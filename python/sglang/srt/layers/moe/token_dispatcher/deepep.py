# 2026 - Modified by MetaX Integrated Circuits (Shanghai) Co., Ltd. All Rights Reserved.
from __future__ import annotations

import inspect
import logging
import os
from contextlib import nullcontext
from dataclasses import dataclass
from typing import TYPE_CHECKING, List, NamedTuple, Optional, Tuple, Union

from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.dp_attention import get_is_extend_in_batch
from sglang.srt.layers.moe.token_dispatcher.base import (
    BaseDispatcher,
    BaseDispatcherConfig,
    CombineInput,
    CombineInputFormat,
    DispatcherBaseHooks,
    DispatchOutput,
    DispatchOutputFormat,
)
from sglang.srt.layers.moe.topk import TopKOutput
from sglang.srt.layers.moe.utils import (
    DeepEPMode,
    DispatcherOutputDtype,
    get_deepep_config,
    get_deepep_output_dtype,
    is_tbo_enabled,
    get_moe_runner_backend,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import (
    get_bool_env_var,
    is_blackwell,
    is_hip,
    is_maca,
    is_npu,
    load_json_config,
)
import triton
from sglang.kernels.ops.moe.ep_moe_kernels import (
    deepep_permute_triton_kernel_opt,
    deepep_post_reorder_triton_kernel,
    deepep_run_moe_deep_preprocess,
)

_is_npu = is_npu()
_use_zbal = _is_npu and envs.SGLANG_ZBAL_LOCAL_MEM_SIZE.get() > 0

if TYPE_CHECKING:
    from sglang.srt.batch_overlap.single_batch_overlap import CombineOverlapArgs

try:
    if _use_zbal:
        from zbal.zbal.deepep_adaptor import Config
        from zbal.zbal_buffer import Buffer
    else:
        from deep_ep import Buffer, Config

    if not _is_npu:
        from sglang.kernels.ops.quantization.fp8_kernel import (
            sglang_per_token_group_quant_fp8,
        )

    use_deepep = True
except ImportError:
    use_deepep = False

from enum import Enum, IntEnum, auto

import torch
import torch.distributed as dist

from sglang.srt.runtime_context import get_resources
SGLANG_DEEPEP_MODE_NORMAL_USE_INT8_QUANT = envs.SGLANG_DEEPEP_MODE_NORMAL_USE_INT8_QUANT.get()
_use_aiter = get_bool_env_var("SGLANG_USE_AITER") and is_hip()

logger = logging.getLogger(__name__)

_NVSHMEM_QP_DEPTH_DEFAULT = 1024

def check_deepep_package() -> str:
    import importlib.metadata

    try:
        importlib.metadata.distribution("mxmesh")
        return "mxmesh"
    except importlib.metadata.PackageNotFoundError:
        try:
            importlib.metadata.distribution("deep_ep")
            return "deep_ep"
        except importlib.metadata.PackageNotFoundError as exc:
            raise FileNotFoundError(
                "Initializing DeepEP requires either the deep_ep or mxmesh package"
            ) from exc

def _set_nvshmem_qp_depth(num_max_dispatch_tokens_per_rank: int) -> None:
    min_qp_depth = 2 * (num_max_dispatch_tokens_per_rank + 1)
    current_qp_depth = int(
        os.environ.get("NVSHMEM_QP_DEPTH", _NVSHMEM_QP_DEPTH_DEFAULT)
    )
    os.environ["NVSHMEM_QP_DEPTH"] = str(
        max(current_qp_depth, _NVSHMEM_QP_DEPTH_DEFAULT, min_qp_depth)
    )


# def _is_mnnvl_fabric_supported() -> bool:
#     if not is_flashinfer_available():
#         return False

#     from flashinfer.comm.mnnvl import is_mnnvl_fabric_supported

#     return is_mnnvl_fabric_supported(torch.cuda.current_device())


def _deepep_precompile_tp_barrier() -> None:
    # DeepEP's all-to-all operation has a much shorter timeout compared to torch.distributed,
    # so if different ranks compile at different speeds, it may quickly trigger a timeout.
    # To avoid this, we use torch.distributed's barrier during the compile stage.
    # We apply this barrier only in the compile stage to prevent extra all-reduce overhead at runtime.
    if envs.SGLANG_IN_DEEPGEMM_PRECOMPILE_STAGE.get():
        get_parallel().tp_group.barrier()


class DeepEPPDispatchHooks(DispatcherBaseHooks):
    def __call__(self, dispatcher: BaseDispatcher):
        for hook_fun in list(self.hook_dict.values()):
            hook_fun(dispatcher)


class DeepEPNormalDispatchOutput(NamedTuple):
    """DeepEP normal dispatch output."""

    hidden_states: torch.Tensor
    hidden_states_scale: Optional[torch.Tensor]
    topk_ids: torch.Tensor
    topk_weights: torch.Tensor
    num_recv_tokens_per_expert: List[int]
    reorder_topk_ids: Optional[torch.Tensor]
    seg_indptr: Optional[torch.Tensor]

    @property
    def format(self) -> DispatchOutputFormat:
        return DispatchOutputFormat.DEEPEP_NORMAL


class DeepEPLLDispatchOutput(NamedTuple):
    """DeepEP low latency dispatch output."""

    hidden_states: torch.Tensor
    hidden_states_scale: Optional[torch.Tensor]
    topk_ids: torch.Tensor
    topk_weights: torch.Tensor
    masked_m: torch.Tensor
    expected_m: int

    @property
    def format(self) -> DispatchOutputFormat:
        return DispatchOutputFormat.DEEPEP_LL


assert isinstance(DeepEPNormalDispatchOutput, DispatchOutput)
assert isinstance(DeepEPLLDispatchOutput, DispatchOutput)


class DeepEPNormalCombineInput(NamedTuple):
    """DeepEP normal combine input."""

    hidden_states: torch.Tensor
    topk_ids: torch.Tensor
    topk_weights: torch.Tensor

    @property
    def format(self) -> CombineInputFormat:
        return CombineInputFormat.DEEPEP_NORMAL


class DeepEPLLCombineInput(NamedTuple):
    """DeepEP low latency combine input."""

    hidden_states: torch.Tensor
    topk_ids: torch.Tensor
    topk_weights: torch.Tensor

    @property
    def format(self) -> CombineInputFormat:
        return CombineInputFormat.DEEPEP_LL


assert isinstance(DeepEPNormalCombineInput, CombineInput)
assert isinstance(DeepEPLLCombineInput, CombineInput)


class DeepEPDispatchMode(IntEnum):
    NORMAL = auto()
    LOW_LATENCY = auto()


def _validate_maca_dispatch(
    group: dist.ProcessGroup,
    rows: int,
    capacity: int,
    rdma_bytes: int = 0,
    qps_per_rank: int = 0,
    heap_bytes: Optional[int] = None,
) -> bool:
    """Check startup limits and report whether any rank had input rows."""
    # Use the same group as the constructor. Every rank must make the same
    # decision, even if only one rank has a small heap or too many rows.
    requests = [None] * group.size()
    dist.all_gather_object(
        requests, (rows, capacity, rdma_bytes, qps_per_rank, heap_bytes), group=group
    )
    for rank, (tokens, limit, required, qps, size) in enumerate(requests):
        if tokens > limit:
            raise ValueError(
                f"DeepEP rank {rank} needs {tokens} dispatch rows but "
                f"SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK={limit}. "
                "Increase the limit or reduce the per-rank capture batch size."
            )
        if size is not None and size < required:
            raise ValueError(
                f"DeepEP rank {rank} has MXSHMEM_SYMMETRIC_SIZE={size} bytes "
                f"but the RDMA buffer alone requires {required} bytes. "
                "Increase the heap or reduce the dispatch capacity."
            )
        if (limit, required, qps) != requests[0][1:4]:
            raise ValueError(
                f"DeepEP ranks 0 and {rank} disagree on dispatch capacity, "
                "RDMA size or queue pairs per rank."
            )
    return any(tokens for tokens, *_ in requests)


class DeepEPBuffer:
    """Managing facade for the process-wide DeepEP comm buffer; the state
    itself lives on ``ctx.resources`` (one entry per process)."""

    @classmethod
    def _state(cls):
        from types import SimpleNamespace

        buffers = get_resources().buffers
        state = buffers.get("deepep_ep_state")
        if state is None:
            state = SimpleNamespace(
                buffer=None,
                dispatch_mode=None,
                hidden_size=None,
                num_max_dispatch_tokens_per_rank=None,
                num_experts=None,
                maca_rdma_bytes=None,
                maca_qps_per_rank=None,
                check_dispatch=False,
                init_memory=None,
            )
            buffers["deepep_ep_state"] = state
        return state

    @classmethod
    def initialization_memory(cls) -> Optional[Tuple[int, int]]:
        """Device and PyTorch reserved byte deltas during MACA buffer creation."""
        return cls._state().init_memory

    @classmethod
    def prepare_capture(cls) -> None:
        # A buffer created eagerly may have only seen a short draft batch.
        # The decode runner warms up the largest bucket before graph recording.
        state = cls._state()
        state.check_dispatch = state.maca_rdma_bytes is not None

    @classmethod
    def get_deepep_buffer(
        cls,
        group: dist.ProcessGroup,
        hidden_size: int,
        param_bytes: int,
        deepep_mode: DeepEPMode,
        num_max_dispatch_tokens_per_rank: int = -1,
        num_experts: int = -1,
        dispatch_rows: Optional[int] = None,
    ):
        state = cls._state()
        if state.buffer is not None:
            if (
                state.check_dispatch
                and dispatch_rows is not None
                and not torch.cuda.is_current_stream_capturing()
            ):
                state.check_dispatch = not _validate_maca_dispatch(
                    group, dispatch_rows, num_max_dispatch_tokens_per_rank
                )
            if (
                state.maca_rdma_bytes is not None
                and num_experts > 0
                and num_max_dispatch_tokens_per_rank > 0
                and deepep_mode.enable_low_latency()
                and (
                    num_experts > state.num_experts
                    or hidden_size > state.hidden_size
                    or num_max_dispatch_tokens_per_rank
                    > state.num_max_dispatch_tokens_per_rank
                )
            ):
                required = Buffer.get_low_latency_rdma_size_hint(
                    num_max_dispatch_tokens_per_rank,
                    hidden_size,
                    group.size(),
                    num_experts,
                )
                # MXSHMEM fixes the number of queue pairs at construction.
                # Spare RDMA bytes cannot cover additional local experts.
                needed_qps = num_experts // group.size()
                if (
                    required > state.maca_rdma_bytes
                    or needed_qps > state.maca_qps_per_rank
                ):
                    raise ValueError(
                        f"DeepEP requires {needed_qps} queue pairs per rank and "
                        f"{required} RDMA bytes but the shared buffer has "
                        f"{state.maca_qps_per_rank} and {state.maca_rdma_bytes}, "
                        "respectively. Size the buffer for "
                        "the largest target/draft layout before startup "
                        f"(SGLANG_DEEPEP_MAX_NUM_EXPERTS={max(state.num_experts, num_experts)})."
                    )
            return state.buffer

        configured_max_num_experts = envs.SGLANG_DEEPEP_MAX_NUM_EXPERTS.get()
        if configured_max_num_experts > 0:
            if configured_max_num_experts < num_experts:
                raise ValueError(
                    "SGLANG_DEEPEP_MAX_NUM_EXPERTS must be greater than or "
                    f"equal to the model's num_experts ({num_experts}), got "
                    f"{configured_max_num_experts}."
                )
            num_experts = configured_max_num_experts

        state.hidden_size = hidden_size
        state.num_max_dispatch_tokens_per_rank = num_max_dispatch_tokens_per_rank
        state.num_experts = num_experts

        num_nvl_bytes, num_rdma_bytes = 0, 0
        if deepep_mode.enable_normal():
            hidden_bytes = hidden_size * param_bytes
            for config in (
                DeepEPConfig.get_instance().normal_dispatch_config
                or Buffer.get_dispatch_config(group.size()),
                DeepEPConfig.get_instance().normal_combine_config
                or Buffer.get_combine_config(group.size()),
            ):
                num_nvl_bytes = max(
                    config.get_nvl_buffer_size_hint(hidden_bytes, group.size()),
                    num_nvl_bytes,
                )
                num_rdma_bytes = max(
                    config.get_rdma_buffer_size_hint(hidden_bytes, group.size()),
                    num_rdma_bytes,
                )
        if deepep_mode.enable_low_latency():
            assert num_max_dispatch_tokens_per_rank != -1
            assert num_experts != -1 and num_experts % group.size() == 0
            if not _is_npu:
                _set_nvshmem_qp_depth(num_max_dispatch_tokens_per_rank)
            num_rdma_bytes = max(
                Buffer.get_low_latency_rdma_size_hint(
                    num_max_dispatch_tokens_per_rank,
                    hidden_size,
                    group.size(),
                    num_experts,
                ),
                num_rdma_bytes,
            )

        # We should calculate num_qps_per_rank consistently with DeepEP's test script logic:
        if deepep_mode == DeepEPMode.NORMAL:
            # refer: https://github.com/deepseek-ai/DeepEP/blob/main/tests/test_internode.py#L235
            num_qps_per_rank = DeepEPConfig.get_instance().num_sms
        elif deepep_mode == DeepEPMode.LOW_LATENCY:
            # refer: https://github.com/deepseek-ai/DeepEP/blob/main/tests/test_low_latency.py#L176
            num_qps_per_rank = num_experts // group.size()
        elif deepep_mode == DeepEPMode.AUTO:
            # low-latency and normal mode all need run
            # refer: https://github.com/deepseek-ai/DeepEP/blob/main/tests/test_internode.py#L235
            num_qps_per_rank = max(
                DeepEPConfig.get_instance().num_sms, num_experts // group.size()
            )
        else:
            raise NotImplementedError

        if not _is_npu:
            total_num_sms = torch.cuda.get_device_properties(
                device="cuda"
            ).multi_processor_count
            if (
                (deepep_mode != DeepEPMode.LOW_LATENCY)
                and not is_tbo_enabled()
                and (DeepEPConfig.get_instance().num_sms < total_num_sms // 2)
            ):
                logger.warning(
                    f"Only use {DeepEPConfig.get_instance().num_sms} SMs for DeepEP communication. "
                    f"This may result in highly suboptimal performance. "
                    f"Consider using --deepep-config to change the behavior."
                )

        # use_mnnvl_fabric = _is_mnnvl_fabric_supported()
        buffer_kwargs = dict(
            low_latency_mode=deepep_mode.enable_low_latency(),
            num_qps_per_rank=num_qps_per_rank,
            # allow_mnnvl=use_mnnvl_fabric,
        )
        logger.error(
            f"## DeepEPBuffer {group.size()=} {num_nvl_bytes=} {num_rdma_bytes=} {num_qps_per_rank=} low_latency_mode={deepep_mode.enable_low_latency()}"
        )
        # Use CU_MEM_HANDLE_TYPE_FABRIC on hardware that advertises MNNVL fabric
        # support, so cross-pod GB200/GB300 EP groups use
        # cuMemImportFromShareableHandle instead of the intra-node-only
        # cudaIpcOpenMemHandle. The DeepEP build we ship is keyed on the CUDA major
        # version:
        #   cu13x -> hybrid-ep, which gates fabric behind a use_fabric kwarg, so we
        #            pass it when the device advertises fabric support.
        #   cu12x -> fzyzcjy/DeepEP, which has no use_fabric kwarg but already
        #            auto-enables fabric in C++ when supported, so we skip it:
        #            https://github.com/fzyzcjy/DeepEP/blob/814e508537c6ffc775d59f6f1b9ba43f3a65968c/csrc/deep_ep.cpp#L52
        # is_cu12 = get_cuda_version()[0] == 12
        # if not is_cu12 and use_mnnvl_fabric:
        #     buffer_kwargs["use_fabric"] = True

        maca_low_latency = (
            is_maca()
            and deepep_mode.enable_low_latency()
            and check_deepep_package() == "deep_ep"
        )
        if maca_low_latency:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("Warm up DeepEP before recording a CUDA graph.")
            heap = os.getenv("MXSHMEM_SYMMETRIC_SIZE", "").strip()
            # Leave defaults and non-byte spellings to the runtime.
            heap_bytes = int(heap) if heap.isdecimal() else None
            state.check_dispatch = not _validate_maca_dispatch(
                group,
                dispatch_rows or 0,
                num_max_dispatch_tokens_per_rank,
                rdma_bytes=num_rdma_bytes,
                qps_per_rank=num_qps_per_rank,
                heap_bytes=heap_bytes,
            )
            free, _ = torch.cuda.mem_get_info()
            reserved = torch.cuda.memory_reserved()
            # RDMA is allocated inside the heap. Free memory can change and
            # the runtime may need other allocations, so this is advisory.
            if free < max(heap_bytes or 0, num_rdma_bytes):
                logger.warning(
                    "DeepEP has %d free device bytes before initialization "
                    "(RDMA=%d bytes, MXSHMEM_SYMMETRIC_SIZE=%s). "
                    "Consider reducing --mem-fraction-static.",
                    free,
                    num_rdma_bytes,
                    heap or "unset",
                )
        state.buffer = Buffer(group, num_nvl_bytes, num_rdma_bytes, **buffer_kwargs)
        if maca_low_latency:
            remaining, _ = torch.cuda.mem_get_info()
            state.maca_rdma_bytes = num_rdma_bytes
            state.maca_qps_per_rank = num_qps_per_rank
            state.init_memory = (
                free - remaining,
                torch.cuda.memory_reserved() - reserved,
            )
            logger.info(
                "DeepEP initialization: device delta=%.2f GiB, free=%.2f GiB",
                (free - remaining) / (1 << 30),
                remaining / (1 << 30),
            )
        return state.buffer

    @classmethod
    def clean_buffer(cls):
        state = cls._state()
        if not state.buffer.low_latency_mode:
            return
        state.buffer.clean_low_latency_buffer(
            state.num_max_dispatch_tokens_per_rank,
            state.hidden_size,
            state.num_experts,
        )

    @classmethod
    def set_dispatch_mode_as_normal(cls):
        cls._state().dispatch_mode = DeepEPDispatchMode.NORMAL

    @classmethod
    def set_dispatch_mode_as_low_latency(cls):
        state = cls._state()
        if state.dispatch_mode == DeepEPDispatchMode.NORMAL:
            cls.clean_buffer()
        state.dispatch_mode = DeepEPDispatchMode.LOW_LATENCY

    @classmethod
    def set_dispatch_mode(cls, mode: DeepEPMode):
        if mode.is_low_latency():
            cls.set_dispatch_mode_as_low_latency()
        elif mode.is_normal():
            cls.set_dispatch_mode_as_normal()
        else:
            raise Exception("unsupported mode")


class DeepEPConfig(BaseDispatcherConfig):
    _instance = None

    def __init__(self):
        config_str = get_deepep_config()
        if config_str:
            config_parsed = load_json_config(config_str)
            if torch.distributed.get_rank() == 0:
                logger.info(f"Use DeepEP Config: {config_parsed}")
            config_dispatch = config_parsed["normal_dispatch"]
            config_combine = config_parsed["normal_combine"]

            self.normal_dispatch_config = Config(**config_dispatch)
            self.normal_combine_config = Config(**config_combine)

            assert config_dispatch["num_sms"] == config_combine["num_sms"]
            self.num_sms = config_dispatch["num_sms"]
        else:
            self.normal_dispatch_config = None
            self.normal_combine_config = None
            self.num_sms = Buffer.num_sms

    @classmethod
    def get_instance(cls):
        if cls._instance is None:
            cls._instance = DeepEPConfig()
        return cls._instance


class _DeepEPDispatcherImplBase:
    def __init__(
        self,
        group: torch.distributed.ProcessGroup,
        router_topk: int,
        permute_fusion: bool,
        num_experts: int,
        num_local_experts: int,
        hidden_size: int,
        params_dtype: torch.dtype,
        deepep_mode: DeepEPMode,
    ):
        if not use_deepep:
            raise ImportError(
                "DeepEP is not installed. Please install DeepEP package from "
                "https://github.com/deepseek-ai/deepep."
            )

        self.group = group
        self.router_topk = router_topk
        self.permute_fusion = permute_fusion
        self.num_experts = num_experts
        self.num_local_experts = num_local_experts
        self.hidden_size = hidden_size
        self.params_dtype = params_dtype
        self.deepep_mode = deepep_mode

        self.params_bytes = 2
        # A large value will lead to large memory occupation, thus users should change it accordingly
        self.num_max_dispatch_tokens_per_rank = (
            envs.SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK.get()
        )
        # DeepEP internode_ll dispatch uses FINISHED_SUM_TAG=1024
        # and the logic requires num-tokens-sent-from-one-rank-to-another-rank less than it
        assert self.num_max_dispatch_tokens_per_rank <= 1024

        self.handle = None

        self.quant_config: Optional[dict] = None

        self.overlap_args: Optional[CombineOverlapArgs] = None
        self.meta_overlap_args: Optional[dict] = None

        self.set_deepep_dispatcher_dtype()

    def _deepep_permute(
        self,
        hidden_states: torch.Tensor,
        topk_idx: torch.Tensor,
        fp8_dtype: Optional[torch.dtype] = None,
        use_fp8_w8a8: bool = False,
        use_block_quant: bool = False,
    ):
        """
        Copy from Megatron-Core token_dispatcher MoEFlexTokenDispatcher
        https://github.com/NVIDIA/Megatron-LM/blob/main/megatron/core/transformer/moe/token_dispatcher.py
        """

        reorder_topk_ids, self.src2dst, seg_indptr = deepep_run_moe_deep_preprocess(
            topk_idx, self.num_local_experts
        )
        num_total_tokens = reorder_topk_ids.numel()
        gateup_input = torch.empty(
            (int(num_total_tokens), hidden_states.shape[1]),
            device=hidden_states.device,
            dtype=(
                fp8_dtype
                if (use_fp8_w8a8 and not use_block_quant)
                else hidden_states.dtype
            ),
        )
        # PreReorder
        # deepep_permute_triton_kernel[(hidden_states.shape[0],)](
        #     hidden_states,
        #     gateup_input,
        #     self.src2dst,
        #     topk_idx,
        #     None,
        #     self.router_topk,
        #     hidden_states.shape[1],
        #     BLOCK_SIZE=512,
        # )
        # TOPK = triton.next_power_of_2(self.router_topk)
        deepep_permute_triton_kernel_opt[(hidden_states.shape[0],)](
            hidden_states,
            gateup_input,
            self.src2dst,
            topk_idx,
            None,
            self.router_topk,
            hidden_states.shape[1],
            BLOCK_SIZE=512,
            K=self.K,
            num_warps = 8
        )

        return reorder_topk_ids, seg_indptr, gateup_input

    def dispatch_a(
        self,
        hidden_states: torch.Tensor,
        topk_output: TopKOutput,
    ):
        raise NotImplementedError

    def dispatch_b(self, *args, **kwargs):
        raise NotImplementedError

    def combine_a(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ):
        raise NotImplementedError

    def combine_b(self, *args, **kwargs):
        raise NotImplementedError

    def _get_buffer(self):
        raise NotImplementedError

    def set_quant_config(self, quant_config: dict) -> None:
        self.quant_config = quant_config
        self.set_deepep_dispatcher_dtype()

    def set_deepep_dispatcher_dtype(self) -> None:
        self.deepep_output_dtype = get_deepep_output_dtype(self)

        # Configuration mapping for each dtype
        config_map = {
            DispatcherOutputDtype.BF16: {
                "use_fp8": False,
                "use_mxfp4": False,
                "use_mxfp8": False,
                "use_nvfp4": False,
            },
            DispatcherOutputDtype.FP8: {
                "use_fp8": True,
                "use_mxfp4": False,
                "use_mxfp8": False,
                "use_nvfp4": False,
            },
            # Needed for Ascend A2/A3 NPU case,
            # despite the use_fp8 flag,
            # quantization will be performed in int8
            DispatcherOutputDtype.INT8: {
                "use_fp8": True,
                "use_mxfp4": False,
                "use_mxfp8": False,
                "use_nvfp4": False,
            },
            DispatcherOutputDtype.NVFP4: {
                "use_fp8": False,
                "use_mxfp4": False,
                "use_mxfp8": False,
                "use_nvfp4": True,
            },
            DispatcherOutputDtype.MXFP4: {
                "use_fp8": False,
                "use_mxfp4": True,
                "use_mxfp8": False,
                "use_nvfp4": False,
            },
            DispatcherOutputDtype.MXFP8: {
                "use_fp8": False,
                "use_mxfp4": False,
                "use_mxfp8": True,
                "use_nvfp4": False,
            },
        }

        # Validate and apply hardware-specific adjustments
        self._validate_and_adjust_dtype()

        # Apply configuration
        config = config_map[self.deepep_output_dtype]
        self.use_fp8 = config["use_fp8"]
        self.use_mxfp4 = config["use_mxfp4"]
        self.use_mxfp8 = config["use_mxfp8"]
        self.use_nvfp4 = config["use_nvfp4"]

        # Handle environment variables
        if _is_npu:
            self._update_int8_quant_env()

    def _validate_and_adjust_dtype(self) -> None:
        """Validate dtype against hardware and adjust if necessary."""
        if _is_npu and self.deepep_output_dtype == DispatcherOutputDtype.FP8:
            from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

            if not is_npu_arch35():
                logger.warning_once(
                    "Ascend A2/A3 NPU does not support fp8 "
                    "deepep_dispatcher_output_dtype; DeepEP will use int8."
                )

        if _is_npu:
            if self.deepep_output_dtype == DispatcherOutputDtype.NVFP4:
                raise RuntimeError(
                    "Ascend A2/A3 NPU does not support nvfp4 deepep_dispatcher_output_dtype."
                )
        else:
            if self.deepep_output_dtype == DispatcherOutputDtype.INT8:
                logger.warning_once(
                    "GPU does not support int8 "
                    "deepep_dispatcher_output_dtype, switching to fp8..."
                )
                self.deepep_output_dtype = DispatcherOutputDtype.FP8
            # NVFP4 is supported on GPU, no adjustment needed

    def _update_int8_quant_env(self) -> None:
        """TODO adapt different quantization schemes for base model and draft model on NPU"""
        pass

    def set_overlap_args(
        self, combine_overlap_args: CombineOverlapArgs, meta_overlap_args: dict
    ) -> None:
        self.overlap_args = combine_overlap_args
        self.meta_overlap_args = meta_overlap_args

    def clear_overlap_args(self) -> None:
        self.overlap_args = None
        self.meta_overlap_args = None


class _DeepEPDispatcherImplNormal(_DeepEPDispatcherImplBase):
    dispatch_mode = DeepEPMode.NORMAL

    def __init__(self, async_finish: bool, **kwargs):
        super().__init__(**kwargs)

        self.async_finish = async_finish
        self.src2dst = None
        self.quant_config = {}
        self.K = triton.next_power_of_2(self.router_topk)

    def dispatch_a(
        self,
        hidden_states: torch.Tensor,
        topk_output: TopKOutput,
    ):
        topk_weights, topk_ids = topk_output.topk_weights, topk_output.topk_ids
        topk_ids = topk_ids.to(torch.int64)
        if deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM and self.use_fp8:
            # TODO hard code 128 block quant,use fp8 communication
            hidden_states = sglang_per_token_group_quant_fp8(
                hidden_states,
                128,
                column_major_scales=deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0,
                scale_tma_aligned=deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0,
                scale_ue8m0=deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0,
            )
        previous_event = Buffer.capture() if self.async_finish else None
        return hidden_states, topk_ids, topk_weights, previous_event

    def _get_quantization_kwargs(self, buffer: Buffer) -> dict:
        if not _is_npu:
            return {}

        dispatch_params = inspect.signature(buffer.dispatch).parameters
        flag_kwargs = {
            "use_fp8": self.use_fp8,
            "use_mxfp4": self.use_mxfp4,
            "use_mxfp8": self.use_mxfp8,
        }
        if all(name in dispatch_params for name in flag_kwargs):
            return flag_kwargs

        if "quant_mode" in dispatch_params:
            if self.use_mxfp4:
                quant_mode = "mx_fp4_e2m1"
            elif self.use_mxfp8:
                quant_mode = "mx_fp8_e4m3"
            elif self.use_fp8:
                quant_mode = "int8"
            else:
                quant_mode = "bf16"
            return {"quant_mode": quant_mode}

        if not self.use_mxfp4 and not self.use_mxfp8:
            # A3's legacy pybind Buffer does not expose its dispatch signature.
            # It selects BF16/INT8 dispatch through the DeepEP runtime instead.
            return {}

        raise RuntimeError(
            "Installed DeepEP normal dispatch does not support either "
            "use_fp8/use_mxfp4/use_mxfp8 or quant_mode."
        )

    def dispatch_b(self, hidden_states, topk_ids, topk_weights, previous_event):
        (
            hidden_states,
            topk_ids,
            topk_weights,
            num_recv_tokens_per_expert,
            event,
        ) = self._dispatch_core(hidden_states, topk_ids, topk_weights, previous_event)
        event.current_stream_wait() if self.async_finish else ()

        if isinstance(hidden_states, tuple):
            hidden_states, hidden_states_scale = hidden_states
        else:
            hidden_states_scale = None

        if SGLANG_DEEPEP_MODE_NORMAL_USE_INT8_QUANT:
            if hidden_states.shape[0] > 0:
                reorder_topk_ids, seg_indptr, hidden_states = self._deepep_permute(
                    hidden_states, topk_ids, fp8_dtype=hidden_states.dtype
                )
            else:
                reorder_topk_ids = torch.empty(
                    (0,), device=hidden_states.device, dtype=torch.int64
                )
                seg_indptr = torch.zeros(
                    (self.num_local_experts + 1,),
                    device=hidden_states.device,
                    dtype=torch.int64,
                )
        else:
            reorder_topk_ids = None
            seg_indptr = None

        return DeepEPNormalDispatchOutput(
            hidden_states,
            hidden_states_scale,
            topk_ids,
            topk_weights,
            num_recv_tokens_per_expert,
            reorder_topk_ids,
            seg_indptr
        )

    def _dispatch_core(
        self,
        x: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        previous_event,
    ):
        buffer = self._get_buffer()
        (
            num_tokens_per_rank,
            num_tokens_per_rdma_rank,
            num_tokens_per_expert,
            is_token_in_rank,
            previous_event,
        ) = buffer.get_dispatch_layout(
            topk_ids,
            self.num_experts,
            previous_event=previous_event,
            async_finish=self.async_finish,
            allocate_on_comm_stream=previous_event is not None,
        )
        # FIXME: `handle` should be transmitted with tokens from dispatch to combine.
        # However, doing this would incur an unknown synchronization error, but keeping
        # `handle` as a member variable works.

        _deepep_precompile_tp_barrier()
        npu_quantization_opts = self._get_quantization_kwargs(buffer)
        (
            recv_x,
            recv_topk_ids,
            recv_topk_weights,
            num_recv_tokens_per_expert,
            self.handle,
            event,
        ) = buffer.dispatch(
            x,
            topk_idx=topk_ids,
            topk_weights=topk_weights,
            num_tokens_per_rank=num_tokens_per_rank,
            num_tokens_per_rdma_rank=num_tokens_per_rdma_rank,
            is_token_in_rank=is_token_in_rank,
            num_tokens_per_expert=num_tokens_per_expert,
            previous_event=previous_event,
            async_finish=self.async_finish,
            allocate_on_comm_stream=(previous_event is not None) and self.async_finish,
            expert_alignment=128 if deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM else 1,
            config=DeepEPConfig.get_instance().normal_dispatch_config,
            **npu_quantization_opts,
        )
        get_global_expert_distribution_recorder().on_deepep_dispatch_normal(
            num_recv_tokens_per_expert,
            num_tokens_per_rank=num_tokens_per_rank,
            num_tokens_per_rdma_rank=num_tokens_per_rdma_rank,
            num_tokens_per_expert=num_tokens_per_expert,
        )

        return (
            recv_x,
            recv_topk_ids,
            recv_topk_weights,
            num_recv_tokens_per_expert,
            event,
        )

    def combine_a(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ):

        if not SGLANG_DEEPEP_MODE_NORMAL_USE_INT8_QUANT or deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM or _use_aiter or _is_npu:
            output = hidden_states
        else:
            # raise NotImplementedError()  # triton runner was supported but it's temporarily disabled
            if hidden_states.shape[0] > 0:
                num_tokens = self.src2dst.shape[0] // self.router_topk
                output = torch.empty(
                    (num_tokens, hidden_states.shape[1]),
                    device=hidden_states.device,
                    dtype=hidden_states.dtype,
                )
                deepep_post_reorder_triton_kernel[(num_tokens,)](
                    hidden_states,
                    output,
                    self.src2dst,
                    topk_ids,
                    topk_weights,
                    self.router_topk,
                    hidden_states.shape[1],
                    routed_scaling_factor=1.0,
                    BLOCK_SIZE=512,
                )
            else:
                output = torch.zeros(
                    (0, hidden_states.shape[1]),
                    device=hidden_states.device,
                    dtype=hidden_states.dtype,
                )

        previous_event = Buffer.capture() if self.async_finish else None
        return output, previous_event

    def combine_b(self, output, previous_event):
        hidden_states, event = self._combine_core(output, previous_event)
        event.current_stream_wait() if self.async_finish else ()
        self.handle = None
        self.src2dst = None
        return hidden_states

    def _combine_core(self, x: torch.Tensor, previous_event):
        buffer = self._get_buffer()
        _deepep_precompile_tp_barrier()
        combined_x, _, event = buffer.combine(
            x,
            self.handle,
            async_finish=self.async_finish,
            previous_event=previous_event,
            allocate_on_comm_stream=previous_event is not None,
            config=DeepEPConfig.get_instance().normal_combine_config,
        )
        return combined_x, event

    def _get_buffer(self):
        DeepEPBuffer.set_dispatch_mode_as_normal()

        return DeepEPBuffer.get_deepep_buffer(
            self.group,
            self.hidden_size,
            self.params_bytes,
            self.deepep_mode,
            self.num_max_dispatch_tokens_per_rank,
            self.num_experts,
        )


class _DeepEPDispatcherImplLowLatency(_DeepEPDispatcherImplBase):
    dispatch_mode = DeepEPMode.LOW_LATENCY

    def __init__(self, return_recv_hook: bool, **kwargs):
        super().__init__(**kwargs)
        self.enable_mxmesh = False
        if check_deepep_package() == "mxmesh":
            self.enable_mxmesh = True

        """
        num_max_dispatch_tokens_per_rank: the actual batch size in the decoding engine should be less than 256
        https://github.com/deepseek-ai/DeepEP?tab=readme-ov-file#example-use-in-inference-decoding
        """
        self.return_recv_hook = return_recv_hook
        self.device_module = torch.get_device_module()
        self.quant_config = {}

    def dispatch_a(
        self,
        hidden_states: torch.Tensor,
        topk_output: TopKOutput,
    ):
        buffer = self._get_buffer(dispatch_rows=hidden_states.shape[0])
        topk_weights, topk_ids = topk_output.topk_weights, topk_output.topk_ids
        topk_ids = topk_ids.to(torch.int64)
        expected_m = (
            hidden_states.shape[0] * buffer.group_size * topk_ids.shape[1]
            + self.num_experts
        ) // self.num_experts
        hidden_states, masked_m, event, hook = self._dispatch_core(
            hidden_states,
            topk_ids,
            topk_weights,
        )
        return (
            hidden_states,
            topk_ids,
            topk_weights,
            masked_m,
            expected_m,
            event,
            hook,
        )

    def dispatch_b(
        self,
        hidden_states,
        topk_ids,
        topk_weights,
        masked_m,
        expected_m,
        event,
        hook,
    ):
        hook() if self.return_recv_hook else event.current_stream_wait()

        get_global_expert_distribution_recorder().on_deepep_dispatch_low_latency(
            masked_m
        )

        if isinstance(hidden_states, tuple):
            hidden_states, hidden_states_scale = hidden_states
        else:
            hidden_states_scale = None

        deepep_output = DeepEPLLDispatchOutput(
            hidden_states,
            hidden_states_scale,
            topk_ids,
            topk_weights,
            masked_m,
            expected_m,
        )
        return deepep_output

    def _dispatch_core(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
       topk_weights: Optional[torch.Tensor]=None,
    ):
        use_nvfp4 = use_fp8 = False
        input_global_scale = None
        # input_global_scale = self.quant_config.get("input_global_scale", None)

        bf16_dispatch = self.quant_config.get("bf16_dispatch", False)
        packed_int8_dispatch = self.quant_config.get(
            "per_token_quant_int8_pack", False
        )
        if packed_int8_dispatch:
            from sglang.kernels.ops.quantization.int8_kernel import (
                per_token_quant_int8_pack,
            )

            hidden_states = per_token_quant_int8_pack(hidden_states)
            bf16_dispatch = True
        if input_global_scale is not None:
            use_nvfp4 = True
        else:
            backend = get_moe_runner_backend()
            # BF16 dispatch is needed when:
            #   - quant_config requests BF16 dispatch explicitly
            #   - flashinfer_cutedsl: kernel quantizes to NVFP4 internally
            #   - NPU with SGLANG_DEEPEP_BF16_DISPATCH: INT8 input + BF16 weight GMM not supported
            #   - deep_gemm with SGLANG_DEEPEP_BF16_DISPATCH: user requests BF16 dispatch
            need_bf16_dispatch = (
                bf16_dispatch
                or backend.is_flashinfer_cutedsl()
                or (_is_npu and envs.SGLANG_DEEPEP_BF16_DISPATCH.get())
                or (backend.is_deep_gemm() and envs.SGLANG_DEEPEP_BF16_DISPATCH.get())
            )
            if not need_bf16_dispatch:
                use_fp8 = True

        # round_scale / use_ue8m0 are FP8-DeepGEMM specific. Dropping use_ue8m0
        # makes DeepEP return fp32 column-major scales the e8m0 cast cannot view.
        # fp8_deepgemm_scale_opts = (
        #     dict(
        #         round_scale=deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM
        #         and deep_gemm_wrapper.DEEPGEMM_BLACKWELL,
        #         use_ue8m0=deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM
        #         and deep_gemm_wrapper.DEEPGEMM_BLACKWELL,
        #     )
        #     if self.use_fp8
        #     else dict()
        # )

        buffer = self._get_buffer()
        _deepep_precompile_tp_barrier()
        # npu_mxfp_quantization_opts = self._get_npu_mxfp_quantization_kwargs(buffer)
        packed_recv_hidden, self.packed_recv_count, self.handle, event, hook = (
            buffer.low_latency_dispatch(
                hidden_states,
                topk_ids,
                **(dict(topk_weights=topk_weights) if self.enable_mxmesh else dict()),
                num_max_dispatch_tokens_per_rank=self.num_max_dispatch_tokens_per_rank,
                num_experts=self.num_experts,
                use_fp8=use_fp8,
                **(dict(use_nvfp4=True) if use_nvfp4 else dict()),
                **(
                    dict(x_global_scale=input_global_scale)
                    if input_global_scale is not None
                    else dict()
                ),
                async_finish=not self.return_recv_hook,
                return_recv_hook=self.return_recv_hook,
                # **fp8_deepgemm_scale_opts,
            )
        )
        return packed_recv_hidden, self.packed_recv_count, event, hook

    def _get_npu_mxfp_quantization_kwargs(self, buffer: Buffer) -> dict:
        if not _is_npu:
            return {}

        parameters = inspect.signature(buffer.low_latency_dispatch).parameters
        if any(
            parameter.kind is inspect.Parameter.VAR_KEYWORD
            for parameter in parameters.values()
        ):
            return {
                "use_mxfp4": self.use_mxfp4,
                "use_mxfp8": self.use_mxfp8,
            }
        return {
            name: value
            for name, value in {
                "use_mxfp4": self.use_mxfp4,
                "use_mxfp8": self.use_mxfp8,
            }.items()
            if name in parameters
        }

    def combine_a(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ):
        hidden_states, event, hook = self._combine_core(
            hidden_states,
            topk_ids,
            topk_weights,
        )
        return hidden_states, event, hook

    def combine_b(self, hidden_states, event, hook):
        overlap_args = self.overlap_args
        if overlap_args is not None:
            overlap_args.stream.wait_stream(self.device_module.current_stream())

        hook() if self.return_recv_hook else event.current_stream_wait()

        if overlap_args is not None:
            self.device_module.current_stream().wait_stream(overlap_args.stream)

        return hidden_states

    def _combine_core(
        self,
        hidden_states: torch.Tensor,
        topk_ids: torch.Tensor,
        topk_weights: torch.Tensor,
    ):
        buffer = self._get_buffer()
        overlap_args = self.overlap_args
        meta_overlap_args = self.meta_overlap_args

        ctx = nullcontext()
        if overlap_args is not None:
            overlap_args.stream.wait_event(overlap_args.wait_event)
            ctx = torch.cuda.stream(overlap_args.stream)

            if is_blackwell():
                overlap_args_dict = dict(
                    overlap=overlap_args.overlap,
                    src_signals=overlap_args.signal,
                    src_signal_expect_value=overlap_args.threshold,
                )
            else:
                overlap_args_dict = dict(
                    overlap=overlap_args.overlap,
                    packed_recv_count=self.packed_recv_count,
                    comp_signal=overlap_args.signal,
                    block_m=meta_overlap_args["block_m"],
                    threshold=meta_overlap_args["threshold"],
                    num_sms=overlap_args.num_sms,
                )
        else:
            overlap_args_dict = {}

        with ctx:
            _deepep_precompile_tp_barrier()
            combined_hidden_states, event, hook = buffer.low_latency_combine(
                x=hidden_states,
                topk_idx=topk_ids,
                topk_weights=topk_weights,
                handle=self.handle,
                async_finish=not self.return_recv_hook,
                return_recv_hook=self.return_recv_hook,
                **overlap_args_dict,
            )

        self.packed_recv_count = self.handle = None
        return combined_hidden_states, event, hook

    def _get_buffer(self, dispatch_rows: Optional[int] = None):
        DeepEPBuffer.set_dispatch_mode_as_low_latency()
        return DeepEPBuffer.get_deepep_buffer(
            self.group,
            self.hidden_size,
            self.params_bytes,
            self.deepep_mode,
            self.num_max_dispatch_tokens_per_rank,
            self.num_experts,
            dispatch_rows=dispatch_rows,
        )


@dataclass
class _Stage(Enum):
    INITIAL = auto()
    AFTER_DISPATCH_A = auto()
    AFTER_DISPATCH_B = auto()
    AFTER_COMBINE_A = auto()


class DeepEPDispatcher(BaseDispatcher):
    def __init__(
        self,
        group: torch.distributed.ProcessGroup,
        router_topk: int,
        permute_fusion: bool = False,
        num_experts: int = None,
        num_local_experts: int = None,
        hidden_size: int = None,
        params_dtype: torch.dtype = None,
        deepep_mode: DeepEPMode = DeepEPMode.AUTO,
        async_finish: bool = False,
        return_recv_hook: bool = False,
    ):
        super().__init__()

        self.deepep_mode = deepep_mode

        common_kwargs = dict(
            group=group,
            router_topk=router_topk,
            permute_fusion=permute_fusion,
            num_experts=num_experts,
            num_local_experts=num_local_experts,
            hidden_size=hidden_size,
            params_dtype=params_dtype,
            deepep_mode=deepep_mode,
        )

        if self.deepep_mode.enable_low_latency():
            self._low_latency_dispatcher = _DeepEPDispatcherImplLowLatency(
                return_recv_hook=return_recv_hook,
                **common_kwargs,
            )
        if self.deepep_mode.enable_normal():
            self._normal_dispatcher = _DeepEPDispatcherImplNormal(
                async_finish=async_finish,
                **common_kwargs,
            )

        self._stage = _Stage.INITIAL
        self._deepep_dispatch_hooks = DeepEPPDispatchHooks()

        # DeepEP/Mooncake/Nixl mark invalid topk slots with -1; the AITER
        # pre_permute reroutes them to a sink slot at index num_local_experts,
        # which is masked off here.
        self.expert_mask_gpu = None
        if _use_aiter and num_local_experts is not None:
            expert_mask = torch.zeros(
                num_local_experts + 1,
                device=torch.cuda.current_device(),
                dtype=torch.int,
            )
            expert_mask[:-1] = 1
            self.expert_mask_gpu = expert_mask

    def dispatch(
        self,
        hidden_states: torch.Tensor,
        topk_output: TopKOutput,
    ) -> DispatchOutput:
        self.dispatch_a(hidden_states, topk_output)
        if self._deepep_dispatch_hooks is not None:
            self._deepep_dispatch_hooks(self)
        ret = self.dispatch_b()
        return ret

    def dispatch_a(
        self,
        hidden_states: torch.Tensor,
        topk_output: TopKOutput,
    ):
        self._update_stage(_Stage.INITIAL, _Stage.AFTER_DISPATCH_A)
        inner_state = self._get_impl().dispatch_a(
            hidden_states=hidden_states,
            topk_output=topk_output,
        )
        self._dispatch_intermediate_state = inner_state

    def dispatch_b(self):
        self._update_stage(_Stage.AFTER_DISPATCH_A, _Stage.AFTER_DISPATCH_B)
        inner_state = self._dispatch_intermediate_state
        del self._dispatch_intermediate_state
        return self._get_impl().dispatch_b(*inner_state)

    def combine(
        self,
        combine_input: CombineInput,
    ) -> torch.Tensor:
        self.combine_a(combine_input)
        ret = self.combine_b()
        return ret

    def combine_a(
        self,
        combine_input: CombineInput,
    ):
        hidden_states, topk_ids, topk_weights = combine_input
        self._update_stage(_Stage.AFTER_DISPATCH_B, _Stage.AFTER_COMBINE_A)
        inner_state = self._get_impl().combine_a(
            hidden_states=hidden_states,
            topk_ids=topk_ids,
            topk_weights=topk_weights,
        )
        self._combine_intermediate_state = inner_state

    def combine_b(self):
        self._update_stage(_Stage.AFTER_COMBINE_A, _Stage.INITIAL)
        inner_state = self._combine_intermediate_state
        del self._combine_intermediate_state
        return self._get_impl().combine_b(*inner_state)

    def _get_impl(self) -> _DeepEPDispatcherImplBase:
        is_extend_in_batch = get_is_extend_in_batch()
        resolved_deepep_mode = self.deepep_mode.resolve(is_extend_in_batch)
        if resolved_deepep_mode == DeepEPMode.NORMAL:
            return self._normal_dispatcher
        elif resolved_deepep_mode == DeepEPMode.LOW_LATENCY:
            return self._low_latency_dispatcher
        else:
            raise ValueError(f"Invalid deepep_mode: {self.deepep_mode}")

    def _update_stage(self, old_stage, new_stage):
        assert self._stage == old_stage
        self._stage = new_stage

    def set_quant_config(self, quant_config: dict):
        super().set_quant_config(quant_config)
        if self.deepep_mode.enable_low_latency():
            self._low_latency_dispatcher.set_quant_config(quant_config)
        if self.deepep_mode.enable_normal():
            self._normal_dispatcher.set_quant_config(quant_config)

    def set_overlap_args(
        self, combine_overlap_args: CombineOverlapArgs, meta_overlap_args: dict
    ):
        super().set_overlap_args(combine_overlap_args, meta_overlap_args)
        if self.deepep_mode.enable_low_latency():
            self._low_latency_dispatcher.set_overlap_args(
                combine_overlap_args, meta_overlap_args
            )
        if self.deepep_mode.enable_normal():
            self._normal_dispatcher.set_overlap_args(
                combine_overlap_args, meta_overlap_args
            )

    def clear_overlap_args(self):
        super().clear_overlap_args()
        if self.deepep_mode.enable_low_latency():
            self._low_latency_dispatcher.clear_overlap_args()
        if self.deepep_mode.enable_normal():
            self._normal_dispatcher.clear_overlap_args()

    def register_deepep_dispatch_hook(self, hook):
        return self._deepep_dispatch_hooks.register_hook(hook)
