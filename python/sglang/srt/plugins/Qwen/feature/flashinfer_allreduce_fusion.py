# SPDX-License-Identifier: Apache-2.0
"""Enable the MetaX FlashInfer TRTLLM allreduce fusion backend.

Requires a MACA FlashInfer build exposing the unified allreduce_fusion and
create_allreduce_fusion_workspace APIs with fine-grained IPC support.
Reuse the native workspace manager, communication groups and norm fallback.
"""

import logging

logger = logging.getLogger(__name__)
_FUSION = "sglang.srt.layers.flashinfer_comm_fusion"
_ADD_NORM = "sglang.srt.layers.layer_boundary.residual.add_norm"


class MacaCommView:
    """Only SGLang's private view changes; flashinfer.comm is not mutated."""

    def __init__(self, comm):
        self._comm = comm

    def __getattr__(self, name):
        return getattr(self._comm, name)

    def allreduce_fusion(self, *args, **kwargs):
        # Both audited SGLang call sites pass this by keyword. Supporting the
        # fourth positional argument too preserves the original API shape.
        if len(args) >= 4:
            args = (*args[:3], False, *args[4:])
        else:
            kwargs["launch_with_pdl"] = False
        return self._comm.allreduce_fusion(*args, **kwargs)


def resolve_backend(backend, is_multi_node=False):
    # This function is registered only on MACA. TRTLLM here names the vendor's
    # ported fine-grained IPC backend, not an NVIDIA capability emulation.
    if is_multi_node:
        raise ValueError("FlashInfer MACA TRTLLM fusion supports single-node only")
    if backend in ("auto", "trtllm"):
        return "trtllm"
    raise ValueError(
        f"FlashInfer MACA fusion backend {backend!r} is not supported; "
        "the native implementation provides trtllm"
    )


def make_backend_resolver(fusion):
    def resolve_maca_backend(backend, is_multi_node=False):
        resolved = resolve_backend(backend, is_multi_node)
        comm = fusion._flashinfer_comm
        if comm is not None and not isinstance(comm, MacaCommView):
            # Both native SGLang call sites use this private module reference.
            # Leave the public FlashInfer module and registered Torch ops intact.
            fusion._flashinfer_comm = MacaCommView(comm)
        return resolved

    return resolve_maca_backend


def make_fusion_gate(add_norm):
    def apply_flashinfer_allreduce_fusion(batch_size):
        # Keep the native 0.5.21 gate except for its NVIDIA-only SM check.
        # Read the published backend, not the CLI bool cleared by serving_hook.
        return (
            add_norm._is_flashinfer_available
            and not add_norm.is_dp_attention_enabled()
            and add_norm.get_exec().comm.flashinfer_allreduce_fusion_backend
            is not None
            and not add_norm.uses_cutedsl_ar_fusion()
            and not add_norm.is_flashinfer_allreduce_unavailable()
            and batch_size > 0
            and batch_size <= add_norm.FUSE_ALLREDUCE_MAX_BATCH_SIZE
        )

    return apply_flashinfer_allreduce_fusion


def preflight_check_workspace_memory(
    world_size,
    max_token_num,
    hidden_dim,
    dtype,
    cpu_group=None,
    use_symm_device_memory=True,
):
    import torch
    import torch.distributed as dist
    from sglang.srt.runtime_context import get_parallel

    group = cpu_group
    if group is None:
        tp_group = get_parallel().tp_group
        if tp_group.world_size <= 1:
            return True
        group = tp_group.cpu_group

    allocation_sizes = []
    allocated = []
    local_ok = False
    try:
        from flashinfer.comm.cuda_ipc import cudart
        from flashinfer.comm.trtllm_ar import BarrierFlagCount, MAX_COMM_SIZE, round_up

        if world_size not in (2, 4) or dtype not in (torch.float16, torch.bfloat16):
            raise ValueError("FlashInfer MACA workspace requires TP2/TP4 and FP16/BF16")
        if max_token_num <= 0 or hidden_dim <= 0:
            raise ValueError("FlashInfer workspace dimensions must be positive")

        buffer_size = world_size * max_token_num * hidden_dim * 2
        flag_size = world_size * BarrierFlagCount * 4
        lamport_comm_size = min(buffer_size, MAX_COMM_SIZE)
        allocation_sizes = [
            round_up(size, 16)
            for size in (buffer_size, flag_size, lamport_comm_size * 3)
        ]

        for size in allocation_sizes:
            pointer = cudart.cudaMallocFineGrained(size)
            allocated.append(pointer)
            cudart.cudaMemset(pointer, 0, size)
            cudart.cudaIpcGetMemHandle(pointer)
        local_ok = True
    except Exception as exc:
        logger.warning("FlashInfer fine-grained IPC preflight failed: %s", exc)
    finally:
        for pointer in reversed(allocated):
            try:
                cudart.cudaFree(pointer)
            except Exception as exc:
                logger.warning("FlashInfer IPC preflight cleanup failed: %s", exc)
                local_ok = False

    flag = torch.tensor([1 if local_ok else 0], dtype=torch.int32)
    dist.all_reduce(flag, op=dist.ReduceOp.BAND, group=group)

    logger.debug(
        "FlashInfer workspace preflight [rank %s]: probe=%.2f GB, "
        "local_probe=%s, vote=%s",
        dist.get_rank(group=group),
        sum(allocation_sizes) / 1e9,
        "OK" if local_ok else "FAIL",
        "PROCEED" if flag.item() == 1 else "SKIP",
    )
    if flag.item() == 0:
        logger.warning(
            "FlashInfer fine-grained IPC preflight failed on at least one rank. "
            "Skipping allreduce fusion to avoid cross-rank desync."
        )
        return False
    return True


def hooks():
    from sglang.srt.utils import is_flashinfer_available, is_maca

    if not is_maca():
        return ()
    if not is_flashinfer_available():
        logger.warning(
            "MetaX FlashInfer AllReduce Fusion unavailable: FlashInfer is not "
            "available or is disabled; skipping fusion hooks."
        )
        return ()

    from sglang.srt.layers import flashinfer_comm_fusion

    fusion = flashinfer_comm_fusion
    if fusion._flashinfer_comm is None:
        # The base module already handles missing unified FlashInfer APIs.
        # Do not prevent the other Qwen features from registering.
        logger.warning(
            "MetaX FlashInfer AllReduce Fusion unavailable: requires "
            "flashinfer.comm.allreduce_fusion and "
            "flashinfer.comm.create_allreduce_fusion_workspace; "
            "skipping fusion hooks."
        )
        return ()

    from sglang.srt.layers.layer_boundary.residual import add_norm
    from sglang.srt.plugins.hook_registry import HookType

    return (
        (
            f"{_FUSION}._resolve_backend",
            make_backend_resolver(fusion),
            HookType.REPLACE,
        ),
        (
            f"{_FUSION}._preflight_check_workspace_memory",
            preflight_check_workspace_memory,
            HookType.REPLACE,
        ),
        (
            f"{_ADD_NORM}.flashinfer_ar_fusion_applies",
            make_fusion_gate(add_norm),
            HookType.REPLACE,
        ),
    )
