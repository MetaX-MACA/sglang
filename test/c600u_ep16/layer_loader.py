"""Set up frozen SGLang and load the selected decoder layer weights."""

from contextlib import contextmanager
import json


def require(condition, message):
    if not condition:
        raise ValueError(message)


@contextmanager
def ep16_runtime(
    checkpoint, rank, world=16, *, mode="target_verify", dspark_block_size=5
):
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.distributed.parallel_state import (
        destroy_distributed_environment,
        destroy_model_parallel,
        get_moe_ep_group,
        init_distributed_environment,
        initialize_model_parallel,
    )
    from sglang.srt.layers.dp_attention import initialize_dp_attention
    from sglang.srt.layers.moe.utils import initialize_moe_config
    from sglang.srt.runtime_context import SpawnRanks, publish
    from sglang.srt.server_args import prepare_server_args

    parallel = ["--tp-size", str(world), "--ep-size", str(world), "--pp-size", "1"]
    if world == 16:
        parallel.extend(("--attn-dp-size", str(world), "--enable-dp-lm-head"))
    require(mode in ("decode", "target_verify"), "unexpected main-model forward mode")
    speculative = (
        [
            "--speculative-algorithm",
            "DSPARK",
            "--speculative-dspark-block-size",
            str(dspark_block_size),
        ]
        if mode == "target_verify"
        else []
    )
    args = prepare_server_args(
        [
            "--model-path",
            str(checkpoint),
            "--trust-remote-code",
            "--device",
            "cuda",
            *parallel,
            *speculative,
            "--attention-backend",
            "dsv4",
            "--moe-a2a-backend",
            "deepep",
            "--moe-runner-backend",
            "deep_gemm",
            "--deepep-mode",
            "low_latency",
            "--deepep-dispatcher-output-dtype",
            "bf16",
            "--language-model-only",
        ]
    )
    args.disaggregation_mode = "decode"
    publish(
        args,
        role="scheduler",
        ranks=SpawnRanks(world_rank=rank, dp_rank=None, gpu_id=rank),
    )
    initialize_moe_config()
    init_distributed_environment(
        world_size=world,
        rank=rank,
        local_rank=rank,
        backend="nccl",
        timeout=180,
        moe_a2a_backend="deepep",
    )
    try:
        initialize_model_parallel()
        initialize_dp_attention(args)
        yield args, ModelConfig.from_server_args(args), get_moe_ep_group()
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()


def load_native_layer(root, device, model_config, load_format, part, *, layer_id):
    """Use the stock checkpoint loader and retain the actual module layer ID."""
    import torch
    from safetensors import safe_open
    from sglang.srt.environ import envs
    from sglang.srt.configs.load_config import LoadConfig
    from sglang.srt.layers.layer_boundary import get_attn_tp_context
    from sglang.srt.model_loader.loader import (
        DefaultModelLoader,
        _get_quantization_config,
    )
    from sglang.srt.models import deepseek_v2, deepseek_v4
    from sglang.srt.runtime_context import get_parallel

    cfg = model_config.hf_text_config
    require(cfg.model_type == "deepseek_v41", "unexpected checkpoint architecture")
    quant = _get_quantization_config(model_config, LoadConfig(load_format=load_format))
    require(quant is not None, "missing frozen FP8/FP4 loader")
    get_attn_tp_context().init_context(cfg.q_lora_rank, is_dsa=True)
    require(
        type(layer_id) is int and 0 <= layer_id < cfg.num_hidden_layers,
        "layer outside the main decoder",
    )
    prefix = f"model.layers.{layer_id}"
    # Use the stream selection from DeepseekV4Model and its decoder layer.
    overlap = envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.get()
    multi = (
        deepseek_v4._is_cuda
        or (
            deepseek_v4._is_hip and (envs.SGLANG_ROCM_USE_MULTI_STREAM.get() or overlap)
        )
        or (deepseek_v4._is_npu and envs.SGLANG_NPU_USE_MULTI_STREAM.get())
    )
    streams = (
        [
            torch.get_device_module().Stream()
            for _ in range(5 if deepseek_v4._is_cuda or deepseek_v4._is_npu else 2)
        ]
        if overlap and multi
        else None
    )
    routed_stream = (
        torch.get_device_module().Stream()
        if part == "experts"
        and deepseek_v4._is_cuda
        and cfg.hc_pre_from_prev_sublayer
        and overlap
        else None
    )
    dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(model_config.dtype)
        with torch.device(device):
            if part == "experts":
                name, checkpoint_prefix = "mlp", f"layers.{layer_id}.ffn."
                module = deepseek_v2.DeepseekV2MoE(
                    cfg,
                    layer_id,
                    quant_config=quant,
                    prefix=f"{prefix}.mlp",
                    is_deepseek_v4=True,
                    alt_stream=streams[0]
                    if streams
                    and (
                        deepseek_v4._is_cuda
                        or envs.SGLANG_ROCM_USE_MULTI_STREAM.get()
                        or envs.SGLANG_NPU_USE_MULTI_STREAM.get()
                    )
                    else None,
                    routed_quant_stream=routed_stream,
                    vl_correction_bias=cfg.vision_n_layers > 0
                    and not getattr(cfg, "language_model_only", False),
                )
            else:
                raise ValueError(f"unknown decoder checkpoint part: {part}")
    finally:
        torch.set_default_dtype(dtype)

    cls = deepseek_v4.DeepseekV4ForCausalLM
    loader_model = cls.__new__(cls)
    torch.nn.Module.__init__(loader_model)
    loader_model.config = cfg
    loader_model.quant_config = quant
    loader_model.wo_a_fp8 = deepseek_v4.wo_a_fp8_gemm_enabled(quant)
    loader_model.use_npu_arch35_mxfp8_wo_a = deepseek_v4.use_npu_arch35_mxfp8_wo_a(
        quant
    )
    loader_model.num_fused_shared_experts = getattr(
        module, "num_fused_shared_experts", 0
    )
    loader_model.vision = None
    loader_model.pp_group = get_parallel().pp_group
    loader_model._mhc_prewarmed_at_load = True
    layer = torch.nn.Module()
    setattr(layer, name, module)
    # Native model post-load calls this after applying any attention transforms.
    # The selected submodule has no mHC norms.
    layer.refresh_mhc_norm_weight_cache = lambda: None
    loader_model.model = torch.nn.Module()
    loader_model.model.layers = torch.nn.ModuleList(
        [torch.nn.Identity() for _ in range(layer_id)] + [layer]
    )
    loader_model.model.start_layer, loader_model.model.end_layer = (
        layer_id,
        layer_id + 1,
    )
    if part != "attention":
        # Skip only the post-load hooks of the absent attention and mHC modules.
        # The loader still runs process_weights_after_loading on all MoE linears.
        loader_model.post_load_weights = lambda **kwargs: None

    index = json.loads((root / "model.safetensors.index.json").read_bytes())[
        "weight_map"
    ]
    shards = {}
    for key, file in index.items():
        if key.startswith(checkpoint_prefix):
            shards.setdefault(file, []).append(key)
    require(bool(shards), f"no checkpoint weights matched {checkpoint_prefix}")

    def weights():
        for file, keys in sorted(shards.items()):
            with safe_open(str(root / file), framework="pt", device="cpu") as handle:
                for key in keys:
                    yield key, handle.get_tensor(key)

    DefaultModelLoader.load_weights_and_postprocess(loader_model, weights(), device)
    return module.eval()


def load_with_sync(loader, checkpoint, device, config, load_format, layer):
    from unittest.mock import patch
    import torch
    from sglang.srt.models import deepseek_v4

    cls = deepseek_v4.DeepseekV4ForCausalLM
    original = cls.load_weights

    def held_load(model, weights, *args, **kwargs):
        held = []

        def retained():
            for name, value in weights:
                held.append(value)
                yield name, value

        result = original(model, retained(), *args, **kwargs)
        torch.cuda.synchronize(device)
        return result

    with (
        patch.object(deepseek_v4, "should_async_load", lambda weight: False),
        patch.object(cls, "load_weights", held_load),
    ):
        moe = loader(checkpoint, device, config, load_format, "experts", layer_id=layer)
        torch.cuda.synchronize(device)
    return moe
