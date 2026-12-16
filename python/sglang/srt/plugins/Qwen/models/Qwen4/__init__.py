"""Qwen4 MoE model support for the MetaX 0.5.21 runtime."""

import os
from functools import wraps
from importlib.util import find_spec

from sglang.srt.configs.qwen4_exp import Qwen4ExpConfig
from transformers import AutoConfig


def normalize(data):
    if data.get("model_type") != "qwen4_moe":
        return data
    cfg = dict(data, model_type="qwen4_exp")
    cfg["architectures"] = [
        "Qwen4ExpForConditionalGeneration"
        if name == "Qwen4MoeForConditionalGeneration"
        else name
        for name in data["architectures"]
    ]
    cfg["text_config"] = dict(
        data["text_config"], model_type="qwen4_exp_text", source_model_type="qwen4_moe"
    )
    if isinstance(data.get("vision_config"), dict):
        cfg["vision_config"] = dict(
            data["vision_config"], model_type="qwen4_exp_vision"
        )
    return cfg


class Qwen4MoeConfig(Qwen4ExpConfig):
    model_type = "qwen4_moe"

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        return Qwen4ExpConfig.from_dict(normalize(config_dict), **kwargs)


def register():
    if (
        os.getenv("SGLANG_ENABLE_QWEN_PLUGIN", "0") != "1"
        and os.getenv("SGLANG_ENABLE_QWEN", "0") != "1"
    ):
        return
    if find_spec("qwen_sparse_attn") is None:
        os.environ.setdefault("SGLANG_QSA_USE_EXTERNAL_KERNEL", "0")
    os.environ.setdefault("SGLANG_GDN_CHUNK_H_NUM_STAGES", "1")
    from sglang.srt.function_call.parser_names import TOOL_CALL_PARSER_NAMES
    from sglang.srt.parser.reasoning_parser_names import REASONING_PARSER_NAMES
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    from . import chat

    AutoConfig.register("qwen4_moe", Qwen4MoeConfig, exist_ok=True)
    # SGLang may reload the normalized config through its Qwen4ExpConfig registry.
    base_from_dict = Qwen4ExpConfig.from_dict.__func__

    @classmethod
    def from_dict(cls, config_dict, **kwargs):
        return base_from_dict(cls, normalize(config_dict), **kwargs)

    Qwen4ExpConfig.from_dict = from_dict
    for names in (TOOL_CALL_PARSER_NAMES, REASONING_PARSER_NAMES):
        if "qwen4" not in names:
            names.append("qwen4")
    chat.register()
    HookRegistry.register(
        "sglang.srt.models.qwen4_exp.Qwen4ExpAttentionDecoderLayer.__init__",
        install_kv_rounding,
        HookType.AROUND,
    )


def install_kv_rounding(original, layer, config, *args, **kwargs):
    original(layer, config, *args, **kwargs)
    if getattr(config, "source_model_type", None) != "qwen4_moe":
        return
    from sglang.kernels.ops.quantization.fp4_fake_quant import fake_quant_compressed_kv

    prepare = layer._prepare_qkv_gate

    @wraps(prepare)
    def prepare_qkv(*args, **kwargs):
        q, k, v, gate = prepare(*args, **kwargs)
        return q, fake_quant_compressed_kv(k), fake_quant_compressed_kv(v), gate

    layer._prepare_qkv_gate = prepare_qkv
