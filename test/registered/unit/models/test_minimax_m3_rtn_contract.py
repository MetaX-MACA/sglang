# Copyright (c) 2026 MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
"""Dependency-free MiniMax RTN dispatch and checkpoint ABI tests."""

import ast
import os
import unittest
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import Mock

ROOT = Path(__file__).resolve().parents[4] / "python/sglang/srt"


def load_adapter():
    class Config:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    class Method:
        def __init__(self, prefix):
            pass

    torch = NS(uint8="uint8", float8_e8m0fnu="e8m0", bfloat16="bf16")
    scope = dict(
        os=os,
        torch=torch,
        Mxfp4Config=Config,
        Mxfp4MoEMethod=Method,
        is_maca=lambda: True,
        get_moe_runner_backend=lambda: NS(is_triton=lambda: True),
        get_moe_a2a_backend=lambda: NS(is_none=lambda: True),
    )
    path = ROOT / "layers/quantization/minimax_m3_mxfp4.py"
    tree = ast.parse(path.read_text())
    tree.body = [n for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef))]
    exec(compile(tree, str(path), "exec"), scope)
    return scope


class TestMiniMaxRTN(unittest.TestCase):
    def test_dispatch_preserves_dense_fp8_config(self):
        scope = load_adapter()
        dispatch = scope["minimax_m3_routed_quant_config"]
        fp8 = NS(get_name=lambda: "fp8")
        self.assertIs(dispatch(NS(), fp8), fp8)
        cfg = NS(expert_dtype="fp4", hidden_act="swigluoai")
        self.assertTrue(dispatch(cfg, fp8).is_checkpoint_mxfp4_serialized)
        for bad in (None, NS(get_name=lambda: "int8")):
            with self.assertRaisesRegex(ValueError, "original FP8"):
                dispatch(cfg, bad)
        with self.assertRaisesRegex(ValueError, "SwiGLU"):
            dispatch(NS(expert_dtype="fp4", hidden_act="silu"), fp8)

    def test_strict_loader_preserves_e8m0_bytes_and_rejects_bad_shards(self):
        scope = load_adapter()
        method = scope["MiniMaxM3Mxfp4MoEMethod"]("experts")
        method._loaded_slots = {"w13_weight_scale": set()}
        layer = NS(moe_tp_size=2, _map_global_expert_id_to_local_expert_id=lambda e: e)
        param = NS(shape=(2, 128, 2))
        original = Mock()
        loader = method._strict_loader(layer, "w13_weight_scale", original)
        byte_view = NS(shape=(128, 2))
        weight = NS(ndim=2, dtype="e8m0", view=Mock(return_value=byte_view))
        loader(param, weight, "expert.scale", "w1", 0)
        weight.view.assert_called_once_with("uint8")
        self.assertIs(original.call_args.args[1], byte_view)
        self.assertEqual(method._loaded_slots["w13_weight_scale"], {(0, "w1")})
        with self.assertRaisesRegex(ValueError, "expected individual"):
            loader(param, weight, "expert.scale", "w2", 0)
        byte_view.shape = (64, 2)
        with self.assertRaisesRegex(ValueError, "refusing partial/padded"):
            loader(param, weight, "expert.scale", "w3", 0)
        with self.assertRaisesRegex(ValueError, "invalid expert"):
            loader(param, weight, "expert.scale", "w1", 2)

    def test_coverage_requires_every_expert_and_shard(self):
        method = load_adapter()["MiniMaxM3Mxfp4MoEMethod"]("experts")
        method._loaded_slots = {"w13_weight": {(0, "w1"), (0, "w3")}}
        with self.assertRaisesRegex(ValueError, "incomplete"):
            method.validate_checkpoint_coverage(NS(num_local_experts=2))
        method._loaded_slots["w13_weight"].update({(1, "w1"), (1, "w3")})
        method.validate_checkpoint_coverage(NS(num_local_experts=2))

    def test_new_stage_norms_do_not_restore_legacy_packed_inputs(self):
        tree = ast.parse((ROOT / "models/minimax_m3.py").read_text())
        decoder = next(
            n for n in tree.body if getattr(n, "name", None) == "MiniMaxM3DecoderLayer"
        )
        init = next(n for n in decoder.body if getattr(n, "name", None) == "__init__")
        calls = [n for n in ast.walk(init) if isinstance(n, ast.Call)]
        self.assertTrue(any(ast.unparse(n.func) == "make_stages" for n in calls))
        for n in calls:
            if ast.unparse(n.func) in ("RMSNorm", "GemmaRMSNorm"):
                self.assertFalse(
                    {k.arg for k in n.keywords} & {"fused_quant", "packed_quant"}
                )


if __name__ == "__main__":
    unittest.main()
