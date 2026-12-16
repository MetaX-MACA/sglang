"""Pack valid expert rows only when the masked INT8 optimization is enabled."""

from sglang.srt.environ import envs
from sglang.srt.plugins.hook_registry import HookType

_RUNNER = "sglang.srt.layers.moe.moe_runner.deep_gemm.DeepGemmRunnerCore"


def init_runner(result, self, *args, **kwargs):
    self.use_masked_int8_pack = envs.SGLANG_QWEN38_ENABLE_MASKED_INT8_PACK.get()
    if self.use_masked_int8_pack and not self.use_fused_quant:
        from .int8_kernel import per_token_quant_int8_masked_pack

        # Select once per runner. Keep the per-layer path free of hook dispatch.
        self._quantize_masked_int8 = per_token_quant_int8_masked_pack


def hooks():
    return ((f"{_RUNNER}.__init__", init_runner, HookType.AFTER),)
