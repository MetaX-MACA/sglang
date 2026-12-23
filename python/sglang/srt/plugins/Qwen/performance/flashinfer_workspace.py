"""Adjust the FlashInfer workspace through the Qwen performance plugin."""

from contextvars import ContextVar

from sglang.srt.plugins.hook_registry import HookType

_initializing_backend = ContextVar("flashinfer_workspace_initializing", default=False)
_MIB = 1024 * 1024


def _around_init(original, *args, **kwargs):
    token = _initializing_backend.set(True)
    try:
        return original(*args, **kwargs)
    finally:
        _initializing_backend.reset(token)


def _around_workspace_set(original, value):
    # Intercept only this EnvField instance, and only during backend init.
    # The later deterministic-inference setting (2048 MiB) passes through.
    if _initializing_backend.get() and value == 512 * _MIB:
        value = 640 * _MIB
    return original(value)


def hooks():
    return (
        (
            "sglang.srt.layers.attention.flashinfer_backend.FlashInferAttnBackend.__init__",
            _around_init,
            HookType.AROUND,
        ),
        (
            "sglang.srt.environ.envs.SGLANG_FLASHINFER_WORKSPACE_SIZE.set",
            _around_workspace_set,
            HookType.AROUND,
        ),
    )
