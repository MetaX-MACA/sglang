"""Register Qwen features through the SGLang runtime plugin entry point."""

from sglang.srt.plugins.hook_registry import HookRegistry


def register():
    from . import feature, performance

    for module in (*feature.PATCH_MODULES, *performance.PATCH_MODULES):
        for target, callback, hook_type in module.hooks():
            HookRegistry.register(target, callback, hook_type)
