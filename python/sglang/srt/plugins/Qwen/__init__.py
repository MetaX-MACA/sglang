"""Load MetaX runtime patches through SGLang's general plugin entry point."""

from sglang.srt.plugins.hook_registry import HookRegistry


def register():
    from . import feature, performance

    modules = (*feature.PATCH_MODULES, *performance.PATCH_MODULES)
    # Collect all hooks before registering any of them.
    hooks = tuple(hook for module in modules for hook in module.hooks())
    for target, callback, hook_type in hooks:
        HookRegistry.register(target, callback, hook_type)
