"""Load MetaX runtime patches through SGLang's general plugin entry point."""

import logging
import os

from sglang.srt.plugins.hook_registry import HookRegistry

logger = logging.getLogger(__name__)


def register():
    if (
        os.getenv("SGLANG_ENABLE_QWEN_PLUGIN", "1") != "1"
    ):
        return

    from . import feature, performance

    modules = (*feature.PATCH_MODULES, *performance.PATCH_MODULES)
    # Collect all hooks before registering any of them.
    hooks = tuple(hook for module in modules for hook in module.hooks())
    for target, callback, hook_type in hooks:
        HookRegistry.register(target, callback, hook_type)

    from .models.Qwen4 import register as register_qwen4

    register_qwen4()
    logger.warning("Registered MetaX Qwen runtime patches")