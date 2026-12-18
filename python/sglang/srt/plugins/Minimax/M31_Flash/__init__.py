# SPDX-License-Identifier: Apache-2.0
"""MiniMax-M3.1-Flash MXFP4 routed-expert plugin.

Registered through the setuptools entry-point group ``sglang.srt.plugins``::

    [project.entry-points."sglang.srt.plugins"]
    minimax_m31_flash = "sglang.srt.plugins.Minimax.M31_Flash:register"

The plugin is additive: it never edits ``sglang/srt/models/minimax_m3*.py``.
Non-FP4 checkpoints fall through to the unmodified in-tree implementation via
``super()``.
"""

import logging

logger = logging.getLogger(__name__)

_QUANT_METHOD = "minimax_m3_mxfp4"


def register() -> None:
    """Install the MiniMax-M3.1-Flash MXFP4 patches.

    Idempotent: ``setdefault`` / ``overwrite=True`` keep repeated calls safe.
    """

    from sglang.srt.layers.quantization import QUANTIZATION_METHODS
    from sglang.srt.models.registry import ModelRegistry
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    from .models.minimax_m3_plugin import MOE_CLASS as MiniMaxM3MoE
    from .quantization import MiniMaxM3Mxfp4Config

    # 1) Make the MiniMax MXFP4 quant method resolvable by name.
    QUANTIZATION_METHODS.setdefault(_QUANT_METHOD, MiniMaxM3Mxfp4Config)

    # 2) Replace the per-layer MoE class (reaches the decoder construction site
    #    inside minimax_m3.py without editing it).
    HookRegistry.register(
        "sglang.srt.models.minimax_m3.MiniMaxM3MoE",
        MiniMaxM3MoE,
        HookType.REPLACE,
    )

    # 3) Route the two MiniMax architecture names to the override subclasses
    #    (EntryClass in models/minimax_m3_vl_plugin.py).
    ModelRegistry.register(
        "sglang.srt.plugins.Minimax.M31_Flash.models",
        overwrite=True,
    )

    logger.warning("Registered MiniMax-M3.1-Flash MXFP4 runtime patches")
