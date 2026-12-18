# SPDX-License-Identifier: Apache-2.0
"""Model-side overrides for MiniMax M3 / M3.1-Flash MXFP4 routed experts.

Intentionally contains no imports: ``sglang.srt.models.registry.import_model_classes``
imports every submodule of this package and picks up ``EntryClass`` from
``minimax_m3_vl_plugin``.  ``minimax_m3_plugin`` supplies the per-layer ``MiniMaxM3MoE``
override that the plugin REPLACEs into the in-tree model.
"""
