"""Limit the V4 DSpark draft loader to files with at least one MTP tensor.

The MACA DeepseekV4ForCausalLMDSpark._remap_dspark_weight_name contract
ignores every name outside mtp.*. Read the actual safetensors header of
each file, including unindexed draft tensors in mixed or additional shards.
Keep shard order, whole files and normal loader validation. A stale index
alone must never remove parameters.
"""

import logging

logger = logging.getLogger(__name__)


def select_mtp_shards(files):
    from safetensors import safe_open

    selected = []
    for path in files:
        with safe_open(path, framework="pt", device="cpu") as src:
            if any(name.startswith("mtp.") for name in src.keys()):
                selected.append(path)
    if not selected or len(selected) == len(files):
        return files
    logger.info(
        "DSpark V4 draft uses %d of %d safetensors shards", len(selected), len(files)
    )
    return selected


def filter_draft_shards(source, files):
    config = source.model_config
    if source.prefix or not getattr(config, "is_draft_model", False) or len(files) < 2:
        return files
    arch = getattr(config.hf_config, "architectures", None)
    if not arch or arch[0] != "DeepseekV4ForCausalLMDSpark":
        return files
    from sglang.srt.utils.device import is_maca

    return select_mtp_shards(files) if is_maca() else files
