def band(counts, local_rows):
    """All EP ranks must agree, including idle ranks and padded graph replay."""
    if counts is None or len(counts) != 16 or min(counts) < 0:
        raise ValueError("missing EP16 token counts")
    upper = max(counts)
    if local_rows < 0 or local_rows > upper or upper > 512:
        raise ValueError(
            f"unsupported EP16 Decode shape (max 512 rows/rank, DSPARK 3+1 BS128) {local_rows}, {counts}"
        )
    return next(b for b in (6, 12, 24, 48, 96, 192, 256, 512) if upper <= b)


def supports_decode(
    config, *, role, tp, dp, ep, is_draft, mega_mhc, deep_ep, deep_gemm, fused_shared
):
    """Only the dedicated DS41F Decode configuration has this weight ABI."""
    return (
        role == "decode"
        and not is_draft
        and not fused_shared
        and tp == dp == ep == 16
        and mega_mhc
        and deep_ep
        and deep_gemm
        and getattr(config, "model_type", None) in ("deepseek_v41", "deepseek_v41_text")
        and getattr(config, "hidden_size", None) == 5120
        and getattr(config, "moe_intermediate_size", None) == 2304
        and getattr(config, "num_experts_per_tok", None) == 6
        and getattr(config, "n_routed_experts", None) == 384
        and getattr(config, "n_shared_experts", None) == 1
        and getattr(config, "num_hidden_layers", None) == 40
    )


def execution_rows(counts, bucket, dynamic):
    # All ranks use the same global upper bound, including idle ranks.
    # DSPARK 3+1 uses four positions per request. Keep legacy 5+1
    # rows intact, and use the smallest safe launch for idle ranks.
    upper = max(counts)
    if not dynamic or (upper <= 6 and upper != 4):
        return bucket
    return min(bucket, 4 * ((upper + 3) // 4))
