"""Only skip the CP8 SWA tail when a later chunk replaces the complete window."""


def can_skip_tail(batch, runner, par):
    """Read the same host-side extend boundary as ForwardBatch.init_new.

    The fixed-size FCFS P scheduler admits a continuation first. With a
    page-aligned cut, no mixed decode and no shared prefixes, a continuation
    gets whole free pages or waits. Leave a full page beyond the last SWA
    window too. A near-final fragment may read rows from the previous chunk.
    """
    if len(batch.reqs) != 1 or batch.return_logprob or batch.return_hidden_states:
        return False
    if runner.is_draft_worker or not runner.spec_algorithm.is_dspark():
        return False
    from sglang.srt.arg_groups.model_override_base import resolved_view

    cfg = resolved_view(runner.server_args)
    if not (
        cfg.disaggregation_mode == "prefill"
        and cfg.enable_prefill_cp
        and cfg.cp_strategy == "interleave"
        and cfg.enable_decoder_swa_bounded_replay
        and cfg.disable_radix_cache
        and not cfg.enable_hierarchical_cache
        and not cfg.enable_dynamic_chunking
        and not cfg.enable_mixed_chunk
        and not cfg.enable_two_batch_overlap
        and not cfg.enable_return_hidden_states
        and cfg.cuda_graph_backend_prefill == "disabled"
        and cfg.schedule_policy == "fcfs"
        and cfg.page_size == 256
        and cfg.swa_prefix_tails == 128
        and cfg.chunked_prefill_size is not None
        and cfg.chunked_prefill_size > 0
        and cfg.chunked_prefill_size % cfg.page_size == 0
        and par.tp_size == par.attn_cp_size == 8
        and par.pp_size == par.dp_size == par.attn_dp_size == par.moe_ep_size == 1
    ):
        return False
    req = batch.reqs[0]
    if (
        req.output_ids
        or getattr(req, "mm_inputs", None) is not None
        or getattr(req, "is_retracted", False)
        or getattr(req, "grammar", None) is not None
        or getattr(req, "return_hidden_states_before_norm", False)
        or getattr(req, "return_routed_experts", False)
        or getattr(req, "return_indexer_topk", False)
        or getattr(req, "disagg_decode_prefix_len", 0)
    ):
        return False
    # No tensor reads or host sync. Prefix and end are scheduler token counts.
    end = req.extend_end
    return (
        end > 0
        and end % cfg.page_size == 0
        and end - req.prefix_len == cfg.chunked_prefill_size
        and len(req.full_untruncated_fill_ids) - end >= 2 * cfg.page_size
    )
