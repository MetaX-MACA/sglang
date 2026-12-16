"""Resume overlapped Qwen PD decode from the last committed EAGLE step."""

import logging
import weakref
from typing import Any, NamedTuple

import torch
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.environ import envs
from sglang.srt.plugins.hook_registry import HookType
from sglang.srt.utils import is_maca

logger = logging.getLogger(__name__)
_BATCH = "sglang.srt.managers.schedule_batch"


class _QSAState(NamedTuple):
    keys: tuple[torch.Tensor, ...]
    pending: tuple[torch.Tensor, ...]


class _Checkpoint(NamedTuple):
    target: Any
    target_qsa: _QSAState
    draft: Any
    draft_qsa: _QSAState | None
    tokens: int
    topk_p: torch.Tensor
    topk_index: torch.Tensor
    hidden_states: torch.Tensor
    draft_probs: torch.Tensor | None


def _qsa_layout(pool, indices, slot):
    # Pages can move independently. Include the final partial group, and
    # address the pending keys and RoPE positions by request slot, not page.
    ratio = pool.qsa_compress_ratio
    starts = indices[::ratio].long()
    groups = starts // ratio
    valid = (
        (starts % ratio == 0) & (groups > 0) & (groups < pool.qsa_compressed_capacity)
    )
    if not valid.all().item():
        raise RuntimeError("Invalid QSA group location during retraction")
    slots = pool.qsa_num_request_slots
    width, extra = divmod(pool.qsa_rope_position_buffer.shape[0], slots)
    if not 0 < slot < slots or extra or width < ratio:
        raise RuntimeError("Invalid QSA request ring during retraction")
    region = slice(slot * width, (slot + 1) * width)
    ring = (*pool.qsa_key_state_buffer_pool, pool.qsa_rope_position_buffer)
    return groups, tuple(buf[region] for buf in ring)


def _cpu(tensor):
    return tensor.detach().to("cpu", copy=True)


def _save_qsa(pool, indices, slot):
    groups, ring = _qsa_layout(pool, indices, slot)
    keys = tuple(
        _cpu(t.index_select(0, groups)) for t in pool.qsa_compressed_k_buffer_pool
    )
    return _QSAState(keys, tuple(_cpu(row) for row in ring))


def _restore_qsa(pool, state, indices, slot):
    groups, ring = _qsa_layout(pool, indices, slot)
    tables = pool.qsa_compressed_k_buffer_pool
    if len(state.keys) != len(tables) or len(state.pending) != len(ring):
        raise RuntimeError("QSA checkpoint layer count changed")
    for table, keys in zip(tables, state.keys):
        table.index_copy_(0, groups, keys.to(table.device))
    for row, saved in zip(ring, state.pending):
        row.copy_(saved)


def init_retraction(result, self):
    # The batch and Req.load_kv_cache share this pool. Keep the association
    # local to one scheduler and leave the normal decode step untouched.
    if (
        self.disaggregation_mode != DisaggregationMode.DECODE
        or not self.enable_overlap
        or not self.spec_algorithm.is_eagle()
        or "Qwen4ExpForConditionalGeneration"
        not in (getattr(self.model_config.hf_config, "architectures", None) or ())
    ):
        return

    from sglang.srt.runtime_context import get_disagg, get_parallel

    if (
        get_parallel().pp_size == 1
        and get_disagg().disaggregation_decode_retraction_backup == "cpu_tensor"
        and hasattr(self.token_to_kv_pool_allocator.get_kvcache(), "qsa_compress_ratio")
    ):
        self.req_to_token_pool._qwen_decode_scheduler = weakref.ref(self)


def retract_decode(original, self, request_retirer):
    ref = getattr(self.req_to_token_pool, "_qwen_decode_scheduler", None)
    if ref is None:
        return original(self, request_retirer)

    scheduler = ref()
    # A publish event can precede draft extend. Finish both, including the
    # bypassed relay, before comparing device rows with committed host output.
    scheduler.schedule_stream.wait_stream(scheduler.forward_stream)
    relay = scheduler.future_map
    relay.flush_deferred_relay()
    if scheduler.result_queue:
        while scheduler.result_queue:
            scheduler.process_batch_result(*scheduler.result_queue.popleft())
        # The overlap loop must not pop the same result again.
        scheduler.last_batch = None
        self.filter_batch()
        forced = (
            envs.SGLANG_TEST_RETRACT.get()
            and scheduler.forward_ct % envs.SGLANG_TEST_RETRACT_INTERVAL.get() == 0
        )
        empty = self.is_empty()
        if empty or (not forced and self.check_decode_mem()):
            self.batch_is_full = False
            if not empty:
                scheduler.new_token_ratio_tracker.decay_step()
            return [], scheduler.new_token_ratio_tracker.current, []
        # Processing the result can start more KV copies after the
        # scheduler's initial drain. Do not release their source pages yet.
        if scheduler.decode_offload_manager is not None:
            scheduler.decode_offload_manager.drain_before_retraction()

    # Let native retraction choose victims and handle aborts. Only its
    # resumable releases should snapshot a settled draft row.
    self._qwen_retraction = (relay, scheduler.draft_worker.primary_draft_kv_pool)
    try:
        return original(self, request_retirer)
    finally:
        del self._qwen_retraction


def _checkpoint(batch, idx, relay, draft_pool):
    req = batch.reqs[idx]
    slot = req.kv.req_pool_idx
    future = batch.spec_info.future_indices
    if (
        slot is None
        or not 0 < slot < relay.req_pool_size
        or future is None
        or len(future) != len(batch.reqs)
        or future[idx].item() != slot
        or batch.req_pool_indices[idx].item() != slot
        or req.finished()
        or req.is_retracted
        or not req.output_ids
    ):
        raise RuntimeError("Invalid Qwen request row at retraction")
    n = req.seqlen - 1
    if (
        relay.new_seq_lens_buf[slot].item() != n
        or req.kv.kv_committed_len != n
        or relay.output_tokens_buf[slot].item() != req.output_ids[-1]
    ):
        raise RuntimeError(f"Unsettled Qwen relay for request {req.rid} at slot {slot}")
    if (
        draft_pool is None
        or not relay.need_topk
        or relay.topk_p_buf is None
        or relay.topk_index_buf is None
        or not relay.need_hidden_states
        or relay.hidden_states_buf is None
        or batch.spec_info.future_dsa_topk_indices_available
    ):
        raise RuntimeError("Expected a Qwen MTP relay with top-k and hidden states")

    indices = batch.req_to_token_pool.req_to_token[slot, :n]
    target_pool = batch.token_to_kv_pool_allocator.get_kvcache()
    return _Checkpoint(
        target=None,
        target_qsa=_save_qsa(target_pool, indices, slot),
        draft=draft_pool.get_cpu_copy(indices, req_pool_index=slot),
        draft_qsa=(
            _save_qsa(draft_pool, indices, slot)
            if hasattr(draft_pool, "qsa_compress_ratio")
            else None
        ),
        tokens=n,
        topk_p=_cpu(relay.topk_p_buf[slot]),
        topk_index=_cpu(relay.topk_index_buf[slot]),
        hidden_states=_cpu(relay.hidden_states_buf[slot]),
        draft_probs=(
            _cpu(relay.draft_probs_buf[slot])
            if relay.draft_probs_buf is not None
            else None
        ),
    )


def release_req(
    original, self, idx, remaing_req_count, request_retirer, offload_kv=True
):
    context = getattr(self, "_qwen_retraction", None)
    saved = _checkpoint(self, idx, *context) if context and offload_kv else None
    resumable = original(self, idx, remaing_req_count, request_retirer, offload_kv)
    if saved is not None and resumable:
        req = self.reqs[idx]
        backup = req.kv.retraction_backup
        if backup is None:
            # A rebootstrap will recompute KV and receive a fresh draft.
            return resumable
        # One owner for all CPU tensors: native discard also releases the
        # draft and QSA state if a queued request gets cancelled.
        req.kv.retraction_backup = backup._replace(
            cpu_tensors=saved._replace(target=backup.cpu_tensors)
        )
        logger.info(
            "Checkpointed Qwen PD request %s (%d tokens)", req.rid, saved.tokens
        )
    return resumable


def load_kv_cache(original, self, req_to_token_pool, token_to_kv_pool_allocator):
    backup = self.kv.retraction_backup
    saved = getattr(backup, "cpu_tensors", None)
    if not isinstance(saved, _Checkpoint):
        return original(self, req_to_token_pool, token_to_kv_pool_allocator)

    scheduler = req_to_token_pool._qwen_decode_scheduler()
    draft = scheduler.draft_worker.primary_draft_kv_pool
    slot = self.kv.req_pool_idx
    if saved.tokens != self.seqlen - 1 or draft is None or not slot:
        raise RuntimeError("Inconsistent Qwen draft KV restore")
    indices = req_to_token_pool.req_to_token[slot, : saved.tokens]
    self.kv.retraction_backup = backup._replace(cpu_tensors=saved.target)
    original(self, req_to_token_pool, token_to_kv_pool_allocator)
    _restore_qsa(
        token_to_kv_pool_allocator.get_kvcache(), saved.target_qsa, indices, slot
    )
    draft.load_cpu_copy(saved.draft, indices, req_pool_index=slot)
    if saved.draft_qsa is not None:
        _restore_qsa(draft, saved.draft_qsa, indices, slot)

    self.output_topk_p = saved.topk_p
    self.output_topk_index = saved.topk_index
    self.hidden_states_tensor = saved.hidden_states
    self._qwen_draft_probs = saved.draft_probs
    logger.info("Restored Qwen PD request %s at slot %d", self.rid, slot)


def restore_proposals(result, batch, last_tokens_tensor, future_map):
    # build_eagle_disagg_draft_input has already stashed its one-hot PD
    # proposal. Resumed rows must use the actual proposal in both copies.
    for i, req in enumerate(batch.reqs):
        if not hasattr(req, "_qwen_draft_probs"):
            continue
        probs = req._qwen_draft_probs
        if (result.draft_probs is None) != (probs is None):
            raise RuntimeError("Inconsistent Qwen MTP proposal restore")
        if probs is not None:
            result.draft_probs[i].copy_(probs)
            future_map.draft_probs_buf[req.kv.req_pool_idx].copy_(result.draft_probs[i])
        del req._qwen_draft_probs


def hooks():
    if not is_maca():
        return ()
    return (
        (
            "sglang.srt.managers.scheduler.Scheduler.init_request_retirer",
            init_retraction,
            HookType.AFTER,
        ),
        (f"{_BATCH}.ScheduleBatch.retract_decode", retract_decode, HookType.AROUND),
        (f"{_BATCH}.ScheduleBatch.release_req", release_req, HookType.AROUND),
        (f"{_BATCH}.Req.load_kv_cache", load_kv_cache, HookType.AROUND),
        (
            "sglang.srt.speculative.eagle_disaggregation.build_eagle_disagg_draft_input",
            restore_proposals,
            HookType.AFTER,
        ),
    )
