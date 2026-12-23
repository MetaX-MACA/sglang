import torch

from sglang.kernels.ops.speculative.cache_locs import assign_extend_cache_locs_func
from sglang.kernels.ops.speculative.dflash import (
    compute_dflash_correct_drafts_and_bonus,
)
from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend
from sglang.srt.layers.dp_attention import get_dp_tp_group
from sglang.srt.layers.logprob_processor import compute_spec_logprobs
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode
from sglang.srt.runtime_context import get_exec, get_parallel, get_schedule, get_spec
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.base_spec_worker import BaseSpecWorker
from sglang.srt.speculative.dflash_info import DFlashVerifyInput
from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
from sglang.srt.speculative.dflash_utils import (
    apply_dflash_verify_logits_adjustments,
    commit_accept,
    compute_dflash_sampling_correct_drafts_and_bonus,
    is_dflash_sampling_verify_available,
)
from sglang.srt.speculative.draft_worker_common import make_draft_input_v2
from sglang.srt.speculative.hy4_dfly_utils import (
    VLDFlyRequestState,
    dfly_source_rows,
    dfly_verify_positions,
)
from sglang.srt.speculative.spec_sampling_mask import SpeculativeSamplingMaskCapture
from sglang.srt.speculative.spec_tp_sync import SpecTpSync, SpecTpSyncSite


class DFlyWorkerV2(BaseSpecWorker):
    def __init__(
        self,
        server_args: ServerArgs,
        gpu_id: int,
        nccl_port: int,
        target_worker: TpModelWorker,
    ):
        super().__init__()
        self.server_args = server_args
        self._target_worker = target_worker
        self._draft_worker = None
        self.model_runner = target_worker.model_runner
        self.device = self.model_runner.device
        self.dfly = self.model_runner.model.dfly
        if self.dfly is None:
            raise ValueError("DFLY requires a target model with a bundled DFly draft")
        self.dfly_config = self.dfly.dfly_config
        self.block_size = int(get_spec().speculative_num_draft_tokens)
        if self.block_size != self.dfly_config.block_size:
            raise ValueError("DFly draft and verify block sizes disagree")
        self._tp_sync = SpecTpSync(get_dp_tp_group())
        self._max_rows = self._max_verify_rows()
        self._topk_capture = self._bind_topk_capture()

    def _max_verify_rows(self) -> int:
        graph = get_exec().graph.cuda_graph_config
        graph_bs = graph.decode.max_bs if graph is not None else None
        max_bs = max(graph_bs or 0, get_schedule().max_running_requests or 0, 1)
        return max_bs * self.block_size

    def _bind_topk_capture(self) -> torch.Tensor:
        config = self.dfly_config
        capture = torch.full(
            (config.num_layers, self._max_rows, config.target_index_topk),
            -1,
            dtype=torch.int32,
            device=self.device,
        )
        model = self.model_runner.model.model
        for i, layer_id in enumerate(config.target_index_layers):
            indexer = model.layers[layer_id].self_attn.indexer
            indexer.dfly_topk_capture = capture[i]
        hasher = model.engram_hasher
        if hasher is not None:
            hasher.verify_recent = torch.zeros(
                (self._max_rows, hasher.max_ngram_size - 1),
                dtype=torch.int64,
                device=self.device,
            )
        return capture

    def alloc_memory_pool(
        self,
        memory_pool_config=None,
        req_to_token_pool=None,
        token_to_kv_pool_allocator=None,
    ):
        super().alloc_memory_pool(
            memory_pool_config=memory_pool_config,
            req_to_token_pool=req_to_token_pool,
            token_to_kv_pool_allocator=token_to_kv_pool_allocator,
        )
        config = self.dfly_config
        self._state = VLDFlyRequestState(
            num_rows=req_to_token_pool.req_to_token.shape[0],
            hidden_size=self.model_runner.model_config.hidden_size,
            num_producers=config.num_layers,
            topk=config.target_index_topk,
            hidden_dtype=self.model_runner.dtype,
            device=self.device,
        )
        self.dfly.bind_buffers(
            state=self._state,
            draft_rows=torch.full(
                (config.num_layers, self._max_rows, config.draft_index_topk),
                -1,
                dtype=torch.int32,
                device=self.device,
            ),
            draft_counts=torch.zeros(
                self._max_rows, dtype=torch.int32, device=self.device
            ),
            candidates_out=torch.zeros(
                self._max_rows, dtype=torch.int64, device=self.device
            ),
        )

    def clear_cache_pool(self):
        self._state.invalidate_all()

    def _state_rows(self, batch: ScheduleBatch):
        rows_cpu = batch.req_pool_indices_cpu
        return dict(
            rows_cpu=rows_cpu,
            rows=batch.req_pool_indices,
            generations=self.model_runner.req_to_token_pool.req_generation[rows_cpu],
        )

    def _live_rows(self, batch: ScheduleBatch) -> torch.Tensor:
        return self._state.live(**self._state_rows(batch), committed_len=batch.seq_lens)

    def _write_state(self, batch: ScheduleBatch, **values) -> None:
        self._state.write(**self._state_rows(batch), **values)

    def init_attention_backends(self):
        if not isinstance(self.model_runner.attn_backend, DeepseekSparseAttnBackend):
            raise ValueError("DFLY requires the DSA attention backend")

    def forward_batch_generation(
        self,
        batch: ScheduleBatch,
        on_publish=None,
        grammar_barrier=None,
        pp_proxy_tensors=None,
    ) -> GenerationBatchResult:
        if batch.forward_mode.is_extend() or batch.is_extend_in_batch:
            return self._forward_prefill(batch, on_publish)
        if batch.forward_mode.is_idle():
            return self._forward_idle(batch, on_publish)
        return self._forward_decode(batch, on_publish)

    def _forward_prefill(self, batch: ScheduleBatch, on_publish):
        result = self.target_worker.forward_batch_generation(
            batch, capture_hidden_mode=CaptureHiddenMode.LAST
        )
        result.new_seq_lens = batch.seq_lens
        if on_publish is not None:
            on_publish(result.new_seq_lens)
        if batch.forward_mode.is_idle():
            result.next_draft_input = DFlashDraftInputV2.create_idle_input(
                device=self.device
            )
            return result
        logits_output = result.logits_output
        bs = batch.batch_size()
        self._write_state(
            batch,
            committed_len=batch.seq_lens,
            hidden=logits_output.hidden_states[:bs],
            topk=self._topk_capture[:, :bs],
        )
        logits_output.hidden_states = None
        result.next_draft_input = make_draft_input_v2(
            bonus_tokens=result.next_token_ids, new_seq_lens=batch.seq_lens
        )
        return result

    def _forward_idle(self, batch: ScheduleBatch, on_publish):
        # Idle DP ranks must join the same padded verify as active ranks.
        can_run_cuda_graph = False
        empty = torch.empty(0, dtype=torch.int64, device=self.device)
        if get_parallel().attn_dp_enabled:
            verify_input = DFlashVerifyInput(
                draft_token=empty, positions=empty, draft_token_num=self.block_size
            )
            forward_batch, _ = verify_input.prepare_for_verify(
                batch, self.target_worker, defer_metadata_init=True
            )
            output = self.target_worker.forward_batch_generation(
                batch=None, forward_batch=forward_batch, is_verify=True
            )
            can_run_cuda_graph = output.can_run_cuda_graph

        next_draft_input = DFlashDraftInputV2.create_idle_input(device=self.device)
        if on_publish is not None:
            on_publish(next_draft_input.new_seq_lens)
        return GenerationBatchResult(
            logits_output=None,
            next_token_ids=empty,
            accept_lens=torch.empty((0,), dtype=torch.int32, device=self.device),
            next_draft_input=next_draft_input,
            can_run_cuda_graph=can_run_cuda_graph,
            speculative_num_draft_tokens=self.block_size,
            new_seq_lens=next_draft_input.new_seq_lens,
        )

    def _forward_decode(self, batch: ScheduleBatch, on_publish):
        draft_input = batch.spec_info
        if not isinstance(draft_input, DFlashDraftInputV2):
            raise RuntimeError("DFLY expects DFlashDraftInputV2 on the running batch")
        batch.seq_lens.record_stream(torch.cuda.current_stream())
        bs = len(batch.seq_lens)
        width = self.block_size
        prefix_lens = batch.seq_lens
        sampling_info = batch.sampling_info
        active = self._live_rows(batch) & (
            prefix_lens + width <= self.model_runner.model_config.context_len
        )
        verify_forward_batch = self._prepare_verify(batch, draft_input)
        # Graph replay reads a fixed buffer. Keep idle and padded rows inactive.
        self.dfly.draft_active[:bs].copy_(active)
        try:
            target_out = self.target_worker.forward_batch_generation(
                batch=None, forward_batch=verify_forward_batch, is_verify=True
            )
        finally:
            self.dfly.draft_active[:bs].zero_()
        logits_output = target_out.logits_output
        candidates = self.dfly.candidates_out[: bs * width].view(bs, width)
        num_correct_drafts, bonus = self._accept(
            sampling_info,
            draft_input,
            candidates,
            logits_output.next_token_logits,
            active,
        )
        out_tokens, commit_lens = commit_accept(candidates, num_correct_drafts, bonus)
        sampling_mask_capture = SpeculativeSamplingMaskCapture.from_logits(
            sampling_info,
            next_token_logits=logits_output.next_token_logits,
            draft_input=draft_input,
            draft_token_num=width,
            bs=bs,
        )
        if sampling_mask_capture is not None:
            logits_output.sampling_mask_output = sampling_mask_capture.build_output(
                out_tokens=out_tokens,
                commit_lens=commit_lens,
            )

        if batch.return_logprob:
            compute_spec_logprobs(
                batch,
                logits_output,
                out_tokens.reshape(-1),
                chain_stride=width,
            )

        new_seq_lens = prefix_lens + commit_lens.to(prefix_lens.dtype)
        if on_publish is not None:
            on_publish(new_seq_lens)
        source_rows = dfly_source_rows(
            row_starts=torch.arange(bs, device=self.device) * width,
            commit_lens=commit_lens,
        )
        self._commit_state(
            batch, logits_output.hidden_states, source_rows, new_seq_lens
        )
        logits_output.hidden_states = None
        return GenerationBatchResult(
            logits_output=logits_output,
            next_token_ids=out_tokens.reshape(-1),
            accept_lens=commit_lens,
            can_run_cuda_graph=target_out.can_run_cuda_graph,
            next_draft_input=make_draft_input_v2(
                bonus_tokens=bonus, new_seq_lens=new_seq_lens
            ),
            speculative_num_draft_tokens=width,
            new_seq_lens=new_seq_lens,
            routed_experts_output=target_out.routed_experts_output,
            indexer_topk_output=target_out.indexer_topk_output,
            kv_weight_version_record=target_out.kv_weight_version_record,
        )

    def _prepare_verify(
        self, batch: ScheduleBatch, draft_input: DFlashDraftInputV2
    ) -> ForwardBatch:
        bs = len(batch.seq_lens)
        width = self.block_size
        block_ids = torch.full(
            (bs, width),
            self.dfly_config.mask_token_id,
            dtype=torch.int64,
            device=self.device,
        )
        block_ids[:, 0] = draft_input.bonus_tokens
        batch.out_cache_loc = assign_extend_cache_locs_func(
            req_pool_indices=batch.req_pool_indices,
            req_to_token=self.model_runner.req_to_token_pool.req_to_token,
            start_offset=batch.seq_lens,
            end_offset=batch.seq_lens + width,
            batch_size=bs,
            draft_token_num=width,
            device=self.device,
        )
        verify_input = DFlashVerifyInput(
            draft_token=block_ids.view(-1),
            positions=dfly_verify_positions(
                anchors=batch.seq_lens,
                query_width=width,
                max_context_len=self.model_runner.model_config.context_len,
            ).flatten(),
            draft_token_num=width,
            custom_mask=None,
            capture_hidden_mode=CaptureHiddenMode.FULL,
        )
        seq_lens_cpu, seq_lens_sum = batch.seq_lens_cpu, batch.seq_lens_sum
        try:
            if seq_lens_cpu is not None:
                batch.seq_lens_cpu = seq_lens_cpu + width
                batch.seq_lens_sum = int(batch.seq_lens_cpu.sum())
            elif draft_input.nxt_kv_lens_cpu is not None:
                batch.seq_lens_cpu = draft_input.nxt_kv_lens_cpu
                batch.seq_lens_sum = int(draft_input.nxt_kv_lens_sum)
            verify_forward_batch, _ = verify_input.prepare_for_verify(
                batch, self.target_worker, defer_metadata_init=True
            )
            return verify_forward_batch
        finally:
            batch.seq_lens_cpu, batch.seq_lens_sum = seq_lens_cpu, seq_lens_sum

    def _accept(
        self, sampling_info, draft_input, candidates, next_token_logits, active
    ):
        if sampling_info is not None:
            apply_dflash_verify_logits_adjustments(
                next_token_logits=next_token_logits,
                sampling_info=sampling_info,
                draft_token_num=self.block_size,
            )
        if (
            sampling_info is not None
            and not sampling_info.is_all_greedy
            and is_dflash_sampling_verify_available()
        ):
            num_correct_drafts, bonus = (
                compute_dflash_sampling_correct_drafts_and_bonus(
                    candidates=candidates,
                    draft_active=active,
                    next_token_logits=next_token_logits,
                    sampling_info=sampling_info,
                    max_top_k=draft_input.max_top_k,
                    uniform_top_k_value=draft_input.uniform_top_k_value,
                )
            )
            self._tp_sync.sync(SpecTpSyncSite.DFLY_ACCEPT_SAMPLE, num_correct_drafts)
            self._tp_sync.sync(SpecTpSyncSite.DFLY_ACCEPT_SAMPLE, bonus)
            return num_correct_drafts, bonus
        target_predict = torch.argmax(next_token_logits, dim=-1).view(candidates.shape)
        target_predict = self._tp_sync.sync(
            SpecTpSyncSite.DFLY_ACCEPT_GREEDY, target_predict
        )
        # A placeholder token can match the target. Never accept it as a draft.
        return compute_dflash_correct_drafts_and_bonus(
            candidates=candidates.masked_fill(~active[:, None], -1),
            target_predict=target_predict,
        )

    def _commit_state(self, batch, hidden_states, source_rows, new_seq_lens) -> None:
        self._write_state(
            batch,
            committed_len=new_seq_lens,
            hidden=hidden_states[source_rows],
            topk=self._topk_capture[:, source_rows],
        )
        hasher = self.model_runner.model.model.engram_hasher
        if hasher is not None:
            hasher.commit_verify(batch.req_pool_indices, source_rows)
