"""Decode-side draft context KV for a PD-transferred prompt
(--speculative-dspark-pd-draft-kv-source random).

The prefill server hosts no draft, so no draft KV crosses the wire and the two
roles need not share a draft KV layout. The decode server fills the prompt's
draft KV rows from a fixed bank of random target hidden states; verify commits
store real rows after them, so the draft context turns real as tokens commit.
"""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager
from typing import TYPE_CHECKING

import torch
from sglang.srt.model_executor.forward_batch_info import compute_position
from sglang.srt.speculative.dspark_components.dspark_pd_layout import SEED_BANK_ROWS
from sglang.srt.utils.device import async_h2d

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.speculative.dspark_components.dspark_kv_inject import (
        TargetHiddenKvInjector,
    )

# Reuse a small deterministic bank across requests and attention TP ranks.
_SEED_CHUNK_TOKENS = 4096


def build_hidden_bank(
    *, feature_size: int, seed: int, dtype: torch.dtype, device
) -> torch.Tensor:
    """Draw the same CPU rows for every attention TP rank to project."""
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    bank = torch.randn((SEED_BANK_ROWS, feature_size), generator=generator)
    return bank.to(device=device, dtype=dtype)


class DraftKVRing:
    """One ring per PD request slot, with a private chronological attention table."""

    def __init__(
        self,
        window: int,
        stride: int,
        rows: int,
        device,
        page_size: int,
        *,
        table: torch.Tensor | None = None,
    ):
        self.history = window - 1
        self.stride = stride
        self.page_size = page_size
        self.offsets = torch.arange(stride, dtype=torch.int32, device=device)
        if table is None:
            table = torch.zeros((rows, stride), dtype=torch.int32, device=device)
        if table.shape != (rows, stride) or table.dtype != torch.int32:
            raise ValueError(
                "DSpark PD requires an int32 [request slots, stride] table."
            )
        self.table = table

    def locations(self, slots, positions):
        # PD slots start at one. Reserve physical row zero for graph padding.
        loc = (slots - 1) * self.stride + positions % self.stride + self.page_size
        return torch.where(slots > 0, loc, 0)

    def prepare(self, slots, lengths):
        # Backend sees a bounded prefix followed by the query block. RoPE still
        # uses absolute positions. Refresh only integer indices, never move KV.
        prefix = lengths.clamp_max(self.history)
        start = (lengths - prefix).to(torch.int32)
        indices = self.locations(
            slots.to(torch.int32)[:, None], start[:, None] + self.offsets
        )
        self.table.index_copy_(0, slots.long(), indices)
        return prefix


class RandomDraftKVSeeder:
    def __init__(
        self,
        *,
        kv_injector: TargetHiddenKvInjector,
        draft_context: Callable[[], AbstractContextManager[None]],
        ring: DraftKVRing,
        feature_size: int,
        seed: int,
        dtype: torch.dtype,
        device,
    ) -> None:
        self._kv_injector = kv_injector
        self._ring = ring
        self._draft_context = draft_context
        # Only the dense draft is supported here. Project the bank once under
        # the same parallel context used for decode, keeping only compact rows.
        with self._draft_context(), torch.inference_mode():
            bank = build_hidden_bank(
                feature_size=feature_size, seed=seed, dtype=dtype, device=device
            )
            self._bank = kv_injector.draft_model.project_target_hidden(bank)
        self.num_seed_tokens = 0

    @torch.inference_mode()
    def seed(self, batch: ScheduleBatch) -> None:
        """Seed each private slot, including radix hits and restored requests."""
        # Restored sequences may include generated tokens past the last extend.
        ends = batch.seq_lens_cpu.tolist()
        lengths = [min(end, self._ring.history) for end in ends]
        prefix = [end - n for end, n in zip(ends, lengths)]
        num_tokens = sum(lengths)
        if not num_tokens:
            return
        model_runner = self._kv_injector.model_runner
        device = model_runner.device
        lens_gpu = async_h2d(lengths, dtype=torch.int32, device=device)
        positions, _ = compute_position(
            model_runner.prefill_attention_backend_str,
            async_h2d(prefix, dtype=torch.int32, device=device),
            lens_gpu,
            num_tokens,
        )
        # Use absolute positions to respect cached prefixes. Materialize a
        # bounded number of rows even when several long prompts arrive together.
        positions = positions.to(torch.int64)
        slots = torch.repeat_interleave(
            batch.req_pool_indices, lens_gpu, output_size=num_tokens
        )
        cache_loc = self._ring.locations(slots, positions)
        bank_rows = positions % SEED_BANK_ROWS
        with self._draft_context():
            for start in range(0, num_tokens, _SEED_CHUNK_TOKENS):
                end = min(start + _SEED_CHUNK_TOKENS, num_tokens)
                self._kv_injector.inject_target_hidden(
                    target_hidden=self._bank.index_select(0, bank_rows[start:end]),
                    cache_loc=cache_loc[start:end],
                    positions=positions[start:end],
                    target_hidden_is_projected=True,
                )
        self.num_seed_tokens += num_tokens
