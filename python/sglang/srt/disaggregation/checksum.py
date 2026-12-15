from __future__ import annotations

from typing import List, Optional, Sequence, Union

import torch

from sglang.kernels.ops.memory.adler32 import adler32_strided_checksum
from sglang.srt.constants import is_health_check_request
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool, MiniMaxSparseKVPool

NestedInts = Sequence[int] | Sequence[Sequence[int]]

# On MACA the JIT adler32 kernel's block reduce drops items past one warp
# (items >= 33 all return the digest of the first 32), so every kernel call is
# kept within one warp and the chunk digests are combined with Adler-32's
# combine rule here.
_ADLER32_MOD = 65521
_ADLER32_CHUNK_ITEMS = 32


def _adler_split(digest: int) -> tuple[int, int]:
    return digest & 0xFFFF, (digest >> 16) & 0xFFFF


def _adler_join(state: tuple[int, int]) -> int:
    return (state[1] << 16) | state[0]


def _adler_combine(
    left: tuple[int, int], right: tuple[int, int], right_len: int
) -> tuple[int, int]:
    a_left, b_left = left
    a_right, b_right = right
    new_a = (a_left + a_right - 1) % _ADLER32_MOD
    new_b = (
        b_left
        + b_right
        + (right_len % _ADLER32_MOD) * ((a_left - 1) % _ADLER32_MOD)
    ) % _ADLER32_MOD
    return new_a, new_b


def adler32_strided_checksum_chunked(
    data_ptrs: Sequence[int],
    strides: Sequence[int],
    indices: Sequence[torch.Tensor],
    max_items: int = _ADLER32_CHUNK_ITEMS,
) -> int:
    state = (1, 0)
    chunk_ptrs: List[int] = []
    chunk_strides: List[int] = []
    chunk_indices: List[torch.Tensor] = []
    chunk_items = 0
    chunk_len = 0

    def flush() -> None:
        nonlocal state, chunk_ptrs, chunk_strides, chunk_indices
        nonlocal chunk_items, chunk_len
        if chunk_ptrs:
            digest = adler32_strided_checksum(
                chunk_ptrs, chunk_strides, chunk_indices
            )
            state = _adler_combine(state, _adler_split(digest), chunk_len)
            chunk_ptrs, chunk_strides, chunk_indices = [], [], []
            chunk_items = 0
            chunk_len = 0

    for base, stride, idx in zip(data_ptrs, strides, indices):
        assert idx.is_cuda and idx.is_contiguous()
        n = idx.numel()
        start = 0
        while start < n:
            take = min(max_items - chunk_items, n - start)
            sub = idx[start : start + take]
            chunk_ptrs.append(base)
            chunk_strides.append(stride)
            chunk_indices.append(sub)
            chunk_items += take
            chunk_len += take * stride
            start += take
            if chunk_items == max_items:
                flush()
    flush()
    return _adler_join(state)


def _flatten_ints(values: NestedInts) -> list[int]:
    flattened: list[int] = []
    for value in values:
        if isinstance(value, (list, tuple)):
            flattened.extend(int(item) for item in value)
        else:
            flattened.append(int(value))
    return flattened


def is_health_check_req(req: Req) -> bool:
    return is_health_check_request(req.rid)


def _to_page_indices_gpu(idx: torch.Tensor, page_size: int) -> torch.Tensor:
    idx = idx.to(torch.int64).contiguous().reshape(-1)
    if page_size == 1:
        return idx
    return (idx[::page_size] // page_size).contiguous()


def page_indices_for_request(
    scheduler, req: Req, end_idx: int, start_idx: int = 0
) -> torch.Tensor:
    # start_idx is the page-aligned prefix decode already held, which prefill
    # never sent; both sides digest [start_idx, end_idx) of their own row.
    page_size = scheduler.token_to_kv_pool_allocator.page_size
    kv_indices = scheduler.req_to_token_pool.req_to_token[
        req.kv.req_pool_idx, start_idx:end_idx
    ]
    return _to_page_indices_gpu(kv_indices, page_size)


def _window_rows(scheduler, req: Req, ids, window, seq_len, start_idx):
    page_size = scheduler.token_to_kv_pool_allocator.page_size
    window_start = max(start_idx, seq_len - window)
    window_start = (window_start // page_size) * page_size
    window_full = scheduler.req_to_token_pool.req_to_token[
        req.kv.req_pool_idx, window_start:seq_len
    ]
    return _to_page_indices_gpu(ids.ids(window_full), page_size)


def state_indices_for_request(
    scheduler, req: Req, seq_len: int, start_idx: int = 0
) -> Union[None, torch.Tensor, List[torch.Tensor]]:
    """The state rows the transfer of ``req`` digests: one tensor for every
    entry, or one per entry for a unified pool of several windows."""
    from sglang.srt.mem_cache.static_kv_storage import kv_storage_of

    storage = kv_storage_of(
        scheduler.req_to_token_pool, scheduler.token_to_kv_pool_allocator
    )
    sub_pools = storage.entry_sub_pools()
    # Only a storage whose entries are sub-pools keeps a tail per window.
    windows = storage.retained_window_lengths() if sub_pools else {}
    if any(name in windows for name in sub_pools):
        # Each entry digests the units the transfer sends of its own sub-pool:
        # a window its kept tail, a recurrent state the request's slots.
        state = set(storage.state_sub_pools())
        return [
            (
                storage.state_unit_ids(name, req)
                if name in state
                else storage.resume_units(
                    name, req, token_start=start_idx, token_boundary=seq_len
                ).unit_ids
            )
            for name in sub_pools
        ]
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool

    if isinstance(
        scheduler.token_to_kv_pool_allocator.get_kvcache(), DeepSeekV4TokenToKVPool
    ):
        return _dsv4_state_indices(scheduler, req, seq_len, start_idx)
    return _state_indices(scheduler, req, seq_len, start_idx)


def _dsv4_state_indices(
    scheduler, req: Req, seq_len: int, start_idx: int = 0
) -> Union[None, List[torch.Tensor]]:
    """Per-entry state indices for DeepSeek-V4: the SWA pages (which also carry
    the c4 compressor state), the unified SWA ring rows when the pool keeps a
    ring, and the request-scoped c128 ring rows. Ordered like the storage's wire
    entries, which is the order ``KvChecksumComputer.for_kv_args`` keeps."""
    from sglang.srt.disaggregation.base.conn import StateType
    from sglang.srt.mem_cache.base_prefix_cache import window_sub_pool_of
    from sglang.srt.mem_cache.static_kv_storage import kv_storage_of

    pool = scheduler.token_to_kv_pool_allocator.get_kvcache()
    storage = kv_storage_of(
        scheduler.req_to_token_pool, scheduler.token_to_kv_pool_allocator
    )
    device = scheduler.req_to_token_pool.req_to_token.device

    def _swa_units():
        sub_pool = window_sub_pool_of(scheduler.token_to_kv_pool_allocator)
        return storage.resume_units(
            sub_pool, req, token_start=start_idx, token_boundary=seq_len
        ).unit_ids

    def _swa_ring_rows():
        ring_stride = pool.unified_swa_ring_size
        window_size = pool.unified_swa_window
        window_start = max(0, seq_len - window_size)
        positions = torch.arange(
            window_start, seq_len, dtype=torch.int64, device=device
        )
        return int(req.kv.req_pool_idx) * ring_stride + (positions % ring_stride)

    def _request_state_rows():
        return pool.request_state_transfer_indices(int(req.kv.req_pool_idx), seq_len)

    def _request_row_rows():
        # A draft pool's SWA valid-from marks: one slot row per request, indexed
        # by req_pool_idx (transferred as the REQUEST_ROW component).
        return [int(req.kv.req_pool_idx)]

    builders = {
        StateType.SWA: _swa_units,
        StateType.SWA_RING: _swa_ring_rows,
        StateType.DSV4_REQUEST_STATE: _request_state_rows,
        StateType.REQUEST_ROW: _request_row_rows,
    }

    indices: List[torch.Tensor] = []
    for entry in storage.wire_entries():
        state_type = entry.state_type
        if not isinstance(state_type, StateType):
            state_type = StateType(state_type)
        builder = builders.get(state_type)
        if builder is None:
            return None
        indices.append(
            torch.as_tensor(builder(), dtype=torch.int64, device=device).contiguous()
        )
    return indices


def _state_indices(
    scheduler, req: Req, seq_len: int, start_idx: int = 0
) -> Optional[torch.Tensor]:
    pool = scheduler.token_to_kv_pool_allocator.get_kvcache()
    router = pool.layer_router
    # A pool wrapping one token KV view keeps its other layers' state per request.
    if router.wrapped_view() is not None:
        return (
            scheduler.req_to_token_pool.req_index_to_mamba_index_mapping[
                req.kv.req_pool_idx
            ]
            .to(torch.int64)
            .contiguous()
            .reshape(-1)
        )
    if router.sub_pool(IdSpaceKind.SLIDING_WINDOW) is not None:
        from sglang.srt.mem_cache.static_kv_storage import kv_storage_of

        tails = kv_storage_of(
            scheduler.req_to_token_pool, scheduler.token_to_kv_pool_allocator
        ).retained_window_lengths()
        return _window_rows(
            scheduler,
            req,
            scheduler.token_to_kv_pool_allocator.id_spaces()[
                router.sub_pool(IdSpaceKind.SLIDING_WINDOW).name
            ],
            max(tails.values()),
            seq_len,
            start_idx,
        )
    if isinstance(pool, (DSATokenToKVPool, MiniMaxSparseKVPool)):
        device_page_size = pool.page_size
        kv_full = scheduler.req_to_token_pool.req_to_token[
            req.kv.req_pool_idx, start_idx:seq_len
        ]
        return _to_page_indices_gpu(kv_full, device_page_size)
    return None


class KvChecksumComputer:
    def __init__(
        self,
        device: torch.device,
        kv_data_ptrs: Sequence[int],
        kv_item_lens: Sequence[int],
        state_data_ptrs: NestedInts = (),
        state_item_lens: NestedInts = (),
    ):
        assert len(kv_data_ptrs) == len(kv_item_lens)
        self._device = torch.device(device)
        self._kv_data_ptrs = [int(ptr) for ptr in kv_data_ptrs]
        self._kv_item_lens = [int(item_len) for item_len in kv_item_lens]
        self._state_data_ptrs = _flatten_ints(state_data_ptrs)
        self._state_item_lens = _flatten_ints(state_item_lens)
        # How many of the flattened state buffers each state entry holds.
        self._state_entry_sizes = [
            len(value) if isinstance(value, (list, tuple)) else 1
            for value in state_data_ptrs
        ]
        assert len(self._state_data_ptrs) == len(self._state_item_lens)
        assert self._kv_data_ptrs or self._state_data_ptrs

    @classmethod
    def for_kv_args(cls, kv_args, device: torch.device) -> KvChecksumComputer:
        """Leaves out a DFLASH draft KV ring's two entries (rows and floor): they
        are addressed per position, not by the request's state slots."""
        from sglang.srt.disaggregation.base.conn import StateType

        keep = list(range(len(kv_args.state_types)))
        if StateType.DRAFT_RING in kv_args.state_types:
            ring = kv_args.state_types.index(StateType.DRAFT_RING)
            keep = [i for i in keep if i not in (ring, ring + 1)]
        return cls(
            device=device,
            kv_data_ptrs=kv_args.kv_data_ptrs,
            kv_item_lens=kv_args.kv_item_lens,
            state_data_ptrs=[kv_args.state_data_ptrs[i] for i in keep],
            state_item_lens=[kv_args.state_item_lens[i] for i in keep],
        )

    def compute(
        self,
        kv_page_indices_gpu: torch.Tensor,
        state_indices_gpu: Union[None, torch.Tensor, Sequence[torch.Tensor]] = None,
    ) -> int:
        """``state_indices_gpu`` is one tensor for every state buffer, or one
        per state entry (`state_indices_for_request`)."""
        assert kv_page_indices_gpu.is_cuda and kv_page_indices_gpu.is_contiguous()
        all_ptrs = list(self._kv_data_ptrs)
        all_lens = list(self._kv_item_lens)
        all_indices: List[torch.Tensor] = [kv_page_indices_gpu] * len(
            self._kv_data_ptrs
        )
        if self._state_data_ptrs:
            assert state_indices_gpu is not None
            if isinstance(state_indices_gpu, torch.Tensor):
                per_entry = [state_indices_gpu] * len(self._state_entry_sizes)
            else:
                per_entry = list(state_indices_gpu)
                assert len(per_entry) == len(self._state_entry_sizes)
            for indices, size in zip(per_entry, self._state_entry_sizes):
                assert indices.is_cuda and indices.is_contiguous()
                all_indices += [indices] * size
            all_ptrs += self._state_data_ptrs
            all_lens += self._state_item_lens
        digest = adler32_strided_checksum_chunked(all_ptrs, all_lens, all_indices)
        return digest
