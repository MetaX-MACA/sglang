"""Coalesce rank-agreed Mooncake hits before allocating host pages."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sglang.srt.mem_cache.unified_radix_cache import (
        CacheRequestHandle,
        PrefetchOperation,
        UnifiedRadixCache,
        _OngoingPrefetch,
    )


@dataclass
class _Follower:
    operation: PrefetchOperation
    owner: PrefetchOperation
    committed: bool = False


class MooncakePrefetch:
    """Only the owner allocates pages and receives transfer ACKs."""

    def __init__(self):
        self.pending: dict[CacheRequestHandle, _Follower] = {}

    @staticmethod
    def _eligible(cache: UnifiedRadixCache, info: _OngoingPrefetch) -> bool:
        op = info.operation
        n = op.storage_hit_count
        return (
            not info.comp_xfers
            and op.storage_start == 0
            and cache.is_root(info.anchor_node_id)
            and not info.prefetch_key.is_bigram
            and 0 < n <= len(info.prefetch_key)
            and n % cache.page_size == 0
        )

    @staticmethod
    def _covered(cache: UnifiedRadixCache, info: _OngoingPrefetch) -> bool:
        n = info.operation.storage_hit_count
        matched, _, _ = cache.tree_core.match_full_device_prefix(info.prefetch_key[:n])
        return matched >= n

    def take(self, cache: UnifiedRadixCache, info: _OngoingPrefetch) -> bool:
        if not self._eligible(cache, info):
            return False
        op = info.operation
        if self._covered(cache, info):
            cache.revoke_pending_prefetch(op.handle)
            return True

        key = info.prefetch_key
        n = op.storage_hit_count
        for other in cache.ongoing_prefetch.values():
            # Never join another follower or consult rank-local IO progress.
            if other.host_indices is None or len(other.host_indices) != n:
                continue
            if other.operation is op or not self._eligible(cache, other):
                continue
            candidate = other.prefetch_key
            if (
                other.operation.storage_hit_count == n
                and candidate.extra_key == key.extra_key
                and candidate.cache_salt == key.cache_salt
                and candidate.token_ids[:n] == key.token_ids[:n]
            ):
                self.pending[op.handle] = _Follower(op, other.operation)
                return True
        return False

    def committed(self, owner: PrefetchOperation, completed_tokens: int) -> None:
        for follower in self.pending.values():
            if follower.owner is owner:
                follower.committed = (
                    completed_tokens == follower.operation.storage_hit_count
                )

    def resolve(self, cache: UnifiedRadixCache, retry) -> None:
        for handle, follower in list(self.pending.items()):
            info = cache.ongoing_prefetch.get(handle)
            if info is None or info.operation is not follower.operation:
                del self.pending[handle]
                continue
            owner = cache.ongoing_prefetch.get(follower.owner.handle)
            if owner is not None and owner.operation is follower.owner:
                continue
            del self.pending[handle]
            if follower.committed or self._covered(cache, info):
                cache.revoke_pending_prefetch(handle)
            else:
                # Aborted owner, short read or dropped insertion. Cache mode
                # always submits or revokes the original hit on this path.
                retry(follower.operation)
