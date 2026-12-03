"""Bounded prefix-affinity hints for DP routing, with a load-spill policy.

Hints record dispatches, not cache ownership acknowledgements. Evictions, flushes
and in-flight prefills may make them stale; only the destination Radix tree can
promise a KV hit. A stale hint changes placement, never the PD transfer contract.
"""

import hashlib
import json
import struct
from collections import OrderedDict


class PrefixCacheRouter:
    def __init__(self, page_size=256, max_entries=16384, load_slack=1):
        if page_size <= 0 or max_entries <= 0 or load_slack < 0:
            raise ValueError("Invalid prefix router capacity or load slack")
        self.page_size = page_size
        self.max_entries = max_entries
        self.load_slack = load_slack
        self._owners = OrderedDict()

    def clear(self):
        self._owners.clear()

    def _keys(self, token_ids, namespace):
        # Include the cache namespace and adapter, never Python's randomized hash.
        h = hashlib.blake2b(digest_size=16, person=b"sgl-dp-prefix-v1")
        h.update(json.dumps(namespace, ensure_ascii=False).encode("utf-8"))
        h.update(b"\0")
        keys = []
        for start in range(0, len(token_ids) - self.page_size + 1, self.page_size):
            page = token_ids[start : start + self.page_size]
            h.update(struct.pack(f"<{len(page)}I", *page))
            keys.append(h.digest())
        return keys

    def _remember(self, keys, rank):
        for key in keys:
            self._owners.setdefault(key, set()).add(rank)
            self._owners.move_to_end(key)
            if len(self._owners) > self.max_entries:
                self._owners.popitem(last=False)

    def record(self, token_ids, namespace, rank):
        self._remember(self._keys(token_ids, namespace), rank)

    def choose(self, token_ids, namespace, loads, per_rank_limit=None):
        """Choose an active rank from {rank: running+waiting}, then remember it.

        Reuse the longest previously dispatched page prefix among ranks whose
        queue is at most `load_slack` above the least loaded rank. This lets a
        hot shared system prompt spill across workers instead of pinning all
        requests to one DP rank. Explicit caller routing is handled upstream.
        """
        if not loads:
            raise RuntimeError("No active DP workers are available for routing.")
        minimum = min(loads.values())
        candidates = [r for r in loads if loads[r] <= minimum + self.load_slack]
        if per_rank_limit is not None:
            below_cap = [r for r in candidates if loads[r] < per_rank_limit]
            if below_cap:
                candidates = below_cap
        keys = self._keys(token_ids, namespace)
        matched = dict.fromkeys(candidates, 0)
        for i, key in enumerate(keys, 1):
            owners = self._owners.get(key, ())
            for rank in candidates:
                if rank in owners:
                    matched[rank] = i * self.page_size
        # Stable rendezvous tie-break avoids rank-0 preference across cold keys.
        seed = keys[0] if keys else b""
        rank = min(
            candidates,
            key=lambda r: (
                -matched[r],
                loads[r],
                hashlib.blake2b(seed + struct.pack("<I", r), digest_size=8).digest(),
            ),
        )
        self._remember(keys, rank)
        return rank
