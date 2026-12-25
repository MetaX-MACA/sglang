"""Integrated CP8 Prefill strategy for one immutable chunk and one eager stream.

Compressed KV contents and raw top-k may change between dynamic calls. Group
reuse requires the same cache, same physical layout and an explicit no-write
contract between a producer and its five readers. Discard on any layout change.
"""

from functools import lru_cache
from .pd_panelplan31 import strategy
from .pd_panelmap31 import assembly
from .pd_lane31 import validate
from .pd_livemix31 import Sparse, image
from .pd_live31 import CAP, eligible, torch
from .pd_cores31 import bound

PANEL = (
    "e28bfd148cb5e58142e3021471d8b4f0f88d095cfc437eac62edc8c4fd46b425",
    "2adbebb95afe1050cc69cce11b896fcccbee6a30baa5b2a38983ace7a798af38",
)


@lru_cache(None)
def panels(device):
    return validate(assembly({}), *PANEL, device)


def provider(device, t):
    return image(device, 4) if t == 4 else panels(device)


def policy(n, bs, r, small, large):
    if r == 0:
        return n >= 256 and small <= 8 * n + 127
    if n < 256 or large > 8 * n:
        return False
    # A long request accompanied by many small requests mostly has a full
    # mask. Keep its continuous 640-key suffix when it dominates the block.
    if 2 * large > 8 * n and bs > 2:
        return bs >= (16 if n > 1024 else (9 if n > 512 else 5))
    if n > 1024:
        return bs >= (3 if r == 2 else 4)
    if n > 512:
        return bs >= (2 if r == 2 else 3)
    return bs >= 2


def mode(c, args):
    q, k, r, fb, p, m, s = args
    if r not in (1, 2) or c is None or c.seq_lens_cpu is None:
        return None
    slots = sum(int(t) // r for t in c.seq_lens_cpu)
    nw = len(c.swa_token_ids)
    n = len(q)
    if slots + nw <= CAP and (slots < 131072 or slots < 1024 * n):
        return None
    # Return a boolean only for the selected-page algorithms. Both choices
    # use the actual physical table for every key. The overlap estimate here
    # changes only the cost, never the mapping.
    if n < 768:
        return False
    if slots <= n * 768:
        return True
    if c.num_reqs <= 1:
        return n >= 1536
    if c.num_reqs >= 2:
        table = getattr(m, "page_table", None)
        col = min(c.seq_lens_cpu) // 512
        if (
            table is not None
            and table.ndim == 2
            and len(table) >= n
            and n
            and 0 < col < table.shape[1]
            and table.device == q.device
            and table.dtype == torch.int32
        ):
            # Only a route hint, never a shortcut in the address calculation.
            if bool(
                ((table[0, col] >= 0) & (table[0, col] == table[n - 1, col])).item()
            ):
                return True
    if r == 2 and slots <= 1024 * n:
        return True
    return False


@lru_cache(None)
def configured(key="natural", tracker=None, cls=None):
    core = cls or bound(key)
    base = strategy(provider, policy, key, tracker, core)

    class Chunk(base):
        def __init__(self, *a, **kw):
            self.live = {}
            self.picks = {}
            super().__init__(*a, **kw)

        def invalidate(self):
            for f in self.live.values():
                f.invalidate()
            super().invalidate()

        def inspect(self):
            info = super().inspect()
            info.update(live={k: f.inspect() for k, f in self.live.items()})
            return info

        def __call__(self, *args):
            q, k, r, fb, p, m, s = args
            c = self.cache
            if c is not self.b.forward_metadata.sparse_prefill_cache:
                return self.original(args)
            if r in (1, 2) and r not in self.picks:
                self.picks[r] = mode(c, args) if eligible(self.b, args) else None
            chosen = self.picks.get(r)
            if chosen is not None:
                self.frozen = None
                self.saved = None
                if r not in self.live:
                    self.live[r] = Sparse(self.b, args, chosen, core)
                f = self.live[r]
                for j, other in self.live.items():
                    if j != r:
                        other.invalidate()
                hits, gathers = f.hits, f.gathers
                y = f(args, self.reuse_groups)
                if y is None:
                    return self.original(args)
                self.last = f.last
                self.hits += f.hits - hits
                self.gathers += f.gathers - gathers
                return y
            for f in self.live.values():
                f.invalidate()
            return super().__call__(*args)

    return Chunk
