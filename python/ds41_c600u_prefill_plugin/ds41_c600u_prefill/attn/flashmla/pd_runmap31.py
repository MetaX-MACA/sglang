"""P-side variable lengths. Widths depend on valid keys, not request names.
The caller supplies an immutable checked map until a producer refreshes it.
"""

from .pd_live31 import torch, triton, tl
from .pd_livemix31 import Rows, image, _remove_holes
from .pd_panelmap31 import encode, widths, Panel
from .pd_router31 import panels
from .pd_fast31 import Short
from .pd_counts31 import _finite
from .pd_extend31 import layout


@triton.jit
def _window_map(ix, lens, clean, length, flags, nk):
    i = tl.program_id(0)
    j = tl.arange(0, 128)
    size = tl.load(lens + i)
    x = tl.load(ix + i * 128 + j)
    invalid = (
        (size <= 0)
        | (size > 128)
        | (tl.max(((j < size) & ((x < 0) | (x >= nk))).to(tl.int32), axis=0) > 0)
    )
    tl.store(clean + i * 128 + j, tl.where((j < size) & (x >= 0) & (x < nk), x, 0))
    tl.store(length + i, size)
    tl.store(flags + i, invalid.to(tl.int32) * 2)


def precise(z):
    # Slow path for data outside the numerical domain of the masked ISA.
    # FP32 normalization, including the model's per-head softmax sink.
    q, v, i, s, l = z
    y = torch.empty_like(q)
    col = torch.arange(i.shape[2], device=q.device)[None, :]
    for a in range(0, len(q), 32):
        b = min(a + 32, len(q))
        kv = v[i[a:b, 0].long(), 0].float()
        dots = (q[a:b].float() @ kv.transpose(-2, -1)) * 512**-0.5
        dots.masked_fill_((col >= l[a:b, None])[:, None, :], -torch.inf)
        den = torch.logaddexp(dots.logsumexp(-1), s[None, :])
        y[a:b].copy_(torch.exp(dots - den[:, :, None]) @ kv)
    return y


def bucket(length):
    if length == 640:
        return 640
    if length <= 256:
        return -256
    return -448 if length <= 448 else -640


class Schedule:
    def __init__(self, ix, lens, nk, core, choice="auto", align=1):
        self.core = core
        self.n, self.w = ix.shape
        self.dev = d = ix.device
        n = self.n
        if not (
            1 <= n <= 2048
            and align in (1, 8, 16, 28)
            and self.w in (128, 640)
            and choice in ("auto", "flat", "panel", "buckets", "runs", "single")
        ):
            raise ValueError("unknown row policy")
        self.align = align
        self.choice = choice
        self.repairs = 0
        self.lengths = torch.ones(2048, device=d, dtype=torch.int32)
        self.status = torch.empty(n + (n + 15) // 16, device=d, dtype=torch.int32)
        self.ix = torch.empty_like(ix)
        if self.w == 128:
            _window_map[(n,)](
                ix, lens, self.ix, self.lengths, self.status, nk, num_warps=1
            )
        else:
            _remove_holes[(n,)](ix, self.ix, self.lengths, self.status, nk, num_warps=4)
        check = torch.stack((self.status[:n], self.lengths[:n])).cpu().tolist()
        if max(check[0]) > 0:
            raise ValueError("invalid or empty logical row")
        self.counts = counts = check[1]
        self.useful = sum(counts)
        self.padded = 0
        self.slabs = []
        self.grouped = False
        if self.w == 128:
            self.add(0, n, 128 if min(counts) == 128 else -128)
        elif min(counts) == 640 and choice != "flat":
            self.add(0, n, 640)
        elif choice == "flat":
            self.add(0, n, -640)
        elif choice == "single":
            self.add(0, n, -abs(bucket(max(counts))))
        elif choice == "buckets":
            by = {}
            for i, l in enumerate(counts):
                by.setdefault(bucket(l), []).append(i)
            if len(by) == 1:
                self.add(0, n, next(iter(by)))
            else:
                self.grouped = True
                for width, rows in by.items():
                    self.add(0, len(rows), width, rows)
        else:
            states = []
            for i in range(0, n, 16):
                rows = counts[i : i + 16]
                full = min(rows) == 640
                if states and states[-1][-1] == full:
                    states[-1][1] = i + len(rows)
                else:
                    states.append([i, i + len(rows), full])
            fast = sum(b - a for a, b, f in states if f)
            # Avoid a split for isolated full rows or frequent request boundaries.
            if choice == "runs" or (
                choice == "auto" and fast >= 0.64 * n and n >= 512 and len(states) <= 4
            ):
                for a, b, full in states:
                    self.add(a, b, 640 if full else 0)
            else:
                self.add(0, n, 0)

    def add(self, a, b, width, rows=None):
        d = self.dev
        n = b - a
        m = min(2048, ((n + self.align - 1) // self.align) * self.align)
        if rows is not None:
            src = torch.tensor(rows, device=d, dtype=torch.int64)
            ix = self.ix.index_select(0, src)
            length = self.lengths.index_select(0, src)
            counts = [self.counts[i] for i in rows]
        else:
            src = None
            ix = self.ix[a:b]
            length = self.lengths[a:b]
            counts = self.counts[a:b]
        if m > n:
            ix = torch.cat((ix, ix[-1:].expand(m - n, -1)))
            counts = counts + [counts[-1]] * (m - n)
        if a or rows is not None or m > n:
            temp = torch.ones(2048, dtype=torch.int32, device=d)
            temp[:n].copy_(length)
            if m > n:
                temp[n:m].fill_(counts[-1])
            length = temp[:m]
        if not width:
            words = encode(counts)
            work = widths(words, m)
            if any(x > y for x, y in zip(counts, work)):
                raise ValueError("schedule truncates attention")
            if min(work) == max(work):
                width = -max(work)
        if width:
            if max(counts) > abs(width) or (width > 0 and min(counts) != width):
                raise ValueError("invalid stage count")
            work = [abs(width)] * m
            words = None
        self.padded += sum(work)
        self.slabs.append((a, b, m, width, ix[:, None], length, words, src))

    def __call__(self, q, v, s):
        multi = len(self.slabs) > 1
        if multi:
            out = torch.empty_like(q)
        for a, b, m, w, ix, l, words, src in self.slabs:
            n = b - a
            x = q.index_select(0, src) if src is not None else q[a:b]
            if m != n:
                x = torch.cat((x, x[-1:].expand(m - n, -1, -1)))
            z = x, v, ix, s, l
            if w == 640:
                layout(*z)
                y = self.core(*z, "direct3")()[0]
            elif w == 128:
                y = Short(*z)()[0]
            else:
                op = (
                    Panel(z, words, panels(self.dev.index))
                    if words
                    else Rows(z, -w // 32, image(self.dev.index, -w // 32))
                )
                y, mx, lse = op()
                blocks = (m + 15) // 16
                _finite[(blocks,)](
                    mx,
                    lse,
                    self.status if m <= self.n else self.more(m),
                    m,
                    num_warps=4,
                )
                flags = self.status if m <= self.n else self.extra
                if int(flags[m : m + blocks].cpu().numpy().max()):
                    self.repairs += 1
                    y = precise(z)
            if not multi:
                return y[:n]
            if src is not None:
                out.index_copy_(0, src, y[:n])
            else:
                out[a:b].copy_(y[:n])
        return out

    def more(self, m):
        if not hasattr(self, "extra"):
            self.extra = torch.empty(2176, dtype=torch.int32, device=self.dev)
        return self.extra

    def inspect(self):
        return dict(
            valid=self.useful,
            scheduled=self.padded,
            repairs=self.repairs,
            launches=[(b - a, m, w) for a, b, m, w, *_ in self.slabs],
            permuted=self.grouped,
        )
