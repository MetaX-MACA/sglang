"""Clear inactive rows inside the existing numerical check grid.
The final zero-only programs never touch KV, Q, or the valid output.
Only masked plans with an exact CP8 tail opt into this grid.
"""

from .pd_ktail31 import (
    _dispatcher,
    Quick as ordinary,
    WindowLaunch as window,
    TailQuick,
    TailWindow,
    clone,
    direct,
    compact,
)
from .pd_shortbind31 import Binding
from .pd_scan31 import _scan, tl, triton


@triton.jit
def _guard(
    q,
    kv,
    ix,
    sink,
    lens,
    y,
    mx,
    lse,
    counter,
    n,
    ROWS: tl.constexpr,
    PITCH: tl.constexpr,
    HEADS: tl.constexpr,
    TILE: tl.constexpr,
    RESIDUAL: tl.constexpr,
):
    pid = tl.program_id(0)
    used = tl.cdiv(n, ROWS)
    if pid < used:
        _scan(
            q,
            kv,
            ix,
            sink,
            lens,
            y,
            mx,
            lse,
            counter,
            n,
            ROWS,
            PITCH,
            HEADS,
            TILE,
            RESIDUAL,
        )
    else:
        col = (pid - used) * 1024 + tl.arange(0, 1024)
        tl.store(y + 32768 * n + col, 0.0)


guard = Binding(_guard, 9)


def extended(base):
    class Work(base):
        withzero = clone(base.__bases__[0].issue, _scan=guard)

        def issue(self, sw, q, s, prebind):
            if self.masked and prebind:
                self.first = q.new_empty((self.physical, 64, 512))
                return self.withzero(sw, q, s, prebind)
            return super().issue(sw, q, s, prebind)

    return Work


def setup(fn):
    def init(*a):
        op = fn(*a)
        if op.masked and op.n < op.physical <= op.n + 8:
            op.ext += 32 * (op.physical - op.n)
        return op

    return init


Quick = setup(clone(ordinary, TailQuick=extended(TailQuick)))
WindowLaunch = setup(clone(window, TailWindow=extended(TailWindow)))
fast = clone(
    _dispatcher, Quick=Quick, compact=clone(compact, WindowLaunch=WindowLaunch)
)()
