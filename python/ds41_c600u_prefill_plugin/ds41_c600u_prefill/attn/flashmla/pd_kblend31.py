"""CPU validation of short group reads and early full-window prefetch.
The MACA-only layout checker is stateless. Both host options have the same
constraints and share all GPU kernels. Nothing is installed system-wide.
"""

from functools import lru_cache
import os, subprocess, warnings
from .pd_kmeta31 import direct as native, backend, compatible
from .pd_ksfast31 import window as preload
from .pd_kzero31 import Quick, WindowLaunch, compact, clone, _dispatcher, guard
from .pd_ktail31 import direct as python_direct


@lru_cache(None)
def host():
    setting = os.environ.get("HEY_MLA_P_P10_HOST", "auto")
    if setting not in ("auto", "native", "python"):
        raise ValueError("bad P10 host mode")
    if setting == "python":
        return None
    if setting == "auto" and not compatible():
        return None
    try:
        return backend()
    except (
        FileNotFoundError,
        OSError,
        subprocess.CalledProcessError,
        ImportError,
        RuntimeError,
    ) as exc:
        if setting == "native":
            raise
        warnings.warn(
            "P10 layout checker unavailable, using Python validation: " + str(exc),
            RuntimeWarning,
        )
        return None


def window(part, q, s, stream):
    # The original short launch avoids the separate full-schedule descriptor.
    if part.window.n > 256 and part.window.useful == part.window.n * 128:
        return preload(part, q, s, stream)
    return WindowLaunch(part, q, s, stream)


def direct(x, k, fb, pool, m, sw, ex, q, s, prebind):
    # Small single pieces are sensitive to interpreter overhead. Preserve
    # the larger checked traversal when there is no single verified piece.
    if x.small and x.real <= 256 and host() is not None:
        return native(x, k, fb, pool, m, sw, ex, q, s, prebind)
    return plain(x, k, fb, pool, m, sw, ex, q, s, prebind)


plain = clone(python_direct, Reused=Quick)
fast = clone(
    _dispatcher, direct=direct, Quick=Quick, compact=clone(compact, WindowLaunch=window)
)()
