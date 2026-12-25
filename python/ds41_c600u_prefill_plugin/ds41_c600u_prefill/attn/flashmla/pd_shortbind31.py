"""Checked, eager Triton submissions for the P path.

The bounded process cache contains only code and scalar metadata. No tensor,
storage, request, KV state, or validation result is retained there. A live
callback, an unrecognized launcher or an incompatible runtime keeps Triton
in charge of submission.
"""

from functools import lru_cache
from importlib import metadata, util
from pathlib import Path
from hashlib import sha256
from triton import knobs
from .pd_ragplan31 import clone
from .pd_nimble31 import _scan, _v4, current, Tight
from .pd_fan31 import Launch
from .pd_wisp31 import WindowLaunch

FILES = {
    "backends/metax/driver.py": "bb8b29aac76c21688661d8458b2783dba744abfeb89016c532fc35ef5e177e3f",
    "compiler/compiler.py": "0f81413ba2a6e388ba86216d45094b2b2529fbf6060dbcd47de3e67289bd39aa",
    "runtime/jit.py": "1eed8d82c1bc0533ccede2ef9c59eabadd186a72cf612e14f0d82885a6fcbd76",
    "knobs.py": "85c2809cba0dd7efa2e632774254f70868b9553065ff8174b828a6ab0abb749c",
}


@lru_cache(None)
def compatible():
    try:
        root = Path(util.find_spec("triton").origin).resolve().parent
        return (
            metadata.version("triton") == "3.6.0+metax3.10.0.9.dsv41torch2.10"
            and metadata.version("torch") == "2.10.0+metax3.10.0.9.dsv41"
            and all(
                sha256((root / f).read_bytes()).hexdigest() == h
                for f, h in FILES.items()
            )
        )
    except (OSError, AttributeError, TypeError, metadata.PackageNotFoundError):
        return False


def free(hook):
    return hook is None or (
        type(hook) is getattr(knobs, "HookChain", None) and not hook.calls
    )


def bind(obj, count, original):
    fn = obj[(count, 1, 1)]
    driver = obj.run
    if (
        not compatible()
        or type(driver).__name__ != "MacaLauncher"
        or not hasattr(driver, "launch")
        or getattr(driver, "global_scratch_size", 1)
        or getattr(driver, "profile_scratch_size", 1)
    ):
        return fn
    params = (
        count,
        1,
        1,
        original,
        obj.function,
        None,
        None,
        obj.packed_metadata,
        None,
        None,
        None,
    )
    launch = driver.launch
    rt = knobs.runtime

    def start(*args, stream):
        if (
            not free(rt.launch_enter_hook)
            or not free(rt.launch_exit_hook)
            or stream != original
        ):
            return fn(*args, stream=stream)
        launch(*params, *args)

    return start


class Binding:
    def __init__(self, op, ptrs, extra=-1):
        self.op = op
        self.p = ptrs
        self.extra = extra
        self.codes = {}
        self.hits = 0

    def __getitem__(self, grid):
        def submit(*args, **kw):
            rt = knobs.runtime
            if (
                not compatible()
                or not free(rt.launch_enter_hook)
                or not free(rt.launch_exit_hook)
                or len(grid) != 1
                or not isinstance(grid[0], int)
            ):
                return self.op[grid](*args, **kw)
            p = self.p
            inputs = args[:p]
            scalars = args[p:]
            if self.extra >= p:
                inputs = inputs + (args[self.extra],)
                scalars = scalars[: self.extra - p] + scalars[self.extra + 1 - p :]
            dev = args[0].device.index
            ptrs = tuple(t.data_ptr() for t in inputs)
            # The Triton launcher uses the types, alignment and scalar
            # specialization. Kernels called here have a fixed validated
            # ordered type signature, including int32 indices and lengths.
            key = (
                dev,
                grid,
                scalars,
                tuple(kw.items()),
                tuple(a & 15 for a in ptrs),
                tuple(t.dtype for t in inputs),
            )
            pair = self.codes.get(key)
            if pair is not None:
                obj, start = pair
                if self.extra < 0:
                    start(*ptrs, *scalars, stream=current(dev))
                else:
                    start(*args, stream=current(dev))
                self.hits += 1
                return obj
            obj = self.op[grid](*args, **kw)
            driver = obj.run
            if (
                type(driver).__name__ == "MacaLauncher"
                and hasattr(driver, "launch")
                and not getattr(driver, "global_scratch_size", 1)
                and not getattr(driver, "profile_scratch_size", 1)
            ):
                if len(self.codes) >= 192:
                    self.codes.clear()
                self.codes[key] = (obj, bind(obj, grid[0], current(dev)))
            return obj

        return submit


dec = Binding(_v4, 5)
scan = Binding(_scan, 9)


class Bound(Launch):
    issue = clone(Tight.issue, _scan=scan, _v4=dec, bind=bind)


class Window(WindowLaunch):
    issue = clone(WindowLaunch.issue, _scan=scan, _v4=dec)
