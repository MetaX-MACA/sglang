"""Register the verified Prefill functions with SGLang's plugin hook registry."""

from hashlib import sha256
from importlib import import_module
from importlib.resources import files
import json
import logging
import os
from pathlib import Path
from types import FunctionType


ENTRY_POINT = "ds41_c600u_prefill"
logger = logging.getLogger(__name__)
_installed = False


def cell(value):
    return (lambda: value).__closure__[0]


def method_for_owner(function, owner):
    free = function.__code__.co_freevars
    if "__class__" not in free:
        return function
    scopes = tuple(
        cell(owner) if name == "__class__" else saved
        for name, saved in zip(free, function.__closure__)
    )
    bound = FunctionType(
        function.__code__,
        function.__globals__,
        function.__name__,
        function.__defaults__,
        scopes,
    )
    bound.__kwdefaults__ = function.__kwdefaults__
    bound.__annotations__ = function.__annotations__
    bound.__dict__.update(function.__dict__)
    bound.__qualname__ = f"{owner.__qualname__}.{function.__name__}"
    return bound


def load_plan():
    payload = json.loads(
        files(__package__).joinpath("payload.json").read_text(encoding="utf-8")
    )
    modules = {}
    for name, spec in payload.items():
        module = import_module(name)
        path = Path(module.__file__)
        digest = sha256(path.read_text(encoding="utf8").encode("utf8")).hexdigest()
        if digest != spec["native_sha256"]:
            raise RuntimeError(f"Unexpected framework source for {name}: {digest}")
        modules[name] = module

    # Each helper samples these environment switches at import time.
    marker = str(Path(__file__).resolve())
    os.environ.setdefault("DS41_PREFILL_MOE_CANDIDATE_FLAG", marker)
    os.environ.setdefault("DS41_PREFILL_GROUPED_FLAG", marker)
    if os.getenv("MC_FORCE_TCP") == "1":
        os.environ.setdefault("SGLANG_MOONCAKE_TCP_PINNED_STAGING", "1")
        os.environ.setdefault("SGLANG_MOONCAKE_TCP_STAGE_SWA", "1")

    for name, spec in payload.items():
        namespace = vars(modules[name])
        origin = f"<{ENTRY_POINT}:{name}>"
        if spec["imports"]:
            exec(compile(spec["imports"], origin, "exec"), namespace)
        for target, replacement in spec["targets"].items():
            local = {}
            exec(compile(replacement["source"], origin, "exec"), namespace, local)
            owner_name, _, member = target.rpartition(".")
            if owner_name:
                owner = namespace[owner_name]
                method = vars(local[owner_name])[member]
                method = method_for_owner(method, owner)
                yield f"{name}.{target}", method
            else:
                yield f"{name}.{target}", local[member]


def install():
    global _installed
    selected = {key.strip() for key in os.getenv("SGLANG_PLUGINS", "").split(",")}
    if ENTRY_POINT not in selected or _installed:
        return
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    try:
        from .attn.attention_prefill import around_hooks

        from sglang.srt.layers.quantization import fp8
        from sglang.srt.environ import envs

        if (
            os.getenv("SGLANG_FP8_32_TO_128_BLOCK") != "1"
            or not envs.MX_ENABLE_DSV41_MEGA_MHC.get()
        ):
            raise RuntimeError("v0.3.3+s1.v1 requires W128 and Mega-mHC")
        if not callable(getattr(fp8.Fp8LinearMethod, "_convert_to_block_128", None)):
            raise RuntimeError("missing W128 native converter")
        from sglang.srt.plugins import prefill
        from .attn.flashmla.prewarm import prewarm
        from .attn.flashmla.late_prefill import run as late
        from .moe import graph_projection
        from .pd import prefill_requests

        plan = list(load_plan())
        attention = list(around_hooks())
        for target, replacement in plan:
            HookRegistry.register(target, replacement, HookType.REPLACE)
        for target, wrapper in attention:
            HookRegistry.register(target, wrapper, HookType.AROUND)
    except Exception as exc:
        # The framework treats plugin exceptions as optional. A requested
        # benchmark candidate must stop on a version mismatch.
        logger.exception("Cannot activate the requested Prefill plugin")
        raise SystemExit(f"{ENTRY_POINT} activation failed: {exc}") from exc
    prefill.projection = graph_projection
    prefill.prewarm = prewarm
    prefill.late_attention = late
    prefill.warmup_lengths = prefill_requests.warmup_lengths
    if os.getenv("DS41_CP8_SKIP_MIDDLE") == "1":
        from .pd.middle_chunk import can_skip_tail

        prefill.can_skip_tail = can_skip_tail
    if prefill_requests.join_ms:
        prefill.join_requests = prefill_requests.join_requests
    _installed = True
    logger.info("Registered %d C600U Prefill hook targets", len(plan) + len(attention))
