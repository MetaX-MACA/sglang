"""Public routing controls; independent of accelerator extensions."""

import math

DEFAULT_DENSE_STEPS = 5
DEFAULT_TAU = -0.37


def route_config(args):
    return parse_route_config(getattr(args, "attention_backend_config", None) or {})


def parse_route_config(cfg):
    """Resolve the MetaX SOL route as ``(dense_steps, tau)``.

    Reads the shared ``attention_backend_config`` keys ``dense_steps``
    (default 5) and ``tau`` (default -0.37), mirroring upstream's
    sol_attn configuration surface.
    """
    dense_steps = int(cfg.get("dense_steps", DEFAULT_DENSE_STEPS))
    tau = float(cfg.get("tau", DEFAULT_TAU))
    if dense_steps < 0 or not math.isfinite(tau):
        raise ValueError(
            "metax_sol_attn requires nonnegative dense_steps and finite tau"
        )
    return dense_steps, tau


def warmup_route_steps(args, num_steps):
    config = route_config(args)
    if num_steps <= 0:
        return ()
    return tuple(sorted({0, min(config[0], num_steps - 1)}))
