# Copyright (c) 2026 MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
"""Public routing controls; independent of accelerator extensions."""
import math


def route_config(args):
    """Resolve the MetaX SOL route as ``(dense_steps, tau)``.

    Reads the shared ``attention_backend_config`` keys ``dense_steps``
    (default 5) and ``tau`` (default -0.37), mirroring upstream's
    sol_attn configuration surface.
    """
    cfg = getattr(args, "attention_backend_config", None) or {}
    dense_steps = int(cfg.get("dense_steps", 5))
    tau = float(cfg.get("tau", -0.37))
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
