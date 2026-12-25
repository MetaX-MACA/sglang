"""DS41F probes are opt-in before worker import and graph capture."""

import os


def _enabled(name: str) -> bool:
    return os.environ.get("FLASHMLA_DIAGNOSTICS") == "1" and os.environ.get(name) == "1"


EP = _enabled("FLASHMLA_DIAG_EP")
ROUTES = _enabled("AB_D_OBSERVE")
PREFILL = _enabled("DS41_PREFILL_AUDIT")
COMPARE = _enabled("AB_ATTENTION_COMPARE")
