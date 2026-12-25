"""Select the captured full-history or partial-history graph using
existing CPU request metadata. Key attributes other than the label are kept.
The device checks remain authoritative on both graphs.
"""

from sglang.srt.flashmla_diag import ROUTES as _MLA_ROUTES
from pathlib import Path
from dataclasses import replace
import os, json, collections

from contextvars import ContextVar

# One key for each family. Preserve v1's attention and logits variants.
ENABLED = os.environ.get("DS41_C600U_DECODE_MLA") == "1"
# The C600-U generator accepts up to 128 requests, including optional
# padding. Use the same limit in capture, replay and the operator binding.
MAX_VERIFY_BS = 128 if os.environ.get("DS41_C600U_MLA_WIDE") == "1" else 32
SHORT = "c600u_partial"
partial_capture = ContextVar("c600u_partial_capture", default=False)


def enabled_for(model_runner):
    if not ENABLED or not model_runner.spec_algorithm.is_dspark():
        return False
    from sglang.srt.runtime_context import get_disagg, get_parallel, get_spec
    from sglang.srt.utils.device import is_maca

    return (
        is_maca()
        and get_disagg().disaggregation_mode == "decode"
        and get_spec().speculative_num_draft_tokens == 4
        and get_parallel().attn_tp_size == 1
        and getattr(model_runner.model_config.hf_config, "model_type", None)
        in ("deepseek_v41", "deepseek_v41_text")
    )


def audit_dir():
    return Path(os.environ.get("AB_RUN", "."))


counts = collections.Counter() if _MLA_ROUTES else None
calls = 0

origin = collections.Counter() if _MLA_ROUTES else None


def history(reqs, n, width):
    if not reqs or len(reqs) != n:
        return None
    # Text prompts are already resident in D. Discount one potentially
    # outstanding verify step when adding the committed output to the bound.
    m = None
    for req in reqs:
        if (
            getattr(req, "input_embeds", None) is not None
            or getattr(req, "multimodal_inputs", None) is not None
            or getattr(req, "to_finish", None) is not None
        ):
            return None
        prompt = getattr(req, "origin_input_ids", None)
        output = getattr(req, "output_ids", None)
        if prompt is None or output is None:
            return None
        low = len(prompt) + max(0, len(output) - width)
        m = low if m is None else min(low, m)
    return m


def short(batch):
    n = int(batch.batch_size)
    if n == 0:
        if _MLA_ROUTES:
            origin["idle"] += 1
        return False
    lower = getattr(batch, "_mla_history", None)
    if lower is not None:
        choice = lower < 1024
        if _MLA_ROUTES:
            origin["bound_short" if choice else "bound_full"] += 1
        return choice
    if _MLA_ROUTES:
        origin["metadata"] += 1
    seq = getattr(batch, "seq_lens_cpu", None)
    if seq is None:
        return True
    if hasattr(seq, "device") and seq.device.type != "cpu":
        return True
    v = seq[:n]
    if hasattr(v, "tolist"):
        v = v.tolist()
    if len(v) != n:
        return True
    # At ratio 2 the earliest query must have 2*512 tokens available.
    # A slightly conservative boundary avoids relying on the draft width.
    return min(v) < 1024


def select(key, fb):
    global calls
    if key.variant_label is not None or not 1 <= key.size <= MAX_VERIFY_BS:
        return key
    partial = short(fb)
    if _MLA_ROUTES:
        counts["partial" if partial else "full", int(key.size)] += 1
        calls += 1
        if calls % 16 == 0 and os.path.isfile(os.path.join(audit_dir(), "MOE_CHECK")):
            import torch

            record = dict(
                visit=calls,
                origin=dict(origin),
                values=[[a, b, n] for (a, b), n in sorted(counts.items())],
            )
            path = Path(audit_dir()) / (
                "family_%02d.jsonl" % torch.cuda.current_device()
            )
            with path.open("a") as f:
                f.write(json.dumps(record) + "\n")
    return replace(key, variant_label=SHORT) if partial else key
