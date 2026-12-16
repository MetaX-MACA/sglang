"""FlashInfer GDN checkpoints for Qwen prefix reuse."""

import logging
import os
from copy import copy
from functools import cache, partial
from itertools import pairwise

import torch
from sglang.srt.plugins.hook_registry import HookType
from sglang.srt.utils import is_maca

_MODULE = "sglang.srt.layers.attention.linear.kernels.gdn_flashinfer"


@cache
def _get_kernels():
    # The wheel exposes FP32-state MTP, without NVIDIA's BF16 module.
    os.environ.setdefault("FLASHINFER_DISABLE_VERSION_CHECK", "1")
    try:
        from flashinfer.gdn_decode import (
            gated_delta_rule_decode_pretranspose,
            gated_delta_rule_mtp,
        )
        from flashinfer.gdn_prefill import chunk_gated_delta_rule
    except (ImportError, RuntimeError) as exc:
        logging.getLogger(__name__).warning("FlashInfer GDN unavailable: %s", exc)
        return False, None, None, None, None
    return (
        True,
        partial(_prefill, chunk_gated_delta_rule),
        gated_delta_rule_mtp,
        gated_delta_rule_decode_pretranspose,
        None,
    )


def init_kernel(result, self):
    self.supports_target_verify = True


def _prefill(
    prefill,
    *,
    use_cp="auto",
    state_checkpoints=None,
    checkpoint_cu_starts=None,
    checkpoint_every_n_tokens=0,
    checkpoint_indices=None,
    **kwargs,
):
    # 1.0 prewarms both checkpoint modes directly, outside extend().
    if use_cp is True:
        raise ValueError("The GDN wrapper does not support forced CP")
    if state_checkpoints is None:
        return prefill(**kwargs)
    return _prefill_with_checkpoints(
        prefill,
        state_checkpoints=state_checkpoints,
        checkpoint_cu_starts=checkpoint_cu_starts,
        checkpoint_every_n_tokens=checkpoint_every_n_tokens,
        checkpoint_indices=checkpoint_indices,
        **kwargs,
    )


def supports_extra_buffer(result, view, hf_config):
    return result or (
        is_maca()
        and hf_config.architectures[0] == "Qwen4ExpForConditionalGeneration"
        and view.linear_attn_backend == "flashinfer"
    )


def extend(original, self, *args, **kwargs):
    if not is_maca() or kwargs.get("num_state_checkpoints", 0) <= 0:
        return original(self, *args, **kwargs)
    # Keep the original preparation, dtype conversion and state write-back.
    # Only this call sees the segmented prefill and its packed checkpoint slots.
    kernel = copy(self)
    kernel._prefill_fn = partial(
        self._prefill_fn,
        checkpoint_indices=kwargs.get("state_checkpoint_indices"),
    )
    return original(kernel, *args, **kwargs)


def _prefill_with_checkpoints(
    prefill,
    *,
    q,
    k,
    v,
    g,
    beta,
    scale,
    initial_state,
    output_final_state,
    cu_seqlens,
    use_qk_l2norm_in_kernel,
    output,
    output_state,
    state_checkpoints,
    checkpoint_cu_starts,
    checkpoint_every_n_tokens,
    checkpoint_indices=None,
):
    # The FLA prefill wrapper exposes only the final state. End a segment
    # at each tracked checkpoint and leave unused checkpoint slots alone.
    if output is None:
        output = torch.empty_like(v)
    offsets = cu_seqlens.tolist()
    checkpoint_offsets = checkpoint_cu_starts.tolist()
    # Tracking supplies offsets into the packed checkpoint buffer.
    selected = (
        set(checkpoint_indices.tolist()) if checkpoint_indices is not None else None
    )
    for row, (begin, end) in enumerate(pairwise(offsets)):
        state = initial_state[row : row + 1]
        first, last = checkpoint_offsets[row : row + 2]
        if last - first != (end - begin) // checkpoint_every_n_tokens:
            raise ValueError("GDN checkpoint count does not match the plan")
        # Map each segment end to its checkpoint slot.
        boundaries = {
            begin + (index - first + 1) * checkpoint_every_n_tokens: index
            for index in range(first, last)
            if selected is None or index in selected
        }
        start = begin
        for stop in sorted(set(boundaries) | {end}):
            if stop == start:
                continue
            segment_cu = cu_seqlens.new_tensor([0, stop - start])
            # Carry the final state into the next segment without replay.
            segment_output, state = prefill(
                q=q[start:stop],
                k=k[start:stop],
                v=v[start:stop],
                g=g[start:stop],
                beta=beta[start:stop],
                scale=scale,
                initial_state=state.contiguous(),
                output_final_state=True,
                cu_seqlens=segment_cu,
                use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
                output=output[start:stop],
                output_state=torch.empty_like(state),
            )
            output[start:stop].copy_(segment_output)
            if stop in boundaries:
                state_checkpoints[boundaries[stop]].copy_(state[0])
            start = stop
        output_state[row].copy_(state[0])
    return output, output_state


def hooks():
    if not is_maca():
        return ()
    return (
        (f"{_MODULE}._get_flashinfer_gdn_kernels", _get_kernels, HookType.REPLACE),
        (f"{_MODULE}.FlashInferGDNKernel.__init__", init_kernel, HookType.AFTER),
        (
            "sglang.srt.arg_groups.overrides.supports_mamba_cache_extra_buffer",
            supports_extra_buffer,
            HookType.AFTER,
        ),
        (
            f"{_MODULE}.FlashInferGDNKernel.extend",
            extend,
            HookType.AROUND,
        ),
    )
