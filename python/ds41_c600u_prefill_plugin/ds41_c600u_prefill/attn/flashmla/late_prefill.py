"""FP8 paged KV reader for the 1214 CP8 late layers. Only one owner
stream per backend. Renew all addresses at each of the model's five index
epochs, including when the same device allocation is filled in place.
"""

from sglang.srt import flashmla_diag as _diag
import torch, os
from .p64b_fast import Reader, supported
from sglang.srt.models.deepseek_v4 import get_is_capture_mode
from sglang.srt.runtime_context import get_parallel, get_exec, get_disagg
from sglang.srt.layers.cp.utils import is_cp_active


def msg(*args):
    os.write(1, (" ".join(map(str, args)) + "\n").encode())


class Work:
    def __init__(self, q, sw, w, l, ex, e, j, s, st):
        self.device = q.device
        self.stream = st
        self.src = Reader(q, sw, w, l, ex, e, j, s)
        self.prev = None
        self.ident = None
        self.meta = None
        self.seen = 0
        self.reused = 0


def begin(b, q, sw, w, l, ex, e, j, s, st):
    if not ("C600-U" in torch.cuda.get_device_name(q.device)):
        return None
    free = torch.cuda.mem_get_info()[0]
    spare = torch.cuda.memory_reserved() - torch.cuda.memory_allocated()
    if free < 850 * (1 << 20) or free + spare < 2600 * (1 << 20):
        if not getattr(b, "_c600_hold_note", False) and _diag.PREFILL:
            msg(
                "CP8_TAIL_DEFER",
                get_parallel().tp_rank,
                len(q),
                free >> 20,
                spare >> 20,
            )
            b._c600_hold_note = True
        return None
    work = Work(q[:, 0], sw, w, l, ex, e, j, s, st)
    b._c600_tail = work
    if _diag.PREFILL:
        msg("CP8_TAIL_READY", get_parallel().tp_rank, len(q), free >> 20, spare >> 20)
    return work


def init(b, q, sw, w, l, ex, e, j, s, st):
    c = b.model_runner.model_config.hf_text_config
    if (
        tuple(c.kv_source_layer_ids) == (2, 8, 14, 20)
        and tuple(c.index_source_layer_ids) == (2, 8, 14, 20, 24, 28, 32, 36)
        and tuple(c.compress_ratios[20:40]) == (1,) * 20
        and c.index_topk == 512
        and b.head_dim_v == b.model_runner.model_config.head_dim == 512
        and b.softmax_scale == 512**-0.5
        and get_disagg().disaggregation_mode == "prefill"
        and not get_exec().moe.enable_eplb
    ):
        return begin(b, q, sw, w, l, ex, e, j, s, st)


def run(b, fb, r, i, q, sw, w, l, ex, e, j, s):
    n = len(q)
    # Bind once at layer 21 of the first compatible call, including model
    # warmup. The dispatch floor only controls computation. The private
    # workspace is then available before the FFN graphs claim their pools.
    if n < 160 and (i != 21 or getattr(b, "_c600_tail", None) is not None):
        return None
    par = get_parallel()
    if (
        not 8 <= n <= 512
        or not 21 <= i <= 39
        or r != 1
        or not b.is_dsv41
        or not fb.forward_mode.is_extend_without_speculative()
        or not is_cp_active(fb)
        or torch.is_grad_enabled()
        or torch.cuda.is_current_stream_capturing()
        or get_is_capture_mode()
        or get_exec().deterministic.enable_deterministic_inference
        or par.attn_tp_size != 1
        or par.attn_cp_size != 8
        or par.tp_size != 8
        or par.moe_ep_size != 1
        or par.dp_size != 1
        or par.attn_cp_group is not par.tp_group
        or b.hisparse_coordinator is not None
        or not q.is_cuda
        or not supported()
        or ex is None
        or e is None
        or j is None
        or s is None
    ):
        return None
    p = b.token_to_kv_pool
    if (
        p.request_window is not None
        or p.layer_transfer_counter is not None
        or p.source_layer_of(i) != 20
    ):
        return None
    q0, sw0, w0, l0, ex0, e0, j0, s0 = map(
        torch.Tensor.data_ptr, (q, sw, w, l, ex, e, j, s)
    )
    dev = q.device
    if not (
        q.dtype == torch.bfloat16
        and q.shape == (n, 1, 64, 512)
        and s.dtype == torch.float32
        and s.shape == (64,)
        and sw.dtype == ex.dtype == torch.float8_e4m3fn
        and sw.shape[1:] == ex.shape[1:] == (256, 1, 584)
        and sw.stride() == ex.stride() == (149760, 584, 584, 1)
        and 0 < len(sw) <= 65536
        and 0 < len(ex) <= 65536
        and w.shape == (n, 1, 128)
        and l.shape == j.shape == (n,)
        and e.shape == (n, 1, 512)
        and w.dtype == l.dtype == e.dtype == j.dtype == torch.int32
        and not (q0 | sw0 | w0 | l0 | ex0 | e0 | j0 | s0) & 15
        and all(a.device == dev for a in (w, l, sw, ex, e, j, s))
        and all(a.is_contiguous() for a in (q, w, l, e, j, s))
    ):
        return None
    if q.device.index != torch.cuda.current_device():
        return None
    st = torch.cuda.current_stream().cuda_stream
    z = getattr(b, "_c600_tail", None)
    if z is None:
        if i != 21:
            return None
        z = init(b, q, sw, w, l, ex, e, j, s, st)
    if (
        n < 160
        or z is None
        or z.device != q.device
        or z.stream != st
        or len(sw) * 256 != z.src.cs
        or len(ex) * 256 != z.src.ce
    ):
        return None
    meta = b.forward_metadata
    # Hold the owning metadata only for the tail pass. Never let id reuse on a later
    # request, allocation reuse or forward re-entry carry a table across.
    if i == 21:
        z.meta = meta
        z.prev = z.ident = None
    k = (n, i // 4, w0, l0, ex0, e0, j0)
    reuse = (
        i % 4 != 0 and i != 21 and z.prev == i - 1 and k == z.ident and z.meta is meta
    )
    z.prev = z.ident = None
    t = z.src
    t.gather(n, sw0, w0, l0, ex0, e0, j0, not reuse)
    y = t.read(n, q0, s0)
    z.prev = i
    z.ident = k
    z.seen += 1
    z.reused += int(reuse)
    if i == 39:
        torch._assert_async(t.bad[0] == 0, "CP8 invalid tail page")
        z.prev = z.ident = z.meta = None
        if not getattr(z, "live", False) and _diag.PREFILL:
            msg("CP8_TAIL_LIVE", par.tp_rank, n, z.seen, z.reused)
            z.live = True
    return y
