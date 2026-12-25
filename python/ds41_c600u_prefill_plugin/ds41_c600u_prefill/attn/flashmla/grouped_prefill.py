"""CPU-sized, GPU-validated grouped CP8 Prefill using S1's native KV workspace.
The index plan is local to one SparsePrefillChunkCache, source and stream.
"""

from sglang.srt import flashmla_diag as _diag
import os, torch, json
from pathlib import Path
from . import p22_pack, p65_capacity, p_bridge, p_window
from types import SimpleNamespace

DIAG = _diag.COMPARE
TRACE = _diag.PREFILL
seen = set()
serial = 0


def short_tiles(sizes, rank, n, ratio):
    """Whether moving the short rows to a 128-key tile saves more than
    10% of the critical CTA's padded work. Cold CP8 only. Valid for
    max position <= 128*ratio, hence at most 256 total keys.
    """
    # At position x in a new request, min(128,x)+floor(x/ratio)
    # first exceeds 128 at x=86 (C2) or x=65 (C1).
    first = 85 if ratio == 2 else 64
    grid = 28
    delta = [0] * grid
    whole = 0
    base = 7 - rank
    for length in sizes:
        # Interleaved local row numbers for the half-open short segment.
        left = base // 8
        stop = (base + min(first, length)) // 8
        a = left % grid
        b = stop % grid
        delta[a] += 1
        delta[b] -= 1
        whole += b < a
        base += length
    # b3 always takes two 128-key tiles here. A short row saves one.
    # A block that owns one fewer row already saves two tiles.
    rows = (n + grid - 1) // grid
    peak = n - (rows - 1) * grid
    required = rows // 5
    for i in range(grid):
        whole += delta[i]
        if whole + (0 if i < peak else 2) <= required:
            return False
    return True


def init(backend, cache, fb, rank, q):
    global serial
    serial += 1
    n = (sum(map(int, fb.extend_seq_lens_cpu)) + 7 - rank) // 8
    cfg = backend.model_runner.model_config.hf_text_config
    tied = tuple(getattr(cfg, "kv_source_layer_ids", ()) or ()) == (
        2,
        8,
        14,
        20,
    ) and tuple(getattr(cfg, "index_source_layer_ids", ()) or ()) == (
        2,
        8,
        14,
        20,
        24,
        28,
        32,
        36,
    )
    stats = torch.zeros(2, dtype=torch.int32, device=q.device)
    st = SimpleNamespace(
        n=n,
        rank=rank,
        key=None,
        reuse=0,
        prepared=None,
        previous=None,
        stats=stats,
        bad=stats[:1],
        repairs=stats[1:],
        linked=tied,
        step=serial,
        launches=0,
        validations=0,
        packets=0,
        problem=(
            id(backend),
            id(fb),
            id(backend.forward_metadata),
            q.device,
            len(q),
            torch.cuda.current_stream().cuda_stream,
        ),
    )
    sizes = list(map(int, fb.extend_seq_lens_cpu))
    prefix = getattr(fb, "extend_prefix_lens_cpu", None)
    prefix = (
        list(map(int, prefix))
        if prefix is not None and len(prefix) == len(sizes)
        else [0] * len(sizes)
    )
    starts = [v for v, w in zip(prefix, sizes) if w > 0]
    st.minimum = min(starts, default=0)
    st.peak = max((v + w for v, w in zip(prefix, sizes)), default=0)
    st.total = sum(sizes)
    st.widths = len(starts)
    st.masked = (
        "b4c0d8"
        if st.total >= 4096 * st.widths or st.minimum >= 768
        else ("b3c3d12" if st.widths > 1 else "b6c5d8")
    )
    st.sparse2 = st.masked
    st.sparse1 = st.masked
    if (
        200 <= n <= 2048
        and st.widths > 1
        and st.peak <= 256
        and not any(prefix)
        and all(x > 0 for x in sizes)
    ):
        if short_tiles(sizes, rank, n, 2):
            st.sparse2 = "b6c5d8"
        if st.peak <= 128 and short_tiles(sizes, rank, n, 1):
            st.sparse1 = "b6c5d8"
    st.cutoff = 200
    st.route = None
    st.table = None
    st.plans = {}
    st.uses = 0
    st.modes = {}
    cache._compact_prefill = st
    return st


def inputs(st, b, p, c, k, r, meta, page, ex):
    # Only layers without a new indexer and compressor can be consumers.
    # No per-run heuristics, no reuse through a cache eviction or a stream change.
    st.shared = False
    src = None
    if (
        r == 2
        and 2 <= k < 20
        and st.linked
        and p.layer_transfer_counter is None
        and b.hisparse_coordinator is None
        and ex is not None
        and page == 128
    ):
        src = p.source_layer_of(k)
        raw = meta.sparse_raw_indices(r)
        if raw is None or src != 2 + 6 * ((k - 2) // 6):
            src = None
    previous = getattr(c, "_cp8_shared_kv", None)
    if src is not None:
        key = (
            src,
            id(meta),
            id(p),
            id(raw),
            raw.data_ptr(),
            raw.shape,
            raw.stride(),
            meta.page_table.data_ptr(),
            ex.data_ptr(),
            ex.shape,
            ex.stride(),
            page,
        )
        if (
            k != src
            and st.previous == k - 1
            and st.key == key
            and st.prepared is not None
            and previous is not None
            and previous[0] == k - 1
            and previous[1] is st.maps[0]
            and previous[2] is not None
            and previous[2][0] == src
            and c.compressed[r].dequantized_source == previous[2]
        ):
            st.shared = True
            st.reuse += 1
            if DIAG:
                # Check the source snapshot and refresh independently, leaving
                # the reference indices intact for the installed operator.
                prev_i, prev_l = st.snapshot
                ids, ix, l = c.layer_inputs(r, meta, page)
                assert torch.equal(prev_l, l)
                assert torch.equal(prev_i, ix)
                assert ids is st.maps[0]
                st.validations += 1
            return st.maps
        st.key = key
    else:
        st.key = None
    st.maps = c.layer_inputs(r, meta, page)
    if DIAG and src is not None:
        st.snapshot = tuple(x.clone() for x in st.maps[1:])
    return st.maps


def compare(st, k, r, x, y, n, chosen):
    ref = x[:n].float()
    err = y[:n].float() - ref
    den = ref.norm(dim=-1)
    v = err.norm(dim=-1)
    m = (
        torch.stack(
            (
                err.norm() / ref.norm().clamp_min(1.0e-6),
                err.abs().max(),
                (v / den.clamp_min(1.0e-4)).max(),
                (v > 0.02 * den + 0.001).float().sum(),
                st.bad[0].float(),
                st.repairs[0].float(),
            )
        )
        .cpu()
        .tolist()
    )
    row = dict(
        rank=st.rank,
        step=st.step,
        layer=k,
        ratio=r,
        rows=n,
        physical=len(x),
        reused=st.reuse,
        packs=st.packets,
        calls=st.launches,
        checked=st.validations,
        algorithm=chosen,
        l2=m[0],
        absolute=m[1],
        head=m[2],
        outliers=m[3],
        invalid=m[4],
        repairs=m[5],
        **st.timing,
    )
    with (Path(os.environ.get("AB_RUN", ".")) / ("p22_%02d.jsonl" % st.rank)).open(
        "a"
    ) as f:
        f.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
    assert not m[3] and not m[4], row


def advance(st, b, k, r, q, v, idx, l, s, fn):
    n = st.n
    p = idx.shape[-1]
    if n < st.cutoff or not p65_capacity.supported(
        q, v, idx, l, s, b.softmax_scale, b.head_dim_v, n
    ):
        st.prepared = None
        st.previous = k
        return fn(
            q=q,
            kv=v,
            indices=idx,
            topk_length=l,
            sm_scale=b.softmax_scale,
            d_v=b.head_dim_v,
            attn_sink=s,
        )[0]
    if TRACE and len(v) > p65_capacity.HISTORY and "wide" not in seen:
        seen.add("wide")
        os.write(1, f"CP8_WIDE {st.rank} {k} {len(v)} {n} {r}\n".encode())
    skip = 0
    if p == 128:
        use = (
            "swa"
            if (st.minimum >= 128 and r == 0 and len(v) >= 128 and st.linked)
            else "window"
        )
    elif n > 2048:
        # The dense selector reads its flag at a fixed 2,048-row offset.
        # Keep large, potentially partial batches in one masked device pass.
        use = st.masked
    elif r in (1, 2) and st.linked and n >= 384 and st.minimum >= 512 * r:
        use = "select"
    elif r in (1, 2) and st.linked and n >= 1408 and st.widths == 1:
        # The first CP rank has the earliest potentially full row.
        # This is only a split hint. Real lengths choose the suffix on device.
        skip = 16 * ((512 * r - st.minimum + 127) // 128)
        use = "split"
    elif r == 2:
        use = st.sparse2
    elif r == 1:
        use = st.sparse1
    else:
        use = st.masked
    if DIAG:
        e1, e2, e3, f1, f2 = [torch.cuda.Event(enable_timing=True) for _ in range(5)]

        def original():
            f1.record()
            ans = fn(
                q=q,
                kv=v,
                indices=idx,
                topk_length=l,
                sm_scale=b.softmax_scale,
                d_v=b.head_dim_v,
                attn_sink=s,
            )[0]
            f2.record()
            return ans

        reverse = (st.step + st.rank + k) % 2 == 1
        if reverse:
            ref = original()
        e1.record()
    key = use, skip
    if not st.shared or st.prepared is None or st.route != key:
        flag = None
        if use in ("select", "split"):
            if st.table is None:
                st.table = p22_pack.create(q.device)
            clean, count, flag = p22_pack.pack(
                idx, l, n, len(v), st.bad, st.table, k, skip
            )
        elif use == "swa":
            clean, count = p_window.prepare(idx, l, n, len(v), st.bad)
        else:
            clean, count = p_bridge.prepare(idx, l, n, len(v), st.bad)
        st.prepared = clean, count, flag
        st.route = key
        st.packets += 1
    clean, count, flag = st.prepared
    if DIAG:
        e2.record()
    if use == "swa":
        y = p_window.op(q[:n], v, clean, s, count, "p13")()
    else:
        plan = st.plans.get(key)
        if plan is None:
            plan = st.plans[key] = p65_capacity.Plan(q.device.index, n, p, use, skip)
        y = plan.run(
            q if n == len(q) else q[:n], v, clean, s, count, st.repairs, flag, len(q)
        )
    if len(y) != len(q):
        full = torch.empty_like(q)
        full[:n].copy_(y)
        full[n:].zero_()
        y = full
    if DIAG:
        e3.record()
        if not reverse:
            ref = original()
    st.launches += 1
    branch = "group" if st.shared else "fresh"
    if TRACE and k in (0, 2, 3, 19, 20):
        marker = (k, use, st.shared)
        if marker not in seen:
            seen.add(marker)
            os.write(
                1,
                (
                    f"AB_P22 {st.rank} {k} {len(q)} {r} live True active True route {branch} impl {use} valid {n} hits {st.reuse} builds {st.packets}\n"
                ).encode(),
            )
    if DIAG:
        work = int(count.sum().item())
        st.timing = dict(
            use=use,
            keys=p,
            pairs=work,
            total=st.total,
            requests=st.widths,
            prefix=st.minimum,
            suffix_partial=int(flag.item()) if flag is not None else -1,
            split_rows=skip,
            tail_corrections=0,
            mask_bad=int(st.bad.item()),
            native=f1.elapsed_time(f2) * 1e3,
            reader=e2.elapsed_time(e3) * 1e3,
            pack=e1.elapsed_time(e2) * 1e3,
            total_us=e1.elapsed_time(e3) * 1e3,
            reverse=reverse,
        )
        compare(st, k, r, ref, y, n, branch)
    st.previous = k
    if k == 20:
        torch._assert_async(st.bad[0] == 0, "P22 invalid workspace map")
    return y


def for_layer(b, c, fb, p, k, rank, q):
    st = getattr(c, "_compact_prefill", None)
    if st is None or k == 0:
        st = init(b, c, fb, rank, q)
    now = (
        id(b),
        id(fb),
        id(b.forward_metadata),
        q.device,
        len(q),
        torch.cuda.current_stream().cuda_stream,
    )
    if (
        st.problem != now
        or st.rank != rank
        or st.previous != k - 1
        and st.previous is not None
    ):
        st = init(b, c, fb, rank, q)
    st.shared = False
    st.key = st.key if k >= 2 else None
    return st
