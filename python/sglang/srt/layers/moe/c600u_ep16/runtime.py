import json
from dataclasses import replace
import ctypes as ct
from pathlib import Path
import torch
import torch.distributed as dist
import triton
import triton.language as tl

from sglang.srt.flashmla_diag import EP as _EP_ENABLED

from .ep16_tile_plan import TilePlan
from .persistent_ep2 import PTR, Problem, bind, check_status
from .shared_service import SharedFp8Kernel, shared_fp8_projections
from .arena import RoutedArena, prepare_projections
from .verify_top6 import verify_routes
from .fp8_decode import DecodeFp8
from .policy import band, execution_rows
from .mhc_input import MhcFp8

BASE = Path(__file__).parent
_runtime = None


@triton.jit
def unpack_mhc(words, scales, n: tl.constexpr, rows: tl.constexpr, pitch: tl.constexpr):
    # One E8M0 byte replicated four times by the verified K128 producer.
    i = tl.program_id(0) * 128 + tl.arange(0, 128)
    r = i % rows
    w = tl.load(words + (i // rows) * pitch + r, (r < n) & (i < rows * 40), 127)
    scale = ((w & 255) << 23).to(tl.float32, bitcast=True)
    tl.store(scales + i, scale, i < rows * 40)


@triton.jit
def quant_groups(
    source,
    values,
    scales,
    rows: tl.constexpr,
    width: tl.constexpr,
    gated: tl.constexpr,
    limit: tl.constexpr,
    group: tl.constexpr,
    BLOCK: tl.constexpr,
    exact: tl.constexpr = False,
    packed: tl.constexpr = False,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    stride = width * (2 if gated else 1)
    x = tl.load(source + row * stride + col, col < width, 0.0).to(tl.float32)
    if gated:
        up = tl.load(source + row * stride + width + col, col < width, 0.0).to(
            tl.float32
        )
        x = tl.minimum(x, limit)
        up = tl.maximum(-limit, tl.minimum(up, limit))
        x = (x * tl.sigmoid(x) * up).to(tl.bfloat16).to(tl.float32)
    v = tl.reshape(x, (BLOCK // group, group))
    peak = tl.maximum(tl.max(tl.abs(v), 1), 1.0e-4)
    if exact:
        scale = peak * (1.0 / 448.0)
        multiplier = tl.div_rn(tl.full((BLOCK // group,), 448.0, tl.float32), peak)
        q = tl.reshape(v * multiplier[:, None], (BLOCK,))
    else:
        scale = tl.exp2(tl.ceil(tl.log2(peak / 448.0)))
        q = tl.reshape(v / scale[:, None], (BLOCK,))
    tl.store(
        values + row * width + col,
        tl.maximum(-448.0, tl.minimum(q, 448.0)),
        col < width,
    )
    g = tl.program_id(1) * (BLOCK // group) + tl.arange(0, BLOCK // group)
    if packed:
        tl.static_assert(not exact)
        tl.store(
            scales + g * rows + row,
            ((scale.to(tl.int32, bitcast=True) >> 23) & 255) * 0x01010101,
            g < width // group,
        )
    else:
        tl.store(scales + g * rows + row, scale, g < width // group)


def pack_weights(moe, owners):
    """Pack local expert tensors once. Expert ownership and order never change."""
    (wu, su), (wd, sd) = moe.experts._c600u_weights
    for t, shape, axes in (
        (wu, (-1, 16, 4, 4), (0, 2, 1, 3)),
        (su, (-1, 4, 1152), (0, 2, 1)),
        (wd, (-1, 16, 4, 4), (0, 3, 1, 2)),
        (sd, None, None),
    ):
        x = t.detach().cpu().view(torch.uint8)
        if shape:
            src = x.view(torch.int32).reshape(shape)
            dst = src.permute(*axes).contiguous()
            assert torch.equal(
                dst.permute(*[axes.index(i) for i in range(len(axes))]), src
            )
            x = dst.view(torch.uint8)
        t.view(torch.uint8).copy_(x.view(t.shape))
    from sglang.srt.layers.quantization.fp8 import _requant_fp8_32_to_128

    for w, sc in zip(owners[::2], owners[1::2]):
        n, k = w.shape
        q, s = _requant_fp8_32_to_128(
            w.detach().cpu(), sc.detach().cpu().view(k // 32, n // 32).T, n, k
        )
        w.view(torch.uint8).copy_(q.view(torch.uint8))
        sc.view(-1)[: s.numel()].copy_(s.T.contiguous().view(-1))


class Band(DecodeFp8):
    def __init__(self, moe, group, profile, reuse=None):
        import deep_gemm

        device = moe.experts.w13_weight.device
        a = RoutedArena.prepare(
            moe.experts, device, profile.routed_lib, None, group=group, profile=profile
        )
        a.allocate(reuse=reuse.arena if reuse is not None else None)
        k = SharedFp8Kernel(
            profile.shared_lib,
            profile.shared_sha256,
            a,
            profile.shared_rows,
            profile.shared_groups,
            routed_tile=profile.tile,
            require_dynamic_rows=profile.dynamic_shared,
            ctas_per_mp=profile.ctas_per_mp,
            reuse=reuse.kernel if reuse is not None else None,
        )
        super().__init__(k, a)
        self.kernel = k
        self.set_valid = (
            bind(k.lib, "ep16_valid_rows", None, PTR)
            if hasattr(k.lib, "ep16_valid_rows")
            else None
        )
        self.packed = hasattr(k.lib, "mm_set_mhc_words41")
        setter = "mm_set_mhc_words41" if self.packed else "mm_set_framework_pointers"
        self.direct = bind(k.lib, setter, ct.c_int, PTR, PTR)
        self.bindmap = bind(
            k.lib, "bind_ep16_placement", ct.c_int, PTR, ct.c_int, PTR, PTR, PTR, PTR
        )
        self.bind_input = bind(
            k.lib,
            "mm_bind_external_fp8",
            ct.c_int,
            ct.POINTER(Problem),
            ct.c_int,
            PTR,
            PTR,
        )
        self.gemm = deep_gemm.fp8_gemm_nt
        if reuse is not None:
            self.y, self.tokens, self.scales = reuse.y, reuse.tokens, reuse.scales
            return
        self.y = torch.zeros(
            profile.capacity * 5120, device=device, dtype=torch.bfloat16
        )
        self.tokens = torch.empty(
            (profile.capacity, 5120), device=device, dtype=torch.float8_e4m3fn
        )
        self.scales = torch.empty(
            (40, profile.capacity), device=device, dtype=torch.float32
        )

    def prepare_fp8(self, moe, x, mapping, handoff=None, output=None):
        rows = x.shape[0]
        (wu, su), (wd, sd) = moe.experts._c600u_weights
        check_status(
            self.bindmap(
                mapping.data_ptr(),
                24,
                wu.data_ptr(),
                su.data_ptr(),
                wd.data_ptr(),
                sd.data_ptr(),
            ),
            "expert mapping",
        )
        q = self.tokens[:rows]
        scale = self.scales.flatten()[: 40 * rows].view(40, rows)
        if self.packed:
            # The native entry consumes the low byte of one int32 per K128 group.
            # Reuse the scale scratch for locally quantized or padded rows.
            scale = scale.view(torch.int32)
        # The gate still needs BF16. Quantize once for both kinds of experts.
        if handoff is None:
            quant_groups[(rows, 20)](
                x,
                q,
                scale,
                rows,
                5120,
                False,
                0.0,
                128,
                256,
                hasattr(self.arena.lib, "ep16_float_scale"),
                self.packed,
            )
        else:
            n = handoff.gate.shape[0]
            words = handoff.words
            if (
                handoff.values.shape != (n, 5120)
                or handoff.values.dtype != torch.float8_e4m3fn
                or not handoff.values.is_contiguous()
                or words.dtype != torch.int32
                or words.shape != (n, 40)
                or words.stride(0) != 1
                or words.stride(1) < n
                or handoff.values.device != x.device
                or words.device != x.device
            ):
                raise ValueError("invalid Mega-mHC handoff")
            if n == rows:
                q = handoff.values
            else:
                q.view(torch.uint8).zero_()
                q[:n].view(torch.uint8).copy_(handoff.values.view(torch.uint8))
            if self.packed:
                if n == rows and words.stride(1) == rows:
                    scale = words
                else:
                    # Use the same 32-bit scale representation for strided inputs.
                    scale[:, :n].copy_(words.T)
                    if n < rows:
                        scale[:, n:].fill_(0x7F7F7F7F)
            else:
                unpack_mhc[(triton.cdiv(rows * 40, 128),)](
                    words, scale, n, rows, words.stride(1), num_warps=1
                )
            # The persistent launcher is invoked after routing. Keep the
            # producer allocation live until that launch is enqueued.
        check_status(self.direct(q.data_ptr(), scale.data_ptr()), "FP8 input")
        check_status(
            self.bind_input(
                ct.byref(self.arena.shape),
                rows,
                x.data_ptr(),
                self.arena.work.data_ptr(),
            ),
            "bind input",
        )
        if rows > 12 and not (
            (rows <= 16 and hasattr(self.arena.lib, "ep16_shared_16"))
            or (rows <= 32 and hasattr(self.arena.lib, "ep16_dual_shared"))
        ):
            w, s, v, t, limit = self.weights[moe.layer_id]
            gu = self.y[: rows * 4608].view(rows, 4608)
            self.gemm((q, scale.T), (w, s), gu, recipe=(1, 128, 128))
            q2 = self.q[: rows * 2304].view(rows, 2304)
            s2 = self.s[: rows * 18].view(18, rows)
            quant_groups[(rows, 9)](
                gu,
                q2,
                s2,
                rows,
                2304,
                True,
                limit,
                128,
                256,
                num_warps=1 if rows in (64, 128) else 4,
            )
            self.gemm(
                (q2, s2.T),
                (v, t),
                self.y[: rows * 5120].view(rows, 5120),
                recipe=(1, 128, 128),
            )
            self.bind_event(None)
        self.set_result(self.y.data_ptr())


class Runtime:
    def __init__(self, moe, device):
        from sglang.srt.distributed.parallel_state import get_moe_ep_group

        group = get_moe_ep_group()
        self.rank = group.rank_in_group
        if group.world_size != 16 or moe.num_fused_shared_experts:
            raise RuntimeError("C600U Decode requires EP16 and separate shared experts")
        self.cpu = group.cpu_group
        self.mappings = {}
        self.profiles = TilePlan.read(BASE / "_build" / "profiles.json", 512)
        self.bands = {}
        storage = {}
        self.group = group
        self.shared_stream = torch.cuda.Stream(device=device)
        # A wide IPC arena is needed only for graphs above 192 rows.
        for p in self.profiles.profiles():
            if p.capacity == 512:
                continue
            key = (
                p.shared_lib,
                p.capacity,
                p.tile,
                p.ctas_per_mp,
                p.shared_rows,
                p.shared_groups,
                p.dynamic_shared,
            )
            b = Band(moe, group, p, reuse=storage.get(key))
            storage.setdefault(key, b)
            self.bands[p] = b
        layout = [(p.capacity, b.arena.grid) for p, b in self.bands.items()]
        if (
            layout != [(8, 112), (12, 112), (192, 84)]
            or len({z.arena.work.data_ptr() for z in self.bands.values()}) != 3
            or any(b.set_valid is None for b in self.bands.values())
        ):
            raise RuntimeError(
                "inconsistent EP16 band layout or missing valid-row support"
            )
        # Dynamic launch widths can share a capture bucket (16 and 32 rows
        # share the 192-row arena). Reuse includes the IPC mapping, scratch,
        # FP8 temporaries, shared projections and immutable per-layer metadata.
        self.specialized = {}
        self.bf16_ready = set()
        cfg_path = BASE / "_build" / "row_kernels.json"
        specs = json.loads(cfg_path.read_text())
        widths = (4, 8, 16, 32, 64, 128)
        if set(specs) != {str(r) for r in widths}:
            raise ValueError("incomplete DSPARK row-kernel manifest")
        for rows in widths:
            filename, digest = specs[str(rows)]
            path = str((cfg_path.parent / filename).resolve())
            base = self.profiles.select(rows)
            parent = self.bands[base]
            variant = replace(
                base,
                routed_lib=path,
                shared_lib=path,
                routed_sha256=digest,
                shared_sha256=digest,
            )
            child = Band(moe, group, variant, reuse=parent)
            if child.packed != (rows <= 16) or child.set_valid is None:
                raise ValueError("invalid row kernel ABI")
            if rows == 16 and not hasattr(child.arena.lib, "ep16_shared_16"):
                raise ValueError("packed input requires in-kernel shared expert")
            child.weights = parent.weights
            self.specialized[rows] = child
        formats = {b.arena.vector_gateup for b in self.bands.values()}
        if len(formats) != 1:
            raise RuntimeError("incompatible FP4 layouts across graph buckets")
        self.vector = formats.pop()
        self.layers = {}
        self.warmed = set()

    def select(self, moe, profile, rows):
        if rows in self.specialized:
            return self.specialized[rows]
        if profile not in self.bands:
            # All ranks agree on profile via the global padded maximum. Attach
            # the same layer pointers, but use the wide kernel's own scratch.
            if profile.capacity != 512 or torch.cuda.is_current_stream_capturing():
                raise RuntimeError("warm up wide EP16 before capture")
            wide = Band(moe, self.group, profile)
            if (
                wide.set_valid is None
                or wide.arena.grid != 84
                or wide.arena.vector_gateup != self.vector
            ):
                raise RuntimeError("incompatible wide EP16 kernel")
            wide.weights = self.bands[self.profiles.select(192)].weights
            for layer, (_, _, shared, alpha) in self.layers.items():
                wide.kernel.set_layer(layer, shared, alpha)
            self.bands[profile] = wide
        return self.bands[profile]

    def register(self, moe):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("warm up all C600U Decode layers before capture")
        layer = moe.layer_id
        ex = moe.experts
        shared, owners = shared_fp8_projections(moe, ex.w13_weight.device)
        ex._c600u_weights, ex._c600u_projections = prepare_projections(
            ex, vector_gateup=self.vector, ranks=16
        )
        inv = list(range(384))
        pack_weights(moe, owners)
        w, s, v, t = owners
        # After reblocking, W13 only reads 1440 out of 23040 FP32 scales.
        # Keep the immutable per-layer lookup in the unused suffix.
        mapping = s.view(-1)[-768:].view(torch.int64)
        mapping.copy_(torch.tensor(inv, dtype=torch.int64))
        self.mappings[layer] = mapping
        limit = float(ex.quant_method.moe_runner_config.swiglu_limit)
        alpha = (
            1.0
            if ex.should_fuse_routed_scaling_factor_in_topk
            else moe.routed_scaling_factor
        )
        for b in self.bands.values():
            b.kernel.set_layer(layer, shared, alpha)
            b.weights[layer] = (
                w,
                s.flatten()[:1440].view(40, 36).T,
                v,
                t.flatten()[:720].view(18, 40).T,
                limit,
            )
        self.layers[layer] = moe, owners, shared, alpha


def decode(moe, x, batch, ids):
    global _runtime
    from sglang.srt.eplb.expert_location_dispatch import ExpertLocationDispatchInfo

    mode = batch.global_forward_mode
    if mode is None:
        mode = batch.forward_mode
    if not (mode.is_target_verify() or mode.is_decode() or mode.is_idle()):
        raise RuntimeError("C600U EP16 is for a dedicated Decode worker only")
    counts = batch.global_num_tokens_padded_cpu or batch.global_num_tokens_cpu
    handoff = x if isinstance(x, MhcFp8) else None
    if handoff is not None:
        x = handoff.gate
    elif getattr(x, "_c600u_fp8", None) is not None:
        # v1 owns the BF16 tensor and attaches the FP8 values and scales.
        handoff = MhcFp8(x, *x._c600u_fp8)
    n = x.shape[0]
    bucket = band(counts, n)
    if _runtime is None:
        _runtime = Runtime(moe, x.device)
    run = _runtime
    if moe.layer_id not in run.layers:
        run.register(moe)
    if run.layers[moe.layer_id][0] is not moe:
        raise RuntimeError("model reload requires restarting the Decode worker")
    profile = run.profiles.select(bucket)
    rows = execution_rows(counts, bucket, profile.dynamic_shared)
    # Choose from globally agreed rows. All ranks, even idle ones, agree.
    b = run.select(moe, profile, rows)
    assert n <= rows <= bucket and profile == run.profiles.select(rows)
    x = x.contiguous()
    if n < rows:
        x = torch.nn.functional.pad(x, (0, 0, 0, rows - n))
        if ids is not None and moe.is_hash:
            ids = torch.nn.functional.pad(ids, (0, rows - n))
    output = torch.empty_like(x)
    # At 128 rows the shared expert can overlap the gate and Top-6.
    # Join before using shared results or entering the IPC kernel.
    if rows == 128:
        run.shared_stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(run.shared_stream):
            b.prepare_fp8(moe, x, run.mappings[moe.layer_id], handoff, output)
    else:
        b.prepare_fp8(moe, x, run.mappings[moe.layer_id], handoff, output)
    logits = moe.gate(x, forward_batch=batch)
    routes = verify_routes(
        moe,
        x,
        logits,
        batch,
        ExpertLocationDispatchInfo.init_new(layer_id=moe.layer_id),
        {"input_ids": ids} if moe.is_hash else {},
        bucket,
    )
    if n < rows:
        routes.topk_ids[n:].fill_(-1)
        routes.topk_weights[n:].zero_()
    if rows == 128:
        torch.cuda.current_stream().wait_stream(run.shared_stream)
    # First use may compile Triton or repack the layer on one rank long before
    # its peers. Never enter the device polling loop while peers are preparing.
    # The 1-row Decode specialization can JIT after the 6-row verification run.
    # Use the global maximum so idle ranks enter the same one-time barrier.
    key = (moe.layer_id, rows, max(counts), bucket)
    if key not in run.warmed and not torch.cuda.is_current_stream_capturing():
        # A switch to the BF16 fallback at the same row count may happen
        # after the first-use barrier. Compile before that barrier once,
        # without a quantization launch or a new collective during replay.
        if b.packed and rows not in run.bf16_ready:
            if handoff is not None:
                quant_groups.warmup(
                    x,
                    b.tokens[:rows],
                    b.scales.view(torch.int32),
                    rows,
                    5120,
                    False,
                    0.0,
                    128,
                    256,
                    False,
                    True,
                    grid=(rows, 20),
                )
            run.bf16_ready.add(rows)
        torch.cuda.synchronize()
        dist.barrier(group=run.cpu)
        if _EP_ENABLED and run.rank == 0:
            print(
                f"C600U_INPUT layer={moe.layer_id} rows={rows} mhc_fp8={int(handoff is not None)} bucket={bucket} direct={int(handoff is not None and n == rows)}",
                flush=True,
            )
        run.warmed.add(key)
    valid = batch.moe_num_token_non_padded()
    if b.set_valid is not None:
        if valid is not None and (
            valid.device != x.device
            or valid.dtype not in (torch.int32, torch.int64)
            or valid.numel() != 1
        ):
            raise ValueError(
                "EP16 expects a single device-side integral valid-row count"
            )
        if valid is not None:
            valid = valid.to(dtype=torch.int32)
        b.set_valid(None if valid is None else valid.data_ptr())
    return b.arena.run(
        moe.experts,
        x,
        routes,
        phase="decode",
        capture=_EP_ENABLED and torch.cuda.is_current_stream_capturing(),
        shared=b.kernel,
        output=output,
    )[:n]
