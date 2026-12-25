"""C600U IPC workspace and fused expert launch for EP16 Decode."""

import ctypes as ct
import json

import torch

from sglang.srt.flashmla_diag import EP as _EP_ENABLED

from .persistent_ep2 import (
    KernelArgs,
    Problem,
    Projection,
    PTR,
    SIZE,
    bind,
    check_status,
)
from .single_layer import stage_major_weight_in_place
from .problem import frozen_service_problem, integer, native_clamp
from .group_contract import (
    arena_contract,
    agree_service_arena,
    group_phase,
    validate_resident_pair,
)
from .native_contract import bind_workspace_identity
from .ep16_tile_plan import load_profile, profile_workspace


WORLD = 16
STAGE_K = 128


def byte_scales(weight, scale, *, reuse_storage=False):
    experts, rows, packed_k = weight.shape
    groups = packed_k // 16
    scale = scale.detach()
    if scale.element_size() == 1 and scale.shape == (experts, groups, rows):
        if not reuse_storage or (
            scale.is_contiguous() and scale.device == weight.device
        ):
            return scale.view(torch.uint8).contiguous()
    if reuse_storage:
        raise ValueError(
            f"MegaMoE requires the resident SGLang UE8M0 scale allocation "
            f"({experts}, {groups}, {rows}) on {weight.device}, "
            f"got {scale.dtype} {tuple(scale.shape)} {scale.stride()} on {scale.device}"
        )
    scale = scale.cpu()
    if scale.dtype == torch.float32 and scale.shape == (experts, rows, groups):
        bits = scale.contiguous().view(torch.int32)
        if (
            ((bits < 0) | ((bits & 0x007FFFFF) != 0) | ~torch.isfinite(scale))
            .any()
            .item()
        ):
            raise ValueError("expected positive power-of-two UE8M0 scales")
        scale = ((bits >> 23) & 255).to(torch.uint8)
    elif scale.dtype == torch.int32 and scale.shape == (experts, rows, groups // 4):
        scale = scale.contiguous().view(torch.uint8)
    elif scale.element_size() == 1 and scale.shape == (experts, rows, groups):
        scale = scale.contiguous().view(torch.uint8)
    else:
        raise ValueError(
            f"unsupported DeepGEMM scale layout {scale.dtype} {tuple(scale.shape)}"
        )
    return scale.transpose(1, 2).contiguous()


def library_weight_layout(lib):
    stage_k = bind(lib, "mm_persistent_stage_major_weights", ct.c_int)()
    vector = getattr(lib, "mm_persistent_gateup_vector_weight", None)
    vector_gateup = vector() if vector is not None else 0
    dispatch = bind(lib, "mm_persistent_dispatch_ctas", ct.c_int)()
    if stage_k != STAGE_K or vector_gateup not in (0, 1) or dispatch != 4:
        raise RuntimeError(
            f"unsupported MegaMoE layout: K{stage_k}, vector={vector_gateup}, dispatch={dispatch}"
        )
    return vector_gateup


def prepare_projections(layer, *, vector_gateup=False, ranks=WORLD):
    problem = frozen_service_problem(
        "main", 0, clamp=layer.quant_method.moe_runner_config.swiglu_limit, ranks=ranks
    )
    local_experts = problem.model.local_experts
    weights = (layer.w13_weight, layer.w2_weight)
    if tuple(w.shape for w in weights) != (
        (local_experts, 4608, 2560),
        (local_experts, 5120, 1152),
    ) or any(w.element_size() != 1 or not w.is_contiguous() for w in weights):
        raise ValueError(
            f"unexpected packed weights {[(w.dtype, tuple(w.shape), w.stride()) for w in weights]}"
        )
    original_scales = (layer.w13_weight_scale_inv, layer.w2_weight_scale_inv)
    for weight, scale, n, k in zip(
        weights, original_scales, (4608, 5120), (5120, 2304)
    ):
        validate_resident_pair(
            weight, scale, local_experts, n, k, device=weights[0].device
        )
    scales = tuple(
        byte_scales(weight, scale, reuse_storage=True)
        for weight, scale in zip(weights, original_scales)
    )
    if any(
        scale.data_ptr() != original.data_ptr()
        for scale, original in zip(scales, original_scales)
    ):
        raise RuntimeError("MegaMoE must reuse the resident scale allocations")
    prepared = []
    for index, (weight, scale) in enumerate(zip(weights, scales)):
        packed = stage_major_weight_in_place(
            weight, STAGE_K, vector_gateup=vector_gateup and index == 0
        )
        if packed.data_ptr() != weight.data_ptr():
            raise RuntimeError(
                "MegaMoE must reuse the resident packed weight allocation"
            )
        # W13 and W2 are read in four-column groups by all Verify row bands.
        # Reorder on the host and retain the checkpoint's sole device allocation.
        columns = scale.shape[-1]
        step = 128 if index == 0 else 256
        separation = columns // 2 if index == 0 else 128
        end = columns // 2 if index == 0 else columns
        order = [
            start + row + delta
            for start in range(0, end, step)
            for row in range(64)
            for delta in (0, 64, separation, separation + 64)
        ]
        assert scale.is_contiguous() and sorted(order) == list(range(columns))
        scale.copy_(
            scale.detach().cpu().index_select(-1, torch.tensor(order, dtype=torch.long))
        )
        prepared.append((packed, scale))
    return tuple(prepared), tuple(Projection.from_tensors(pair) for pair in prepared)


def _check_mx_islands(ids):
    """C600-U S1 wiring verified on two 32-device hosts. Fail closed elsewhere."""
    order = (0, 1, 3, 2, 4, 5, 7, 6)
    islands = {
        tuple(f"0000:{base + offset:02x}:00.0" for offset in order)
        for base in (0x5C, 0x6E, 0xDB, 0xEC)
    }
    if (
        len(ids) != 16
        or len(set(ids)) != 16
        or tuple(ids[:8]) not in islands
        or tuple(ids[8:]) not in islands
    ):
        raise ValueError(f"unsupported C600-U EP16 MX relay rank order: {ids}")


class RoutedArena:
    @classmethod
    def prepare(cls, layer, device, library, config, *, group=None, profile=None):
        obj = cls.__new__(cls)
        obj._prepare(layer, device, library, config, group=group, profile=profile)
        return obj

    def _prepare(self, layer, device, library, config, *, group=None, profile=None):
        self.group = group
        agree_service_arena(
            lambda: self._preflight(layer, device, library, config, profile=profile),
            rank=getattr(layer, "moe_ep_rank", None),
            group=group,
            expected_ranks=16,
        )
        self._allocation_started = False

    def _preflight(self, layer, device, library, config, *, profile=None):
        clamp = layer.quant_method.moe_runner_config.swiglu_limit
        self.problem = profile.problem(clamp=clamp)
        integer("rank", layer.moe_ep_rank, 0, 15)
        self.tile = profile.tile
        ctas_per_mp, dispatch_ctas = profile.ctas_per_mp, 4
        self.lib, fused_library, self.native_contract, _ = load_profile(
            profile, self.problem
        )
        self.runtime = ct.CDLL("libmcruntime.so")
        if not hasattr(self.lib, "ep16_export_ipc"):
            raise RuntimeError("EP16 IPC entry point is missing")
        self.rank, world = self.group.rank_in_group, self.group.world_size
        if world != self.problem.model.ranks or self.rank != layer.moe_ep_rank:
            raise RuntimeError(
                f"unexpected service EP mapping: rank {self.rank}, world {world}"
            )
        self.shape = Problem(
            self.rank,
            world,
            self.problem.model.local_experts,
            self.problem.capacity.max_tokens,
            0,
            1,
            self.problem.model.numerical.clamp,
        )
        grid, limit = ct.c_int(), ct.c_int()
        residency = bind(
            self.lib,
            "mm_persistent_residency",
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.POINTER(ct.c_int),
            ct.POINTER(ct.c_int),
        )
        check_status(
            residency(device.index, ctas_per_mp, ct.byref(grid), ct.byref(limit)),
            "service residency",
        )
        self.grid = grid.value
        fused_grid = ct.c_int()
        fused_residency = bind(
            fused_library,
            "mm_persistent_residency",
            ct.c_int,
            ct.c_int,
            ct.c_int,
            ct.POINTER(ct.c_int),
            ct.POINTER(ct.c_int),
        )
        check_status(
            fused_residency(
                device.index, ctas_per_mp, ct.byref(fused_grid), ct.byref(limit)
            ),
            "EP16 row-band fused residency",
        )
        if fused_grid.value != self.grid:
            raise ValueError("EP16 row-band routed and fused grids differ")
        # Check the service contract before allocating the per-band arena.
        # Each large kernel limits remote waits to 47 compute blocks.
        self.resident_grid = self.grid
        if profile.capacity >= 192 and (ctas_per_mp != 3 or self.grid != 84):
            raise RuntimeError("unexpected C600-U EP16 service grid")
        self.expected_service_grid = self.grid
        sizes, _ = profile_workspace(
            profile, self.lib, fused_library, self.shape, self.grid
        )
        stage_k = bind(self.lib, "mm_persistent_stage_major_weights", ct.c_int)()
        dispatch = bind(self.lib, "mm_persistent_dispatch_ctas", ct.c_int)()
        if sizes[8] != self.tile or stage_k != STAGE_K or dispatch != dispatch_ctas:
            raise RuntimeError(
                "service library does not match its measured JIT configuration"
            )
        arena_bytes, work_bytes = sizes[:2]
        self.arena_bytes = arena_bytes
        if sizes[4] != ct.sizeof(KernelArgs):
            raise RuntimeError("service persistent ABI mismatch")
        self.vector_gateup = library_weight_layout(self.lib)
        self._sizes, self.device, self.layer_id = tuple(sizes), device, layer.layer_id
        self.launch = bind(
            self.lib,
            "mm_persistent_launch",
            ct.c_int,
            ct.POINTER(KernelArgs),
            ct.c_int,
            PTR,
        )
        self.copy = bind(
            self.runtime, "mcMemcpyAsync", ct.c_int, PTR, PTR, SIZE, ct.c_int, PTR
        )
        self._memset = bind(
            self.runtime, "mcMemsetAsync", ct.c_int, PTR, ct.c_int, SIZE, PTR
        )
        self._bind_workspace_identity()
        return arena_contract(
            self.problem,
            self.rank,
            "main",
            library,
            sizes,
            self.grid,
            private_workspace=True,
        )

    def _bind_workspace_identity(self):
        return bind_workspace_identity(
            self,
            self.native_contract,
            self.problem,
            "main",
            self.rank,
            self.device,
            self._sizes,
            self.grid,
            True,
        )

    def allocate(self, reuse=None):
        if self._allocation_started:
            raise RuntimeError("arena allocation cannot be retried in this process")
        self._allocation_started = True
        sizes, device = self._sizes, self.device
        arena_bytes, work_bytes = sizes[:2]
        world = self.problem.model.ranks
        phase_options = dict(group=self.group, expected_ranks=world)
        group_phase(
            "main_workspace_identity",
            self.rank,
            self._bind_workspace_identity,
            **phase_options,
        )
        if reuse is not None:
            # Graph buckets run serially on the same Decode stream. Keep both
            # libraries pinned to their own contracts and share only the storage.
            if (
                self.group is not reuse.group
                or self.device != reuse.device
                or self.rank != reuse.rank
                or self.grid != reuse.grid
                or self._sizes != reuse._sizes
                or self.problem != reuse.problem
                or self.shape.ring_slots != reuse.shape.ring_slots
                or self.native_contract.values != reuse.native_contract.values
                or hasattr(self.lib, "ep16_requires_mx_islands")
                != hasattr(reuse.lib, "ep16_requires_mx_islands")
                or self.vector_gateup != reuse.vector_gateup
            ):
                raise ValueError("incompatible EP16 workspace for specialization")
            self.work, self.arena = reuse.work, reuse.arena
            self._init_args(reuse.args.peers)
            return
        self.work = group_phase(
            "main_local_workspace",
            self.rank,
            lambda: torch.zeros(work_bytes, dtype=torch.uint8, device=device),
            **phase_options,
        )
        # All bands stay mapped for the lifetime of the graph-owning worker.
        peers = (PTR * 32)()
        handle = ct.create_string_buffer(
            bind(self.lib, "ep16_handle_bytes", ct.c_int)()
        )
        export = bind(self.lib, "ep16_export_ipc", ct.c_int, ct.POINTER(PTR), SIZE, PTR)
        attach = bind(self.lib, "ep16_import_ipc", ct.c_int, ct.POINTER(PTR), PTR)

        relay = hasattr(self.lib, "ep16_requires_mx_islands")
        bdf = ct.create_string_buffer(48) if relay else None

        def export_local():
            if relay:
                bus_id = bind(
                    self.runtime,
                    "mcDeviceGetPCIBusId",
                    ct.c_int,
                    PTR,
                    ct.c_int,
                    ct.c_int,
                )
                check_status(
                    bus_id(bdf, len(bdf), device.index), "read EP16 MX PCI address"
                )
            addr = PTR()
            check_status(
                export(ct.byref(addr), arena_bytes, handle), "allocate and export IPC"
            )
            self.arena = addr.value
            check_status(
                self._memset(
                    self.arena, 0, arena_bytes, torch.cuda.current_stream().cuda_stream
                ),
                "IPC arena init",
            )
            torch.cuda.synchronize(device)

        group_phase("mesh_export", self.rank, export_local, **phase_options)
        # Use the existing startup collective. No additional synchronization
        # or topology lookups in replay. Stock libraries keep the bytes protocol.
        record = (
            (handle.raw, bdf.value.decode("ascii").lower()) if relay else handle.raw
        )
        records = self.group.all_gather_object(record)

        def import_peers():
            if any(isinstance(rec, tuple) != relay for rec in records):
                raise ValueError("mixed EP16 MX relay libraries")
            if relay:
                _check_mx_islands([rec[1] for rec in records])
            for peer, rec in enumerate(records):
                raw = rec[0] if relay else rec
                if len(raw) != len(handle):
                    raise ValueError("IPC handle size mismatch")
                if peer == self.rank:
                    peers[peer] = self.arena
                else:
                    addr = PTR()
                    check_status(
                        attach(ct.byref(addr), ct.create_string_buffer(raw)),
                        "map peer IPC",
                    )
                    peers[peer] = addr.value

        group_phase("mesh_import", self.rank, import_peers, **phase_options)
        self._init_args(peers)

    def _init_args(self, peers):
        sizes = self._sizes
        self.args = KernelArgs(
            self.shape,
            None,
            None,
            None,
            None,
            Projection(),
            Projection(),
            self.work.data_ptr(),
            peers,
        )
        self.error_offset, self.returned_offset, self.consumed_offset = (
            sizes[2],
            sizes[12],
            sizes[13],
        )
        if _EP_ENABLED:
            self.captured_layers = set()
            self.eager_layers = set()
            self.eager_launches = 0
            self.prefill_launches = 0
            print(
                f"C600U_MEGAMOE_READY rank={self.rank} layer={self.layer_id} tile={self.tile} "
                f"grid={self.grid} ring={self.shape.ring_slots} arena={self.arena_bytes}",
                flush=True,
            )

    def run(self, layer, hidden, routes, *, phase, capture, shared=None, output=None):
        clamp = native_clamp(layer.quant_method.moe_runner_config.swiglu_limit)
        tokens = hidden.size(0)
        if (
            hidden.dtype != torch.bfloat16
            or hidden.shape != (tokens, 5120)
            or tokens > self.problem.capacity.max_tokens
        ):
            raise ValueError(
                f"unsupported service input {hidden.dtype} {tuple(hidden.shape)}"
            )
        if routes.topk_ids.shape != (tokens, 6) or routes.topk_weights.shape != (
            tokens,
            6,
        ):
            raise ValueError(
                "the routed main-model layer requires six routes per token"
            )
        if any(
            t.device != self.device
            for t in (hidden, routes.topk_ids, routes.topk_weights)
        ):
            raise ValueError("routed inputs must belong to the arena device")
        if routes.topk_ids.dtype not in (torch.int32, torch.int64):
            raise ValueError("expert IDs must use an integer routing representation")
        if routes.topk_weights.dtype not in (
            torch.float16,
            torch.bfloat16,
            torch.float32,
            torch.float64,
        ):
            raise ValueError("routing weights must use a floating representation")
        hidden = hidden.contiguous()
        ids = routes.topk_ids.to(torch.int64).contiguous()
        weights = routes.topk_weights.to(torch.float32).contiguous()
        if output is None:
            output = torch.empty_like(hidden)
        elif (
            output.shape != hidden.shape
            or output.device != hidden.device
            or output.dtype != hidden.dtype
            or not output.is_contiguous()
        ):
            raise ValueError("Invalid output storage")
        self.args.shape.tokens = tokens
        self.args.shape.clamp = clamp
        self.args.gateup, self.args.down = layer._c600u_projections
        self.args.input, self.args.experts = hidden.data_ptr(), ids.data_ptr()
        self.args.routing_weight, self.args.output = (
            weights.data_ptr(),
            output.data_ptr(),
        )
        stream = torch.cuda.current_stream(self.device).cuda_stream
        if shared is None:
            check_status(
                self.launch(ct.byref(self.args), self.grid, stream),
                "launch service persistent kernel",
            )
        else:
            shared.launch(self.args, layer.layer_id, self.grid, stream)
        if _EP_ENABLED:
            entry = (layer.layer_id, phase)
            if capture and entry not in self.captured_layers:
                print(
                    f"C600U_MEGAMOE_CAPTURE rank={self.rank} layer={layer.layer_id} phase={phase} "
                    f"tile={self.tile} tokens={tokens}",
                    flush=True,
                )
                self.captured_layers.add(entry)
            if not capture:
                self.eager_launches += 1
                if phase == "prefill" and tokens:
                    self.prefill_launches += 1
                if entry not in self.eager_layers:
                    print(
                        f"C600U_MEGAMOE_EAGER rank={self.rank} layer={layer.layer_id} phase={phase} "
                        f"tile={self.tile} tokens={tokens}",
                        flush=True,
                    )
                    self.eager_layers.add(entry)
        return output

    def report_failure_state(self):
        """Collect bounded protocol evidence only after a device failure."""
        ranks = self.problem.model.ranks
        flags = torch.empty((3, ranks), dtype=torch.int32, device=self.work.device)
        for row, offset in zip(flags, (0, self.returned_offset, self.consumed_offset)):
            check_status(
                self.copy(
                    row.data_ptr(),
                    self.arena + offset,
                    ranks * 4,
                    3,
                    torch.cuda.current_stream().cuda_stream,
                ),
                "failure epoch snapshot",
            )
        inputs, returned, consumed = flags.cpu().tolist()
        state = dict(
            rank=self.rank,
            tile=self.tile,
            input=inputs,
            returned=returned,
            consumed=consumed,
            cta_epoch=self.work[: self.grid * 4].view(torch.int32).cpu().tolist(),
        )
        offsets_fn = getattr(self.lib, "mm_persistent_debug_offsets", None)
        if offsets_fn is not None:
            offsets = (SIZE * 7)()
            check_status(
                bind(
                    self.lib, "mm_persistent_debug_offsets", ct.c_int, ct.POINTER(SIZE)
                )(offsets),
                "failure control layout",
            )
            names = (
                "linear1",
                "linear2",
                "workers_returned",
                "workers_combined",
                "started",
                "pool_blocks",
                "error",
            )
            state["control"] = {
                name: self.work[offset : offset + 4].view(torch.int32).item()
                for name, offset in zip(names, offsets)
            }
            if offsets[0] - offsets[4] == 12:
                for name, offset in (
                    ("input_copy_epoch", offsets[4] + 4),
                    ("input_copies_done", offsets[4] + 8),
                ):
                    state["control"][name] = (
                        self.work[offset : offset + 4].view(torch.int32).item()
                    )
        print("C600U_MEGAMOE_FAILURE " + json.dumps(state), flush=True)
