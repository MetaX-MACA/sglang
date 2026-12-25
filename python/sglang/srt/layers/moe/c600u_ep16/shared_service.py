"""Small-bucket C600U routed and FP8 shared experts in one cooperative launch."""

import ctypes as ct
import hashlib
from pathlib import Path

import torch

from .persistent_ep2 import KernelArgs, Problem, PTR, SIZE, bind, check_status
from .weight_owner import prepare_once


class Fp8Projection(ct.Structure):
    _fields_ = [("weight", PTR), ("scale", PTR)]


class SharedArgs(ct.Structure):
    _fields_ = [
        ("gate_up", Fp8Projection),
        ("down", Fp8Projection),
        ("hidden", PTR),
        ("hidden_scales", PTR),
        ("state", PTR),
        ("block_m", ct.c_int),
        ("slots", ct.c_int),
        ("routed_scale", ct.c_float),
    ]


def shared_fp8_projections(model, device):
    pairs = []
    for linear, n, k in (
        (model.shared_experts.gate_up_proj, 4608, 5120),
        (model.shared_experts.down_proj, 5120, 2304),
    ):
        weight, scale = linear.weight, linear.weight_scale_inv
        if (
            weight.dtype != torch.float8_e4m3fn
            or scale.dtype != torch.float32
            or weight.shape != (n, k)
            or scale.shape != (n // 32, k // 32)
            or weight.device != device
            or scale.device != device
            or not weight.is_contiguous()
            or list(linear.quant_method.weight_block_size) != [32, 32]
        ):
            raise ValueError("unsupported shared FP8 weight layout")
        pairs.append((weight, scale))

    def build(scales):
        projections, owners = [], []
        for (weight, _), scale in zip(pairs, scales, strict=True):
            owners.extend((weight, scale))
            projections.append(Fp8Projection(weight.data_ptr(), scale.data_ptr()))
        return projections, owners

    shared = model.shared_experts

    def transpose_into_storage():
        scales = [scale.detach() for _, scale in pairs]
        if any(not (s.is_contiguous() or s.T.is_contiguous()) for s in scales):
            raise ValueError(
                "in-place shared scales require contiguous FP32 storage in either axis order"
            )
        if any(
            s.is_contiguous()
            and (
                s.storage_offset()
                or s.untyped_storage().nbytes() != s.numel() * s.element_size()
            )
            for s in scales
        ):
            raise ValueError("in-place shared scales require dedicated storage")
        # Stage the transpose on CPU at load time. The copy only changes the
        # byte order of the existing device allocation used by the fused kernel.
        staged = [
            s.cpu().T.contiguous().view(-1) if s.is_contiguous() else None
            for s in scales
        ]
        for scale, packed in zip(scales, staged):
            if packed is not None:
                scale.view(-1).copy_(packed)
        return build(scales)

    tensors = tuple(tensor for pair in pairs for tensor in pair)
    return prepare_once(
        shared, "shared", ("fp8", 32, "k_major"), tensors, transpose_into_storage
    )


class SharedFp8Kernel:
    @staticmethod
    def load_contract(
        path,
        digest,
        bucket,
        groups,
        *,
        topk=6,
        routed_tile=16,
        require_dynamic_rows=False,
    ):
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise ValueError("fused shared library digest mismatch")
        lib = ct.CDLL(path)
        row_partition = None
        abi = (ct.c_int * 8)()
        check_status(
            bind(
                lib,
                "mm_persistent_shared_model_contract",
                ct.c_int,
                ct.POINTER(ct.c_int),
                ct.c_int,
            )(abi, 8),
            "shared model ABI",
        )
        dynamic_rows = abi[0] == 5
        if require_dynamic_rows and not dynamic_rows:
            raise ValueError("the EP16 capacity override requires shared ABI 5")
        version = 5 if dynamic_rows else 2 if bucket <= 8 else 4
        if list(abi) != [
            version,
            5120,
            2304,
            topk,
            1,
            32,
            ct.sizeof(SharedArgs),
            routed_tile,
        ]:
            raise ValueError(f"unexpected shared FP8 contract {list(abi)}")
        if dynamic_rows or bucket > 8:
            partition = (SIZE * 5)()
            check_status(
                bind(
                    lib,
                    "mm_persistent_shared_row_partition",
                    ct.c_int,
                    ct.POINTER(SIZE),
                    ct.c_int,
                )(partition, 5),
                "shared row partition",
            )
            rows, blocks, stride, workers, combine = partition
            bucket_blocks = (bucket + 15) // 16
            if (rows, blocks, workers, combine) != (
                16,
                0 if dynamic_rows else bucket_blocks,
                groups,
                1,
            ) or not stride:
                raise ValueError(
                    f"unexpected fused M16 partition for bucket {bucket}: {list(partition)}"
                )
            row_partition = (rows, bucket_blocks, stride)
        return lib, row_partition

    def __init__(
        self,
        path,
        digest,
        arena,
        bucket,
        groups,
        *,
        topk=6,
        routed_tile=None,
        require_dynamic_rows=False,
        ctas_per_mp=3,
        reuse=None,
    ):
        self.bucket = bucket
        if routed_tile is None:
            routed_tile = arena.tile
        self.lib, self.partition = self.load_contract(
            path,
            digest,
            bucket,
            groups,
            topk=topk,
            routed_tile=routed_tile,
            require_dynamic_rows=require_dynamic_rows,
        )
        self.binary_sha256 = digest
        grid, limit = ct.c_int(), ct.c_int()
        check_status(
            bind(
                self.lib,
                "mm_persistent_residency",
                ct.c_int,
                ct.c_int,
                ct.c_int,
                ct.POINTER(ct.c_int),
                ct.POINTER(ct.c_int),
            )(arena.device.index, ctas_per_mp, ct.byref(grid), ct.byref(limit)),
            "shared residency",
        )
        if (
            grid.value != arena.resident_grid
            or limit.value < ctas_per_mp
            or arena.grid != arena.expected_service_grid
            or not 0 < arena.grid <= grid.value
        ):
            raise ValueError("fused M16 grid differs from the routed arena")
        sizes = (SIZE * 15)()
        check_status(
            bind(
                self.lib,
                "mm_persistent_layout",
                ct.c_int,
                ct.POINTER(Problem),
                ct.POINTER(SIZE),
            )(ct.byref(arena.shape), sizes),
            "shared routed layout",
        )
        if tuple(sizes) != arena._sizes:
            raise ValueError("fused M16 requires a different routed arena layout")
        scratch = (SIZE * 3)()
        check_status(
            bind(
                self.lib,
                "mm_persistent_shared_layout",
                ct.c_int,
                ct.POINTER(Problem),
                ct.c_int,
                ct.c_int,
                ct.POINTER(SIZE),
                ct.c_int,
            )(ct.byref(arena.shape), 16, 1, scratch, 3),
            "M16 shared scratch",
        )
        if reuse is None:
            self.scratch = [
                torch.zeros(n, dtype=torch.uint8, device=arena.device) for n in scratch
            ]
            self.layers = {}
        else:
            if [v.numel() for v in reuse.scratch] != list(scratch):
                raise ValueError("row-band override has incompatible workspace sizes")
            self.scratch = reuse.scratch
            self.layers = reuse.layers
        self.call = bind(
            self.lib,
            "mm_persistent_shared_launch",
            ct.c_int,
            ct.POINTER(KernelArgs),
            ct.POINTER(SharedArgs),
            ct.c_int,
            PTR,
        )

    def set_layer(self, index, projections, alpha):
        self.layers[index] = SharedArgs(
            *projections, *(v.data_ptr() for v in self.scratch), 16, 1, alpha
        )

    def launch(self, args, layer, grid, stream):
        check_status(
            self.call(ct.byref(args), ct.byref(self.layers[layer]), grid, stream),
            "launch fused M16 routed and shared experts",
        )
