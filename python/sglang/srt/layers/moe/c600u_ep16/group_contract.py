"""One-time EP CPU-control-plane agreement before symmetric arena allocation."""

from dataclasses import asdict
from hashlib import sha256
from pathlib import Path

from .problem import integer


def arena_contract(problem, rank, role, library, layout, grid, *, private_workspace):
    integer("rank", rank, 0, problem.model.ranks - 1)
    integer("grid", grid)
    sizes = tuple(int(value) for value in layout)
    if len(sizes) != 15 or any(value < 0 for value in sizes):
        raise ValueError("invalid native layout descriptor")
    return dict(
        schema=1,
        rank=rank,
        role=role,
        model=asdict(problem.model),
        max_tokens=problem.capacity.max_tokens,
        # Actual M is intentionally absent: empty/uneven ranks are legal.
        library_sha256=sha256(Path(library).read_bytes()).hexdigest(),
        layout=sizes,
        grid=grid,
        private_workspace=bool(private_workspace),
    )


def validate_group_contracts(records, expected_ranks):
    integer("expected_ranks", expected_ranks)
    if len(records) != expected_ranks:
        raise ValueError("incomplete EP contract exchange")
    ranks = [record.get("rank") for record in records]
    if any(type(rank) is not int for rank in ranks) or sorted(ranks) != list(
        range(expected_ranks)
    ):
        raise ValueError("missing or duplicate EP rank")
    required = {
        "schema",
        "rank",
        "role",
        "model",
        "max_tokens",
        "library_sha256",
        "layout",
        "grid",
        "private_workspace",
    }
    for record in records:
        if set(record) != required or record["schema"] != 1:
            raise ValueError("unknown EP communication contract")
        if record["model"]["ranks"] != expected_ranks:
            raise ValueError("model EP size differs from communication group")
    reference = {key: value for key, value in records[0].items() if key != "rank"}
    for record in records[1:]:
        different = [key for key, value in reference.items() if record[key] != value]
        if different:
            raise ValueError(
                f"incompatible EP contract at rank {record['rank']}: {different}"
            )


def group_phase(
    phase, rank, action, *, group=None, describe=None, validate=None, expected_ranks=8
):
    """Exchange local preparation results/errors before entering the next phase.

    Only describe(result) is serialized; native handles and tensors stay local.
    A dead/nonparticipating process is bounded by the CPU group's timeout. Never
    retry a failed collective or treat it as recovery from a device fault.
    """
    if group is None:
        from sglang.srt.distributed.parallel_state import get_moe_ep_group

        group = get_moe_ep_group()
    packet = dict(
        schema=1, phase=phase, rank=group.rank_in_group, result=None, error=None
    )
    result = None
    try:
        if (
            group.world_size != expected_ranks
            or type(rank) is not int
            or rank != group.rank_in_group
        ):
            raise ValueError("SGLang EP group differs from native rank mapping")
        result = action()
        if describe is not None:
            packet["result"] = describe(result)
    except Exception as error:
        packet["error"] = f"{type(error).__name__}: {error}"
    records = group.all_gather_object(packet)
    if len(records) != expected_ranks:
        raise ValueError(f"EP phase {phase}: incomplete group")
    fields = {"schema", "phase", "rank", "result", "error"}
    if any(
        not isinstance(record, dict) or set(record) != fields or record["schema"] != 1
        for record in records
    ):
        raise ValueError(f"EP phase {phase}: invalid result envelope")
    ranks = [record["rank"] for record in records]
    if any(type(r) is not int for r in ranks) or sorted(ranks) != list(
        range(expected_ranks)
    ):
        raise ValueError(f"EP phase {phase}: missing or duplicate rank")
    if any(record["phase"] != phase for record in records):
        raise ValueError(f"EP phase {phase}: phase order differs across ranks")
    failures = [
        (record["rank"], record["error"])
        for record in records
        if record["error"] is not None
    ]
    if failures:
        raise ValueError(f"EP phase {phase} rejected: {failures}")
    if validate is not None:
        validate([record["result"] for record in records], expected_ranks)
    return result


def agree_service_arena(contract, *, rank=None, group=None, expected_ranks=8):
    """A callable includes CDLL/layout/residency preflight in the error exchange."""
    if rank is None and isinstance(contract, dict):
        rank = contract.get("rank")

    def inspect():
        result = contract() if callable(contract) else contract
        if result["rank"] != rank:
            raise ValueError("native arena rank mapping mismatch")
        return result

    return group_phase(
        "arena_preflight",
        rank,
        inspect,
        group=group,
        describe=lambda result: result,
        validate=validate_group_contracts,
        expected_ranks=expected_ranks,
    )


def validate_resident_pair(weight, scale, experts, n, k, *, device):
    """Validate the current packed FP4/UE8M0 ABI using metadata, no GPU reads.

    int8/uint8 weights encode two E2M1 nibbles; scale bytes are UE8M0,
    optionally carrying the matching logical torch dtype. A byte-sized bool,
    E4M3 or E5M2 tensor is not interchangeable with either representation.
    """
    if (
        getattr(device, "type", None) != "cuda"
        or type(getattr(device, "index", None)) is not int
        or device.index < 0
    ):
        raise ValueError("resident weights require an explicit local CUDA device")
    for tensor, shape, dtypes in (
        (weight, (experts, n, k // 2), {"torch.int8", "torch.uint8"}),
        (scale, (experts, k // 32, n), {"torch.uint8", "torch.float8_e8m0fnu"}),
    ):
        if (
            tuple(tensor.shape) != shape
            or tensor.element_size() != 1
            or not tensor.is_contiguous()
        ):
            raise ValueError("unsupported resident tensor layout")
        if str(tensor.dtype) not in dtypes:
            raise ValueError(f"unsupported packed FP4/UE8M0 dtype: {tensor.dtype}")
        if tensor.device != device:
            raise ValueError("resident weight/scale device differs from arena device")
