"""Shared allocation geometry for the dense DSpark PD draft on decode."""

SEED_BANK_ROWS = 1024


def ring_stride(window: int, verify_width: int, page_size: int) -> int:
    """Keep an entire verify block writable past the retained draft window."""
    if window < 2 or verify_width < 1 or page_size < 1:
        raise ValueError("Invalid DSpark PD window, verify width or page size.")
    return (window + verify_width + page_size - 1) // page_size * page_size


def ring_capacity(req_rows: int, stride: int) -> int:
    """Slot zero is padding. The KV pool itself adds one physical padding page."""
    if req_rows < 2 or stride < 1:
        raise ValueError("DSpark PD needs at least one usable request slot.")
    return (req_rows - 1) * stride


def ring_storage_bytes(
    *,
    req_rows: int,
    stride: int,
    page_size: int,
    cell_bytes: int,
    hidden_size: int,
    dtype_bytes: int,
) -> int:
    """Persistent allocations made by the draft pool, DraftKVRing and seeder."""
    kv_bytes = (ring_capacity(req_rows, stride) + page_size) * cell_bytes
    # int32 table (including the padding row) and the shared arange offsets.
    table_bytes = (req_rows + 1) * stride * 4
    # The seeder retains projected hidden states at the draft model's width.
    seed_bytes = SEED_BANK_ROWS * hidden_size * dtype_bytes
    return kv_bytes + table_bytes + seed_bytes
