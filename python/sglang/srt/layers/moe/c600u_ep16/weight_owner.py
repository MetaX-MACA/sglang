"""Track in-place weight preparation without allocating a second weight copy."""

from dataclasses import dataclass
from threading import RLock


_preparation_lock = RLock()


def tensor_identity(tensors):
    return tuple(
        (
            id(tensor),
            str(tensor.device),
            tensor.data_ptr(),
            tensor.untyped_storage().data_ptr(),
            tensor.untyped_storage().nbytes(),
            tuple(tensor.shape),
            tuple(tensor.stride()),
            str(tensor.dtype),
        )
        for tensor in tensors
    )


@dataclass
class WeightOwner:
    role: str
    layout: tuple
    tensors: tuple
    identity: tuple
    state: str = "preparing"
    result: object = None


def prepare_once(owner, role, layout, tensors, prepare):
    """Return the first preparation for the same owner/layout; poison on failure.

    The owner retains existing tensors and results, not copies. A failed in-place
    transformation cannot be rolled back from metadata. Reload in a fresh model
    process instead of retrying against partly transformed checkpoint bytes.
    """
    tensors, layout = tuple(tensors), tuple(layout)
    with _preparation_lock:
        identity = tensor_identity(tensors)
        previous = getattr(owner, "_megamoe_weight_owner", None)
        if previous is not None:
            if (
                previous.role != role
                or previous.layout != layout
                or previous.identity != identity
                or previous.state != "prepared"
            ):
                raise RuntimeError(
                    "weight owner/layout is incompatible or incomplete; reload checkpoint in a fresh process"
                )
            return previous.result
        record = WeightOwner(role, layout, tensors, identity)
        owner._megamoe_weight_owner = record
        try:
            result = prepare()
            if tensor_identity(tensors) != identity:
                raise RuntimeError(
                    "in-place preparation changed resident weight storage or metadata"
                )
        except BaseException:
            record.state = "failed"
            raise
        record.result = result
        record.state = "prepared"
        return result
