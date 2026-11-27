"""Single-node, rank-ordered VMM alias for the DSV4 INT8 KV cache."""

import math
import os
import weakref
from contextlib import ExitStack, contextmanager

import torch
import torch.distributed as dist

try:
    from maca.bindings import mc
except ImportError:
    mc = None

from sglang.srt.utils.common import ceil_div
from sglang.srt.utils.cuda_vmm_utils import (
    all_ranks_ok,
    exchange_posix_fds,
    tensor_from_pointer,
)


def _checked(op, *args):
    status, *result = op(*args)
    if status != mc.mcError_t.mcSuccess:
        raise RuntimeError(f"{op.__name__}: {status}")
    return result[0] if result else None


def _close_mapping(device, cleanup):
    with torch.cuda.device(device):
        cleanup.close()


def _allocation_properties(device, fd_type):
    prop = mc.mcMemAllocationProp()
    prop.type = mc.mcMemAllocationType.mcMemAllocationTypePinned
    prop.requestedHandleTypes = fd_type
    prop.location.type = mc.mcMemLocationType.mcMemLocationTypeDevice
    prop.location.id = device
    granularity = _checked(
        mc.mcMemGetAllocationGranularity,
        prop,
        mc.mcMemAllocationGranularity_flags.MC_MEM_ALLOC_GRANULARITY_MINIMUM,
    )
    return prop, granularity


def _has_peer_clique(group):
    """Agree on a directed P2P clique before any rank enters VMM exchange."""
    device = None
    visibility = tuple(
        os.getenv(key) for key in ("MACA_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")
    )
    granularity = None
    try:
        device = torch.cuda.current_device()
        _, granularity = _allocation_properties(
            device, mc.mcMemAllocationHandleType.mcMemHandleTypePosixFileDescriptor
        )
        reachable = {
            peer
            for peer in range(torch.cuda.device_count())
            if peer != device and torch.cuda.can_device_access_peer(device, peer)
        }
    except (AttributeError, RuntimeError):
        reachable = set()
    members = [None] * group.world_size
    descriptor = (visibility, granularity)
    dist.all_gather_object(
        members, (descriptor, device, reachable), group=group.cpu_group
    )
    devices = {ordinal for _, ordinal, _ in members}
    return len(devices) == len(members) and all(
        desc == descriptor and devices - {ordinal} <= peers
        for desc, ordinal, peers in members
    )


def group_has_peer_access(group, pool_layout=None):
    # Model weights and KV pools are constructed separately on the same group.
    available = getattr(group, "_dsv4_vmm_peer_access", None)
    if available is None:
        available = _has_peer_clique(group)
        group._dsv4_vmm_peer_access = available
    if not available or pool_layout is None:
        return available
    layouts = [None] * group.world_size
    dist.all_gather_object(layouts, pool_layout, group=group.cpu_group)
    return all(layout == pool_layout for layout in layouts)


@contextmanager
def _vmm_phase(group, name):
    try:
        yield
    except Exception:
        all_ranks_ok(group.cpu_group, False)
        raise
    if not all_ranks_ok(group.cpu_group, True):
        raise RuntimeError(f"DSV4 peer KV {name} failed on another DCP rank")


class PeerKV:
    """Map each DCP owner at a page-aligned offset in one virtual address range."""

    def __init__(self, slots, page, dim, pitch, group):
        rank = group.rank_in_group
        world = group.world_size
        with ExitStack() as mapping, ExitStack() as handles:
            with _vmm_phase(group, "allocation/export"):
                device = torch.cuda.current_device()
                fd_type = mc.mcMemAllocationHandleType.mcMemHandleTypePosixFileDescriptor
                prop, granularity = _allocation_properties(device, fd_type)
                access = mc.mcMemAccessDesc()
                access.location.type = prop.location.type
                access.location.id = device
                access.flags = mc.mcMemAccessFlags.mcMemAccessFlagsProtReadWrite
                size = (
                    ceil_div((ceil_div(slots, page) + 2) * pitch, granularity) * granularity
                )
                # Reserve padding in virtual address space only. Every owner starts
                # on both a driver allocation boundary and a complete KV page.
                alignment = math.lcm(granularity, pitch)
                stride = ceil_div(size, alignment) * alignment
                pages = stride // pitch
                assert size > 0 and (world - 1) * pages * page + slots < 2**31
                own = _checked(mc.mcMemCreate, size, prop, 0)
                handles.callback(_checked, mc.mcMemRelease, own)
                fd = int(_checked(mc.mcMemExportToShareableHandle, own, fd_type, 0))
                handles.callback(os.close, fd)
            with _vmm_phase(group, "mapping"):
                peers = exchange_posix_fds(
                    group.cpu_group, rank, world, [fd], [1] * world
                )
                for peer_fd in peers.values():
                    handles.callback(os.close, peer_fd)
                start = int(_checked(mc.mcMemAddressReserve, world * stride, 0, 0, 0))
                mapping.callback(_checked, mc.mcMemAddressFree, start, world * stride)
                for owner in range(world):
                    handle = own
                    if owner != rank:
                        handle = _checked(
                            mc.mcMemImportFromShareableHandle, peers[owner, 0], fd_type
                        )
                        handles.callback(_checked, mc.mcMemRelease, handle)
                    address = start + owner * stride
                    _checked(mc.mcMemMap, address, size, 0, handle, 0)
                    mapping.callback(_checked, mc.mcMemUnmap, address, size)
                    _checked(mc.mcMemSetAccess, address, size, access, 1)
                handles.close()
                raw = tensor_from_pointer(
                    start,
                    world * stride,
                    shape=(world * pages, pitch),
                    dtype=torch.int8,
                    device_id=device,
                )
                self.slots = pages * page
                self.data = raw[:, : page * dim].view(-1, page, 1, dim)
                self.owner_raw = raw[rank * pages : rank * pages + size // pitch]
                # A dtype view or a detached tensor can outlive PeerKV. Release the
                # mapping only after the last storage alias and queued work are gone.
                mapping.callback(torch.cuda.synchronize, device)
                self.owner_raw.zero_()
            cleanup = mapping.pop_all()
            weakref.finalize(
                raw.untyped_storage(), _close_mapping, device, cleanup
            ).atexit = False
