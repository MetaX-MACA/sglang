"""In-place CP8 relay. All ranks must use the same wheel and option."""

import ctypes as c
import torch
import torch.distributed as dist

BDF_STARTS = (0x5C, 0x6E, 0xDB, 0xEC)  # surveyed MXC600-U servers only


def physical_ids(tp, box):
    bdf = c.create_string_buffer(48)
    rc = box.lib.mcDeviceGetPCIBusId(bdf, len(bdf), torch.cuda.current_device())
    buses = [None] * 8
    dist.all_gather_object(
        buses,
        bdf.value.decode().lower() if not rc else "invalid",
        group=tp.device_group,
    )
    for start in BDF_STARTS:
        island = ["0000:%02x:00.0" % k for k in range(start, start + 8)]
        if sorted(buses) == island:
            return [island.index(b) for b in buses], buses
    raise RuntimeError(("Not a surveyed 8-device island", buses))


class Relay:
    """During a call 'tp' must use the same order as S1 Mailbox peer_memory.
    This transport is for exactly one 8-rank TP world; all ranks must opt in.
    """

    def __init__(self, tp, box, limit):
        if dist.get_world_size() != 8 or dist.get_rank() != tp.rank_in_group:
            raise ValueError("Requires one unpermuted TP world of 8 logical ranks")
        if box.g.numel() < limit * 8 * 5120:
            raise ValueError("Insufficient mailbox storage")
        self.box = box
        self.max_rows = limit
        self.dll = box.dll
        self.dll.fill_inbox_plan.argtypes = [c.c_int] * 3 + [c.c_void_p] * 3
        self.dll.relay_inbox_step.argtypes = (
            [c.c_int] * 3 + [c.c_void_p] * 3 + [c.c_int, c.c_void_p]
        )
        self.rank = tp.rank_in_group
        physical, self.buses = physical_ids(tp, box)
        self.phys = (c.c_int * 8)(*physical)
        addresses = box.ptrs.cpu().tolist()
        self.base = (c.c_size_t * 8)(*addresses)
        self.plans = {}

    def prepare(self, rows):
        if not (1 <= rows <= self.max_rows):
            raise ValueError(rows)
        if rows not in self.plans:
            hdr = c.create_string_buffer(self.dll.plan_bytes())
            passes = self.dll.fill_inbox_plan(
                self.rank, rows, self.max_rows, self.phys, self.base, hdr
            )
            if passes not in (2, 3):
                raise RuntimeError(("Relay plan", passes))
            plan = torch.frombuffer(hdr, dtype=torch.uint8).cuda()
            self.plans[rows] = (plan, passes)
        return self.plans[rows]

    def publish(self, rows, routes, shared, entry, stream, stripe=8):
        plan, passes = entry
        step = self.dll.relay_inbox_step
        src, sh, p = routes.data_ptr(), shared.data_ptr(), plan.data_ptr()
        for phase in range(passes):
            rc = step(phase, rows, passes, src, sh, p, stripe, stream)
            if rc:
                raise RuntimeError(("Relay pass", phase + 1, rows, rc))
            self.box.fence()


def mailbox_class(Base):
    class IslandMailbox(Base):
        def __init__(self, tp, max_rows, kind=0):
            super().__init__(tp, max_rows, kind)
            if not hasattr(self.dll, "relay_inbox_step"):
                self.close()
                raise RuntimeError("Rebuild the S1 plugin with DS41_PREFILL_MX_RELAY=1")
            self.mx = Relay(tp, self, max_rows)

        def finish(self, routes, sh, codes, block, out):
            rows = out.shape[0]
            stream = torch.cuda.current_stream().cuda_stream
            self.mx.publish(rows, routes, sh, self.mx.plans[rows], stream)
            rc = self.dll.ordered_read(
                self.g.data_ptr(),
                codes.data_ptr(),
                out.data_ptr(),
                out.numel(),
                block,
                int(block == 0),
                stream,
            )
            if rc:
                raise RuntimeError(("consume", rc))
            return out

        def push(self, routes, sh, codes, block, out, method):
            if method != 2:
                return super().push(routes, sh, codes, block, out, method)
            self.fence()
            return self.finish(routes, sh, codes, block, out)

        def close(self):
            super().close()
            if hasattr(self, "mx"):
                self.mx.plans.clear()
                self.mx.box = None

    return IslandMailbox
