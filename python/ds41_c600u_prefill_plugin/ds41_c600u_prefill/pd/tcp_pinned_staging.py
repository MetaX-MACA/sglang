"""Stage MACA device KV writes through bounded, registered host buffers."""

import ctypes
import threading

import torch


class PinnedTcpStager:
    DEVICE_TO_HOST = 2  # mcMemcpyDeviceToHost

    def __init__(self, engine, device, slots, slot_bytes):
        self.engine = engine
        self.device = device
        self.slot_bytes = slot_bytes
        self._condition = threading.Condition()
        self._active = 0
        self._closed = False
        self._failed = False
        self._runtime = ctypes.CDLL("libmcruntime.so")
        self._copy_async = self._runtime.mcMemcpyAsync
        self._copy_async.argtypes = (
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_size_t,
            ctypes.c_int,
            ctypes.c_void_p,
        )
        self._copy_async.restype = ctypes.c_int
        with torch.cuda.device(device):
            self._buffers = [
                (
                    torch.empty(slot_bytes, dtype=torch.uint8, pin_memory=True),
                    torch.cuda.Stream(device=device, priority=-1),
                )
                for _ in range(slots)
            ]
        self._available = list(self._buffers)
        if engine.batch_register(self._addresses(), [slot_bytes] * slots) != 0:
            raise RuntimeError("Mooncake pinned TCP staging registration failed")

    def _addresses(self):
        return [buffer.data_ptr() for buffer, _ in self._buffers]

    def transfer(self, peer, blocks):
        if not blocks:
            return 0
        with self._condition:
            self._condition.wait_for(
                lambda: self._available or self._closed or self._failed
            )
            if self._closed or self._failed:
                return -1
            buffer, stream = self._available.pop()
            self._active += 1
        succeeded = False
        try:
            with torch.cuda.device(self.device):
                result = self._transfer(buffer.data_ptr(), stream, peer, blocks)
            succeeded = result == 0
            return result
        finally:
            with self._condition:
                self._active -= 1
                if succeeded:
                    self._available.append((buffer, stream))
                else:
                    # A failed transport may still be reading the slot.
                    self._failed = True
                self._condition.notify_all()

    def _transfer(self, host, stream, peer, blocks):
        staged_bytes = 0
        addresses, targets, lengths = [], [], []

        def flush():
            stream.synchronize()
            result = self.engine.batch_transfer_sync(peer, addresses, targets, lengths)
            addresses.clear()
            targets.clear()
            lengths.clear()
            return result

        for source, target, remaining in blocks:
            while remaining > 0:
                length = min(remaining, self.slot_bytes - staged_bytes)
                address = host + staged_bytes
                rc = self._copy_async(
                    address, source, length, self.DEVICE_TO_HOST, stream.cuda_stream
                )
                if rc != 0:
                    stream.synchronize()
                    raise RuntimeError(
                        f"mcMemcpyAsync for Mooncake TCP staging failed ({rc})"
                    )
                addresses.append(address)
                targets.append(target)
                lengths.append(length)
                source += length
                target += length
                remaining -= length
                staged_bytes += length
                if staged_bytes == self.slot_bytes:
                    rc = flush()
                    if rc != 0:
                        return rc
                    staged_bytes = 0
        return flush() if staged_bytes else 0

    def close(self):
        with self._condition:
            self._closed = True
            self._condition.notify_all()
            if self._active or self._failed:
                raise RuntimeError("Mooncake staging slots may still be in use")
            if self._buffers:
                if self.engine.batch_deregister(self._addresses()) != 0:
                    raise RuntimeError(
                        "Mooncake pinned TCP staging deregistration failed"
                    )
                self._available.clear()
                self._buffers.clear()
