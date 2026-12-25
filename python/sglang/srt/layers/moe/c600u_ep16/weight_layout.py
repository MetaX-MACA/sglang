"""Versioned, reversible FP4 byte layouts; representability is not kernel support.

No dequantization, gate/up row permutation or scale conversion occurs here.
The resident tensor is overwritten only by its owner after CPU preparation.
"""

from dataclasses import dataclass
from math import prod

import numpy as np


@dataclass(frozen=True)
class FP4WeightLayout:
    stage_k: int = 128
    vector_gateup: bool = False
    version: int = 1

    def __post_init__(self):
        if type(self.version) is not int or self.version != 1:
            raise ValueError("unsupported FP4 weight layout version")
        if type(self.stage_k) is not int or self.stage_k <= 0 or self.stage_k % 32:
            raise ValueError("FP4 stage K must be a positive multiple of 32")
        if type(self.vector_gateup) is int and self.vector_gateup in (0, 1):
            object.__setattr__(self, "vector_gateup", bool(self.vector_gateup))
        if type(self.vector_gateup) is not bool:
            raise ValueError("vector_gateup must be a boolean or native 0/1 flag")
        if self.vector_gateup and self.stage_k != 128:
            raise ValueError("vector Gate/up requires K128 stages")

    @property
    def key(self):
        # Preserve the existing owner identity; v1 describes these exact bytes.
        return ("fp4-stage-major-v1", self.stage_k, self.vector_gateup)

    def validate_source_shape(self, shape):
        shape = tuple(shape)
        if len(shape) < 2 or any(type(x) is not int or x <= 0 for x in shape):
            raise ValueError(
                "FP4 weight shape requires positive [..., N, K/2] dimensions"
            )
        if prod(shape) > (1 << 63) - 1:
            raise ValueError("FP4 weight byte count exceeds addressable range")
        if shape[-1] % (self.stage_k // 2):
            raise ValueError("FP4 packed K must contain complete stages")
        return shape

    def staged_shape(self, source_shape):
        shape = self.validate_source_shape(source_shape)
        rows, row_bytes = shape[-2:]
        tail = (4, 4, 4) if self.vector_gateup else (self.stage_k // 2,)
        return (*shape[:-2], row_bytes // (self.stage_k // 2), rows, *tail)

    @staticmethod
    def _check_array(value):
        if not isinstance(value, np.ndarray) or value.dtype not in (
            np.dtype("uint8"),
            np.dtype("int8"),
        ):
            raise ValueError("FP4 layout requires signed or unsigned packed bytes")
        if not value.flags.c_contiguous:
            raise ValueError("FP4 layout requires contiguous storage")

    def pack(self, packed):
        self._check_array(packed)
        shape = self.validate_source_shape(packed.shape)
        rows, row_bytes = shape[-2:]
        stage_bytes = self.stage_k // 2
        staged = packed.reshape(
            *shape[:-2], rows, row_bytes // stage_bytes, stage_bytes
        )
        staged = staged.swapaxes(-3, -2)
        if self.vector_gateup:
            staged = staged.reshape(*staged.shape[:-1], 4, 4, 4).swapaxes(-3, -2)
        return np.ascontiguousarray(staged)

    def unpack(self, staged, source_shape):
        """Restore checkpoint bytes for offline validation, not live B1 fallback.

        Accept the declared staged shape or a flat resident-byte snapshot.
        The owner/Graph protocol must separately authorize any live mutation.
        """
        self._check_array(staged)
        shape = self.validate_source_shape(source_shape)
        expected = self.staged_shape(shape)
        if staged.shape not in (expected, (prod(shape),)):
            raise ValueError("staged FP4 shape does not match its layout descriptor")
        values = staged.reshape(expected)
        if self.vector_gateup:
            values = values.swapaxes(-3, -2)
            values = values.reshape(*expected[:-3], self.stage_k // 2)
        values = values.swapaxes(-3, -2).reshape(shape)
        return np.ascontiguousarray(values)
