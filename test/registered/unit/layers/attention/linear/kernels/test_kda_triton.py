# Copyright (c) 2026 MetaX Integrated Circuits (Shanghai) Co., Ltd. All rights reserved.
"""KDA verify must support mcoplib's API without dropping request-ring indices."""

import unittest
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.linear.kernels import kda_triton
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _legacy_verify(
    A_log,
    a,
    dt_bias,
    softplus_beta,
    softplus_threshold,
    q,
    k,
    v,
    b,
    initial_state_source,
    initial_state_indices,
    scale=None,
    use_qk_l2norm_in_kernel=False,
    cu_seqlens=None,
    is_kda=False,
    lower_bound=None,
    disable_state_update=False,
    intermediate_states_buffer=None,
    intermediate_state_indices=None,
    cache_steps=None,
    retrieve_parent_token=None,
    cache_ring=False,
    replayssm_rawv=None,
    replayssm_rawk=None,
    replayssm_g=None,
    replayssm_beta=None,
):
    # Exact keyword contract of mcoplib 0.4.16: no ring_indices or **kwargs.
    return v


class TestTritonKDAVerifyCompatibility(CustomTestCase):
    @staticmethod
    def _inputs():
        tensor = torch.zeros(1, 2, 1, 4)
        return dict(
            A_log=torch.zeros(1),
            dt_bias=torch.zeros(4),
            q=tensor,
            k=tensor,
            v=tensor,
            a=tensor,
            b=torch.zeros(1, 2, 1),
            ssm_states=torch.arange(12).view(3, 4),
            cache_indices=torch.tensor([2]),
            query_start_loc=torch.tensor([0, 2]),
            intermediate_states_buffer=None,
            intermediate_state_indices=torch.tensor([0]),
            cache_steps=2,
            retrieve_parent_token=None,
        )

    def test_verify_without_request_ring_supports_legacy_operator(self):
        inputs = self._inputs()
        with patch.object(
            kda_triton,
            "fused_sigmoid_gating_delta_rule_update",
            _legacy_verify,
            create=True,
        ):
            for optional in ({}, {"ring_indices": None}):
                with self.subTest(optional=optional):
                    out = kda_triton.TritonKDAKernel().target_verify(
                        **inputs, **optional
                    )
                    self.assertIs(out, inputs["v"])

    def test_mcoplib_does_not_consume_explicit_ring_indices(self):
        inputs = self._inputs()
        ring = torch.tensor([1, 0])
        with (
            patch.object(kda_triton, "_mcoplib_update", wraps=_legacy_verify) as vendor,
            patch.object(
                kda_triton, "fused_sigmoid_gating_delta_rule_update", create=True
            ) as native,
        ):
            kernel = kda_triton.TritonKDAKernel()
            kernel.target_verify(**inputs)
            vendor.assert_called_once()
            native.assert_not_called()
            kernel.target_verify(**inputs, cache_ring=True, ring_indices=ring)
            vendor.assert_called_once()
            native.assert_called_once()
            self.assertIs(native.call_args.kwargs["ring_indices"], ring)

    def test_verify_preserves_request_ring_mapping(self):
        def ring_verify(*, ring_indices, initial_state_source, **kwargs):
            return initial_state_source.index_select(0, ring_indices.long())

        inputs = self._inputs()
        with patch.object(
            kda_triton,
            "fused_sigmoid_gating_delta_rule_update",
            ring_verify,
            create=True,
        ):
            out = kda_triton.TritonKDAKernel().target_verify(
                **inputs, cache_ring=True, ring_indices=torch.tensor([1, 0])
            )
        torch.testing.assert_close(out, inputs["ssm_states"][[1, 0]])


if __name__ == "__main__":
    unittest.main()
