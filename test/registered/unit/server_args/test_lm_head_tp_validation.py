"""Validation tests for --lm-head-tp-size layout rules in server_args overrides."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

from sglang.srt.arg_groups import overrides
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _make_view(**kw):
    defaults = dict(
        lm_head_tp_size=1,
        tp_size=16,
        attn_dp_size=16,
        attn_cp_size=1,
        enable_dp_lm_head=False,
        enable_tp_lm_head_all_to_all=False,
    )
    defaults.update(kw)
    return SimpleNamespace(**defaults)


class TestLmHeadTpValidation(CustomTestCase):
    def test_rejects_lm_head_tp_with_attn_cp(self):
        fake_hf_config = SimpleNamespace(
            architectures=["GlmMoeDsaForCausalLM"],
            tie_word_embeddings=False,
        )
        fake_model_cfg = SimpleNamespace(hf_config=fake_hf_config)

        with patch.object(overrides, "model_config_of", lambda _v: fake_model_cfg):
            with pytest.raises(ValueError, match="attn-cp-size"):
                overrides._dp_lm_head_validation(
                    _make_view(lm_head_tp_size=8, attn_cp_size=2)
                )
            self.assertEqual(
                overrides._dp_lm_head_validation(
                    _make_view(lm_head_tp_size=1, attn_cp_size=8)
                ),
                {},
            )
            self.assertEqual(
                overrides._dp_lm_head_validation(
                    _make_view(lm_head_tp_size=8, attn_cp_size=1)
                ),
                {},
            )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
