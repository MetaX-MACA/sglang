"""DP-local routing must not inherit an idle DP0's padding width."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.model_executor import forward_batch_info as m
from sglang.srt.utils import common
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


@pytest.mark.parametrize("gather", [False, True])
@pytest.mark.parametrize(
    "widths,slot,real,attn_size,attn_rank,sharded,expected",
    [
        ([0, 0, 10, 0], 2, 10, 1, 0, True, 10),
        ([0, 0, 10, 0], 0, 0, 1, 0, True, 0),
        ([13], 3, 13, 1, 0, True, 13),
        ([0, 8], 1, 5, 2, 1, True, 1),
        ([0, 8], 1, 5, 2, 0, True, 4),
        ([8, 8], 1, 5, 2, 1, False, 5),
    ],
)
def test_dp_local_non_padded_count(
    gather, widths, slot, real, attn_size, attn_rank, sharded, expected
):
    b = object.__new__(m.ForwardBatch)
    b.global_num_tokens_cpu = widths
    b.global_num_token_non_padded = torch.tensor(real, dtype=torch.int32)
    parallel = SimpleNamespace(
        attn_tp_size=attn_size, attn_tp_rank=attn_rank, attn_dp_rank=slot
    )
    with (
        patch.object(m, "get_parallel", return_value=parallel),
        patch.object(m, "dp_slot_in", return_value=slot if len(widths) > 1 else 0),
        patch.object(common, "require_mlp_tp_gather", return_value=gather),
    ):
        b.set_local_num_token_non_padded(sharded=sharded)
    assert b.num_token_non_padded.item() == expected
