import pytest
import torch
from sglang.srt.layers.attention.deepseek_v4_backend import LateLayerTail
from sglang.srt.models.deepseek_v4 import _scatter_tail_rows
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


@pytest.mark.parametrize(
    "physical,indices,start",
    [
        (8, [0, 1, 2], 0),
        (16, [10, 11, 12], 10),
        (3, [0, 1, 2], 0),
        (8, [], 0),
        (16, [2, 3, 10], None),
    ],
)
def test_late_layer_tail_keeps_only_logical_rows(physical, indices, start):
    ids = torch.tensor(indices, dtype=torch.int64)
    tail = LateLayerTail(
        token_indices=ids,
        positions=ids,
        extend_seq_lens=torch.tensor([len(indices)]),
        extend_seq_lens_cpu=[len(indices)],
        swa_out_cache_loc=ids,
        contiguous_start=start,
    )
    full = torch.arange(physical * 4).reshape(physical, 4)
    rows = tail.real_rows(full)
    torch.testing.assert_close(rows, full[ids])
    restored = _scatter_tail_rows(tail, rows + 1, physical)
    assert restored.shape == full.shape
    torch.testing.assert_close(restored[ids], full[ids] + 1)
