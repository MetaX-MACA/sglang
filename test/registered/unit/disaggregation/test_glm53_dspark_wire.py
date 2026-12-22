"""CPU checks for GLM-5.3 DSpark's explicit target-only Mooncake contract."""

import asyncio
import json
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
from sglang.srt.disaggregation import utils
from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation.common.conn import (
    CommonKVBootstrapServer,
    CommonKVManager,
)
from sglang.srt.managers import schedule_batch
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

SEEDED = {"algorithm": "DSPARK", "draft_kv_source": "random", "num_draft_entries": 0}
INJECTED = {"algorithm": "DSPARK", "num_draft_entries": 6}


def _layout(algorithm, source, entries=0, states=()):
    args = SimpleNamespace(num_draft_entries=entries, state_types=states)
    spec = SimpleNamespace(
        speculative_algorithm=algorithm,
        speculative_dspark_pd_draft_kv_source=source,
    )
    with patch.object(utils, "get_spec", return_value=spec):
        return utils.get_spec_kv_layout(args)


def test_target_only_pd_never_registers_draft_buffers():
    assert _layout(None, "random") == _layout("DSPARK", "random") == SEEDED
    assert _layout(None, None) == {}
    assert _layout("DSPARK", None, entries=6) == INJECTED
    assert _layout("DSPARK", None) is None
    with pytest.raises(ValueError, match="keep all draft KV local"):
        _layout("DSPARK", "random", entries=6)
    with pytest.raises(ValueError, match="keep all draft KV local"):
        _layout("DSPARK", "random", states=[StateType.DRAFT_RING])


def _register(server, rank, layout):
    payload = {
        "attn_tp_size": 1,
        "attn_tp_rank": 0,
        "attn_cp_size": 2,
        "attn_cp_rank": rank,
        "attn_dp_size": 1,
        "attn_dp_rank": 0,
        "pp_size": 1,
        "pp_rank": 0,
        "system_dp_size": 1,
        "system_dp_rank": 0,
        "rank_ip": "127.0.0.1",
        "rank_port": 17000 + rank,
        "page_size": 256,
        "kv_cache_dtype": "bf16",
        "spec_kv_layout": layout,
    }
    request = SimpleNamespace(json=AsyncMock(return_value=payload))
    return asyncio.run(server._handle_route_put(request)).status


@pytest.mark.parametrize("other", [None, INJECTED])
@pytest.mark.parametrize("first_seeded", [True, False])
def test_mixed_prefill_ranks_do_not_become_ready(other, first_seeded):
    with patch.object(CommonKVBootstrapServer, "run"):
        server = CommonKVBootstrapServer("127.0.0.1", 0)
    first, second = (SEEDED, other) if first_seeded else (other, SEEDED)
    assert _register(server, 0, first) == 200
    assert _register(server, 1, second) == 400
    assert not server._is_ready()
    assert _register(server, 1, first) == 200
    assert server._is_ready()


def test_decode_requires_explicit_agreement_before_caching_rank_mapping():
    with patch.object(CommonKVBootstrapServer, "run"):
        server = CommonKVBootstrapServer("127.0.0.1", 0)
    for rank in range(2):
        assert _register(server, rank, SEEDED) == 200
    query = dict.fromkeys(
        ("prefill_dp_rank", "prefill_cp_rank", "target_tp_rank", "target_pp_rank"), "-1"
    )
    response = asyncio.run(server._handle_route_get(SimpleNamespace(query=query)))
    payload = json.loads(response.text)
    assert payload["spec_kv_layout"] == SEEDED

    manager = CommonKVManager.__new__(CommonKVManager)
    manager.prefill_info_table = {}
    manager.kv_args = SimpleNamespace(page_size=256, engine_rank=0)
    manager.kv_cache_dtype_str = "bf16"
    manager.attn_tp_size = manager.attn_cp_size = manager.pp_size = manager.dcp_size = 1
    manager.pp_rank = 0
    manager.enable_all_cp_ranks_for_transfer = True
    addr = "prefill:8998"
    with patch("sglang.srt.disaggregation.common.conn.requests.get") as get:
        get.return_value.status_code = 200
        for local, remote in ((SEEDED, None), (None, SEEDED), (SEEDED, INJECTED)):
            manager.spec_kv_layout = local
            payload["spec_kv_layout"] = remote
            if remote is None:
                payload.pop("spec_kv_layout")
            get.return_value.json.return_value = payload
            with pytest.raises(RuntimeError, match="Speculative KV layout mismatch"):
                manager.try_ensure_parallel_info(addr)
            assert not manager.prefill_info_table

        manager.spec_kv_layout = payload["spec_kv_layout"] = SEEDED
        assert manager.try_ensure_parallel_info(addr)
        assert manager.prefill_info_table[addr].target_cp_ranks == [0, 1]


@pytest.mark.parametrize(
    "source,prefix,branch,checkpoint",
    [
        ("random", 128, None, None),
        ("random", 0, 128, None),
        ("random", 0, 256, 256),
        (None, 128, None, 640),
    ],
)
def test_kda_donation_follows_packed_pages(source, prefix, branch, checkpoint):
    req = SimpleNamespace(
        prefix_len=prefix,
        extend_len=512,
        extend_end=prefix + 512,
        mamba_branching_seqlen=branch,
        kv=SimpleNamespace(mamba_next_track_idx=0),
    )
    batch = Mock()
    batch.tree_cache.page_size = 256
    batch.model_config.hf_text_config.mamba_chunk_size = 64
    storage = Mock()
    with patch.multiple(
        schedule_batch,
        get_spec=lambda: SimpleNamespace(speculative_dspark_pd_draft_kv_source=source),
        get_parallel=lambda: SimpleNamespace(dcp_enabled=False),
        get_exec=Mock(),
        kv_storage_of=lambda *_: storage,
        mamba_cache_chunk_size=lambda: 64,
        mamba_checkpoint_grid=lambda page: page,
    ):
        entry = (
            schedule_batch.ScheduleBatch._mamba_radix_cache_v2_req_prepare_for_extend(
                batch, req
            )
        )
    assert entry.track_mask == (checkpoint is not None)
    if checkpoint is None:
        assert entry.track_seqlen == -1
        storage.advance.assert_not_called()
    else:
        assert storage.advance.call_args.kwargs["tracking"].boundary == checkpoint


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
