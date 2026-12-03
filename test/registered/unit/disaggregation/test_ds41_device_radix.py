from array import array
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.srt.disaggregation.utils import FAKE_BOOTSTRAP_HOST, DisaggregationMode
from sglang.srt.environ import envs
from sglang.srt.managers.prefix_cache_router import PrefixCacheRouter
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
from sglang.srt.mem_cache.pd_decode_radix import validate_dsv41_decode_radix
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize(
    "role", [DisaggregationMode.PREFILL, DisaggregationMode.DECODE]
)
@pytest.mark.parametrize("host", [FAKE_BOOTSTRAP_HOST, "127.0.0.1"])
def test_only_fake_prefill_can_opt_in_to_radix(host, role, enabled):
    with envs.SGLANG_PD_FAKE_ENABLE_RADIX_CACHE.override(enabled):
        request = Req(
            "req",
            "abc",
            array("q", [1, 2, 3]),
            SamplingParams(),
            bootstrap_host=host,
            disagg_mode=role,
        )
    should_skip = host == FAKE_BOOTSTRAP_HOST and not (
        role == DisaggregationMode.PREFILL and enabled
    )
    assert request.skip_radix_cache_insert == should_skip


def test_prefix_owner_and_load_limit():
    router = PrefixCacheRouter(page_size=4)
    ids = list(range(8))
    namespace = ("model", "tenant", None)
    router.record(ids, namespace, 1)
    assert router.choose(ids, namespace, {0: 0, 1: 0}) == 1
    assert router.choose(ids, namespace, {0: 0, 1: 8}, per_rank_limit=2) == 0
    assert router.choose(ids, namespace, {0: 0}) == 0
    router.clear()
    assert not router._owners


@pytest.mark.parametrize("bad", [None, "host", "page", "compression", "replay"])
def test_ds41_device_tree_admission(bad):
    pool = object.__new__(DeepSeekV4TokenToKVPool)
    pool.kv_layout = KVLayout.V4
    pool.page_size = 128 if bad == "page" else 256
    pool.compression_ratios = [0, 4, 128] if bad == "compression" else [0, 1, 2]
    pool.request_window = None
    pool.swa_req_ring_size = None
    model = SimpleNamespace(hf_config=SimpleNamespace(model_type="deepseek_v41"))
    allocator = SimpleNamespace(page_size=256, alloc_extend_swa_tail=lambda: None)
    memory = SimpleNamespace(
        enable_hierarchical_cache=bad == "host",
        disable_radix_cache=False,
        enable_unified_memory=False,
        enable_unified_cache_external_linker=False,
        enable_hisparse=False,
    )
    parallel = SimpleNamespace(pp_size=1, attn_cp_size=1, dcp_enabled=False)
    features = SimpleNamespace(
        enable_encoder_swa_bounded_replay=False,
        enable_decoder_swa_bounded_replay=bad == "replay",
    )
    with (
        patch("sglang.srt.runtime_context.get_memory", return_value=memory),
        patch("sglang.srt.runtime_context.get_parallel", return_value=parallel),
        patch(
            "sglang.srt.runtime_context.get_exec",
            return_value=SimpleNamespace(features=features),
        ),
    ):
        if bad is None:
            validate_dsv41_decode_radix(model, pool, allocator)
        else:
            with pytest.raises(ValueError):
                validate_dsv41_decode_radix(model, pool, allocator)
