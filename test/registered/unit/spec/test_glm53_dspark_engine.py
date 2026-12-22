"""CPU coverage of the private GLM DSpark draft read and commit paths."""

import unittest
from types import SimpleNamespace as NS
from unittest.mock import Mock

import torch
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpace, IdSpaceKind
from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
from sglang.srt.speculative.dspark_components.dspark_draft import DraftBlockProposer
from sglang.srt.speculative.dspark_components.dspark_kv_inject import (
    TargetHiddenKvInjector,
)
from sglang.srt.speculative.dspark_components.dspark_pd import DraftKVRing
from sglang.srt.speculative.dspark_components.dspark_planner import VerifyWindow
from sglang.srt.speculative.dspark_components.dspark_verify import (
    DsparkVerifyEpilogue,
    StaticVerifyIO,
    TargetVerifyExecutor,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _reader(table, name):
    return RunnerIds(
        req_to_token=table,
        token_to_kv_pool_allocator=None,
        token_to_kv_pool=NS(id_spaces=lambda: {IdSpaceKind.FULL: IdSpace(key=name)}),
        page_size=2,
        device="cpu",
    )


class TestGLM53DSparkEngine(CustomTestCase):
    def setUp(self):
        self.ring = DraftKVRing(window=5, stride=8, rows=3, device="cpu", page_size=2)
        self.runner = NS(
            runner_ids=_reader(self.ring.table, "draft"), token_to_kv_pool=NS()
        )
        self.batch = NS(
            req_pool_indices=torch.tensor([2, 1]),
            seq_lens=torch.tensor([15, 3], dtype=torch.int32),
            seq_lens_cpu=None,
            seq_lens_sum=None,
        )
        target = _reader(torch.zeros((3, 32), dtype=torch.int32), "target")
        loc = torch.arange(100, 106)
        self.window = VerifyWindow(
            positions_2d=self.batch.seq_lens[:, None] + torch.arange(3),
            verify_cache_loc=loc,
            verify_cache_loc_2d=loc.view(2, 3),
            iteration_ids=target.plan(
                req_pool_indices=self.batch.req_pool_indices,
                seq_lens=self.batch.seq_lens,
                seq_lens_cpu=None,
                write_virtual=loc,
                read_extent=3,
            ),
        )
        # Slot two wraps between positions 15 and 16. Slot one stays contiguous.
        self.expected = torch.tensor([[17, 10, 11], [5, 6, 7]])

    def test_draft_without_host_lengths(self):
        self.runner.attn_backend = NS(needs_cpu_seq_lens=False)
        self.runner.decode_cuda_graph_runner = None
        self.runner.forward = Mock(
            return_value=NS(
                logits_output=NS(hidden_states=torch.zeros(4, 4)), can_run_graph=False
            )
        )
        proposer = NS(
            pd_ring=self.ring,
            draft_model_runner=self.runner,
            draft_model=NS(),
            gamma=2,
            query_token_num=2,
            sample_from_anchor=True,
            draft_block_ids_view=lambda **kw: torch.zeros(2, 2, dtype=torch.long),
            _draft_block_spec_info=None,
            _fill_dp_moe_sync_metadata=lambda *args: False,
            deferred_draft_kv=None,
        )
        DraftBlockProposer._run_forward(
            proposer,
            batch=self.batch,
            draft_input=NS(bonus_tokens=torch.ones(2)),
            verify_window=self.window,
            bs=2,
            device="cpu",
            embed_module=lambda ids: torch.zeros(*ids.shape, 4),
        )
        draft = self.runner.forward.call_args.args[0]
        self.assertIsNone(draft.seq_lens_cpu)
        self.assertIsNone(draft.seq_lens_sum)
        self.assertEqual(draft.seq_lens.tolist(), [4, 3])
        self.assertEqual(self.batch.seq_lens.tolist(), [15, 3])
        self.assertEqual(draft.positions.tolist(), [15, 16, 3, 4])
        self.assertEqual(self.ring.table[2, :6].tolist(), [13, 14, 15, 16, 17, 10])
        self.assertIsNot(draft.iteration_ids, self.window.iteration_ids)
        torch.testing.assert_close(draft.out_cache_loc, self.expected[:, :2].flatten())

    def test_verify_and_graph_epilogue_commit_to_same_ring(self):
        write = Mock()
        injector = TargetHiddenKvInjector(
            draft_model=NS(write_target_hidden_kv=write),
            draft_model_runner=self.runner,
            model_runner=NS(device="cpu"),
            device="cpu",
            verify_num_draft_tokens=3,
            block_pos_offsets=torch.arange(3),
        )
        injector.pd_ring = self.ring
        # PD uses the admission seeder. A local extend must never use the
        # target's much larger physical ids to index the draft pool.
        with self.assertRaisesRegex(RuntimeError, "seeded on decode admission"):
            injector.place_prefill(self.batch)
        hidden = torch.randn(6, 4)
        lens = torch.tensor([2, 1], dtype=torch.int32)
        TargetVerifyExecutor.commit_hidden(
            NS(kv_injector=injector, verify_num_draft_tokens=3),
            batch=self.batch,
            layout=None,
            hidden_strided=None,
            verify_window=self.window,
            logits_output=NS(hidden_states=hidden),
            commit_lens=lens,
            bs=2,
            run_compact=False,
        )
        io = StaticVerifyIO(
            candidates=torch.zeros(2, 3),
            logits=torch.empty(6, 4),
            hidden=hidden,
            seq_lens=self.batch.seq_lens,
            req_pool_indices=self.batch.req_pool_indices,
            out_cache_loc=self.window.verify_cache_loc,
            positions=self.window.positions_2d.flatten(),
        )
        DsparkVerifyEpilogue.run_static(
            NS(
                verify_lens_buf=torch.full_like(lens, 3),
                folds_commit=True,
                commit_lens_buf=lens,
                _commit_engram_history=lambda *args: False,
                _post_fold=False,
                commit_ctx=NS(kv_injector=injector),
                stride=3,
                deferred_draft_kv=None,
            ),
            io,
            accept=lambda *args, **kw: lens,
            gate=torch.ones_like(lens),
        )
        self.assertEqual(write.call_count, 2)
        for call in write.call_args_list:
            torch.testing.assert_close(
                call.kwargs["cache_loc"], self.expected.flatten()
            )
            torch.testing.assert_close(call.kwargs["cache_loc_2d"], self.expected)
            torch.testing.assert_close(call.kwargs["positions"], io.positions)
            torch.testing.assert_close(call.kwargs["commit_lens"], lens)


if __name__ == "__main__":
    unittest.main()
