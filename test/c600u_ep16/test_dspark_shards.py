"""Exercise mixed-file and opt-out behavior for the V4 DSpark loader."""

import runpy
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from safetensors.torch import save_file
import torch

API = runpy.run_path(
    str(
        Path(__file__).resolve().parents[2]
        / "python/sglang/srt/model_loader/dspark_shards.py"
    )
)


class TestDSparkShards(unittest.TestCase):
    def test_mixed_and_reordered(self):
        with tempfile.TemporaryDirectory() as d:
            files = []
            for index, names in enumerate(
                [
                    ["mtp.1.a", "layers.3.weight"],
                    ["mtp_extra.weight"],
                    ["mtp.0.b"],
                    ["head.weight"],
                    ["mtp.1.a.scale"],
                ]
            ):
                path = str(Path(d) / f"weights-{index}.safetensors")
                save_file({k: torch.ones(1) for k in names}, path)
                files.append(path)
            selected = API["select_mtp_shards"]
            self.assertEqual(selected(files[::-1]), [files[4], files[2], files[0]])
            self.assertEqual(selected(files[1::2]), files[1::2])
            self.assertEqual(selected(files[::2]), files[::2])

    def test_unrelated_paths_are_not_scanned(self):
        files = ["no-such-shard-1", "no-such-shard-2"]
        cfg = SimpleNamespace(is_draft_model=False)
        src = SimpleNamespace(prefix="", model_config=cfg)
        pick = API["filter_draft_shards"]
        self.assertIs(pick(src, files), files)
        cfg.is_draft_model = True
        cfg.hf_config = SimpleNamespace(architectures=["OtherDraft"])
        self.assertIs(pick(src, files), files)
        cfg.hf_config.architectures = ["DeepseekV4ForCausalLMDSpark"]
        src.prefix = "sub."
        self.assertIs(pick(src, files), files)
        src.prefix = ""
        self.assertEqual(pick(src, files[:1]), files[:1])


if __name__ == "__main__":
    unittest.main()
