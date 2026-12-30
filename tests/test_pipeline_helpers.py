"""Unit tests for pipeline helpers (no GPU required)."""

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON_DIR = ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from mymodel.pipeline_helpers import (
    build_masked_shard,
    evaluate_dpo_batch,
    prepare_multimodal_manifest,
    release_gate,
)


class PipelineHelpersTests(unittest.TestCase):
    def test_build_masked_shard_writes_paired_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            tok_p, mask_p, active = build_masked_shard(
                examples=[([1, 2], [3, 4, 5])],
                max_seq_len=6,
                out_dir=tmp,
                name="sft",
            )
            self.assertTrue(tok_p.is_file())
            self.assertTrue(mask_p.is_file())
            self.assertEqual(active, 3)
            self.assertEqual(tok_p.stat().st_size, 6 * 4)
            self.assertEqual(mask_p.stat().st_size, 6 * 4)

    def test_evaluate_dpo_batch_metrics(self):
        res = evaluate_dpo_batch([
            {"logp_chosen": -0.5, "logp_rejected": -2.0, "ref_logp_chosen": -1.0, "ref_logp_rejected": -1.0},
            {"logp_chosen": -2.0, "logp_rejected": -0.5, "ref_logp_chosen": -1.0, "ref_logp_rejected": -1.0},
        ], beta=0.1)
        self.assertEqual(res["count"], 2)
        self.assertAlmostEqual(res["accuracy"], 0.5, places=6)

    def test_prepare_multimodal_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "a.txt").write_text("hi", encoding="utf-8")
            (root / "b.png").write_text("", encoding="utf-8")
            (root / "c.obj").write_text("", encoding="utf-8")
            manifest, counts = prepare_multimodal_manifest(root, root / "manifest.jsonl")
            self.assertTrue(manifest.is_file())
            self.assertEqual(counts, {"3d": 1, "image": 1, "text": 1})

    def test_release_gate(self):
        self.assertTrue(release_gate(2.1, 1.8, min_improvement=0.2)["passed"])
        self.assertFalse(release_gate(2.1, 2.0, min_improvement=0.2)["passed"])


if __name__ == "__main__":
    unittest.main()
