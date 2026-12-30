"""Unit tests for SFT loss masking and DPO loss math (no GPU required)."""

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON_DIR = ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from mymodel.dpo import dpo_loss_scalar
from mymodel.sft_mask import build_sft_loss_mask


class SftAndDpoTests(unittest.TestCase):
    def test_sft_loss_mask_masks_prompt_and_padding(self):
        ids, mask = build_sft_loss_mask([10, 11], [20, 21, 22], max_seq_len=7, pad_token_id=0)
        self.assertEqual(ids, [10, 11, 20, 21, 22, 0, 0])
        self.assertEqual(mask, [0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0])

    def test_sft_loss_mask_truncates_cleanly(self):
        ids, mask = build_sft_loss_mask([1, 2, 3], [4, 5, 6], max_seq_len=4)
        self.assertEqual(ids, [1, 2, 3, 4])
        self.assertEqual(mask, [0.0, 0.0, 0.0, 1.0])

    def test_sft_loss_mask_rejects_non_positive_len(self):
        with self.assertRaises(ValueError):
            build_sft_loss_mask([1], [2], max_seq_len=0)

    def test_dpo_loss_zero_margin_is_log_2(self):
        loss = dpo_loss_scalar(-1.0, -1.0, -1.0, -1.0, beta=0.1)
        self.assertAlmostEqual(loss, math.log(2.0), places=7)

    def test_dpo_loss_decreases_when_chosen_preferred(self):
        good = dpo_loss_scalar(-0.5, -2.0, -1.0, -1.0, beta=0.5)
        bad = dpo_loss_scalar(-2.0, -0.5, -1.0, -1.0, beta=0.5)
        self.assertLess(good, bad)

    def test_dpo_loss_rejects_non_positive_beta(self):
        with self.assertRaises(ValueError):
            dpo_loss_scalar(-1.0, -1.0, -1.0, -1.0, beta=0.0)


if __name__ == "__main__":
    unittest.main()
