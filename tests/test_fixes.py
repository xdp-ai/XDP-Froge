"""Unit tests for documented fixes (no GPU / no Rust backend required)."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PYTHON_DIR = ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from mymodel import cli, models, trainer


class DocumentedFixesTests(unittest.TestCase):
    def test_lora_dropout_with_gradient_checkpointing_raises(self):
        with self.assertRaises(ValueError):
            trainer.train(
                model_dir="dummy_model",
                data_path="dummy.bin",
                gradient_checkpointing=True,
                lora_dropout=0.1,
            )

    def test_strict_true_rejects_unimplemented_flags(self):
        with self.assertRaises(NotImplementedError):
            trainer.train(
                model_dir="dummy_model",
                data_path="dummy.bin",
                flash_attention=True,
                strict=True,
            )

    def test_supported_model_types_matches_registry(self):
        from mymodel import _backend
        expected = (
            ["llama", "mistral", "qwen2"]
            if _backend is None
            else ["llama", "mistral", "qwen2", "qwen3", "smollm2", "yi"]
        )
        self.assertEqual(models.supported_model_types(), expected)

    def test_internlm2_and_unknown_model_types_rejected(self):
        supported = set(models.supported_model_types())
        self.assertNotIn("internlm2", supported)
        self.assertNotIn("unknown_arch_xyz", supported)

    def test_cli_exposes_new_train_flags(self):
        parser = cli.build_parser()
        args = parser.parse_args([
            "train",
            "--model", "m",
            "--data", "d.bin",
            "--grad-accum", "4",
            "--val-split", "0.1",
            "--merge",
            "--grow-layers", "2",
            "--grpo",
            "--seed", "123",
            "--no-strict",
        ])
        self.assertEqual(args.grad_accum, 4)
        self.assertEqual(args.val_split, 0.1)
        self.assertTrue(args.merge)
        self.assertEqual(args.grow_layers, 2)
        self.assertTrue(args.grpo)
        self.assertEqual(args.seed, 123)
        self.assertFalse(args.strict)


if __name__ == "__main__":
    unittest.main()
