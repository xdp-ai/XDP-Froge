"""tests/traintest.py — End-to-end real training test for dphn/Dolphin3.0-Llama3.2-1B
on aimar00/OpenFrontier-10K data from Hugging Face.

Supports two modes:
1. GPU available (Lightning Studio / Kaggle / Colab): real training via mymodel.train()
2. CPU only (local): logic tests only (real training requires GPU)

Usage on Lightning Studio:
    export HF_TOKEN=your_token
    python -m unittest tests.traintest -v

Notes:
- Model dphn/Dolphin3.0-Llama3.2-1B: config + tokenizer previously downloaded.
  Full weights (model.safetensors ~2.5 GB) are loaded automatically when running on GPU
  provided HF_TOKEN is set.
- Dataset aimar00/OpenFrontier-10K: loaded from HF, duplicate rows removed,
  train/val split before tokenization (no leakage).
- Outputs saved to runs/auto (or the path set via out).
"""

import hashlib
import json
import os
import sys
import tempfile
import unittest
from array import array as array_type
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import mymodel as mm
from mymodel.cluster import detect_gpus


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


class DolphinTrainTests(unittest.TestCase):
    """Tests for dphn/Dolphin3.0-Llama3.2-1B with aimar00/OpenFrontier-10K"""

    MODEL = "dphn/Dolphin3.0-Llama3.2-1B"
    DATASET = "aimar00/OpenFrontier-10K"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_gpu_required_for_real_training(self):
        """Real training requires GPU. Without GPU, skip training and test logic only."""
        gpus = detect_gpus()
        hf_token = os.environ.get("HF_TOKEN")

        if not gpus:
            self.skipTest(
                "No GPU available locally. Real training requires GPU (Lightning Studio/Kaggle/Colab). "
                "This session tests logic only."
            )
        if not hf_token:
            self.skipTest("HF_TOKEN not set. Cannot load model from Hugging Face.")

    def test_train_signature(self):
        """train() signature matches the expected one."""
        import inspect
        sig = inspect.signature(mm.train)
        expected = {
            "model", "data", "out", "steps", "epochs", "seed",
            "lora_r", "lora_alpha", "max_seq_len",
            "gradient_checkpointing", "merge", "grow_layers",
            "val_split", "grpo",
        }
        self.assertEqual(set(sig.parameters.keys()), expected)

    def test_dedup_and_split_no_leakage(self):
        """Deduplication + train/val split without leakage between sets."""
        data = self.root / "data.jsonl"
        rows = [
            {"instruction": "Hello", "output": "Hi there"},
            {"instruction": "Hello", "output": "Hi there"},  # exact duplicate
            {"instruction": "How are you?", "output": "Fine, thanks"},
        ]
        _write_jsonl(data, rows)

        seen: set[str] = set()
        unique: list[str] = []
        for row in rows:
            text = f"### Instruction:\n{row['instruction']}\n\n### Response:\n{row['output']}"
            h = hashlib.blake2b(text.encode("utf-8"), digest_size=8).hexdigest()
            if h in seen:
                continue
            seen.add(h)
            unique.append(text)

        self.assertEqual(len(unique), 2, "Exact duplicate record must be removed")

        import random
        rng = random.Random(42)
        rng.shuffle(unique)
        n_val = max(1, int(len(unique) * 0.05))
        train_texts = unique[n_val:]
        val_texts = unique[:n_val]
        self.assertEqual(len(train_texts) + len(val_texts), 2)
        self.assertTrue(
            set(train_texts).isdisjoint(set(val_texts)),
            "No leakage between train and val",
        )

    def test_hardware_auto_plan(self):
        """Auto-select seq_len / lora_r / grad_accum based on VRAM."""
        from mymodel.cluster import (
            auto_seq_len_for_vram,
            auto_lora_r_for_vram,
            auto_grad_accum_for_vram,
        )

        self.assertEqual(auto_seq_len_for_vram(24000), 1024)
        self.assertEqual(auto_lora_r_for_vram(24000), 16)
        self.assertEqual(auto_grad_accum_for_vram(24000, 1024), 1)

        self.assertEqual(auto_seq_len_for_vram(4000), 128)
        self.assertEqual(auto_lora_r_for_vram(4000), 4)
        self.assertEqual(auto_grad_accum_for_vram(4000, 128), 32)

    def test_end_to_end_real_training(self):
        """Real GPU training: dolphin 1b + aimar00/OpenFrontier-10K."""
        gpus = detect_gpus()
        hf_token = os.environ.get("HF_TOKEN")

        if not gpus:
            self.skipTest("No GPU — real training skipped on this device")
        if not hf_token:
            self.skipTest("HF_TOKEN not set")

        import tempfile
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)

        # Load data from HF
        from datasets import load_dataset
        ds = load_dataset(self.DATASET, split="train[:200]", token=hf_token)

        data = root / "data.jsonl"
        rows = []
        for row in ds:
            messages = row.get("messages")
            if messages and isinstance(messages, list):
                user_parts = []
                assistant_parts = []
                for msg in messages:
                    role = msg.get("role", "")
                    content = (msg.get("content") or "").strip()
                    if not content:
                        continue
                    if role == "user":
                        user_parts.append(content)
                    elif role in ("assistant", "model"):
                        assistant_parts.append(content)
                if user_parts or assistant_parts:
                    instr = "\n".join(user_parts)
                    outp = "\n".join(assistant_parts)
                    rows.append({"instruction": instr, "output": outp})
                    continue
            instr = (row.get("instruction") or "").strip()
            outp = (row.get("output") or row.get("response") or "").strip()
            if not instr and not outp:
                prompt = (row.get("prompt") or "").strip()
                solution = (row.get("solution") or "").strip()
                instr, outp = prompt, solution
            if instr and outp:
                rows.append({"instruction": instr, "output": outp})
        _write_jsonl(data, rows)

        self.assertGreater(len(rows), 0, "Must load data from OpenFrontier-10K")

        out = root / "out"
        telemetry = mm.train(
            model=self.MODEL,
            data=str(data),
            out=str(out),
            steps=10,
            epochs=1,
            seed=42,
            lora_r=2,
            merge=False,
            grpo=False,
        )

        tele_path = out / "telemetry.jsonl"
        self.assertTrue(tele_path.exists(), "telemetry.jsonl must be written")

        losses = []
        with tele_path.open(encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                losses.append(rec["loss"])

        self.assertGreaterEqual(len(losses), 1)
        self.assertTrue(all(l > 0 for l in losses), "Loss must be positive")


if __name__ == "__main__":
    unittest.main()
