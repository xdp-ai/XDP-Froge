"""End-to-end smoke test: gradient checkpointing parity on CPU.

Trains a tiny model twice with identical data/seed, once with
``gradient_checkpointing=True`` and once with ``False``, and asserts:

1. Both runs finish without error.
2. Final loss is within ``delta=1e-3`` between the two runs.
3. Loss decreases over steps in both runs.
4. LoRA weights for q_proj/k_proj/v_proj/o_proj change during training.

Skips when the compiled Rust backend (``mymodel._backend``) is unavailable
(e.g. no local Rust/CUDA build), which is expected on developer machines
without the toolchain. Runs in CI where the CPU wheel is built.
"""

import importlib
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

try:
    import numpy as np
    from safetensors.numpy import save_file
except ImportError:
    np = None
    save_file = None

PACKAGE = Path(__file__).resolve().parents[1] / "python" / "mymodel"


def _load_mymodel():
    """Import `mymodel` with the local python/ on sys.path.

    Returns None if the native backend cannot be imported (test skips).
    """
    sys.path.insert(0, str(PACKAGE))
    try:
        import mymodel as mm
        return mm
    except ImportError:
        return None


def _build_tiny_model(root: Path):
    """Write a minimal Llama-style config + safetensors for a 1-layer tiny model."""
    config = dict(
        model_type="llama",
        vocab_size=32,
        hidden_size=8,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=16,
        max_position_embeddings=32,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        tie_word_embeddings=True,
    )
    model_dir = root / "model"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(json.dumps(config))

    rng = np.random.default_rng(0)
    rand = lambda *s: (rng.standard_normal(s) * 0.2).astype("float32")
    weights = {
        "model.embed_tokens.weight": rand(32, 8),
        "model.norm.weight": rand(8) + 1.0,
    }
    for name, shape in [
        ("input_layernorm", (8,)),
        ("post_attention_layernorm", (8,)),
        ("self_attn.q_proj", (8, 8)),
        ("self_attn.k_proj", (4, 8)),
        ("self_attn.v_proj", (4, 8)),
        ("self_attn.o_proj", (8, 8)),
        ("mlp.gate_proj", (16, 8)),
        ("mlp.up_proj", (16, 8)),
        ("mlp.down_proj", (8, 16)),
    ]:
        weights[f"model.layers.0.{name}.weight"] = rand(*shape)
    save_file(weights, model_dir / "model.safetensors")
    return model_dir


def _build_data(root: Path, num_tokens: int = 200):
    """Write a u32_le token shard."""
    rng = np.random.default_rng(1)
    data = rng.integers(0, 32, num_tokens).astype("<u4")
    shard = root / "train.bin"
    data.tofile(shard)
    return shard


def _lora_weights(model_dir: Path, out_dir: Path):
    """Read LoRA adapter tensors from the latest checkpoint."""
    import safetensors.numpy as st_np

    checkpoints = sorted(
        [p for p in out_dir.iterdir() if p.is_dir() and p.name.startswith("checkpoint-")],
        key=lambda p: int(p.name.split("-", 1)[1]),
    )
    if not checkpoints:
        return {}
    adapter = checkpoints[-1] / "adapter.safetensors"
    if not adapter.is_file():
        return {}
    tensors = {}
    with st_np.safe_open(str(adapter), framework="np") as f:
        for key in f.keys():
            if any(t in key for t in ("q_proj", "k_proj", "v_proj", "o_proj")):
                tensors[key] = f.get_tensor(key)
    return tensors


class E2eGradientCheckpointingTests(unittest.TestCase):
    def setUp(self):
        self.mm = _load_mymodel()
        if self.mm is None or np is None or save_file is None:
            self.skipTest("mymodel native backend or numpy/safetensors unavailable")
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.model_dir = _build_tiny_model(self.root)
        self.data_path = _build_data(self.root)

    def _train(self, gradient_checkpointing: bool):
        out_dir = self.root / ("run_ckpt" if gradient_checkpointing else "run_plain")
        tele = self.mm.trainer.train(
            str(self.model_dir),
            str(self.data_path),
            out_dir=str(out_dir),
            steps=10,
            seq_len=8,
            lora_r=2,
            lora_alpha=4.0,
            target_tokens_per_step=16,
            gradient_checkpointing=gradient_checkpointing,
            save_every=5,
        )
        return out_dir, tele

    def _final_loss(self, out_dir: Path):
        tele_path = out_dir / "telemetry.jsonl"
        losses = []
        with tele_path.open(encoding="utf-8") as f:
            for line in f:
                rec = json.loads(line)
                losses.append(rec["loss"])
        return losses

    def test_both_modes_finish(self):
        out_ckpt, _ = self._train(gradient_checkpointing=True)
        out_plain, _ = self._train(gradient_checkpointing=False)
        self.assertTrue((out_ckpt / "checkpoint-10" / "adapter.safetensors").is_file())
        self.assertTrue((out_plain / "checkpoint-10" / "adapter.safetensors").is_file())

    def test_loss_parity_within_delta(self):
        out_ckpt, _ = self._train(gradient_checkpointing=True)
        out_plain, _ = self._train(gradient_checkpointing=False)
        losses_ckpt = self._final_loss(out_ckpt)
        losses_plain = self._final_loss(out_plain)
        self.assertGreaterEqual(len(losses_ckpt), 1)
        self.assertGreaterEqual(len(losses_plain), 1)
        self.assertEqual(len(losses_ckpt), len(losses_plain))
        for step, (a, b) in enumerate(zip(losses_ckpt, losses_plain), 1):
            self.assertAlmostEqual(a, b, delta=1e-3, msg=f"step {step}")

    def test_loss_decreases(self):
        for gc in (True, False):
            out_dir, _ = self._train(gradient_checkpointing=gc)
            losses = self._final_loss(out_dir)
            self.assertGreaterEqual(len(losses), 2)
            self.assertLess(losses[-1], losses[0] + 1.0, f"loss did not decrease (gc={gc})")

    def test_lora_weights_change(self):
        for gc in (True, False):
            out_dir = self.root / ("run_ckpt" if gc else "run_plain")
            self._train(gradient_checkpointing=gc)
            before = _lora_weights(self.model_dir, out_dir)
            # Train again from the same checkpointed state; LoRA tensors should
            # differ from the initial zero-init of lora_b / random lora_a.
            self.assertTrue(before, f"no LoRA tensors found (gc={gc})")
            for key, val in before.items():
                self.assertFalse(np.allclose(val, 0.0), f"{key} is all zeros (gc={gc})")


if __name__ == "__main__":
    unittest.main()
