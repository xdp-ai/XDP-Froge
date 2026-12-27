"""Rust-backed implementation of `ModelBackend` using `python/mymodel` (PyO3 + Candle)."""

import array
import shutil
import sys
from pathlib import Path
from backends.base import ModelBackend

_PYTHON_DIR = str(Path(__file__).resolve().parents[2] / "python")
if _PYTHON_DIR not in sys.path:
    sys.path.insert(0, _PYTHON_DIR)


class RustBackend(ModelBackend):
    def _import_mymodel(self):
        import mymodel  # type: ignore[import-not-found]
        return mymodel

    def _device(self):
        return self.profile.get("device", "cpu")

    def _dtype(self):
        return self.profile.get("dtype", "fp16")

    def prepare(self, model_dir):
        mm = self._import_mymodel()
        model = mm.AutoModel.from_pretrained(
            str(model_dir),
            dtype=self._dtype(),
            device=self._device(),
        )
        return model

    def _load_batches(self, mm, data_path):
        p = Path(data_path)
        if p.suffix != ".bin":
            raise ValueError(f"RustBackend currently expects a u32_le .bin shard, got {data_path}")
        ids = array.array("I")
        ids.frombytes(p.read_bytes())
        seq = int(self.profile.get("max_seq_len", 512))
        dev = self._device()
        batches = []
        for i in range(len(ids) // (seq + 1)):
            chunk = list(ids[i * (seq + 1):(i + 1) * (seq + 1)])
            x = mm.tensor(chunk[:-1], (1, seq), dtype="u32", device=dev)
            y = mm.tensor(chunk[1:], (seq,), dtype="u32", device=dev)
            batches.append((x, y))
        if not batches:
            raise ValueError(f"no training batches in {data_path}")
        return batches

    def train(self, model_dir, data_path, out_dir, steps=None, val_path=None):
        mm = self._import_mymodel()
        model = self.prepare(model_dir)
        targets = self.profile.get("lora_targets", ["q_proj", "k_proj", "v_proj", "o_proj"])
        r = int(self.profile.get("lora_r", 8))
        alpha = float(self.profile.get("lora_alpha", 16.0))
        model.inject_lora(targets, r=r, alpha=alpha)
        batches = self._load_batches(mm, data_path)
        if not steps or steps <= 0:
            steps = len(batches)
        save_every = int(self.profile.get("save_every", 50))
        peak_lr = float(self.profile.get("lr", 1e-4))
        warm = max(1, int(round(steps * float(self.profile.get("warmup_ratio", 0.03)))))
        mm.trainer.train_loop(
            model,
            batches,
            steps=steps,
            out_dir=out_dir,
            peak_lr=peak_lr,
            warmup_steps=warm,
            save_every=save_every,
        )
        return str(out_dir)

    def merge(self, base_dir, adapter_dir, out_dir):
        model = self.prepare(base_dir)
        model.merge_lora()
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        model.save_safetensors(str(out / "model.safetensors"))
        return str(out)

    def export(self, merged_dir, out_dir):
        out = Path(out_dir)
        if Path(merged_dir).resolve() != out.resolve():
            shutil.copytree(merged_dir, out, dirs_exist_ok=True)
        return str(out)
