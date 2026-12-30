"""GRPO orchestration tests with a fake model (no Rust build needed)."""
import importlib
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

PACKAGE = Path(__file__).resolve().parents[1] / "python" / "mymodel"
EVENTS = []


class FakeModel:
    def __init__(self):
        self.weights = ""

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        return cls()

    def inject_lora(self, *args, **kwargs):
        pass

    def load_lora_safetensors(self, path):
        self.weights = Path(path).read_text()

    def save_lora_safetensors(self, path):
        Path(path).write_text(self.weights)

    def init_adamw(self, **kwargs):
        pass

    def save_optimizer_state(self, path):
        Path(path).write_text("opt")

    def load_optimizer_state(self, path):
        pass

    def scaler_state_json(self):
        return "{}"

    def load_scaler_state_json(self, state):
        pass

    def generate_ids_sampled(self, prompt_ids, **kwargs):
        EVENTS.append(prompt_ids[0])
        return prompt_ids + [1]

    def grpo_step(self, *args):
        self.weights += "+u"
        return 0.0


class FakeTokenizer:
    eos_token_id = None

    @classmethod
    def from_pretrained(cls, *args):
        return cls()

    def encode(self, text, **kwargs):
        return [int(text)]

    def decode(self, ids, **kwargs):
        return "x"


def load_trainer():
    saved = {}
    keys = [
        "mymodel",
        "mymodel.optim",
        "transformers",
        "mymodel.cluster",
        "mymodel.models",
        "mymodel.rl",
        "mymodel.trainer",
    ]
    for k in keys:
        saved[k] = sys.modules.get(k)

    def stub(name, **attrs):
        module = types.ModuleType(name)
        module.__dict__.update(attrs)
        sys.modules[name] = module

    package = types.ModuleType("mymodel")
    package.__path__ = [str(PACKAGE)]
    sys.modules["mymodel"] = package
    stub("mymodel.optim", CosineScheduler=object)
    stub("transformers", AutoTokenizer=FakeTokenizer)
    stub("mymodel.cluster", detect_gpus=lambda: [])
    stub("mymodel.models", AutoModel=FakeModel)
    stub(
        "mymodel.rl",
        score_response=lambda text, expected: {"total_reward": 1.0},
        compute_advantages=lambda rewards: [0.0] * len(rewards),
    )
    sys.modules.pop("mymodel.trainer", None)
    mod = importlib.import_module("mymodel.trainer")
    return mod, saved


def restore_modules(saved):
    for k, v in saved.items():
        if v is None:
            sys.modules.pop(k, None)
        else:
            sys.modules[k] = v


class GrpoTests(unittest.TestCase):
    def setUp(self):
        EVENTS.clear()
        self.trainer, saved = load_trainer()
        self.addCleanup(restore_modules, saved)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        (self.out / "best").mkdir()
        (self.out / "best" / "adapter.safetensors").write_text("v1")
        self.data = self.out / "grpo.jsonl"
        self.data.write_text(
            "".join(json.dumps({"prompt": str(i), "expected": "x"}) + "\n" for i in range(5))
        )

    def run_grpo(self, **kwargs):
        args = dict(data_path=str(self.data), grpo_steps=1, max_prompts=2, group_size=2)
        args.update(kwargs)
        return self.trainer.run_grpo("model", str(self.out), **args)

    def best(self):
        return (self.out / "grpo" / "best" / "adapter.safetensors").read_text()

    def test_best_holds_the_weights_that_were_scored(self):
        self.run_grpo()
        self.assertEqual(self.best(), "v1")

    def test_all_examples_are_used(self):
        self.run_grpo(grpo_steps=3)
        self.assertEqual(set(EVENTS), {0, 1, 2, 3, 4})

    def test_new_supervised_adapter_replaces_old_grpo_results(self):
        self.run_grpo()
        (self.out / "best" / "adapter.safetensors").write_text("v2")
        self.run_grpo()
        self.assertEqual(self.best(), "v2")
        self.assertEqual(len(list(self.out.glob("grpo.stale-*"))), 1)

    def test_stale_results_are_moved_even_without_grpo_data(self):
        self.run_grpo()
        (self.out / "best" / "adapter.safetensors").write_text("v2")
        self.run_grpo(data_path=str(self.out / "missing.jsonl"))
        self.assertFalse((self.out / "grpo").exists())

    def test_unchanged_adapter_resumes(self):
        self.run_grpo()
        self.run_grpo(grpo_steps=2)
        self.assertFalse(list(self.out.glob("grpo.stale-*")))
        self.assertTrue((self.out / "grpo" / "checkpoints" / "checkpoint-2").is_dir())


if __name__ == "__main__":
    unittest.main()
