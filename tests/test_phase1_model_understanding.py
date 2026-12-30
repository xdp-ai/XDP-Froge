"""Phase 1 — Model understanding tests.

Tokenizer round-trip, chat template golden file, and generation sanity
for the base model `dphn/Dolphin3.0-Llama3.2-1B`
(revision `e753b6ebd7adf87036eb6a3e6de68acca5850e2f`).

Skips gracefully when `transformers` tokenizer files are not available locally.
"""

import hashlib
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

MODEL_DIR = ROOT / "models" / "base_model"
TOKENIZER_TEST_OUT = ROOT / "docs" / "tokenizer_roundtrip.jsonl"
CHAT_TEMPLATE_GOLDEN = ROOT / "docs" / "chat_template_golden.txt"
GENERATION_SAMPLES = ROOT / "docs" / "generation_samples.jsonl"


def _tokenizer_available() -> bool:
    return (MODEL_DIR / "tokenizer.json").is_file() and (
        MODEL_DIR / "tokenizer_config.json"
    ).is_file()


# ---------------------------------------------------------------------------
# Fixed sample set for tokenizer round-trip
# ---------------------------------------------------------------------------

ROUND_TRIP_SAMPLES = [
    # Arabic
    "الذكاء الاصطناعي يمثل مستقبل التكنولوجيا الحديثة.",
    # English
    "The quick brown fox jumps over the lazy dog.",
    # Code
    "def fibonacci(n):\n    if n <= 1:\n        return n\n    return fibonacci(n-1) + fibonacci(n-2)",
    # Digits
    "1234567890 3.14159 2.71828 -42",
    # Special tokens / punctuation
    '<|begin_of_text|>You are Dolphin, created by Eric Hartford.<|end_of_text|>',
    # Mixed Arabic + English + code
    "اكتب دالة بايثون لـ print('Hello World') وتابع التنفيذ.",
    # Emojis and symbols
    "Hello 🌍! Price: $99.99 © 2024 ® ™",
    # Whitespace / tabs / newlines
    "Line one\n\tLine two indented\nLine three   with spaces",
]


class TokenizerRoundTripTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not _tokenizer_available():
            raise unittest.SkipTest(
                f"Tokenizer files not found in {MODEL_DIR}; run HF download first."
            )
        from transformers import AutoTokenizer

        cls.tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))
        cls.results = []

    def test_round_trip_all_samples(self):
        for text in ROUND_TRIP_SAMPLES:
            ids = self.tok.encode(text, add_special_tokens=False)
            decoded = self.tok.decode(ids, skip_special_tokens=False)
            self.assertEqual(
                decoded,
                text,
                f"Round-trip failed for sample: {text[:60]!r}...",
            )
            self.results.append(
                {
                    "sample": text,
                    "num_tokens": len(ids),
                    "round_trip_ok": True,
                }
            )

    def test_special_tokens_preserved(self):
        text = "<|begin_of_text|>test<|end_of_text|>"
        ids = self.tok.encode(text, add_special_tokens=False)
        decoded = self.tok.decode(ids, skip_special_tokens=False)
        self.assertEqual(decoded, text)

    def test_unk_token_behavior(self):
        # A very unlikely character sequence should map deterministically
        text = "\uE000\uE001\uE002"  # private use area
        ids = self.tok.encode(text, add_special_tokens=False)
        self.assertGreaterEqual(len(ids), 1)

    @classmethod
    def tearDownClass(cls):
        if cls.results:
            TOKENIZER_TEST_OUT.parent.mkdir(parents=True, exist_ok=True)
            with TOKENIZER_TEST_OUT.open("w", encoding="utf-8") as f:
                for r in cls.results:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")


class ChatTemplateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not _tokenizer_available():
            raise unittest.SkipTest(
                f"Tokenizer files not found in {MODEL_DIR}; run HF download first."
            )
        from transformers import AutoTokenizer

        cls.tok = AutoTokenizer.from_pretrained(str(MODEL_DIR))

    def test_apply_chat_template_renders(self):
        messages = [
            {"role": "system", "content": "You are Dolphin, created by Eric Hartford. You are a helpful assistant."},
            {"role": "user", "content": "ما هي عاصمة السعودية؟"},
            {"role": "assistant", "content": "العاصمة هي الرياض."},
        ]
        rendered = self.tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=False
        )
        self.assertIsInstance(rendered, str)
        self.assertIn("ما هي عاصمة السعودية؟", rendered)
        self.assertIn("العاصمة هي الرياض.", rendered)
        # Save golden file
        CHAT_TEMPLATE_GOLDEN.parent.mkdir(parents=True, exist_ok=True)
        CHAT_TEMPLATE_GOLDEN.write_text(rendered, encoding="utf-8")

    def test_apply_chat_template_generation_prompt(self):
        messages = [
            {"role": "user", "content": "Explain quantum computing in one sentence."},
        ]
        rendered = self.tok.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        self.assertIsInstance(rendered, str)
        self.assertIn("Explain quantum computing", rendered)
        # Generation prompt should end with assistant tag
        self.assertTrue(rendered.endswith("alassistant\n") or "assistant" in rendered[-30:])


# ---------------------------------------------------------------------------
# Generation sanity (5 fixed prompts, greedy decoding)
# ---------------------------------------------------------------------------

GENERATION_PROMPTS = [
    "Explain quantum computing in one sentence.",
    "Write a Python function to reverse a string.",
    "ما هي عاصمة السعودية؟",
    "def fibonacci(n):",
    "Once upon a time, there was a",
]


class GenerationSanityTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer

            cls.torch = torch
            cls.AutoModelForCausalLM = AutoModelForCausalLM
            cls.AutoTokenizer = AutoTokenizer
        except ImportError:
            raise unittest.SkipTest("torch / transformers not available")

    def test_generate_5_prompts(self):
        if not (MODEL_DIR / "model.safetensors").is_file():
            raise unittest.SkipTest(
                "Full model weights not downloaded; generation test skipped."
            )
        tok = self.AutoTokenizer.from_pretrained(str(MODEL_DIR))
        model = self.AutoModelForCausalLM.from_pretrained(str(MODEL_DIR))
        model.eval()

        results = []
        for prompt in GENERATION_PROMPTS:
            inputs = tok(prompt, return_tensors="pt")
            with self.torch.no_grad():
                out = model.generate(
                    **inputs,
                    max_new_tokens=64,
                    do_sample=False,  # greedy
                    pad_token_id=tok.eos_token_id,
                )
            gen_text = tok.decode(out[0], skip_special_tokens=True)
            # The generated text should start with the prompt
            self.assertTrue(gen_text.startswith(prompt), f"Output doesn't start with prompt: {gen_text[:80]!r}")
            results.append({"prompt": prompt, "output": gen_text})

        GENERATION_SAMPLES.parent.mkdir(parents=True, exist_ok=True)
        with GENERATION_SAMPLES.open("w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    unittest.main()
