"""Example 2: Automated data cleaning pipeline.

Runs BEFORE training to clean raw JSONL:
  1. MinHash LSH near-duplicate removal
  2. Perplexity filtering (gibberish / broken text)
  3. Toxicity filtering (harmful content)
  4. Sequence packing (bin-pack short sequences to reduce padding waste)

Run standalone:
    python tests/clean_data_example.py

Or use the CLI:
    python main.py clean-data --input data/raw.jsonl --output data/clean.jsonl
"""

from pathlib import Path
import sys
import json

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT / "python") not in sys.path:
    sys.path.insert(0, str(ROOT / "python"))

from mymodel.data_clean import clean_jsonl, CleanStats


def make_dummy_input(path: Path) -> None:
    """Create a small dummy JSONL input if none exists (for demo purposes)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {"text": "The quick brown fox jumps over the lazy dog.", "source": "demo"},
        {"text": "The quick brown fox jumps over the lazy dog.", "source": "demo"},  # exact dup
        {"text": "The quick brown fox jumps over the lazy dog! The quick brown fox jumps over the lazy dog!", "source": "demo"},  # near-dup
        {"text": "asdfghjkl qwertyuiop zxcvbnm asdfghjkl qwertyuiop", "source": "demo"},  # gibberish
        {"text": "Hello, how are you today? I hope you are doing well.", "source": "demo"},
        {"text": "", "source": "demo"},  # empty
        {"text": "x", "source": "demo"},  # too short
    ]
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    print("=== XDP-Forge Data Cleaning Example ===\n")

    input_path = Path("data/raw.jsonl")
    output_path = Path("data/clean.jsonl")

    # Create dummy input for demonstration (remove this in production).
    if not input_path.exists():
        make_dummy_input(input_path)
        print(f"[Demo] Created dummy input: {input_path}\n")

    stats: CleanStats = clean_jsonl(
        input_path,
        output_path,
        text_key="text",
        min_chars=10,
        dedup_threshold=0.85,
        perp_threshold=0.70,
        tox_threshold=0.50,
        remove_duplicates=True,
        filter_perplexity=True,
        filter_toxicity=True,
    )

    print(f"Raw rows:        {stats.raw_rows:,}")
    print(f"Kept rows:       {stats.kept_rows:,}")
    print(f"Removed dup:     {stats.removed_dup:,}")
    print(f"Removed short:   {stats.removed_short:,}")
    print(f"Removed perplex: {stats.removed_perplexity:,}")
    print(f"Removed toxic:   {stats.removed_toxic:,}")
    print(f"Removed empty:   {stats.removed_empty:,}")
    print(f"\nCleaned data -> {output_path}")
    print(f"\nNext:  python main.py train --datasets {output_path}")


if __name__ == "__main__":
    main()
