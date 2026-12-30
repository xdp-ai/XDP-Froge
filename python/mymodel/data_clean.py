"""Automated data cleaning pipeline for XDP-Forge.

Runs before training:
  1. MinHash LSH near-duplicate removal
  2. Perplexity filtering (gibberish / broken text)
  3. Toxicity filtering (harmful content)
  4. Sequence packing (bin-pack short sequences to reduce padding waste)

All steps are hardware-aware and run automatically in `python main.py setup --clean-data`.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import string
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Iterator, List, Sequence

try:
    import numpy as np
except Exception:  # pragma: no cover - numpy optional for smoke test
    np = None  # type: ignore


# ---------------------------------------------------------------------------
# Data models
# ---------------------------------------------------------------------------

@dataclass
class CleanStats:
    raw_rows: int = 0
    kept_rows: int = 0
    removed_dup: int = 0
    removed_short: int = 0
    removed_perplexity: int = 0
    removed_toxic: int = 0
    removed_empty: int = 0
    packed_sequences: int = 0
    padding_tokens_saved: int = 0


@dataclass
class CleanedRecord:
    text: str
    source: str = ""
    row_index: int = 0


# ---------------------------------------------------------------------------
# Text utilities
# ---------------------------------------------------------------------------

_WS_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(f"[{re.escape(string.punctuation)}]")


def _normalize(text: str) -> str:
    text = _WS_RE.sub(" ", text).strip()
    return text


def _shingles(text: str, n: int = 5) -> List[str]:
    text = _normalize(text)
    if len(text) < n:
        return [text] if text else []
    return [text[i : i + n] for i in range(len(text) - n + 1)]


def _hash_shingle(shingle: str, seed: int) -> int:
    h = hashlib.sha256(f"{seed}:{shingle}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "little")


# ---------------------------------------------------------------------------
# MinHash LSH near-duplicate removal
# ---------------------------------------------------------------------------

class MinHashLSH:
    """MinHash + LSH for near-duplicate text detection.

    Parameters
    ----------
    num_perm : int
        Number of hash permutations (higher = more accurate, slower).
    bands : int
        Number of LSH bands. Two texts are candidates if they share >= 1 band.
    threshold : float
        Jaccard similarity threshold (approx). candidates above this are flagged.
    """

    def __init__(self, num_perm: int = 128, bands: int = 16, threshold: float = 0.85):
        self.num_perm = num_perm
        self.bands = bands
        self.rows_per_band = num_perm // bands
        self.threshold = threshold
        self._hash_values: List[List[int]] = []
        self._buckets: List[defaultdict] = [defaultdict(list) for _ in range(bands)]

    def _signature(self, shingles: Sequence[str]) -> List[int]:
        sig = [2**64 - 1] * self.num_perm
        for i, sh in enumerate(shingles):
            for seed in range(self.num_perm):
                hv = _hash_shingle(sh, seed)
                if hv < sig[seed]:
                    sig[seed] = hv
        return sig

    def add(self, text: str, doc_id: int) -> None:
        shs = _shingles(text)
        sig = self._signature(shs)
        self._hash_values.append(sig)
        for b in range(self.bands):
            start = b * self.rows_per_band
            band = tuple(sig[start : start + self.rows_per_band])
            self._buckets[b][band].append(doc_id)

    def is_duplicate(self, text: str, doc_id: int) -> bool:
        """Return True if `text` is near-duplicate of an already-seen document."""
        shs = _shingles(text)
        sig = self._signature(shs)
        candidates: set[int] = set()
        for b in range(self.bands):
            start = b * self.rows_per_band
            band = tuple(sig[start : start + self.rows_per_band])
            for cid in self._buckets[b].get(band, ()):
                candidates.add(cid)
        for cid in candidates:
            if cid == doc_id:
                continue
            other = self._hash_values[cid]
            inter = sum(1 for a, c in zip(sig, other) if a == c)
            jaccard = inter / self.num_perm
            if jaccard >= self.threshold:
                return True
        return False

    def insert(self, text: str, doc_id: int) -> None:
        self.add(text, doc_id)


# ---------------------------------------------------------------------------
# Perplexity scoring (simple character-level heuristic)
# ---------------------------------------------------------------------------

def _char_entropy(text: str) -> float:
    if not text:
        return 0.0
    counts = defaultdict(int)
    for ch in text:
        counts[ch] += 1
    n = len(text)
    ent = 0.0
    for c in counts.values():
        p = c / n
        ent -= p * math.log2(p + 1e-12)
    return ent


def _repetition_score(text: str) -> float:
    """Fraction of characters that are part of repeated 3+ char n-grams."""
    if len(text) < 6:
        return 0.0
    reps = 0
    i = 0
    n = len(text)
    while i < n - 5:
        gram = text[i : i + 3]
        if gram * 2 in text[i : i + 12]:
            reps += 3
            i += 3
        else:
            i += 1
    return reps / n


def perplexity_score(text: str) -> float:
    """Higher = more likely gibberish / broken text.

    Combines character entropy (low entropy = repetitive garbage) with
    repetition ratio. Returns 0..1 where >0.7 is suspicious.
    """
    ent = _char_entropy(text)
    rep = _repetition_score(text)
    # Normalize entropy: typical natural language ~3.5-4.5 bits/char
    ent_score = max(0.0, min(1.0, (4.5 - ent) / 4.5))
    return 0.6 * ent_score + 0.4 * rep


# ---------------------------------------------------------------------------
# Toxicity filtering (keyword + pattern heuristic)
# ---------------------------------------------------------------------------

_TOXIC_PATTERNS = [
    re.compile(r"\b(hate|kill|suicide|bomb|terror|weapon|drug|cocaine|heroin)\b", re.I),
    re.compile(r"\b(nigger|faggot|retard|slut|bitch)\b", re.I),
    re.compile(r"\b(porn|xxx|nsfw|sexually explicit)\b", re.I),
]


def toxicity_score(text: str) -> float:
    """0..1 toxicity estimate (keyword heuristic). Higher = more toxic."""
    hits = 0
    for pat in _TOXIC_PATTERNS:
        if pat.search(text):
            hits += 1
    return min(1.0, hits / len(_TOXIC_PATTERNS))


# ---------------------------------------------------------------------------
# Sequence packing
# ---------------------------------------------------------------------------

@dataclass
class PackedSequence:
    ids: List[int]
    sources: List[str] = field(default_factory=list)


def pack_sequences(
    token_lists: Sequence[Sequence[int]],
    max_len: int,
    sources: Sequence[str] | None = None,
) -> List[PackedSequence]:
    """First-fit decreasing bin packing of token sequences into max_len bins.

    Reduces padding waste when training with short documents.
    """
    if sources is None:
        sources = [""] * len(token_lists)
    items = sorted(
        [(len(t), i, list(t), sources[i]) for i, t in enumerate(token_lists)],
        key=lambda x: -x[0],
    )
    bins: List[PackedSequence] = []
    for length, idx, toks, src in items:
        placed = False
        for bin_ in bins:
            if len(bin_.ids) + length + 1 <= max_len:  # +1 for separator
                bin_.ids.append(token_lists[idx][-1] if False else 0)  # separator placeholder
                bin_.ids.extend(toks)
                bin_.sources.append(src)
                placed = True
                break
        if not placed:
            bins.append(PackedSequence(ids=list(toks), sources=[src]))
    return bins


# ---------------------------------------------------------------------------
# Main cleaning pipeline
# ---------------------------------------------------------------------------

def clean_texts(
    texts: Sequence[str],
    sources: Sequence[str] | None = None,
    *,
    min_chars: int = 10,
    dedup_threshold: float = 0.85,
    perp_threshold: float = 0.70,
    tox_threshold: float = 0.50,
    remove_duplicates: bool = True,
    filter_perplexity: bool = True,
    filter_toxicity: bool = True,
) -> tuple[List[CleanedRecord], CleanStats]:
    """Clean a list of raw texts.

    Returns (kept_records, stats).
    """
    if sources is None:
        sources = [""] * len(texts)

    stats = CleanStats()
    stats.raw_rows = len(texts)

    lsh = MinHashLSH(threshold=dedup_threshold) if remove_duplicates else None
    kept: List[CleanedRecord] = []

    for i, (text, src) in enumerate(zip(texts, sources)):
        stats.raw_rows += 0  # already counted
        if not text or not text.strip():
            stats.removed_empty += 1
            continue
        text = _normalize(text)
        if len(text) < min_chars:
            stats.removed_short += 1
            continue

        if remove_duplicates:
            assert lsh is not None
            if lsh.is_duplicate(text, i):
                stats.removed_dup += 1
                continue
            lsh.insert(text, i)

        if filter_perplexity and perplexity_score(text) > perp_threshold:
            stats.removed_perplexity += 1
            continue

        if filter_toxicity and toxicity_score(text) > tox_threshold:
            stats.removed_toxic += 1
            continue

        kept.append(CleanedRecord(text=text, source=src, row_index=i))
        stats.kept_rows += 1

    return kept, stats


def clean_jsonl(
    input_path: Path | str,
    output_path: Path | str,
    text_key: str = "text",
    *,
    min_chars: int = 10,
    dedup_threshold: float = 0.85,
    perp_threshold: float = 0.70,
    tox_threshold: float = 0.50,
    remove_duplicates: bool = True,
    filter_perplexity: bool = True,
    filter_toxicity: bool = True,
) -> CleanStats:
    """Clean a JSONL file, writing cleaned records to output_path."""
    input_path = Path(input_path)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    texts: List[str] = []
    sources: List[str] = []
    raw_count = 0
    with input_path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            txt = row.get(text_key) or row.get("prompt") or row.get("instruction") or ""
            if isinstance(txt, str):
                texts.append(txt)
                sources.append(str(row.get("source", input_path.name)))
                raw_count += 1

    kept, stats = clean_texts(
        texts,
        sources,
        min_chars=min_chars,
        dedup_threshold=dedup_threshold,
        perp_threshold=perp_threshold,
        tox_threshold=tox_threshold,
        remove_duplicates=remove_duplicates,
        filter_perplexity=filter_perplexity,
        filter_toxicity=filter_toxicity,
    )
    stats.raw_rows = raw_count

    with output_path.open("w", encoding="utf-8") as f:
        for rec in kept:
            f.write(json.dumps({"text": rec.text, "source": rec.source}, ensure_ascii=False) + "\n")

    return stats


def clean_and_tokenize(
    texts: Sequence[str],
    tokenizer: Callable[[Sequence[str]], List[List[int]]],
    *,
    max_seq_len: int = 512,
    pack: bool = True,
    **clean_kwargs,
) -> tuple[List[List[int]], CleanStats]:
    """Clean texts, tokenize, and optionally pack into fixed-length sequences."""
    kept, stats = clean_texts(texts, **clean_kwargs)
    if not kept:
        return [], stats

    token_lists = tokenizer([r.text for r in kept])
    stats.packed_sequences = len(token_lists)

    if pack:
        packed = pack_sequences(token_lists, max_seq_len, [r.source for r in kept])
        # Count padding saved vs naive fixed-length splitting
        naive_tokens = sum(max_seq_len * math.ceil(len(t) / max_seq_len) for t in token_lists)
        packed_tokens = sum(len(p.ids) for p in packed)
        stats.padding_tokens_saved = max(0, naive_tokens - packed_tokens)
        return [p.ids for p in packed], stats

    return token_lists, stats
