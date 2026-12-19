"""Retrieval evaluation helpers: hit@k and MRR over a golden set of (question, expected) pairs.

A question counts as a hit (and is scored at its rank) when at least one expected substring
appears in one of the top-k retrieved chunks. `expected` is usually a single string; a list
means "any of these strings" and keeps golden files simple and readable.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Optional

from .retrieval import Hit


@dataclass
class GoldenItem:
    question: str
    expected: list[str]


@dataclass
class ModeResult:
    mode: str
    hits: int
    total: int
    hit_rate: float
    mrr: float
    misses: list[dict] = field(default_factory=list)


def load_golden(path: str | Path) -> list[GoldenItem]:
    path = Path(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError(f"{path}: golden file must be a non-empty JSON list")
    items: list[GoldenItem] = []
    for i, entry in enumerate(data, 1):
        if not isinstance(entry, dict) or not isinstance(entry.get("question"), str):
            raise ValueError(f"{path}: entry #{i} must be an object with a 'question' string")
        expected = entry.get("expected")
        if isinstance(expected, str):
            expected_list = [expected]
        elif isinstance(expected, list) and expected and all(isinstance(e, str) for e in expected):
            expected_list = list(expected)
        else:
            raise ValueError(f"{path}: entry #{i} needs 'expected' as a string or non-empty list of strings")
        items.append(GoldenItem(entry["question"].strip(), [e.lower() for e in expected_list]))
    return items


def first_hit_rank(hits: Iterable[Hit], expected: Iterable[str]) -> Optional[int]:
    """1-based rank of the first retrieved chunk containing any expected substring."""
    needles = [e.lower() for e in expected]
    for rank, hit in enumerate(hits, 1):
        text = hit.chunk.text.lower()
        if any(needle in text for needle in needles):
            return rank
    return None


def evaluate_retrieval(
    retriever,
    golden: list[GoldenItem],
    *,
    k: int = 4,
    modes: Iterable[str] = ("dense", "bm25", "hybrid", "mmr"),
    alpha: Optional[float] = None,
    fusion: Optional[str] = None,
    mmr_lambda: Optional[float] = None,
) -> list[ModeResult]:
    """Run every mode over every golden question; compute hit@k, MRR and list the misses."""
    results: list[ModeResult] = []
    for mode in modes:
        hits_count = 0
        reciprocal_rank = 0.0
        misses: list[dict] = []
        for item in golden:
            hits = retriever.retrieve(
                item.question,
                top_k=k,
                mode=mode,
                alpha=alpha,
                fusion=fusion,
                mmr_lambda=mmr_lambda,
            )
            rank = first_hit_rank(hits, item.expected)
            if rank is None:
                misses.append({"question": item.question, "expected": item.expected})
            else:
                hits_count += 1
                reciprocal_rank += 1.0 / rank
        total = len(golden)
        results.append(
            ModeResult(
                mode=mode,
                hits=hits_count,
                total=total,
                hit_rate=hits_count / total if total else 0.0,
                mrr=reciprocal_rank / total if total else 0.0,
                misses=misses,
            )
        )
    return results
