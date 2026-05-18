"""Benchmark promptlsh against an exact-match cache.

Pipeline:
1. Seed both caches with the canonical version of every prompt.
2. For each paraphrase, query both caches.
3. Track hits, misses, and correctness (did the cache return the right
   canonical's response).
4. Render docs/before_after.png with hit rate and correctness side by side.

Run from the repo root: python examples/demo.py
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

# Allow running from the repo root without installing the package.
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "examples"))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from promptlsh import ExactCache, PromptLSHCache
from paraphrase_dataset import DATASET, paraphrase_queries


def _seed(cache, dataset) -> None:
    for pair in dataset:
        cache.put(pair.canonical, pair.canonical)


def _evaluate(cache, queries) -> tuple[int, int, int]:
    """Return (hits, correct_hits, total)."""
    hits = 0
    correct = 0
    for q, canonical in queries:
        result = cache.get(q)
        if result is not None:
            hits += 1
            if result == canonical:
                correct += 1
    return hits, correct, len(queries)


def main() -> dict:
    queries = paraphrase_queries()

    exact = ExactCache()
    fuzzy = PromptLSHCache(threshold=0.3, num_perm=128, k=1)

    _seed(exact, DATASET)
    _seed(fuzzy, DATASET)

    e_hits, e_correct, total = _evaluate(exact, queries)
    f_hits, f_correct, _ = _evaluate(fuzzy, queries)

    e_rate = e_hits / total
    f_rate = f_hits / total
    e_acc = e_correct / total
    f_acc = f_correct / total

    print(f"queries:           {total}")
    print(f"exact   hits:      {e_hits:>3}  ({e_rate:.1%})")
    print(f"promptlsh hits:    {f_hits:>3}  ({f_rate:.1%})")
    print(f"exact   correct:   {e_correct:>3}  ({e_acc:.1%})")
    print(f"promptlsh correct: {f_correct:>3}  ({f_acc:.1%})")
    print(f"promptlsh verifications: {fuzzy.verifications}")

    out_path = ROOT / "docs" / "before_after.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    _render_chart(
        out_path=out_path,
        exact_hit=e_rate,
        fuzzy_hit=f_rate,
        exact_correct=e_acc,
        fuzzy_correct=f_acc,
        total=total,
    )
    print(f"chart written:     {out_path}")

    return {
        "queries": total,
        "exact_hits": e_hits,
        "exact_correct": e_correct,
        "promptlsh_hits": f_hits,
        "promptlsh_correct": f_correct,
        "exact_hit_rate": e_rate,
        "promptlsh_hit_rate": f_rate,
    }


def _render_chart(
    out_path: Path,
    exact_hit: float,
    fuzzy_hit: float,
    exact_correct: float,
    fuzzy_correct: float,
    total: int,
) -> None:
    labels = ["exact cache (before)", "promptlsh (after)"]
    hit_vals = [exact_hit * 100, fuzzy_hit * 100]
    correct_vals = [exact_correct * 100, fuzzy_correct * 100]

    x = np.arange(len(labels))
    width = 0.36

    fig, ax = plt.subplots(figsize=(8.0, 5.0), dpi=130)
    bars_hit = ax.bar(x - width / 2, hit_vals, width, label="hit rate", color="#5b8def")
    bars_correct = ax.bar(
        x + width / 2, correct_vals, width, label="correct hit rate", color="#2ca58d"
    )

    ax.set_ylabel("percent of paraphrase queries")
    ax.set_title(
        f"Cache performance on {total} paraphrased LLM prompts",
        fontsize=12,
    )
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 105)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{int(v)}%"))
    ax.grid(axis="y", linestyle=":", alpha=0.4)
    ax.legend(loc="upper left", frameon=False)

    for bars in (bars_hit, bars_correct):
        for b in bars:
            h = b.get_height()
            ax.text(
                b.get_x() + b.get_width() / 2,
                h + 1.5,
                f"{h:.0f}%",
                ha="center",
                va="bottom",
                fontsize=9,
            )

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


if __name__ == "__main__":
    main()
