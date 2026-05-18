"""Word-level k-shingling for prompt fingerprinting."""

from __future__ import annotations

import re
from typing import Iterable

_WORD_RE = re.compile(r"[a-z0-9]+")


def _tokens(text: str) -> list[str]:
    return _WORD_RE.findall(text.lower())


def shingle(text: str, k: int = 3) -> set[str]:
    """Return the set of k-word shingles for a text.

    Falls back to unigrams if the text has fewer than k tokens, so
    short queries still produce a non-empty signature.
    """
    toks = _tokens(text)
    if not toks:
        return set()
    if len(toks) < k:
        return set(toks)
    return {" ".join(toks[i : i + k]) for i in range(len(toks) - k + 1)}


def jaccard(a: Iterable[str], b: Iterable[str]) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    inter = len(sa & sb)
    union = len(sa | sb)
    return inter / union if union else 0.0
