"""MinHash LSH cache for fuzzy LLM prompt matching.

The cache stores responses keyed by a MinHash signature of word-shingles
drawn from the prompt. Lookups consult an LSH index for sub-linear
candidate retrieval, then verify candidates with exact Jaccard over the
stored shingle sets. The verification step keeps false positives bounded
by the configured threshold rather than the LSH band geometry alone.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from datasketch import MinHash, MinHashLSH

from promptlsh.shingles import jaccard, shingle


def _signature(text: str, num_perm: int, k: int) -> tuple[MinHash, set[str]]:
    shingles = shingle(text, k=k)
    mh = MinHash(num_perm=num_perm)
    for s in shingles:
        mh.update(s.encode("utf-8"))
    return mh, shingles


@dataclass
class _Entry:
    prompt: str
    shingles: set[str]
    value: Any


@dataclass
class PromptLSHCache:
    """Fuzzy cache keyed by MinHash LSH of word-shingle signatures.

    Parameters
    ----------
    threshold : float
        Minimum Jaccard similarity required for a cache hit. The LSH
        index uses this same threshold to tune its band/row split.
    num_perm : int
        MinHash permutation count. Higher gives lower variance, more cost.
    k : int
        Shingle length in words.
    """

    threshold: float = 0.6
    num_perm: int = 128
    k: int = 3

    _lsh: MinHashLSH = field(init=False)
    _entries: dict[str, _Entry] = field(default_factory=dict)
    hits: int = 0
    misses: int = 0
    verifications: int = 0

    def __post_init__(self) -> None:
        self._lsh = MinHashLSH(threshold=self.threshold, num_perm=self.num_perm)

    def _next_key(self) -> str:
        return f"e{len(self._entries)}"

    def put(self, prompt: str, value: Any) -> None:
        mh, shingles = _signature(prompt, self.num_perm, self.k)
        if not shingles:
            return
        key = self._next_key()
        self._lsh.insert(key, mh)
        self._entries[key] = _Entry(prompt=prompt, shingles=shingles, value=value)

    def get(self, prompt: str) -> Any | None:
        mh, shingles = _signature(prompt, self.num_perm, self.k)
        if not shingles:
            self.misses += 1
            return None

        candidates = self._lsh.query(mh)
        best_key: str | None = None
        best_sim = 0.0
        for key in candidates:
            self.verifications += 1
            sim = jaccard(shingles, self._entries[key].shingles)
            if sim >= self.threshold and sim > best_sim:
                best_sim = sim
                best_key = key

        if best_key is None:
            self.misses += 1
            return None
        self.hits += 1
        return self._entries[best_key].value

    def __len__(self) -> int:
        return len(self._entries)

    def stats(self) -> dict[str, int]:
        return {
            "hits": self.hits,
            "misses": self.misses,
            "size": len(self._entries),
            "verifications": self.verifications,
        }
