"""Exact-match baseline cache, used as the comparison point."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class ExactCache:
    """Dictionary cache keyed by raw prompt string."""

    store: dict[str, Any] = field(default_factory=dict)
    hits: int = 0
    misses: int = 0

    def get(self, prompt: str) -> Any | None:
        if prompt in self.store:
            self.hits += 1
            return self.store[prompt]
        self.misses += 1
        return None

    def put(self, prompt: str, value: Any) -> None:
        self.store[prompt] = value

    def stats(self) -> dict[str, int]:
        return {"hits": self.hits, "misses": self.misses, "size": len(self.store)}
