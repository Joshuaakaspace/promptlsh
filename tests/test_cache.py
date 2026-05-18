"""Tests for the promptlsh cache."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from promptlsh import ExactCache, PromptLSHCache
from promptlsh.shingles import jaccard, shingle


def test_shingle_unigrams():
    s = shingle("the quick brown fox", k=1)
    assert s == {"the", "quick", "brown", "fox"}


def test_shingle_bigrams():
    s = shingle("the quick brown fox", k=2)
    assert s == {"the quick", "quick brown", "brown fox"}


def test_shingle_short_text_falls_back_to_unigrams():
    s = shingle("hi there", k=5)
    assert s == {"hi", "there"}


def test_shingle_empty_text():
    assert shingle("") == set()
    assert shingle("   ", k=2) == set()


def test_jaccard_identical_sets():
    a = {"a", "b", "c"}
    assert jaccard(a, a) == 1.0


def test_jaccard_disjoint_sets():
    assert jaccard({"a"}, {"b"}) == 0.0


def test_exact_cache_round_trip():
    c = ExactCache()
    c.put("hello", 1)
    assert c.get("hello") == 1
    assert c.get("hello world") is None
    assert c.stats()["hits"] == 1
    assert c.stats()["misses"] == 1


def test_promptlsh_hits_on_paraphrase():
    c = PromptLSHCache(threshold=0.3, num_perm=128, k=1)
    c.put("summarize this article in three sentences", "ANS")
    assert c.get("please summarize this article in three sentences") == "ANS"
    assert c.get("in three sentences, summarize this article") == "ANS"


def test_promptlsh_misses_on_unrelated():
    c = PromptLSHCache(threshold=0.3, num_perm=128, k=1)
    c.put("translate this english text to french", "FR")
    assert c.get("what is the boiling point of water") is None
    assert c.get("write a haiku about autumn") is None


def test_promptlsh_picks_best_match():
    c = PromptLSHCache(threshold=0.3, num_perm=128, k=1)
    c.put("write a python function to reverse a string", "PY")
    c.put("write a python function to sort a list", "PY_SORT")
    # Query should match the reverse one more strongly.
    got = c.get("please write a python function that reverses a string")
    assert got == "PY"


def test_promptlsh_empty_query():
    c = PromptLSHCache()
    c.put("hello world", "ANS")
    assert c.get("") is None
    assert c.stats()["misses"] == 1


def test_promptlsh_stats_increment():
    c = PromptLSHCache(threshold=0.3, num_perm=128, k=1)
    c.put("convert dollars to euros", "EUR")
    c.get("convert dollars to euros")
    c.get("what is the meaning of life")
    s = c.stats()
    assert s["hits"] == 1
    assert s["misses"] == 1
    assert s["size"] == 1


if __name__ == "__main__":
    import subprocess

    subprocess.check_call([sys.executable, "-m", "pytest", __file__, "-v"])
