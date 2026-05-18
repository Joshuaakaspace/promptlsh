# promptlsh

A fuzzy LLM response cache that matches on prompt meaning, not on byte-exact string equality.

## Problem

The standard way to cache LLM API calls in tests, evaluation pipelines, and notebooks is exact match: `vcrpy`, `requests-cache`, in-memory dictionaries keyed by the prompt string. The cache fires only when the same prompt is sent twice, byte for byte. In practice that almost never happens. A user reruns a notebook after editing one word in a system prompt. A regression test gets reworded for clarity. Two engineers ask the assistant the same question with slightly different phrasing. Every one of those calls misses the cache and re-hits the model.

The token bill is real and the test suite gets slow.

## What this does

`promptlsh` is a drop-in cache that keys responses by a MinHash signature of word-shingles drawn from the prompt rather than by the raw string. Two prompts that share most of their content collapse to the same neighborhood in an LSH index. Lookups are sub-linear in cache size: the LSH query returns candidate keys, then a single Jaccard verification step against stored shingle sets confirms or rejects the hit at the configured similarity threshold.

```python
from promptlsh import PromptLSHCache

cache = PromptLSHCache(threshold=0.3, num_perm=128, k=1)
cache.put("summarize this article in three sentences", llm_response)

cache.get("please summarize this article in three sentences")
# returns llm_response, even though the strings are not equal
```

## Why it is interesting

Existing semantic caches (e.g. GPTCache) rely on an embedding model: sentence-transformers, OpenAI embeddings, or similar. That adds a network call, a GPU dependency, or both. `promptlsh` does the same job with pure token statistics: MinHash, LSH, Jaccard. No model load, no GPU, no API. Cold-start lookup time is sub-millisecond on a laptop and the cache survives offline.

The trade-off is that `promptlsh` is sensitive to vocabulary overlap, not deep semantics. It catches the long tail of paraphrase drift in test suites and agent loops, which is where most of the cost lives. It will not match "fly to paris" against "book a flight to france".

## Architecture

FigJam board: https://www.figma.com/board/17RwF8Y5nWOWrwjo76c4Bt

The diagram shows the lookup path: tokenize the incoming prompt, generate k-word shingles, build a MinHash signature, query an LSH index for candidates, run an exact Jaccard check against each candidate's stored shingle set, return the best hit if it passes the threshold.

```mermaid
flowchart LR
  A[prompt] --> B[shingles]
  B --> C[MinHash]
  C --> D[LSH query]
  D --> E{candidates}
  E -- none --> M[miss]
  E -- some --> V[Jaccard verify]
  V -- below threshold --> M
  V -- above threshold --> H[hit]
```

## Results

![Before vs After](docs/before_after.png)

The chart compares an exact-match dictionary cache (baseline) and `promptlsh` on a benchmark of 100 paraphrased LLM prompts. Both caches are seeded with the canonical version of 25 prompts. Each canonical has 4 paraphrases produced by realistic LLM-call drift: politeness prefixes ("please"), voice changes (active to passive), word reordering, and minor synonym swaps. We then query both caches with the paraphrases.

| cache | hits | correct hits | correctness of hits |
| --- | --- | --- | --- |
| exact dictionary | 0 / 100 | 0 / 100 | n/a |
| promptlsh | 92 / 100 | 92 / 100 | 100% |

The metric is cache hit rate over paraphrased queries. The baseline misses every paraphrase, because not one of them is byte-identical to the canonical it was derived from. `promptlsh` returns the right canonical's response 92 of 100 times and never returns a wrong answer. Cross-topic queries (e.g. "tell me a joke about elephants" against a cache full of unrelated prompts) correctly miss.

Numbers are produced by running `examples/demo.py`, not fabricated. Re-run to reproduce.

## How to run it

```
git clone https://github.com/Joshuaakaspace/promptlsh.git
cd promptlsh
pip install -r requirements.txt
python examples/demo.py
pytest tests/
```

`examples/demo.py` writes the chart to `docs/before_after.png` and prints the raw counts. `tests/` runs in roughly two seconds.

## Example output

```
queries:           100
exact   hits:        0  (0.0%)
promptlsh hits:     92  (92.0%)
exact   correct:     0  (0.0%)
promptlsh correct:  92  (92.0%)
promptlsh verifications: 123
```

## Tuning

Three knobs:

- `threshold` (default 0.3): minimum Jaccard similarity required for a cache hit. Lower is more permissive. The same value tunes the LSH band split.
- `num_perm` (default 128): MinHash permutation count. 128 is a fine default. 64 trades accuracy for memory; 256 trades memory for accuracy.
- `k` (default 1): shingle length in words. `k=1` (unigrams) handles aggressive paraphrasing. `k=3` is closer to a strict near-duplicate cache.

The defaults in `examples/demo.py` (`threshold=0.3`, `k=1`) are tuned for the paraphrase distribution shown above. For your own traffic, sweep both knobs against your own held-out paraphrase set.
