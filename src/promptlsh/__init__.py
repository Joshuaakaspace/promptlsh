"""promptlsh: fuzzy LLM response cache using MinHash LSH."""

from promptlsh.cache import PromptLSHCache
from promptlsh.exact_cache import ExactCache
from promptlsh.shingles import shingle

__all__ = ["PromptLSHCache", "ExactCache", "shingle"]
__version__ = "0.1.0"
