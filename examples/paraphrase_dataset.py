"""Synthetic paraphrase dataset for promptlsh benchmarking.

Each base query has a canonical form and several paraphrases produced by
realistic LLM-call drift: politeness prefixes, voice changes, synonym
swaps, reordering, and small filler words. The canonical is the version
written to the cache first. Paraphrases are then queried back. An exact
cache should miss every paraphrase. A semantic cache should hit most.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Pair:
    canonical: str
    paraphrases: tuple[str, ...]


DATASET: tuple[Pair, ...] = (
    Pair(
        "summarize this article about climate change in three sentences",
        (
            "please summarize the climate change article in three sentences",
            "in three sentences, summarize this climate change article",
            "give a three sentence summary of this article about climate change",
            "summarize the article on climate change using three sentences",
        ),
    ),
    Pair(
        "translate the following english text to french",
        (
            "please translate the following english text into french",
            "convert this english text to french",
            "translate the english text below to french",
            "render the following english text in french",
        ),
    ),
    Pair(
        "what is the capital of australia",
        (
            "tell me the capital of australia",
            "what city is the capital of australia",
            "australia's capital is what",
            "name the capital city of australia",
        ),
    ),
    Pair(
        "write a python function that reverses a string",
        (
            "please write a python function to reverse a string",
            "give me a python function that reverses a string",
            "show a python function that takes a string and reverses it",
            "write python code for reversing a string in a function",
        ),
    ),
    Pair(
        "explain how transformers work in machine learning",
        (
            "can you explain how transformers work in machine learning",
            "how do transformers in machine learning work",
            "explain the workings of transformers in machine learning",
            "describe how machine learning transformers operate",
        ),
    ),
    Pair(
        "list five high protein vegetarian foods",
        (
            "please list five vegetarian foods that are high in protein",
            "name five high protein foods that are vegetarian",
            "give me five vegetarian foods rich in protein",
            "what are five vegetarian foods high in protein",
        ),
    ),
    Pair(
        "convert 100 us dollars to euros at current rates",
        (
            "convert one hundred us dollars to euros at the current rate",
            "what is 100 usd in euros right now",
            "exchange 100 us dollars into euros at todays rate",
            "how many euros is 100 us dollars at the current exchange rate",
        ),
    ),
    Pair(
        "generate a haiku about autumn leaves",
        (
            "write a haiku about autumn leaves",
            "compose a haiku on the topic of autumn leaves",
            "give me a haiku about leaves in autumn",
            "create a haiku about falling autumn leaves",
        ),
    ),
    Pair(
        "explain the difference between sql and nosql databases",
        (
            "what is the difference between sql databases and nosql databases",
            "compare sql and nosql databases",
            "how do sql and nosql databases differ",
            "explain how sql databases differ from nosql databases",
        ),
    ),
    Pair(
        "draft a polite email declining a meeting request",
        (
            "draft a polite email to decline a meeting request",
            "write a polite email that declines a meeting invitation",
            "compose a courteous email declining a meeting request",
            "please draft a polite email turning down a meeting request",
        ),
    ),
    Pair(
        "give a recipe for chocolate chip cookies",
        (
            "please give me a chocolate chip cookie recipe",
            "share a recipe for chocolate chip cookies",
            "how do i make chocolate chip cookies, share the recipe",
            "provide a recipe for cookies with chocolate chips",
        ),
    ),
    Pair(
        "list the planets in the solar system in order from the sun",
        (
            "list the planets of the solar system in order starting from the sun",
            "name the solar system planets in order from the sun",
            "what are the planets in our solar system in order from the sun",
            "give the planets in the solar system ordered by distance from the sun",
        ),
    ),
    Pair(
        "write a regex that matches an email address",
        (
            "please write a regex matching an email address",
            "give a regex that matches email addresses",
            "show a regular expression for matching an email address",
            "write a regular expression that matches an email",
        ),
    ),
    Pair(
        "summarize the plot of hamlet in one paragraph",
        (
            "summarize hamlets plot in one paragraph",
            "give a one paragraph summary of the plot of hamlet",
            "in one paragraph, summarize the plot of hamlet",
            "write a one paragraph summary of hamlet's plot",
        ),
    ),
    Pair(
        "explain quantum entanglement in simple terms",
        (
            "please explain quantum entanglement in simple language",
            "describe quantum entanglement simply",
            "give a simple explanation of quantum entanglement",
            "what is quantum entanglement in plain terms",
        ),
    ),
    Pair(
        "write a sql query to find duplicate rows in a table",
        (
            "give me a sql query that finds duplicate rows in a table",
            "write sql to find duplicate rows in a table",
            "compose a sql query for finding duplicate rows in a table",
            "show a sql query that finds duplicates in a table",
        ),
    ),
    Pair(
        "describe the symptoms of vitamin d deficiency",
        (
            "what are the symptoms of vitamin d deficiency",
            "list the symptoms of being deficient in vitamin d",
            "please describe symptoms of vitamin d deficiency",
            "what symptoms occur when you are vitamin d deficient",
        ),
    ),
    Pair(
        "give three tips for improving sleep quality",
        (
            "please give me three tips to improve sleep quality",
            "name three tips for better sleep quality",
            "what are three tips to improve sleep quality",
            "share three tips for improving the quality of sleep",
        ),
    ),
    Pair(
        "explain how to use docker compose to start a service",
        (
            "please explain how to start a service with docker compose",
            "describe using docker compose to start a service",
            "how do i use docker compose to bring up a service",
            "show how docker compose is used to start a service",
        ),
    ),
    Pair(
        "write a tweet announcing a new open source library",
        (
            "compose a tweet that announces a new open source library",
            "draft a tweet announcing a new open source library",
            "give me a tweet announcing the release of a new open source library",
            "write a short tweet to announce a new open source library",
        ),
    ),
    Pair(
        "what is the boiling point of water at sea level in celsius",
        (
            "at sea level, what is the boiling point of water in celsius",
            "in celsius, what temperature does water boil at sea level",
            "tell me the boiling point of water in celsius at sea level",
            "what celsius temperature is water's boiling point at sea level",
        ),
    ),
    Pair(
        "explain what a kalman filter does",
        (
            "please explain what a kalman filter does",
            "describe the function of a kalman filter",
            "what does a kalman filter actually do",
            "give an explanation of what a kalman filter does",
        ),
    ),
    Pair(
        "write a bash script that backs up a directory to s3",
        (
            "please write a bash script to back up a directory to s3",
            "compose a bash script for backing up a directory to s3",
            "give me a bash script that backs up a directory to amazon s3",
            "show a bash script that uploads a directory to s3 as a backup",
        ),
    ),
    Pair(
        "summarize the key ideas of the lean startup",
        (
            "please summarize the main ideas of the lean startup",
            "what are the key ideas of the lean startup, summarized",
            "summarize the key concepts in the lean startup",
            "give a summary of the lean startup's key ideas",
        ),
    ),
    Pair(
        "list the steps of the scientific method",
        (
            "please list the steps of the scientific method",
            "what are the steps of the scientific method",
            "name the steps of the scientific method in order",
            "give the steps of the scientific method",
        ),
    ),
)


def all_queries() -> list[tuple[str, str]]:
    """Return [(query, canonical_key)] for every paraphrase.

    The canonical_key is the canonical version of the same query, used
    only to score whether a cache returned the right answer.
    """
    out: list[tuple[str, str]] = []
    for p in DATASET:
        out.append((p.canonical, p.canonical))
        for q in p.paraphrases:
            out.append((q, p.canonical))
    return out


def canonical_queries() -> list[str]:
    return [p.canonical for p in DATASET]


def paraphrase_queries() -> list[tuple[str, str]]:
    """[(paraphrase, canonical)] only, no canonicals."""
    out: list[tuple[str, str]] = []
    for p in DATASET:
        for q in p.paraphrases:
            out.append((q, p.canonical))
    return out
