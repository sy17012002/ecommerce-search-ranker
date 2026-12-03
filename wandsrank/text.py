"""Tiny, dependency-free tokenizer with a light plural stemmer.

Furniture queries are full of plural/singular mismatches ("chairs" vs "chair"),
so even this crude stemmer helps lexical retrieval a lot.
"""
from __future__ import annotations

import re
import sys

_TOKEN = re.compile(r"[a-z0-9]+")
STOPWORDS = frozenset(
    "a an and are as at be by for from in is it of on or the to with".split()
)


def stem(tok: str) -> str:
    n = len(tok)
    if n > 4 and tok.endswith("ies"):
        return tok[:-3] + "y"
    if n > 4 and tok.endswith(("ches", "shes", "xes", "sses", "zes")):
        return tok[:-2]
    if n > 3 and tok.endswith("s") and not tok.endswith(("ss", "us", "is")):
        return tok[:-1]
    return tok


def tokenize(text, remove_stop: bool = True, do_stem: bool = True) -> list[str]:
    """Lowercase, split on non-alphanumerics, drop stopwords, stem.

    Tokens are interned so that millions of repeated tokens share memory.
    """
    toks = _TOKEN.findall(str(text).lower())
    if remove_stop:
        toks = [t for t in toks if t not in STOPWORDS]
    if do_stem:
        toks = [stem(t) for t in toks]
    return [sys.intern(t) for t in toks]
