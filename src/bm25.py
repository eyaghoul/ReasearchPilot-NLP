
import json
import re

import numpy as np
from rank_bm25 import BM25Okapi

from .config import CHUNKS, TOP_K


def load(path=CHUNKS):
    """Load processed document chunks from a JSONL file."""
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def tokenize(text):
    """Convert text into lowercase alphanumeric tokens."""
    return re.findall(r"[a-z0-9]+", text.lower())


class BM25Retriever:
    """Keyword-based document retrieval using BM25."""

    def __init__(self, chunks):
        self.chunks = chunks

        if not chunks:
            raise ValueError("Cannot initialize BM25 with empty chunks.")

        self.index = BM25Okapi(
            [tokenize(chunk["text"]) for chunk in chunks]
        )

    def search(self, query, k=TOP_K):
        """Return the top-k chunks ranked by BM25 relevance."""

        if not query.strip() or k <= 0:
            return []

        scores = self.index.get_scores(tokenize(query))

        indices = np.argsort(scores)[::-1][:k]

        return [self.chunks[i] for i in indices]
