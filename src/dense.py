import numpy as np
from sentence_transformers import SentenceTransformer
from .config import *

PREFIX = "Represent this sentence for searching relevant passages: "

class DenseRetriever:
    def __init__(self, chunks):
        self.chunks = chunks
        self.model = SentenceTransformer(EMBED_MODEL)
        self.emb = self.model.encode([c["text"] for c in chunks],
                                     normalize_embeddings=True, show_progress_bar=True)

    def search(self, query, k=TOP_K):
        q = self.model.encode(PREFIX + query, normalize_embeddings=True)
        return [self.chunks[i] for i in np.argsort(self.emb @ q)[::-1][:k]]