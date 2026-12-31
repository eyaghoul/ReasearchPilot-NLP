import numpy as np
import hashlib
from sentence_transformers import SentenceTransformer
from .config import *

PREFIX = "Represent this sentence for searching relevant passages: "

class DenseRetriever:
    def __init__(self, chunks):
        self.chunks = chunks
        self.model = SentenceTransformer(EMBED_MODEL)
        texts = [c["text"] for c in chunks]
        key = hashlib.md5((EMBED_MODEL + "".join(texts)).encode("utf-8")).hexdigest()[:10]
        cache = DATA / f"emb_{key}.npy"
        if cache.exists():
            self.emb = np.load(cache)
        else:
            self.emb = self.model.encode(texts, normalize_embeddings=True,
                                         show_progress_bar=True)
            np.save(cache, self.emb)

    def search(self, query, k=TOP_K):
        q = self.model.encode(PREFIX + query, normalize_embeddings=True)
        return [self.chunks[i] for i in np.argsort(self.emb @ q)[::-1][:k]]