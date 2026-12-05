"""Local search over your own notes: BM25 always, plus dense embeddings (fastembed, CPU) when installed.
Both rankings are merged with reciprocal rank fusion (from rag-eval-rerank)."""
import re
import numpy as np
from rank_bm25 import BM25Okapi

_tok = lambda s: re.findall(r"[a-z0-9]+", s.lower())

class LocalIndex:
    def __init__(self, chunks, dense=False, model="BAAI/bge-small-en-v1.5"):
        self.chunks = chunks
        self.bm25 = BM25Okapi([_tok(c["text"]) for c in chunks]) if chunks else None
        self.embedder = self.emb = None
        if dense and chunks:
            from fastembed import TextEmbedding
            self.embedder = TextEmbedding(model)
            self.emb = np.array(list(self.embedder.embed([c["text"] for c in chunks], batch_size=8)))
            self.emb /= np.linalg.norm(self.emb, axis=1, keepdims=True)

    def search(self, q, k=4, rrf_k=60):
        if not self.chunks: return []
        toks = _tok(q)
        if not toks: return []
        rankings = []
        s = self.bm25.get_scores(toks)
        qset = set(toks)   # tiny corpora give BM25 zero or negative idf, so rank by score but require a shared word
        overlap = [bool(qset & set(_tok(c["text"]))) for c in self.chunks]
        rankings.append([int(i) for i in np.argsort(-s)[:30] if overlap[int(i)]])
        if self.embedder is not None:
            v = np.array(list(self.embedder.query_embed([q])))[0]; v /= np.linalg.norm(v)
            rankings.append([int(i) for i in np.argsort(-(self.emb @ v))[:30]])
        score = {}
        for r in rankings:
            for pos, i in enumerate(r): score[i] = score.get(i, 0) + 1 / (rrf_k + pos + 1)
        top = sorted(score.items(), key=lambda x: -x[1])[:k]
        return [{**self.chunks[i], "score": round(sc, 4)} for i, sc in top]
