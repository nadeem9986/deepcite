# Retrieval notes

Hybrid retrieval merges keyword search and embedding search with reciprocal rank fusion, so a document that ranks well in both lists rises to the top.

A cross-encoder reranker re-reads the top candidates against the question. It improves ranking quality but costs far more time per query than plain retrieval.
