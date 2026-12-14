"""Exact retrieval, rank fusion, neural reranking and IVF."""
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from lexical import BM25, SEED, top
from neural import Encoder, passage


class IVF:
    def __init__(self, vectors, clusters=64):
        from sklearn.cluster import KMeans
        self.vectors = vectors
        with threadpool_limits(limits=1):
            model = KMeans(n_clusters=clusters, n_init=1, random_state=SEED,
                           max_iter=100, algorithm="lloyd").fit(vectors)
        self.centers = model.cluster_centers_
        self.ids = np.argsort(model.labels_, kind="stable").astype(np.int32)
        sizes = np.bincount(model.labels_, minlength=clusters)
        self.offsets = np.cumsum(np.r_[0, sizes], dtype=np.int32)
        self.bytes = sum(item.nbytes for item in (vectors, self.centers, self.ids, self.offsets))

    def search(self, vector, probes):
        distances = ((self.centers - vector) ** 2).sum(axis=1)
        nearest = np.argsort(distances, kind="stable")[:probes]
        ids = np.concatenate([self.ids[self.offsets[i]:self.offsets[i + 1]] for i in nearest])
        ids.sort()
        scores = self.vectors[ids] @ vector
        return ids[top(scores, 10)], len(ids)


def fusion(size, *orders):
    scores = np.zeros(size)
    for order in orders:
        ids = order[:100]
        scores[ids] += 1 / (60 + np.arange(1, len(ids) + 1))
    # Preserve the lexical order for equal RRF scores, including the tail.
    lexical = orders[0]
    return lexical[top(scores[lexical], size)]


class Search:
    def __init__(self, docs, vectors, lexical=None, dense=None):
        self.docs = docs
        self.lexical = lexical or BM25(docs)
        self.dense = dense or Encoder("dense")
        self.reranker = Encoder("rerank")
        self.vectors = vectors

    def rank(self, query, timings=None):
        n = len(self.docs)
        start = perf_counter()
        bm = top(self.lexical.scores(query), n)
        lexical_end = perf_counter()
        vector = self.dense.batch([query])[0]
        semantic = top(self.vectors @ vector, n)
        dense_end = perf_counter()
        hybrid = fusion(n, bm, semantic)
        fusion_end = perf_counter()
        pairs = [(query, passage(self.docs[i])) for i in hybrid[:30]]
        logits = self.reranker.encode(pairs)

        def rerank(k):
            return np.concatenate((hybrid[:k][top(logits[:k], k)], hybrid[k:]))

        final = rerank(30)
        if timings is not None:
            timings.update(BM25=lexical_end - start, Dense=dense_end - lexical_end,
                           Hybrid=fusion_end - start, Final=perf_counter() - start)
        return {"BM25": bm, "Dense": semantic, "Hybrid": hybrid,
                "Final": final, "Depth10": rerank(10)}, vector
