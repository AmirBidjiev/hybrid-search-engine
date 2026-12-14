"""Warm CPU latency on nested subsets of the same frozen corpus."""
from time import perf_counter

import numpy as np
from threadpoolctl import threadpool_limits

from lexical import RESULTS, SEED, corpus, queries, write_table
from neural import VECTORS, verify
from search import IVF, Search


def main():
    verify()
    docs, vectors = corpus(), np.load(VECTORS)
    order = np.random.default_rng(SEED).permutation(len(docs))
    questions = queries()
    runs, summary = [], []
    for n in (1000, 2500, 5000, len(docs)):
        ids = np.sort(order[:n])
        base = vectors[ids]
        engine = Search([docs[i] for i in ids], base)
        index = IVF(base)
        engine.rank(questions[0]["query"])
        rows = []
        for q in questions:
            timings = {}
            ranks, vector = engine.rank(q["query"], timings)
            neighbors, count = index.search(vector, 8)
            overlap = len(set(neighbors) & set(ranks["Dense"][:10]))
            rows.append(dict(documents=n, qid=q["qid"], scanned=count, hits=overlap,
                             **{k + "_ms": round(1000 * t, 5) for k, t in timings.items()}))
        runs.extend(rows)
        row = dict(documents=n, vector_bytes=base.nbytes, ivf_bytes=index.bytes,
                   recall10=round(sum(r["hits"] for r in rows) / (10 * len(rows)), 4),
                   scan_percent=round(100 * sum(r["scanned"] for r in rows) / (n * len(rows)), 3))
        for method in ("BM25", "Dense", "Hybrid", "Final"):
            for p in (50, 95):
                row[f"{method}_p{p}_ms"] = round(float(np.percentile(
                    [r[method + "_ms"] for r in rows], p)), 3)
        summary.append(row)
        print(row, flush=True)
    write_table(RESULTS / "scaling_queries.tsv", runs)
    write_table(RESULTS / "scaling.tsv", summary)


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        main()
