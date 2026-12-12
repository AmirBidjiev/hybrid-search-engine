"""Run from the frozen source, or score a new set of judgments with the saved vectors."""
import argparse
import json
from hashlib import sha256
import numpy as np
from threadpoolctl import threadpool_limits

from lexical import BM25, CACHE, DATA, RESULTS, corpus, queries, write_table
from metrics import cp2, labels, metrics, paired, summary
from neural import Encoder, VECTORS, rebuild, verify
from search import IVF, Search


def benchmark(vectors, runs):
    index = IVF(vectors)
    rows = []
    for probes in (1, 2, 4, 8, 16, 32, 64):
        recall, work = [], []
        for rankings, vector in runs.values():
            ids, scanned = index.search(vector, probes)
            recall.append(len(set(ids) & set(rankings["Dense"][:10])) / 10)
            work.append(scanned)
        rows.append(dict(nprobe=probes, recall10=round(float(np.mean(recall)), 5),
                         mean_scanned=round(float(np.mean(work)), 2),
                         mean_distances=round(float(np.mean(work)) + len(index.centers), 2),
                         scan_percent=round(100 * float(np.mean(work)) / len(vectors), 3),
                         ivf_bytes=index.bytes, flat_bytes=vectors.nbytes))
    assert rows[-1]["recall10"] == 1
    write_table(RESULTS / "ivf.tsv", rows)


def evaluate(docs, runs, truth, output):
    names = list(next(iter(runs.values()))[0])
    details, ranks = [], []
    missing = []
    known = {doc["id"] for doc in docs}
    if set(truth) != set(runs):
        raise ValueError("Check query IDs in qrels")
    for qid, (orders, _) in runs.items():
        if not set(truth[qid]) <= known:
            raise ValueError("Unknown PMCID")
        for model, order in orders.items():
            ids = [docs[i]["id"] for i in order]
            assert len(ids) == len(set(ids)) == len(docs)
            details.append(dict(qid=qid, model=model, **metrics(ids, truth[qid])))
            for pos, idx in enumerate(order[:10], 1):
                doc = docs[idx]
                grade = truth[qid].get(doc["id"])
                if grade is None:
                    missing.append((qid, doc["id"]))
                ranks.append(dict(qid=qid, model=model, rank=pos, doc=doc["id"],
                                  grade=grade, title=doc["title"]))
    if missing:
        print("WARNING: unjudged top-10 pairs, scored as 0:", sorted(set(missing)))
    table = [summary(m, [r for r in details if r["model"] == m]) for m in names]
    write_table(output / "metrics.tsv", table)
    write_table(output / "per_query.tsv", details)
    write_table(output / "top10.tsv", ranks)
    by_model = {m: np.array([r["ndcg"] for r in details if r["model"] == m]) for m in names}
    test = paired(by_model["Final"] - by_model["BM25"])
    test["unjudged_top10_pairs"] = len(set(missing))
    (output / "test.json").write_text(json.dumps(test, indent=2), encoding="utf-8")
    print(*table, test, sep="\n")


def pool(docs, runs):
    initial = labels("cp2")
    extra = []
    for qid, (orders, _) in runs.items():
        ids = sorted(set().union(*(r[:10] for r in orders.values())))
        for i in ids:
            if docs[i]["id"] not in initial[qid]:
                extra.append(dict(qid=qid, doc=docs[i]["id"], title=docs[i]["title"]))
    write_table(CACHE / "extra.tsv", extra)
    print("New pairs:", len(extra))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--reuse", action="store_true", help="use the bundled embeddings")
    parser.add_argument("--pool", action="store_true", help="export candidates for judging")
    parser.add_argument("--reviewed", action="store_true", help="use data/reviewed.tsv")
    args = parser.parse_args()
    digest = sha256((DATA / "ehp.jsonl.gz").read_bytes()).hexdigest()
    if digest != (DATA / "sha256.txt").read_text().strip():
        raise ValueError("Frozen snapshot changed")
    docs = corpus()
    bm = BM25(docs)
    cp2(docs, bm)
    verify()
    dense = Encoder("dense")
    vectors = np.load(VECTORS) if args.reuse else rebuild(docs, dense)
    engine = Search(docs, vectors, bm, dense)
    runs = {q["qid"]: engine.rank(q["query"]) for q in queries()}
    if args.pool:
        pool(docs, runs)
        return
    benchmark(vectors, runs)
    output = RESULTS / "reviewed" if args.reviewed else RESULTS
    evaluate(docs, runs, labels("reviewed" if args.reviewed else "qrels"), output)


if __name__ == "__main__":
    with threadpool_limits(limits=1, user_api="blas"):
        main()
