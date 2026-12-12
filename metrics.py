"""Full-ranking AP and RR over the known positives. nDCG at 10."""
from collections import defaultdict
import csv
import numpy as np
from lexical import DATA, RESULTS, BM25, corpus, queries, top, write_table, SEED


def labels(name="qrels"):
    output = defaultdict(dict)
    with (DATA / f"{name}.tsv").open(encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            grade = int(row["grade"])
            qid, pid = row["qid"], row["doc"]
            if pid in output[qid] or grade not in (0, 1, 2):
                raise ValueError(row)
            output[qid][pid] = grade
    return output


def metrics(order, grades):
    gains = np.asarray([grades.get(pid, 0) for pid in order])
    ideal = sorted(grades.values(), reverse=True)[:10]
    discounts = 1 / np.log2(np.arange(2, 12))
    idcg = np.dot(2 ** np.asarray(ideal) - 1, discounts[:len(ideal)])
    dcg = np.dot(2 ** gains[:10] - 1, discounts[:len(gains[:10])])
    ranks = np.flatnonzero(gains > 0) + 1
    total = sum(v > 0 for v in grades.values())
    ap = (np.arange(1, len(ranks) + 1) / ranks).sum() / total if total else 0
    return dict(ndcg=dcg / idcg if idcg else 0, ap=ap, rr=1 / ranks[0] if len(ranks) else 0)


def summary(model, rows):
    return {"model": model, **{name: round(float(np.mean([r[key] for r in rows])), 8)
                               for key, name in (("ndcg", "nDCG@10"), ("ap", "MAP"), ("rr", "MRR"))}}


def paired(deltas):
    """Two-sided exact sign randomization, omitting zero differences."""
    nonzero = deltas[deltas != 0]
    observed = abs(deltas.sum())
    sums = np.zeros(1)
    for value in nonzero:
        sums = np.concatenate((sums - value, sums + value))
    rng = np.random.default_rng(SEED)
    boot = rng.choice(deltas, (10000, len(deltas))).mean(axis=1)
    return dict(delta=float(deltas.mean()), wins=int((deltas > 0).sum()),
                ties=int((deltas == 0).sum()), losses=int((deltas < 0).sum()),
                p=float(np.mean(abs(sums) >= observed - 1e-12)), permutations=len(sums),
                bootstrap95=np.quantile(boot, [0.025, 0.975]).tolist())


def cp2(docs, engine):
    truth = labels("cp2")
    rows = []
    for q in queries():
        qid = q["qid"]
        order = [docs[i]["id"] for i in top(engine.scores(q["query"]), len(docs))]
        assert set(order[:10]) == set(truth[qid])
        rows.append(dict(qid=qid, **metrics(order, truth[qid])))
    write_table(RESULTS / "cp2_queries.tsv", rows)
    baseline = summary("BM25", rows)
    write_table(RESULTS / "cp2.tsv", [baseline])
    print("CP2", baseline, flush=True)


if __name__ == "__main__":
    docs = corpus()
    cp2(docs, BM25(docs))
