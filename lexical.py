"""Frozen corpus, query set and a postings-based Okapi BM25."""
import csv
import gzip
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RESULTS = ROOT / "results"
CACHE = ROOT / ".cache"
SEED = 20260605
STOP = set("a an and are as at be by can do does for from get happens has have how in "
           "into is it more of on or the to what when where which who with".split())


def corpus():
    with gzip.open(DATA / "ehp.jsonl.gz", "rt", encoding="utf-8") as f:
        return [json.loads(row) for row in f]


def queries():
    with (DATA / "queries.tsv").open(encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def write_table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def tokens(text):
    return [t for t in re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", text.lower())
            if t not in STOP]


def top(scores, k):
    return np.argsort(-scores, kind="stable")[:k]


class BM25:
    def __init__(self, docs, k1=1.5, b=0.75):
        postings = defaultdict(list)
        lengths = []
        for i, doc in enumerate(docs):
            words = tokens(doc["title"] + " " + doc["abstract"])
            lengths.append(len(words))
            for term, freq in Counter(words).items():
                postings[term].append((i, freq))
        self.n = len(docs)
        self.index = {}
        norm = k1 * (1 - b + b * np.asarray(lengths) / np.mean(lengths))
        for term, entries in postings.items():
            df = len(entries)
            ids, freq = np.asarray(entries).T
            idf = math.log1p((self.n - df + 0.5) / (df + 0.5))
            weights = idf * freq * (k1 + 1) / (freq + norm[ids])
            self.index[term] = ids, weights

    def scores(self, query):
        scores = np.zeros(self.n)
        for word in dict.fromkeys(tokens(query)):
            if word in self.index:
                ids, weights = self.index[word]
                scores[ids] += weights
        return scores


if __name__ == "__main__":
    docs = corpus()
    engine = BM25(docs)
    rows = []
    for q in queries():
        scores = engine.scores(q["query"])
        for rank, i in enumerate(top(scores, 10), 1):
            rows.append(dict(qid=q["qid"], rank=rank, doc=docs[i]["id"], title=docs[i]["title"]))
    write_table(CACHE / "baseline.tsv", rows)
