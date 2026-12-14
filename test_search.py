import csv
import unittest

import numpy as np

from lexical import BM25, RESULTS, corpus, queries
from metrics import labels, metrics, paired
from search import fusion


class SearchTests(unittest.TestCase):
    def test_bm25(self):
        docs = [dict(title=t, abstract=t) for t in ("dog", "cat")]
        scores = BM25(docs).scores("dog")
        np.testing.assert_allclose(scores, [np.log(2) * 5 / 3.5, 0])

    def test_fusion_uses_lexical_order_for_ties(self):
        bm = np.array([1, 0, 2])
        np.testing.assert_array_equal(fusion(3, bm, np.array([0, 1, 2])), bm)

    def test_metrics(self):
        scores = metrics(["a", "b", "c"], {"a": 0, "b": 2, "c": 1})
        self.assertAlmostEqual(scores["ap"], 7 / 12)
        self.assertAlmostEqual(scores["rr"], .5)
        self.assertAlmostEqual(scores["ndcg"], (3 / np.log2(3) + .5) / (3 + 1 / np.log2(3)))
        self.assertEqual(metrics(["z"], {})["ndcg"], 0)
        self.assertEqual(paired(np.array([1, 1, 1, 0]))["p"], .25)

    def test_top10_coverage(self):
        docs = {doc["id"] for doc in corpus()}
        truth = labels()
        self.assertEqual(len(docs), 8618)
        self.assertEqual(set(truth), {q["qid"] for q in queries()})
        self.assertEqual(sum(map(len, truth.values())), 363)
        seen = set()
        with (RESULTS / "top10.tsv").open(encoding="utf8") as f:
            for row in csv.DictReader(f, delimiter="\t"):
                q, pid = row["qid"], row["doc"]
                self.assertIn(pid, docs)
                self.assertEqual(truth[q][pid], int(row["grade"]))
                seen.add((q, row["model"], pid))
        self.assertEqual(len(seen), len(truth) * 5 * 10)


if __name__ == "__main__":
    unittest.main()
