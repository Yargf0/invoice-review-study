"""Focused checks for selection, costs, and leakage from unseen annotations."""
import unittest
from copy import deepcopy

from compare_review import CFG, FIELDS, METHODS, MONEY, make_queue, order, read, review_cost


class FrozenReview(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.pages = read("pages.csv")
        cls.signals = read("signals.csv")
        cls.q = make_queue(cls.pages, cls.signals)

    def test_no_access_to_hidden_labels(self):
        blind = deepcopy(self.pages)
        for row in blind.values():
            for field in ("quality", "errors", "scored", "direct_errors", "direct_marked"):
                del row[field]
            for field in MONEY:
                if field not in row["marked"].split():
                    del row["gold_" + field]
        self.assertEqual(self.q, make_queue(blind, self.signals))

    def test_each_field_once_in_reviewed_pages_only(self):
        eligible = {(k, f) for k,v in self.q.items() for f in FIELDS if f not in v["marked"]}
        for method in METHODS:
            ranking = order(self.q, method)
            self.assertEqual(eligible, set(ranking))
            self.assertEqual(len(ranking), len(eligible))
            for n in CFG["extra_fields"]:
                self.assertEqual(len(set(ranking[:n])), n)

    def test_money_stage_can_skip_direct_reading(self):
        checks = {(k,f) for k,v in self.q.items() for f in v["money"]}
        self.assertEqual(len(checks), 9)
        for method in ("combined8","combined9"):
            self.assertEqual(set(order(self.q,method)[:9]), checks)
            self.assertEqual(review_cost(self.q,method,9), 0)
            self.assertEqual(review_cost(self.q,method,25), 74)

    def test_disagreement_is_not_an_oracle(self):
        hidden = {(k,f) for k,v in self.q.items()
                  for f in set(self.pages[k]["errors"].split()) - v["marked"]}
        self.assertEqual(len(hidden),22)
        nine = {(k,f) for k,v in self.q.items() for f in v["diff9"]}
        self.assertEqual(len(nine), 25)
        self.assertTrue(hidden <= nine)
        self.assertEqual(sum(f in self.pages[k]["direct_errors"].split() for k,f in hidden),1)
        self.assertEqual(sum(f not in self.pages[k]["scored"].split() for k,f in nine),1)
        eight = {(k,f) for k,v in self.q.items() for f in v["diff8"]}
        self.assertEqual(len(eight),18)
        self.assertEqual(len(hidden - eight),5)
        self.assertEqual({f for _,f in hidden - eight},{"document_date"})


if __name__ == "__main__":
    unittest.main()
