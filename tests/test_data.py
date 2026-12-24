import unittest

from monocr.data import fitted_size, plan_batches
from monocr.evaluate import plain, score
from monocr.train import plan_steps


class DataTest(unittest.TestCase):
    recs = [{"tokens": 100 + (i * 37) % 900, "i": i} for i in range(503)]

    def test_every_image_once_and_within_budget(self):
        plan = plan_batches(self.recs, 8, seed="a")
        self.assertEqual(sorted(r["i"] for b in plan for r in b), list(range(503)))
        cost = lambda b: len(b) * max(r["tokens"] for r in b)
        budget = 8 * sorted(r["tokens"] for r in self.recs)[int(0.75 * 502)]
        self.assertTrue(all(len(b) <= 8 and (len(b) == 1 or cost(b) <= budget) for b in plan))

    def test_same_seed_same_plan(self):
        self.assertEqual(plan_batches(self.recs, 8, "a"), plan_batches(self.recs, 8, "a"))
        self.assertNotEqual(plan_batches(self.recs, 8, "a"), plan_batches(self.recs, 8, "b"))

    def test_steps(self):
        one, half = plan_steps(self.recs, 4, 16, 1.0), plan_steps(self.recs, 4, 16, 0.5)
        self.assertTrue(all(sum(map(len, s)) >= 16 for s in one))
        self.assertEqual(half, one[: round(len(one) / 2)])

    def test_image_size_limits(self):
        for size in ((50, 30), (3000, 60), (9000, 9000), (10, 5000)):
            w, h = fitted_size(*size)
            self.assertTrue(w % 28 == h % 28 == 0 and w * h <= 3072 * 2048, size)

    def test_score(self):
        recs = [{"target": "<p>အခိၚ် ဂှ်</p>"}]
        self.assertEqual(score(["<p>အခိၚ် ဂှ်</p>"], recs)["cer"], 0)
        self.assertAlmostEqual(score(["<p>အခိင် ဂှ်</p>"], recs)["cer"], 1 / 9)
        self.assertEqual(plain("<p>က<br/>ခ &amp;</p>"), "က ခ &")


if __name__ == "__main__":
    unittest.main()
