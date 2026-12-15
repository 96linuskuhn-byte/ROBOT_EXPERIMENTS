"""Auswahl-Logik mit Attrappen (schnell, ohne Simulator und Modelle)."""
import unittest
import numpy as np
from pusht.selection import BestOfN


class FakeProposer:
    def __init__(self, acts): self.acts, self.calls = acts, 0
    def sample(self, n): self.calls += 1; return self.acts[:n]


class FakeTwin:
    def __init__(self, final): self.final = final
    def evaluate(self, obs, pose, actions): return self.final[:len(actions)]


class FakeScorer:
    def __call__(self, poses): return np.asarray(poses)[:, 0]          # Score = x


class SelectionTest(unittest.TestCase):
    def setUp(self):
        self.acts = np.arange(4 * 3 * 3, dtype=float).reshape(4, 3, 3)
        self.final = np.array([[3.0, 0, 0], [1.0, 0, 0], [2.0, 0, 0], [0.5, 0, 0]])

    def test_waehlt_niedrigsten_score(self):
        s = BestOfN(FakeProposer(self.acts), FakeTwin(self.final), FakeScorer(), n=4).select(None, None)
        np.testing.assert_array_equal(s.chunk, self.acts[3])
        self.assertAlmostEqual(s.score_best, 0.5)
        self.assertAlmostEqual(s.score_median, 1.5)

    def test_n1_nimmt_erste_folge_ohne_zwilling(self):
        s = BestOfN(FakeProposer(self.acts), None, None, n=1).select(None, None)
        np.testing.assert_array_equal(s.chunk, self.acts[0])

    def test_nur_ein_zug_der_policy(self):
        p = FakeProposer(self.acts)
        BestOfN(p, FakeTwin(self.final), FakeScorer(), n=4).select(None, None)
        self.assertEqual(p.calls, 1)


if __name__ == "__main__":
    unittest.main()
