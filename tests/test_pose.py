"""Rauschmodell der Lageschaetzung."""
import math, unittest
import numpy as np
from pusht.types import Obs, pose4
from pusht.pose import NoisyPose, TruePose


def obs(truth): return Obs(state=np.zeros(5, np.float32), tip=np.zeros(3), truth=np.array(truth, float))


class PoseTest(unittest.TestCase):
    def test_pose4_ist_einheitskreis(self):
        p = pose4(0.2, 0.0, 0.7)
        self.assertAlmostEqual(float(p[2] ** 2 + p[3] ** 2), 1.0, places=5)

    def test_wahre_lage(self):
        np.testing.assert_allclose(TruePose().estimate(obs([0.1, 0.2, 0.3])), pose4(0.1, 0.2, 0.3), atol=1e-6)

    def test_rauschen_hat_gewuenschte_staerke(self):
        est, o = NoisyPose(pos_mm=2.0, ang_deg=3.0, seed=1), obs([0.2, 0.0, 0.5])
        e = np.array([est.estimate(o) for _ in range(4000)])
        self.assertAlmostEqual(float(np.std(e[:, 0])) * 1000, 2.0, delta=0.15)
        ang = np.degrees(np.arctan2(e[:, 3], e[:, 2]) - 0.5)
        self.assertAlmostEqual(float(np.std(ang)), 3.0, delta=0.25)

    def test_aussetzer_wiederholen_letzten_wert(self):
        est, o = NoisyPose(drop=1.0, seed=2), obs([0.2, 0.0, 0.0])
        first = est.estimate(o)                  # erster Wert wird immer neu gezogen
        for _ in range(5):
            np.testing.assert_array_equal(est.estimate(o), first)


if __name__ == "__main__":
    unittest.main()
