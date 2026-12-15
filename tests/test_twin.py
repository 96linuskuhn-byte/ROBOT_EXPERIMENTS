"""Zwilling und Bewertung mit dem echten Simulator (braucht MuJoCo Menagerie; sonst uebersprungen)."""
import unittest
from pathlib import Path
import numpy as np

import push_t as P

HAS_SIM = Path(P.DEFAULT_MENAGERIE).exists()
HAS_V = Path("outputs/value/V_arm.npy").exists()


@unittest.skipUnless(HAS_SIM, "MuJoCo Menagerie nicht gefunden (MENAGERIE_PATH)")
class TwinTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from pusht.robot import SimRobot
        from pusht.twin import SnapshotTwin, SyncedTwin
        cls.env = P.PushTEnv("arm", seed=5, vmax=0.35, render=False)
        cls.robot = SimRobot(cls.env)
        cls.obs = cls.robot.reset()
        rng = np.random.default_rng(0)
        base = np.array([0.18, 0.0, 0.0]) + np.zeros((4, 12, 3))
        cls.acts = base + np.concatenate([rng.normal(0, 0.03, (4, 12, 2)), np.zeros((4, 12, 1))], -1)
        cls.snap, cls.synced = SnapshotTwin(cls.env), SyncedTwin()

    def test_snapshot_stellt_zustand_wieder_her(self):
        e = self.env
        before = (e.data.qpos.copy(), e.data.qvel.copy(), e.cmd.copy(), e.cmd_z, e.q_ik.copy(), e.n_steps, e.t_pose().copy())
        self.snap.evaluate(self.obs, None, self.acts)
        after = (e.data.qpos, e.data.qvel, e.cmd, e.cmd_z, e.q_ik, e.n_steps, e.t_pose())
        for b, a in zip(before, after):
            np.testing.assert_array_equal(b, a)

    def test_vorausspielen_ist_deterministisch(self):
        a = self.snap.evaluate(self.obs, None, self.acts)
        b = self.snap.evaluate(self.obs, None, self.acts)
        np.testing.assert_array_equal(a, b)

    def test_vorausspielen_entspricht_echtem_ablauf(self):
        pred = self.snap.evaluate(self.obs, None, self.acts)[2]
        for a in self.acts[2]:
            self.robot.act(a[:2], a[2] > 0.033)
        np.testing.assert_allclose(self.env.t_pose(), pred, atol=1e-9)

    def test_synced_zwilling_liefert_lagen(self):
        from pusht.types import pose4
        obs = self.robot.reset()
        out = self.synced.evaluate(obs, pose4(*obs.truth), self.acts)
        self.assertEqual(out.shape, (4, 3))
        self.assertTrue(np.isfinite(out).all())


@unittest.skipUnless(HAS_SIM and HAS_V, "Simulator oder Wertfunktion fehlt")
class ScorerTest(unittest.TestCase):
    def test_ziel_besser_als_weit_weg(self):
        from pusht.scoring import ValueScorer
        s = ValueScorer(0.3)(np.array([[0.21, 0.0, 0.0], [0.15, 0.1, 2.0]]))
        self.assertLess(s[0], s[1])


if __name__ == "__main__":
    unittest.main()
