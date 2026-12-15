"""Lageschaetzung: Beobachtung -> T-Lage (x, y, cos, sin)."""
import math

import numpy as np

from pusht.types import Obs, pose4


class PoseEstimator:
    def estimate(self, obs: Obs) -> np.ndarray:
        """-> (x, y, cos, sin) float32"""
        raise NotImplementedError


class NetPose(PoseEstimator):
    """Wahrnehmungsnetz auf dem Frontkamerabild."""
    def __init__(self):
        from eval_chain import load_percep
        self.net = load_percep()

    def estimate(self, obs):
        from eval_chain import perceive
        return perceive(self.net, obs.front)[0]


class TruePose(PoseEstimator):
    """Exakte Lage aus dem Simulator (nur zum Vergleich)."""
    def estimate(self, obs):
        return pose4(*obs.truth)


class NoisyPose(PoseEstimator):
    """Exakte Lage plus Rauschen: pos_mm / ang_deg (Gauss); mit Wahrscheinlichkeit drop kommt der letzte Wert nochmal (Aussetzer,
    z.B. verdeckter Marker)."""
    def __init__(self, pos_mm=1.5, ang_deg=1.5, drop=0.0, seed=0):
        self.p, self.a, self.drop = pos_mm / 1000, math.radians(ang_deg), drop
        self.rng, self.last = np.random.default_rng(seed), None

    def estimate(self, obs):
        if self.last is not None and self.rng.random() < self.drop:
            return self.last
        x, y, yaw = obs.truth
        self.last = pose4(x + self.rng.normal(0, self.p), y + self.rng.normal(0, self.p), yaw + self.rng.normal(0, self.a))
        return self.last
