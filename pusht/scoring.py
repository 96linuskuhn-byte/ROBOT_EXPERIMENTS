"""Bewertung von T-Lagen mit der Wertfunktion V (outputs/value/V_arm.npy, siehe value_iter.py)."""
import math

import numpy as np

import push_t as P


class ValueScorer:
    """Score = V(T-Lage) + w_fine * (Positionsfehler/1 cm + Winkelfehler/10 Grad). Kleiner ist besser."""
    def __init__(self, w_fine=0.3, value_fn=None):
        if value_fn is None:
            from expert_v4 import value as value_fn
        self.value, self.w = value_fn, w_fine

    def __call__(self, poses: np.ndarray) -> np.ndarray:
        poses = np.asarray(poses, float)
        pe = np.hypot(poses[:, 0] - P.GOAL[0], poses[:, 1] - P.GOAL[1])
        ae = np.abs((poses[:, 2] - P.GOAL[2] + math.pi) % (2 * math.pi) - math.pi)
        return np.asarray(self.value(poses), float) + self.w * (pe / 0.01 + ae / math.radians(10))
