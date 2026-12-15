"""Auswahl: Vorschlaege ziehen, im Zwilling vorausspielen, bewerten, die beste Folge nehmen."""
import time
from dataclasses import dataclass

import numpy as np

from pusht.types import Obs


@dataclass
class Selection:
    chunk: np.ndarray
    score_best: float = 0.0
    score_median: float = 0.0
    t_sample: float = 0.0
    t_twin: float = 0.0
    t_score: float = 0.0


class BestOfN:
    def __init__(self, proposer, twin, scorer, n=16):
        self.proposer, self.twin, self.scorer, self.n = proposer, twin, scorer, n

    def select(self, obs: Obs, pose: np.ndarray) -> Selection:
        t0 = time.perf_counter()
        acts = self.proposer.sample(self.n)
        t1 = time.perf_counter()
        if self.n == 1 or self.twin is None:
            return Selection(acts[0], t_sample=t1 - t0)
        final = self.twin.evaluate(obs, pose, acts)
        t2 = time.perf_counter()
        sc = self.scorer(final)
        t3 = time.perf_counter()
        j = int(np.argmin(sc))
        return Selection(acts[j], float(sc[j]), float(np.median(sc)), t1 - t0, t2 - t1, t3 - t2)
