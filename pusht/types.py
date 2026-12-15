"""Gemeinsame Datentypen."""
import math
from dataclasses import dataclass

import numpy as np

import push_t as P

MID_LIFT = (P.TIP_Z + P.LIFT_Z) / 2      # Spitzenhoehe, ab der "Stab oben" gilt


@dataclass
class Obs:
    """Beobachtung. Echt gibt es nur state, tip und front; truth/metrics stammen aus dem Simulator und dienen der Auswertung."""
    state: np.ndarray                       # Gelenkwinkel
    tip: np.ndarray                         # Stabspitze (x, y, z)
    front: np.ndarray | None = None         # Frontkamerabild (H, W, 3) uint8
    wrist: np.ndarray | None = None
    truth: np.ndarray | None = None         # exakte T-Lage (x, y, yaw), nur Simulator
    metrics: dict | None = None             # nur Simulator


def pose4(x, y, yaw):
    """T-Lage als (x, y, cos, sin) float32 -- das Format, das die Policy sieht."""
    return np.array([x, y, math.cos(yaw), math.sin(yaw)], np.float32)
