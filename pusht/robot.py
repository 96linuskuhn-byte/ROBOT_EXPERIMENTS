"""Roboter-Schnittstelle. Am echten Aufbau kommt eine Klasse dazu, die dieselben zwei Methoden anbietet."""
import numpy as np

import push_t as P
from pusht.types import Obs


class Robot:
    def reset(self) -> Obs:
        raise NotImplementedError

    def act(self, xy, lift: bool) -> Obs:
        raise NotImplementedError


class SimRobot(Robot):
    def __init__(self, env: P.PushTEnv):
        self.env = env

    def _obs(self, o) -> Obs:
        return Obs(state=o["state"], tip=o["tip"], front=o.get("front"), wrist=o.get("wrist"), truth=o["t_pose"], metrics=o["metrics"])

    def reset(self) -> Obs:
        return self._obs(self.env.reset())

    def act(self, xy, lift) -> Obs:
        return self._obs(self.env.step(np.asarray(xy, float), lift=bool(lift))[0])
