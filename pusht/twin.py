"""Zwilling: spielt Aktionsfolgen voraus und liefert die T-Lage danach."""
import math

import numpy as np
import mujoco

import push_t as P
from pusht.types import Obs, MID_LIFT


def rollout(env: P.PushTEnv, snap_data, actions) -> np.ndarray:
    """Spielt jede der N Folgen (K Schritte) ab dem gesicherten Zustand vor und stellt ihn danach wieder her. -> (N, 3) T-Lagen."""
    saved = (env.cmd.copy(), float(env.cmd_z), np.array(env.q_ik, float), int(env.n_steps), env.render_obs)
    env.render_obs = False
    out = np.zeros((len(actions), 3))
    try:
        for i, chunk in enumerate(actions):
            for a in chunk:
                env.step(a[:2], lift=bool(a[2] > MID_LIFT))
            out[i] = env.t_pose()
            mujoco.mj_copyData(env.data, env.model, snap_data)
            env.cmd, env.cmd_z, env.q_ik, env.n_steps = saved[0].copy(), saved[1], saved[2].copy(), saved[3]
    finally:
        env.render_obs = saved[4]
    return out


class Twin:
    def evaluate(self, obs: Obs, pose: np.ndarray, actions: np.ndarray) -> np.ndarray:
        """actions (N, K, 3) -> T-Lagen (N, 3) nach den K Schritten"""
        raise NotImplementedError


class SnapshotTwin(Twin):
    """Spielt im Simulator selbst vor (sichern/zuruecksetzen). Orakel: exakter Zustand, exakt dieselbe Physik."""
    def __init__(self, env: P.PushTEnv):
        self.env, self.snap = env, mujoco.MjData(env.model)

    def evaluate(self, obs, pose, actions):
        mujoco.mj_copyData(self.snap, self.env.model, self.env.data)
        return rollout(self.env, self.snap, actions)


class SyncedTwin(Twin):
    """Eigener Simulator neben dem Roboter. Vor jeder Auswahl wird er aus der Beobachtung gestellt (Spitzenlage aus den Gelenkwinkeln,
    T-Lage aus der Lageschaetzung). So arbeitet ein digitaler Zwilling am echten Aufbau: er kennt nur, was gemessen wird."""
    def __init__(self, env: P.PushTEnv | None = None):
        self.env = env or P.PushTEnv("arm", seed=0, vmax=0.35, render=False)
        self.snap = mujoco.MjData(self.env.model)

    def evaluate(self, obs, pose, actions):
        env = self.env
        env.reset(t_pose=(float(pose[0]), float(pose[1]), math.atan2(float(pose[3]), float(pose[2]))),
                  tip_xy=(float(obs.tip[0]), float(obs.tip[1])))
        mujoco.mj_copyData(self.snap, env.model, env.data)
        return rollout(env, self.snap, actions)
