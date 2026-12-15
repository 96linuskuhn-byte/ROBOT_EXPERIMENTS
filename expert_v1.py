#!/usr/bin/env python3
"""Skript-Experte fuer Push-T: erzeugt Demos ohne Mensch.

Idee: Der Experte plant "Schiebe-Primitive" (Stab hebt ab, faehrt hinter das T, senkt sich, schiebt ein
Stueck, hebt wieder ab). Fuer jede Entscheidung werden viele zufaellige Primitive in einer Kopie der
Simulation (free-Modus, schnell) durchprobiert; ausgefuehrt wird das mit dem kleinsten Fehler zum Ziel.
Die Primitive laufen dann in der echten Umgebung (free oder arm) durch Session.tick und werden dabei aufgenommen.

    .venv/bin/python expert.py --mode free --episodes 20 --no-record       # nur Erfolgsquote testen
    .venv/bin/python expert.py --mode arm --episodes 50 --dataset-root datasets/expert_arm
"""
from __future__ import annotations

import argparse
import math
import time

import mujoco
import numpy as np

import push_t as P

VMAX = 0.35
APPROACH = 0.07      # Abstand des Startpunkts hinter dem T-Schwerpunkt (ausserhalb des T)
LENGTHS = (0.05, 0.07, 0.09)


def cost(pose):
    pe = math.hypot(pose[0] - P.GOAL[0], pose[1] - P.GOAL[1])
    ae = abs(P.wrap_pi(pose[2] - P.GOAL[2]))
    return pe / 0.05 + ae / 0.8


def in_ws(p):
    # etwas enger als der Arbeitsbereich: am Rand erreicht der Arm die Punkte nicht mehr genau (siehe Reichweitentest)
    return 0.145 <= p[0] <= 0.28 and -0.118 <= p[1] <= 0.118


def run_primitive(env, prim, step_fn, max_steps=400):
    """Fuehrt ein Primitiv aus. step_fn(target_xy, lift) macht einen Regelschritt in env."""
    p0, p1 = prim
    cur = env.tip_pos()[:2].copy()
    wps = [(cur, True), (p0, True), (p0, False), (p1, False), (p1, True)]
    n = 0
    for xy, lift in wps:
        zt = P.LIFT_Z if lift else P.TIP_Z
        for _ in range(80):
            step_fn(xy, lift)
            n += 1
            tip = env.tip_pos()
            if np.linalg.norm(tip[:2] - xy) < 0.005 and abs(tip[2] - zt) < 0.006:
                break
        if n > max_steps:
            break
    return n


class Planner:
    def __init__(self, seed=0, n_cand=40, vmax=0.25):
        self.env = P.PushTEnv("free", seed=seed, render=False, vmax=vmax)
        self.rng = np.random.default_rng(seed)
        self.snap = mujoco.MjData(self.env.model)
        self.n_cand = n_cand

    def _save(self):
        mujoco.mj_copyData(self.snap, self.env.model, self.env.data)
        return self.env.cmd.copy(), self.env.cmd_z

    def _restore(self, st):
        mujoco.mj_copyData(self.env.data, self.env.model, self.snap)
        self.env.cmd, self.env.cmd_z = st[0].copy(), st[1]

    def sample(self, pose):
        th = self.rng.uniform(-math.pi, math.pi)
        d = np.array([math.cos(th), math.sin(th)])
        perp = np.array([-d[1], d[0]])
        s = self.rng.uniform(-0.04, 0.04)
        L = self.rng.choice(LENGTHS)
        p0 = pose[:2] + s * perp - APPROACH * d
        p1 = p0 + (APPROACH + L - 0.04) * d
        return p0, p1

    def plan(self, tip_xy, t_pose, n=None):
        env = self.env
        env.reset(t_pose=tuple(t_pose), tip_xy=tuple(tip_xy))
        st = self._save()
        best, best_c = None, 1e9
        for _ in range(n or self.n_cand):
            p0, p1 = self.sample(t_pose)
            if not (in_ws(p0) and in_ws(p1)):
                continue
            self._restore(st)
            run_primitive(env, (p0, p1), lambda xy, lift: env.step(xy, lift))
            c = cost(env.t_pose())
            # Stab nicht auf dem T absetzen lassen etc. wird durch die Simulation selbst bestraft
            if c < best_c:
                best, best_c = (p0, p1), c
        return best, best_c


def run_episode(env, sess, planner, max_prims=40, max_steps=1200, verbose=False):
    """Eine Episode mit dem Experten. sess.recording muss aktiv sein (oder rec=None)."""
    for k in range(max_prims):
        mt = env.metrics()
        if mt["success"]:
            break
        pose = env.t_pose()
        prim, c = planner.plan(env.tip_pos()[:2], pose)
        if prim is None or c > cost(pose) - 0.02:      # kein Gewinn: einmal gruendlicher suchen
            prim2, c2 = planner.plan(env.tip_pos()[:2], pose, n=4 * planner.n_cand)
            if prim2 is not None and (prim is None or c2 < c):
                prim, c = prim2, c2
        if prim is None:
            continue

        def step_fn(xy, lift, sess=sess):
            sess.lift = lift
            sess.tick([], target=np.asarray(xy, float))

        run_primitive(env, prim, step_fn)
        if verbose:
            print(f"  primitiv {k}: kosten {cost(pose):.2f} -> geplant {c:.2f} -> real {cost(env.t_pose()):.2f}")
        if not sess.recording and sess.rec is not None:
            return          # Auto-Ende (Erfolg) oder Zeitlimit hat die Episode schon gespeichert
        if sess.steps >= max_steps:
            break
    # Erfolg halten, damit die Aufnahme (Auto-Ende nach `auto_end_hold` Erfolgsschritten) speichert
    for _ in range(sess.auto_end_hold + 5):
        if not sess.recording or not env.metrics()["success"]:
            break
        sess.lift = True
        sess.tick([], target=env.tip_pos()[:2].copy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["free", "arm"], default="free")
    ap.add_argument("--episodes", type=int, default=10, help="Anzahl ERFOLGREICHER Episoden (bei Aufnahme)")
    ap.add_argument("--max-attempts", type=int, default=0, help="max. Versuche (0 = 3x episodes)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cands", type=int, default=40)
    ap.add_argument("--no-record", action="store_true")
    ap.add_argument("--dataset-root", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()

    env = P.PushTEnv(a.mode, seed=a.seed, render=not a.no_record, vmax=VMAX)   # Experte darf schneller fahren
    rec = None
    if not a.no_record:
        root = a.dataset_root or str(P.HERE / "datasets" / f"expert_{a.mode}")
        rec = P.Recorder(env, root, f"local/expert_{a.mode}", "tip_xy", a.resume)
    sess = P.Session(env, rec, max_steps=10**9, render_idle=False)
    planner = Planner(a.seed, a.cands, VMAX)
    tries, ok, t0 = 0, 0, time.time()
    max_tries = a.max_attempts or 3 * a.episodes
    while ok < a.episodes and tries < max_tries:
        tries += 1
        sess.new_scene()
        if rec is not None:
            sess.recording, sess.steps, sess.succ_run = True, 0, 0
        else:
            sess.steps, sess.succ_run = 0, 0
        run_episode(env, sess, planner, verbose=a.verbose)
        mt = env.metrics()
        if rec is None:
            ok += mt["success"]
            print(f"Versuch {tries}: success={mt['success']} pos={mt['pos_err'] * 100:.1f}cm ang={math.degrees(mt['ang_err']):.0f}°"
                  f"  [{time.time() - t0:.0f}s]", flush=True)
            continue
        if sess.recording:               # nicht erfolgreich beendet -> verwerfen
            sess.stop(save=False, reason="Experte erfolglos")
        elif mt["success"] or sess.saved > ok:
            ok = sess.saved
        print(f"Versuch {tries}: gespeicherte Erfolgs-Episoden {sess.saved}/{a.episodes}  [{time.time() - t0:.0f}s]", flush=True)
    if rec is not None:
        rec.close()
    print(f"fertig: {ok} Erfolge in {tries} Versuchen, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
