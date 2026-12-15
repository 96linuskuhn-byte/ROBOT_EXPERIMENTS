#!/usr/bin/env python3
"""Schub-Daten MIT Arm (wie worldmodel_data.py, aber Arm-Modus: der Stab hängt am SO-101).
Zusaetzlich wird jeder Schub im free-Modus aus derselben Lage simuliert (Spalte Yfree), damit
Arm und Planungsmodell direkt vergleichbar sind. T-Lagen breiter als im Training des free-Modells.
    .venv/bin/python worldmodel_data_arm.py <anzahl> <seed> <ausgabe.npz>
"""
import math, sys, time
import numpy as np
import push_t as P
import expert as E

SPEEDS = (0.06, 0.35)


def sample(rng):
    while True:
        x = rng.uniform(0.12, 0.29); y = rng.uniform(-0.13, 0.13); yaw = rng.uniform(-math.pi, math.pi)
        pose = np.array([x, y, yaw])
        th_rel = rng.uniform(-math.pi, math.pi)
        s = rng.uniform(-0.05, 0.05); L = rng.uniform(0.015, 0.09)
        a = rng.uniform(0.052, 0.09); v = rng.uniform(*SPEEDS)
        p0, p1 = E.build(pose, yaw + th_rel, s, L, a)
        if E.in_ws(p0) and E.in_ws(p1):
            return pose, (th_rel, s, L, a, v), (p0, p1)


def delta(pose, end):
    dw = end[:2] - pose[:2]
    c, s_ = math.cos(pose[2]), math.sin(pose[2])
    return (c * dw[0] + s_ * dw[1], -s_ * dw[0] + c * dw[1], P.wrap_pi(end[2] - pose[2]))


def run(n, seed, out):
    env = P.PushTEnv("arm", seed=seed, render=False, vmax=E.VMAX); env.random_tip = True
    sess = P.Session(env, None, max_steps=10**9, auto_end_hold=10**9, render_idle=False)
    F = P.PushTEnv("free", seed=seed, render=False, vmax=E.VMAX)
    rng = np.random.default_rng(seed)
    X, Y, YF, POSE = [], [], [], []
    t0 = time.time()

    def step_fn(xy, lift):
        sess.lift = lift
        sess.tick([], target=np.asarray(xy, float))

    for i in range(n):
        pose, par, prim = sample(rng)
        sess.new_scene(); env.reset(t_pose=pose); sess.steps, sess.succ_run = 0, 0
        F.reset(t_pose=tuple(pose), tip_xy=tuple(env.tip_pos()[:2]))
        E.run_primitive(F, prim, lambda xy, lift: F.step(xy, lift), slow=par[4])
        yf = delta(pose, np.array(F.t_pose()))
        E.run_primitive(env, prim, step_fn, slow=par[4])
        X.append(par); Y.append(delta(pose, np.array(env.t_pose()))); YF.append(yf); POSE.append(pose)
        if (i + 1) % 100 == 0:
            print(f"{i+1}/{n} {time.time()-t0:.0f}s", flush=True)
            np.savez(out, X=np.array(X), Y=np.array(Y), Yfree=np.array(YF), pose=np.array(POSE))
    np.savez(out, X=np.array(X), Y=np.array(Y), Yfree=np.array(YF), pose=np.array(POSE))


if __name__ == "__main__":
    run(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
