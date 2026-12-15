#!/usr/bin/env python3
"""Erzeugt Schub-Daten fuer den Weltmodell-Test (free-Modus, ohne Bilder).

Jede Zeile: ein Schub relativ zur T-Lage (T-Koordinaten) und die Lageaenderung des T danach.
    .venv/bin/python worldmodel_data.py <anzahl> <seed> <ausgabe.npz>
"""
import math, sys, time
import numpy as np
import push_t as P
import expert as E

SPEEDS = (0.06, 0.35)


def sample(env, rng):
    while True:
        x = rng.uniform(*P.T_SPAWN_X); y = rng.uniform(*P.T_SPAWN_Y); yaw = rng.uniform(-math.pi, math.pi)
        pose = np.array([x, y, yaw])
        th_rel = rng.uniform(-math.pi, math.pi)
        s = rng.uniform(-0.05, 0.05)
        L = rng.uniform(0.015, 0.09)
        a = rng.uniform(0.052, 0.09)
        v = rng.uniform(*SPEEDS)
        p0, p1 = E.build(pose, yaw + th_rel, s, L, a)
        if E.in_ws(p0) and E.in_ws(p1):
            return pose, (th_rel, s, L, a, v), (p0, p1)


def run(n, seed, out):
    env = P.PushTEnv("free", seed=seed, render=False, vmax=0.25)
    rng = np.random.default_rng(seed)
    X, Y = [], []
    t0 = time.time()
    for i in range(n):
        pose, par, prim = sample(env, rng)
        env.reset(t_pose=pose, tip_xy=prim[0])
        E.run_primitive(env, prim, lambda xy, lift: env.step(xy, lift), slow=par[4])
        end = env.t_pose()
        dw = end[:2] - pose[:2]
        c, s_ = math.cos(pose[2]), math.sin(pose[2])
        dx = c * dw[0] + s_ * dw[1]              # Verschiebung in T-Koordinaten
        dy = -s_ * dw[0] + c * dw[1]
        dth = P.wrap_pi(end[2] - pose[2])
        X.append(par); Y.append((dx, dy, dth))
        if (i + 1) % 500 == 0:
            print(f"{i+1}/{n} {time.time()-t0:.0f}s", flush=True)
    np.savez(out, X=np.array(X), Y=np.array(Y))


if __name__ == "__main__":
    run(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3])
