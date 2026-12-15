#!/usr/bin/env python3
"""Karte des loesbaren Gebiets: Der Experte (Arm-Modus, ohne Rendern) startet von T-Lagen auf einem Raster.
Aufruf: solvable_scan.py <shard> <n_shards>   -> outputs/solv/scan_<shard>.jsonl"""
import json, math, sys, time
import numpy as np
import push_t as P
import expert as E

shard, nsh = int(sys.argv[1]), int(sys.argv[2])
XS = np.round(np.arange(0.09, 0.331, 0.03), 3)
YS = np.round(np.arange(-0.15, 0.151, 0.03), 3)
cells = [(i, j) for i in range(len(XS)) for j in range(len(YS))]
env = P.PushTEnv("arm", seed=100 + shard, render=False, vmax=E.VMAX); env.random_tip = True
sess = P.Session(env, None, max_steps=10**9, auto_end_hold=10**9, render_idle=False)
planner = E.Planner(100 + shard, 300, E.VMAX)
out = open(f"outputs/solv/scan_{shard}.jsonl", "a")
t0 = time.time()
for n, (i, j) in enumerate(cells):
    if n % nsh != shard:
        continue
    rng = np.random.default_rng(1000 * i + j)
    for yaw in rng.uniform(-math.pi, math.pi, 2):
        x, y = float(XS[i]), float(YS[j])
        sess.new_scene(); env.reset(t_pose=(x, y, float(yaw))); sess.steps, sess.succ_run = 0, 0
        try:
            E.run_episode(env, sess, planner)
            mt = env.metrics(); ok, pe, ae = bool(mt["success"]), mt["pos_err"] * 100, math.degrees(mt["ang_err"])
        except Exception as ex:
            ok, pe, ae = False, -1.0, -1.0
        out.write(json.dumps(dict(x=x, y=y, yaw=float(yaw), ok=ok, pos=pe, ang=ae)) + "\n"); out.flush()
    print(f"Zelle {n}/{len(cells)} x={XS[i]:.2f} y={YS[j]:+.2f}  [{time.time()-t0:.0f}s]", flush=True)
