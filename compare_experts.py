#!/usr/bin/env python3
"""Vergleich der Experten: .venv/bin/python compare_experts.py <old|v2> <rand|hard> <free|arm> [anzahl]
Alle Laeufe starten von denselben Lagen; Ausgabe: Erfolg, Endfehler, Schubzahl, Schritte, Zeit."""
import json, math, sys, time
import numpy as np
import push_t as P
import expert as E

which, sett, mode = sys.argv[1:4]
n = int(sys.argv[4]) if len(sys.argv) > 4 else 20
env = P.PushTEnv(mode, seed=777, render=False, vmax=E.VMAX); env.random_tip = True
if sett == "hard":
    poses = [tuple(p) for p in json.load(open("outputs/hard20.json"))][:n]
elif sett == "hard2":
    poses = [tuple(p) for p in json.load(open("outputs/hard20b.json"))][:n]
else:
    rng = np.random.default_rng(777)
    poses = []
    while len(poses) < n:
        x, y, th = rng.uniform(*P.T_SPAWN_X), rng.uniform(*P.T_SPAWN_Y), rng.uniform(-math.pi, math.pi)
        if math.hypot(x - P.GOAL[0], y - P.GOAL[1]) > 0.05 or abs(P.wrap_pi(th - P.GOAL[2])) > 0.8:
            poses.append((x, y, th))
sess = P.Session(env, None, max_steps=10**9, auto_end_hold=10**9, render_idle=False)
if which == "v2":
    import expert_v2
    import os
    planner = expert_v2.PlannerV2(int(os.environ.get("SEED", 7)), 300, E.VMAX)
elif which == "v4":
    import expert_v4, os
    planner = expert_v4.PlannerV4(int(os.environ.get("SEED", 7)), 300, E.VMAX)
elif which == "v3":
    import expert_v3, os
    planner = expert_v3.PlannerV3(int(os.environ.get("SEED", 7)), 300, E.VMAX)
else:
    planner = E.Planner(7, 300, E.VMAX)
import os
RUN = E.run_episode
if which == "v4" and os.environ.get("STALL", "value") == "value":
    RUN = expert_v4.run_episode_v4
count = [0]
orig = E.run_primitive
def counting(*a, **k):
    if getattr(a[2], "__name__", "") == "step_fn":
        count[0] += 1
    return orig(*a, **k)
E.run_primitive = counting
rows, ends, t0 = [], [], time.time()
for i, pose in enumerate(poses):
    sess.new_scene(); env.reset(t_pose=pose); sess.steps, sess.succ_run = 0, 0
    count[0] = 0; t1 = time.time()
    RUN(env, sess, planner)
    mt = env.metrics()
    ends.append((list(map(float, pose)), [float(x) for x in env.t_pose()], bool(mt["success"])))
    rows.append((bool(mt["success"]), mt["pos_err"] * 100, math.degrees(mt["ang_err"]), count[0], env.n_steps, time.time() - t1))
    print(f"{i:2d}: {'OK  ' if rows[-1][0] else 'FEHL'} {rows[-1][1]:.2f}cm {rows[-1][2]:.1f}°  Schuebe={rows[-1][3]:2d} Schritte={rows[-1][4]:4d} {rows[-1][5]:.1f}s", flush=True)
r = np.array(rows, float); ok = r[:, 0] > 0
print(f"\n{which}/{sett}/{mode}: Erfolg {int(ok.sum())}/{len(r)} | Erfolge: Endfehler Ø {r[ok, 1].mean() if ok.any() else float('nan'):.2f} cm / {r[ok, 2].mean() if ok.any() else float('nan'):.1f}°, "
      f"Schuebe Ø {r[ok, 3].mean() if ok.any() else float('nan'):.1f}, Schritte Ø {r[ok, 4].mean() if ok.any() else float('nan'):.0f} | Zeit/Episode Ø {r[:, 5].mean():.1f}s (gesamt {time.time() - t0:.0f}s)")

import os
if os.environ.get("SAVE_POSES"):
    json.dump(ends, open(os.environ["SAVE_POSES"], "w"))
