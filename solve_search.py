#!/usr/bin/env python3
"""Gibt es fuer die zwei Fehlschlag-Lagen (hard[14], hard2[15]) irgendeine Loesung mit dem Arm?
Viele Seeds, ein Planer pro Prozess:  <v4|v2> <anzahl_seeds> <ausgabe.jsonl>   (Einstellungen per Umgebungsvariable)"""
import json, math, sys, time
import numpy as np
import push_t as P
import expert as E

kind, n_seeds, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
POSES = {"hard14": tuple(json.load(open("outputs/hard20.json"))[14]), "hard2_15": tuple(json.load(open("outputs/hard20b.json"))[15])}
env = P.PushTEnv("arm", seed=777, render=False, vmax=E.VMAX); env.random_tip = True
sess = P.Session(env, None, max_steps=10**9, auto_end_hold=10**9, render_idle=False)
f = open(out, "a"); t0 = time.time()
import os
RUN = E.run_episode
if kind == "v4" and os.environ.get("STALL", "value") == "value":
    import expert_v4; RUN = expert_v4.run_episode_v4
for seed in range(1000, 1000 + n_seeds):
    if kind == "v4":
        import expert_v4; planner = expert_v4.PlannerV4(seed, 300, E.VMAX)
    else:
        import expert_v2; planner = expert_v2.PlannerV2(seed, 300, E.VMAX)
    for name, pose in POSES.items():
        sess.new_scene(); env.reset(t_pose=pose); sess.steps, sess.succ_run = 0, 0
        RUN(env, sess, planner)
        mt = env.metrics()
        f.write(json.dumps(dict(pose=name, seed=seed, ok=bool(mt["success"]), pos=mt["pos_err"] * 100, ang=math.degrees(mt["ang_err"]), steps=env.n_steps)) + "\n"); f.flush()
print("fertig", round(time.time() - t0), "s")
