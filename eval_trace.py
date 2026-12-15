#!/usr/bin/env python3
"""Wie eval_chain.py, aber protokolliert je Schritt Positionsfehler, Winkelfehler, Erfolgsflag und Stab-Aktion in eine .npz.
    .venv/bin/python eval_trace.py <ckpt> <ausgabe.npz> [--episodes 30] [--pose perceived|exact]"""
import argparse, math
import numpy as np, torch
import push_t as P
from eval_policy import load
from eval_chain import load_percep, perceive

ap = argparse.ArgumentParser()
ap.add_argument("ckpt"); ap.add_argument("out"); ap.add_argument("--episodes", type=int, default=30)
ap.add_argument("--max-steps", type=int, default=400); ap.add_argument("--seed", type=int, default=2000)
ap.add_argument("--pose", default="perceived", choices=["perceived", "exact"]); ap.add_argument("--ddim-steps", type=int, default=10)
a = ap.parse_args()
cfg, policy, pre, post = load(a.ckpt, a.ddim_steps)
net = load_percep()
env = P.PushTEnv("arm", seed=a.seed, vmax=0.35)
rows = []
for ep in range(a.episodes):
    obs = env.reset(); policy.reset(); hold = 0
    for k in range(a.max_steps):
        tp = obs["t_pose"]
        if a.pose == "perceived":
            pose, th = perceive(net, obs["front"])
        else:
            pose = np.array([tp[0], tp[1], math.cos(tp[2]), math.sin(tp[2])], np.float32)
        batch = {"observation.state": torch.from_numpy(obs["state"])[None], "observation.environment_state": torch.from_numpy(pose)[None]}
        with torch.no_grad():
            act = post(policy.select_action(pre(batch))).squeeze().cpu().numpy()
        tip0 = env.tip_pos()[:2].copy()
        obs, _ = env.step(act[:2], lift=bool(act[2] > (P.TIP_Z + P.LIFT_Z) / 2))
        mt = obs["metrics"]
        tip = env.tip_pos()
        rows.append((ep, k, mt["pos_err"], mt["ang_err"], float(mt["success"]), float(act[2]), float(np.hypot(*(tip[:2] - tip0))), obs["t_pose"][0], obs["t_pose"][1]))
        hold = hold + 1 if mt["success"] else 0
        if hold >= 10:
            break
    print(f"Episode {ep}: {'OK' if hold >= 10 else 'FEHL'} Schritte {k+1}", flush=True)
np.savez(a.out, rows=np.array(rows))
