#!/usr/bin/env python3
"""Sammelt Zustaende aus Policy-Laeufen (Kette Bild -> Wahrnehmung -> Policy) als Startpunkte fuer die Experten-Uebernahme.
    .venv/bin/python dagger_collect.py <ckpt> <ausgabe.json> --episodes 75 --seed 3000
Fehlschlaege: alle 40 Schritte ein Zustand (Schritt 40, 80, ...). Erfolge: ein Zustand bei Schritt 40, falls noch nicht fertig.
Gespeichert wird je Zustand die T-Lage (x, y, yaw) und die Stabspitze (x, y)."""
import argparse, json, math, time
import numpy as np, torch
import push_t as P
from eval_policy import load
from eval_chain import load_percep, perceive

ap = argparse.ArgumentParser()
ap.add_argument("ckpt"); ap.add_argument("out")
ap.add_argument("--episodes", type=int, default=75); ap.add_argument("--seed", type=int, default=3000)
ap.add_argument("--max-steps", type=int, default=400); ap.add_argument("--every", type=int, default=40)
a = ap.parse_args()
cfg, policy, pre, post = load(a.ckpt, 10)
net = load_percep()
env = P.PushTEnv("arm", seed=a.seed, vmax=0.35)
snaps, ok, t0 = [], 0, time.time()
for ep in range(a.episodes):
    obs = env.reset(); policy.reset(); hold = 0; cand = []
    for k in range(a.max_steps):
        pose, _ = perceive(net, obs["front"])
        batch = {"observation.state": torch.from_numpy(obs["state"])[None], "observation.environment_state": torch.from_numpy(pose)[None]}
        with torch.no_grad():
            act = post(policy.select_action(pre(batch))).squeeze().cpu().numpy()
        obs, _ = env.step(act[:2], lift=bool(act[2] > (P.TIP_Z + P.LIFT_Z) / 2))
        mt = obs["metrics"]
        hold = hold + 1 if mt["success"] else 0
        if (k + 1) % a.every == 0 and not mt["success"]:
            tp = env.t_pose(); tip = env.tip_pos()[:2]
            cand.append(dict(ep=ep, step=k + 1, t=[float(tp[0]), float(tp[1]), float(tp[2])], tip=[float(tip[0]), float(tip[1])],
                             pos_err=float(mt["pos_err"]), ang_err=float(mt["ang_err"])))
        if hold >= 10:
            break
    success = hold >= 10; ok += success
    for c in (cand[:1] if success else cand):
        c.update(seed=a.seed, policy_success=bool(success)); snaps.append(c)
    print(f"Episode {ep}: {'OK' if success else 'FEHL'} Zustaende {len(cand[:1] if success else cand)}  gesamt {len(snaps)}  [{time.time()-t0:.0f}s]", flush=True)
    json.dump(snaps, open(a.out, "w"))
print(f"fertig: {ok}/{a.episodes} Erfolge, {len(snaps)} Zustaende")
