#!/usr/bin/env python3
"""Probe: Steckt die T-Lage in den Bildzahlen der trainierten Policy?

Die Bildverarbeiter der Policy (je ein ResNet18 pro Kamera) liefern pro Bild 64 Zahlen. Darauf wird ein kleines
Netz trainiert, das die T-Lage (aus dem Datensatz, nie Teil des Policy-Trainings) ablesen soll. Das Policy-Netz selbst
bleibt unveraendert.   .venv/bin/python probe_policy.py <checkpoint> [--stride 3]"""
import argparse, math, time
import numpy as np, torch, torch.nn as nn
from lerobot.datasets import LeRobotDataset
import eval_policy as E

ap = argparse.ArgumentParser()
ap.add_argument("ckpt"); ap.add_argument("--root", default="datasets/expert_arm_v4")
ap.add_argument("--repo", default="local/expert_arm_v4"); ap.add_argument("--stride", type=int, default=3)
ap.add_argument("--out", default="outputs/probe_feats.npz")
a = ap.parse_args()

cfg, policy, pre, post = E.load(a.ckpt)
enc = policy.diffusion.rgb_encoder
dev = next(policy.parameters()).device
ds = LeRobotDataset(a.repo, root=a.root)
idx = list(range(0, len(ds), a.stride))
print(f"{len(idx)} von {len(ds)} Frames", flush=True)

F, S, T, EP = [], [], [], []
t0 = time.time()
B = 64
for i in range(0, len(idx), B):
    items = [ds[j] for j in idx[i:i + B]]
    front = torch.stack([it["observation.images.front"] for it in items])
    wrist = torch.stack([it["observation.images.wrist"] for it in items])
    state = torch.stack([it["observation.state"] for it in items])
    batch = pre({"observation.images.front": front, "observation.images.wrist": wrist, "observation.state": state})
    with torch.no_grad():
        f = enc[0](batch["observation.images.front"].to(dev)).cpu()   # Reihenfolge der Kameras wie in der Konfiguration
        w = enc[1](batch["observation.images.wrist"].to(dev)).cpu()
    F.append(torch.cat([f, w], 1).numpy()); S.append(state.numpy())
    T.append(torch.stack([it["observation.environment_state"] for it in items]).numpy())
    EP.append(np.array([int(it["episode_index"]) for it in items]))
    if (i // B) % 20 == 0:
        print(f"  {i}/{len(idx)}  {time.time()-t0:.0f}s", flush=True)
np.savez(a.out, F=np.concatenate(F), S=np.concatenate(S), T=np.concatenate(T), EP=np.concatenate(EP),
         order=np.array(list(cfg.image_features.keys())))
print("Features gespeichert", flush=True)
