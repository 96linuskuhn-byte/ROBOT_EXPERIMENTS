#!/usr/bin/env python3
"""Ersetzt die exakte T-Lage im bildfreien Datensatz durch die Schaetzung des Wahrnehmungsnetzes (aus der Frontkamera).
Danach lernt die Policy nur noch aus dem, was auch im Einsatz verfuegbar waere."""
import glob, math, sys, time
import numpy as np, pyarrow as pa, pyarrow.parquet as pq, torch, torch.nn as nn, torchvision
from PIL import Image
from lerobot.datasets import LeRobotDataset
import percep_train as PT

dev = PT.dev
net = torchvision.models.resnet18(); net.fc = nn.Linear(512, 4)
net.load_state_dict(torch.load("outputs/percep/model_mix.pt", map_location="cpu")); net = net.to(dev).eval()

ds = LeRobotDataset("local/expert_arm_v4", root="datasets/expert_arm_v4")
N = len(ds); est = np.zeros((N, 4), np.float32); exact = np.zeros((N, 3), np.float32); epi = np.zeros(N, int)
t0 = time.time(); B = 64
for i in range(0, N, B):
    its = [ds[j] for j in range(i, min(i + B, N))]
    ims = []
    for it in its:
        im = (it["observation.images.front"].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        ims.append(np.array(Image.fromarray(im).resize((160, 120), Image.BILINEAR)))
    p = PT.predict(net, np.array(ims))
    th = np.arctan2(p[:, 2], p[:, 3])
    est[i:i + len(its)] = np.stack([p[:, 0] * 0.05, p[:, 1] * 0.05, np.cos(th), np.sin(th)], 1)
    for k, it in enumerate(its):
        exact[i + k] = it["observation.environment_state"].numpy(); epi[i + k] = int(it["episode_index"])
    if (i // B) % 50 == 0:
        print(f"{i}/{N} {time.time()-t0:.0f}s", flush=True)
np.savez("outputs/percep/demo_estimates.npz", est=est, exact=exact, ep=epi)

# Fehler der Schaetzung: Trainings- gegen zurueckgehaltene Episoden (gleiche Aufteilung wie beim Training des Netzes)
eps = np.unique(epi); rng = np.random.default_rng(0); rng.shuffle(eps); held = np.isin(epi, eps[:20])
pos = np.hypot(est[:, 0] - exact[:, 0], est[:, 1] - exact[:, 1]) * 1000
da = np.arctan2(est[:, 3], est[:, 2]) - exact[:, 2]; ang = np.degrees(np.abs(np.arctan2(np.sin(da), np.cos(da))))
for name, m in (("80 Trainings-Episoden", ~held), ("20 zurueckgehaltene Episoden", held)):
    print(f"{name:30s} Position Ø {pos[m].mean():.2f} mm, Winkel Ø {ang[m].mean():.2f}°")

for f in sorted(glob.glob("outputs/ds_v4_state/data/**/*.parquet", recursive=True)):
    t = pq.read_table(f); idx = np.array(t["index"].to_pylist())
    col = pa.FixedSizeListArray.from_arrays(pa.array(est[idx].reshape(-1)), 4)
    i = t.schema.get_field_index("observation.environment_state")
    t = t.set_column(i, t.schema.field(i), col)
    pq.write_table(t, f)
print("Datensatz mit geschaetzter Lage gespeichert")
