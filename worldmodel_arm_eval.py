#!/usr/bin/env python3
"""Trainiert das Weltmodell auf Arm-Schueben und misst den Fehler (Test: neue Schuebe, Arm).
Vergleich: (a) altes free-Modell auf Arm-Daten, (b) free-Simulator selbst auf Arm-Daten, (c) neues Arm-Modell."""
import glob, math, time
import numpy as np, torch, torch.nn as nn
import worldmodel_net as W

def conv(Y):
    return np.stack([Y[:, 0] * 1000, Y[:, 1] * 1000, np.degrees(Y[:, 2])], 1).astype(np.float32)

def load(pat):
    d = [np.load(f) for f in sorted(glob.glob(pat))]
    return (np.concatenate([x["X"] for x in d]), conv(np.concatenate([x["Y"] for x in d])),
            conv(np.concatenate([x["Yfree"] for x in d])), np.concatenate([x["pose"] for x in d]))

def report(name, p, y, pose):
    e = p - y; pe = np.hypot(e[:, 0], e[:, 1]); ae = np.abs(e[:, 2])
    edge = (np.abs(pose[:, 1]) > 0.09) | (pose[:, 0] < 0.15) | (pose[:, 0] > 0.26)
    print(f"{name:38s} Pos Ø {pe.mean():5.2f} mm (Median {np.median(pe):5.2f}, 90% {np.percentile(pe,90):5.2f}) | "
          f"Winkel Ø {ae.mean():4.2f}° (90% {np.percentile(ae,90):4.2f}) | Rand: {pe[edge].mean():5.2f} mm / Mitte: {pe[~edge].mean():5.2f} mm")

Xtr, Ytr, _, _ = load("outputs/wm_arm/train_*.npz")
Xte, Yte, YFte, Pte = load("outputs/wm_arm/test_99.npz")
print(f"Train {len(Xtr)} Arm-Schuebe, Test {len(Xte)}; mittlere Verschiebung im Test {np.hypot(Yte[:,0],Yte[:,1]).mean():.1f} mm")
report("free-Simulator (Planungsumgebung)", YFte, Yte, Pte)
report("altes free-Weltmodell", W.WM().predict(Xte), Yte, Pte)
torch.manual_seed(0)
net = W.make_net(); xt, yt = W.feats(Xtr), torch.tensor(Ytr) / W.SCALE
opt = torch.optim.Adam(net.parameters(), 2e-3); epochs = 150
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs); t0 = time.time()
for ep in range(epochs):
    perm = torch.randperm(len(xt))
    for i in range(0, len(xt), 256):
        idx = perm[i:i + 256]
        loss = nn.functional.smooth_l1_loss(net(xt[idx]), yt[idx], beta=0.05)
        opt.zero_grad(); loss.backward(); opt.step()
    sched.step()
net.eval(); torch.save(net.state_dict(), "outputs/wm_arm/model_arm.pt")
with torch.no_grad():
    p = (net(W.feats(Xte)) * W.SCALE).numpy()
print(f"(Training {time.time()-t0:.0f}s)")
report("neues Arm-Weltmodell", p, Yte, Pte)
