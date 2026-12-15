#!/usr/bin/env python3
"""Weltmodell fuer Schuebe: MLP, trainiert auf Einzelschuebe aus dem Simulator (outputs/wm/train_*.npz).
    .venv/bin/python worldmodel_net.py        # trainiert und speichert outputs/wm/model.pt
Eingabe (T-Koordinaten): th_rel, s, L, a, v. Ausgabe: (dx mm, dy mm, dtheta Grad) in T-Koordinaten."""
import math, sys, time
import numpy as np, torch, torch.nn as nn

PATH = "outputs/wm/model.pt"
SCALE = torch.tensor([20.0, 20.0, 15.0])


def make_net(width=256):
    return nn.Sequential(nn.Linear(6, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                         nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 3))


def feats(X):
    X = torch.as_tensor(X, dtype=torch.float32)
    th, s, L, a, v = X.unbind(-1)
    return torch.stack([torch.sin(th), torch.cos(th), s / 0.05, (L - 0.05) / 0.04, (a - 0.07) / 0.02, (v - 0.2) / 0.15], -1)


def train(epochs=150):
    import worldmodel_train as W
    torch.manual_seed(0)
    Xtr, Ytr = W.load("outputs/wm/train_*.npz")
    Xte, Yte = W.load("outputs/wm/test_99.npz")
    net = make_net()
    xt, yt = feats(Xtr), torch.tensor(Ytr) / SCALE
    opt = torch.optim.Adam(net.parameters(), 2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    t0 = time.time()
    for ep in range(epochs):
        perm = torch.randperm(len(xt))
        for i in range(0, len(xt), 256):
            idx = perm[i:i + 256]
            loss = nn.functional.smooth_l1_loss(net(xt[idx]), yt[idx], beta=0.05)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    net.eval()
    torch.save(net.state_dict(), PATH)
    with torch.no_grad():
        p = (net(feats(Xte)) * SCALE).numpy()
    err = p - Yte
    print(f"trainiert ({time.time() - t0:.0f}s), Test: Position Ø {np.hypot(err[:, 0], err[:, 1]).mean():.2f} mm, Winkel Ø {np.abs(err[:, 2]).mean():.2f}°")


class WM:
    def __init__(self, path=PATH):
        self.net = make_net(); self.net.load_state_dict(torch.load(path, map_location="cpu")); self.net.eval()

    def predict(self, X, chunk=200000):
        out = []
        with torch.no_grad():
            for i in range(0, len(X), chunk):
                out.append((self.net(feats(X[i:i + chunk])) * SCALE).numpy())
        return np.concatenate(out)


if __name__ == "__main__":
    train()
