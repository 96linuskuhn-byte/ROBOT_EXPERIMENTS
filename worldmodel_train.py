#!/usr/bin/env python3
"""Kleiner Weltmodell-Test: lernt ein MLP die Kontaktphysik des Schubs?
Eingabe (T-Koordinaten): Schubrichtung relativ zum T, seitlicher Versatz, Laenge, Anfahrabstand, Schubtempo.
Ausgabe: Lageaenderung des T (dx, dy in mm, dtheta in Grad)."""
import glob, math, time
import numpy as np, torch, torch.nn as nn

torch.manual_seed(0)
dev = "cpu"


def feats(X):
    th, s, L, a, v = X.T
    return np.stack([np.sin(th), np.cos(th), s / 0.05, (L - 0.05) / 0.04, (a - 0.07) / 0.02, (v - 0.2) / 0.15], 1).astype(np.float32)


def load(pattern):
    xs, ys = [], []
    for f in sorted(glob.glob(pattern)):
        d = np.load(f); xs.append(d["X"]); ys.append(d["Y"])
    X, Y = np.concatenate(xs), np.concatenate(ys)
    Y = np.stack([Y[:, 0] * 1000, Y[:, 1] * 1000, np.degrees(Y[:, 2])], 1).astype(np.float32)   # mm, mm, Grad
    return X, Y


def train(Xtr, Ytr, epochs=300, width=256):
    net = nn.Sequential(nn.Linear(6, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                        nn.Linear(width, width), nn.SiLU(), nn.Linear(width, 3))
    scale = torch.tensor([20.0, 20.0, 15.0])
    xt, yt = torch.tensor(feats(Xtr)), torch.tensor(Ytr) / scale
    opt = torch.optim.Adam(net.parameters(), 2e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    n = len(xt)
    for ep in range(epochs):
        perm = torch.randperm(n)
        for i in range(0, n, 256):
            idx = perm[i:i + 256]
            loss = nn.functional.smooth_l1_loss(net(xt[idx]), yt[idx], beta=0.05)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    net.eval()
    return lambda X: (net(torch.tensor(feats(X))) * scale).detach().numpy()


def report(name, pred, Y, X):
    err = pred - Y
    pos = np.hypot(err[:, 0], err[:, 1]); ang = np.abs(err[:, 2])
    mov = np.hypot(Y[:, 0], Y[:, 1])
    print(f"{name:28s} Position: Ø {pos.mean():5.2f} mm  Median {np.median(pos):5.2f}  90% {np.percentile(pos,90):5.2f} | Winkel: Ø {ang.mean():5.2f}°  Median {np.median(ang):5.2f}  90% {np.percentile(ang,90):5.2f}")
    return pos, ang, mov


if __name__ == "__main__":
    Xtr, Ytr = load("outputs/wm/train_*.npz")
    Xte, Yte = load("outputs/wm/test_99.npz")
    mov = np.hypot(Yte[:, 0], Yte[:, 1])
    print(f"Train {len(Xtr)}, Test {len(Xte)}; echte Verschiebung im Test: Median {np.median(mov):.1f} mm, 90% {np.percentile(mov,90):.1f} mm; Winkel Ø {np.abs(Yte[:,2]).mean():.1f}°")
    print("--- Grundlinien (ohne Lernen) ---")
    report("T bewegt sich nicht", np.zeros_like(Yte), Yte, Xte)
    report("Mittelwert der Trainingsdaten", np.tile(Ytr.mean(0), (len(Yte), 1)), Yte, Xte)
    print("--- gelerntes Modell, Menge der Trainingsdaten ---")
    best = None
    for n in (2000, 10000, 40000):
        t0 = time.time()
        f = train(Xtr[:n], Ytr[:n], epochs=300 if n < 40000 else 150)
        r = report(f"MLP mit {n} Schuebe ({time.time()-t0:.0f}s)", f(Xte), Yte, Xte)
        best = (f, r)
    pos, ang, mov = best[1]
    print("--- bestes Modell, Fehler nach Groesse der echten Verschiebung ---")
    for lo, hi in ((0, 3), (3, 10), (10, 25), (25, 1000)):
        m = (mov >= lo) & (mov < hi)
        print(f"Verschiebung {lo:3d}-{hi if hi<1000 else '+':>4} mm  (n={m.sum():4d}): Positionsfehler Ø {pos[m].mean():5.2f} mm, Winkelfehler Ø {ang[m].mean():5.2f}°")
    print("--- bestes Modell, Feinschuebe (L<3 cm, Tempo<0.12 m/s) ---")
    m = (Xte[:, 2] < 0.03) & (Xte[:, 4] < 0.12)
    print(f"n={m.sum()}: echte Verschiebung Ø {mov[m].mean():.1f} mm; Fehler Position Ø {pos[m].mean():.2f} mm, Winkel Ø {ang[m].mean():.2f}°")
