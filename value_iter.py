#!/usr/bin/env python3
"""Wertfunktion V(x, y, yaw) ueber das Arm-Weltmodell (Value Iteration).
V = erwartete Zahl von Schuebe bis zum Ziel, wenn man immer den besten Schub waehlt. Ziel: Position <= 1 cm, Winkel <= 10 Grad.
Zustaende: T-Lage auf einem Raster (1 cm, 1 cm, 10 Grad). Aktionen: je Zustand K zufaellige Schuebe (wie im Planer
gesampelt), ihre Wirkung sagt das Arm-Weltmodell voraus. Schuebe, deren Anfahr- oder Endpunkt ausserhalb des
Arbeitsbereichs liegen, gibt es nicht -> Sackgassen bekommen automatisch hohe Werte. T ausserhalb des Rasters = verloren.
Modellunsicherheit: der Wert des Folgezustands wird ueber kleine Verschiebungen (+-3 mm, +-2 Grad) gemittelt.
    .venv/bin/python value_iter.py [K] [Iterationen]     -> outputs/value/V_arm.npy"""
import math, os, sys, time
import numpy as np
import expert as E
import expert_v2 as X
from worldmodel_net import WM

GX = np.round(np.arange(0.10, 0.3201, 0.01), 3); GY = np.round(np.arange(-0.16, 0.1601, 0.01), 3)
NA = 36; DA = 2 * math.pi / NA
V_BIG = 25.0
ROBUST = int(os.environ.get("ROBUST", 0))      # 0: Mittel ueber kleine Verschiebungen; 1: Mischung mit Worst-Case ueber grosse; 2: nur Worst-Case
OFFS_LARGE = np.array([[0, 0, 0], [0.01, 0, 0], [-0.01, 0, 0], [0, 0.01, 0], [0, -0.01, 0], [0, 0, math.radians(10)], [0, 0, -math.radians(10)]])
OFFS = np.array([[0, 0, 0], [0.003, 0, math.radians(2)], [-0.003, 0, -math.radians(2)],
                 [0, 0.003, -math.radians(2)], [0, -0.003, math.radians(2)]])


def interp(V, p):
    """Trilineare Interpolation (Yaw periodisch). Ausserhalb des Rasters: V_BIG."""
    fx = (p[..., 0] - GX[0]) / 0.01; fy = (p[..., 1] - GY[0]) / 0.01
    fa = ((X.wrap(p[..., 2]) + math.pi) / DA) % NA
    out = (fx < 0) | (fx > len(GX) - 1) | (fy < 0) | (fy > len(GY) - 1)
    fx = np.clip(fx, 0, len(GX) - 1.0001); fy = np.clip(fy, 0, len(GY) - 1.0001)
    i, j, k = fx.astype(int), fy.astype(int), fa.astype(int)
    u, v, w = fx - i, fy - j, fa - k
    k1 = (k + 1) % NA
    r = ((V[i, j, k] * (1 - w) + V[i, j, k1] * w) * (1 - u) * (1 - v) + (V[i + 1, j, k] * (1 - w) + V[i + 1, j, k1] * w) * u * (1 - v)
         + (V[i, j + 1, k] * (1 - w) + V[i, j + 1, k1] * w) * (1 - u) * v + (V[i + 1, j + 1, k] * (1 - w) + V[i + 1, j + 1, k1] * w) * u * v)
    return np.where(out, V_BIG, r)


def agg(V, p, mode=None):
    """Wert einer (vorhergesagten) Folgelage unter Modellunsicherheit. mode 0: Mittel ueber +-3 mm/+-2 Grad;
    mode 1: halb Mittel, halb schlechtester Wert ueber +-1 cm/+-10 Grad; mode 2: nur schlechtester Wert."""
    mode = ROBUST if mode is None else mode
    small = sum(interp(V, p + o) for o in OFFS) / len(OFFS)
    if mode == 0:
        return small
    large = np.max([interp(V, p + o) for o in OFFS_LARGE], axis=0)
    return large if mode == 2 else 0.5 * small + 0.5 * large


def goal_mask():
    gx, gy, ga = np.meshgrid(GX, GY, -math.pi + DA * np.arange(NA), indexing="ij")
    pe = np.hypot(gx - 0.21, gy - 0.0); ae = np.abs(X.wrap(ga - 0.0))
    return (pe <= 0.0105) & (ae <= math.radians(10.5))


def build_actions(K, wm, seed=0, block=2000):
    gx, gy, ga = np.meshgrid(GX, GY, -math.pi + DA * np.arange(NA), indexing="ij")
    poses = np.stack([gx.ravel(), gy.ravel(), ga.ravel()], 1)
    rng = np.random.default_rng(seed)
    N = len(poses); nxt = np.zeros((N, K, 3), np.float32); valid = np.zeros((N, K), bool)
    for b in range(0, N, block):
        p = poses[b:b + block]; n = len(p); e0 = X.ease_vec(p)
        th = rng.uniform(-math.pi, math.pi, (n, K)); s = rng.uniform(-0.04, 0.04, (n, K))
        l0, l1 = E.lerp(E.L_NEAR[0], E.L_FAR[0], e0), E.lerp(E.L_NEAR[1], E.L_FAR[1], e0)
        L = l0[:, None] + rng.uniform(0, 1, (n, K)) * (l1 - l0)[:, None]; a = rng.uniform(*E.A_RANGE, (n, K))
        v = np.broadcast_to(X.speed_vec(e0)[:, None], (n, K))
        q0, q1 = X.build_vec(p[:, None, :2], p[:, None, 2] + th, s, L, a)
        valid[b:b + n] = X.in_ws_vec(q0) & X.in_ws_vec(q1)
        d = wm.predict(np.stack([th, s, L, a, v], -1).reshape(-1, 5)).reshape(n, K, 3)
        nxt[b:b + n] = X.apply_vec(np.broadcast_to(p[:, None, :], (n, K, 3)), d)
    return poses, nxt, valid


def main(K=300, iters=60):
    wm = WM(os.environ.get("WM_PATH", "outputs/wm_arm/model_arm.pt"))
    t0 = time.time()
    poses, nxt, valid = build_actions(K, wm)
    print(f"Aktionen: {len(poses)} Zustaende x {K} Schuebe, gueltig {valid.mean()*100:.0f} % ({time.time()-t0:.0f}s)", flush=True)
    shape = (len(GX), len(GY), NA); goal = goal_mask().reshape(-1)
    V = np.full(shape, V_BIG); V[goal.reshape(shape)] = 0.0
    for it in range(iters):
        Vn = np.empty(len(poses)); blk = 1500
        for b in range(0, len(poses), blk):
            nb = nxt[b:b + blk].astype(np.float64)
            cand = np.where(valid[b:b + blk], 1.0 + agg(V, nb), np.inf)
            Vn[b:b + blk] = cand.min(1)
        Vn = np.minimum(Vn, V_BIG); Vn[goal] = 0.0
        diff = np.abs(Vn - V.reshape(-1)).max(); V = Vn.reshape(shape)
        print(f"Iteration {it+1}: max. Aenderung {diff:.3f}, Ø V {V.mean():.2f}, Anteil < V_BIG {(V < V_BIG - 0.01).mean()*100:.0f} % ({time.time()-t0:.0f}s)", flush=True)
        if diff < 0.02:
            break
    np.save(os.environ.get("VOUT", "outputs/value/V_arm.npy"), V)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 300, int(sys.argv[2]) if len(sys.argv) > 2 else 60)
