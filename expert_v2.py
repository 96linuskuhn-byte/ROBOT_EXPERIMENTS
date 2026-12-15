#!/usr/bin/env python3
"""Planer v2: zwei Schuebe Vorausschau mit dem gelernten Weltmodell, Nachpruefung im Simulator.

Weit vom Ziel (e > E_MIN) bewertet das Weltmodell tausende Schubpaare in Millisekunden. Die besten Paare (und die
besten Einzelschuebe) werden im Simulator exakt nachgerechnet; ausgefuehrt wird der erste Schub des besten
Kandidaten, danach wird neu geplant. Nah am Ziel (Feinjustierung) gilt unveraendert der Planer aus expert.py."""
import math
import numpy as np

import expert as E
import push_t as P
from worldmodel_net import WM

import os
NO_VERIFY = os.environ.get("NO_VERIFY", "0") == "1"
PUSH_PEN = float(os.environ.get("PUSH_PEN", 0.15))

# --- Erreichbarkeitsterm: Anteil der Schuebe, deren Anfahr- und Endpunkt im Arbeitsbereich liegen (Tabelle) ---
REACH_W = float(os.environ.get("REACH_W", 0.0))      # Gewicht (0 = aus); Strafe = REACH_W * e * (1 - min(1, reach/REACH_REF))
REACH_REF = float(os.environ.get("REACH_REF", 0.45))
_GX = np.arange(0.10, 0.321, 0.01); _GY = np.arange(-0.16, 0.161, 0.01); _GA = np.radians(np.arange(-180, 180, 10))


def _build_reach_table():
    th = np.linspace(-math.pi, math.pi, 24, endpoint=False)[:, None] + np.zeros((1, 3))
    s = np.broadcast_to(np.array([-0.03, 0.0, 0.03])[None, :], th.shape)
    th, s = th.ravel(), s.ravel()
    tab = np.zeros((len(_GX), len(_GY), len(_GA)))
    for i, x in enumerate(_GX):
        for j, y in enumerate(_GY):
            for k, yaw in enumerate(_GA):
                p0, p1 = build_vec(np.array([[x, y]]), yaw + th, s, np.full(len(th), 0.05), np.full(len(th), 0.07))
                tab[i, j, k] = (in_ws_vec(p0) & in_ws_vec(p1)).mean()
    return tab


def reach_frac(p):
    p = np.asarray(p, float)
    i = np.clip(np.rint((p[..., 0] - _GX[0]) / 0.01).astype(int), 0, len(_GX) - 1)
    j = np.clip(np.rint((p[..., 1] - _GY[0]) / 0.01).astype(int), 0, len(_GY) - 1)
    k = np.rint((wrap(p[..., 2]) - _GA[0]) / math.radians(10)).astype(int) % len(_GA)
    return REACH_TAB[i, j, k]


REACH_TAB = None
MAP_GRID = None
MAP_W = float(os.environ.get("MAP_W", 0.0))   # Gewicht der Loesbarkeits-Karte (0 = aus)
   # Kostenstrafe pro Schub (weit weg; wird mit e skaliert)
E_MIN = 0.35              # darunter: Feinphase, alter Planer
VMAX = E.VMAX
E.EDGE_PEN = float(os.environ.get("EDGE_PEN", E.EDGE_PEN))     # Randstrafe (je Meter ausserhalb des sicheren Bereichs)
E.SAFE_Y = float(os.environ.get("SAFE_Y", E.SAFE_Y))


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def ease_vec(p):
    pe = np.hypot(p[..., 0] - P.GOAL[0], p[..., 1] - P.GOAL[1])
    ae = np.abs(wrap(p[..., 2] - P.GOAL[2]))
    return np.minimum(1.0, np.maximum(pe / E.EASE_POS, ae / E.EASE_ANG))


def cost_vec(p, e):
    pe = np.hypot(p[..., 0] - P.GOAL[0], p[..., 1] - P.GOAL[1])
    ae = np.abs(wrap(p[..., 2] - P.GOAL[2]))
    out = (np.maximum(0.0, p[..., 0] - E.SAFE_X[1]) + np.maximum(0.0, E.SAFE_X[0] - p[..., 0])
           + np.maximum(0.0, np.abs(p[..., 1]) - E.SAFE_Y))
    c = pe / E.lerp(0.01, 0.05, e) + ae / E.lerp(0.17, 0.8, e) + E.EDGE_PEN * out
    if REACH_TAB is not None:
        c = c + REACH_W * e * (1 - np.minimum(1.0, reach_frac(p) / REACH_REF))
    if MAP_GRID is not None:
        c = c + MAP_W * e * (1 - map_frac(p))
    return c


def speed_vec(e):
    return np.where(e > 0.95, VMAX, E.VMIN_PUSH + (VMAX - E.VMIN_PUSH) * e ** 1.5)


def build_vec(xy, th, s, L, a):
    d = np.stack([np.cos(th), np.sin(th)], -1); perp = np.stack([-d[..., 1], d[..., 0]], -1)
    p0 = xy + s[..., None] * perp - a[..., None] * d
    p1 = xy + s[..., None] * perp + (L - 0.04)[..., None] * d
    return p0, p1


def in_ws_vec(p):
    return (p[..., 0] >= 0.145) & (p[..., 0] <= 0.28) & (np.abs(p[..., 1]) <= 0.118)


def apply_vec(pose, d):
    c, s = np.cos(pose[..., 2]), np.sin(pose[..., 2])
    dx, dy = d[..., 0] / 1000, d[..., 1] / 1000
    return np.stack([pose[..., 0] + c * dx - s * dy, pose[..., 1] + s * dx + c * dy,
                     wrap(pose[..., 2] + np.radians(d[..., 2]))], -1)


class PlannerV2(E.Planner):
    def __init__(self, seed=0, n_cand=300, vmax=VMAX, n1=1500, n2=150, n_verify=24):
        super().__init__(seed, n_cand, vmax)
        self.wm = WM(os.environ.get("WM_PATH", "outputs/wm/model.pt")); self.n1, self.n2, self.n_verify = n1, n2, n_verify

    def _eval_seq(self, st, pose, pars, e):
        """Pruefung im Simulator: Schubfolge pars = [(th_rel, s, L, a), ...], jeder Schub relativ zur wahren Lage."""
        self._restore(st); env = self.env
        cur, n_ok = np.asarray(pose, float), True
        for th_rel, s, L, a in pars:
            p0, p1 = E.build(cur, cur[2] + th_rel, s, L, a)
            if not (E.in_ws(p0) and E.in_ws(p1)):
                return None
            E.run_primitive(env, (p0, p1), lambda xy, lift: env.step(xy, lift), slow=E.push_speed(E.ease(cur)))
            cur = np.array(env.t_pose())
        return E.cost(cur, e) + PUSH_PEN * e * len(pars)

    def plan(self, tip_xy, t_pose, n=None, e=None, explore=False):
        e = E.ease(t_pose) if e is None else e
        if explore or e < E_MIN:
            return super().plan(tip_xy, t_pose, n=n, e=e, explore=explore)
        rng, env = self.rng, self.env
        env.reset(t_pose=tuple(t_pose), tip_xy=tuple(tip_xy)); st = self._save()
        pose = np.asarray(t_pose, float)
        scale = (n or self.n_cand) / self.n_cand
        N1 = int(self.n1 * scale)
        Ls = (E.lerp(E.L_NEAR[0], E.L_FAR[0], e), E.lerp(E.L_NEAR[1], E.L_FAR[1], e))
        th1 = rng.uniform(-math.pi, math.pi, N1); s1 = rng.uniform(-0.04, 0.04, N1)
        L1 = rng.uniform(Ls[0], Ls[1], N1); a1 = rng.uniform(*E.A_RANGE, N1)
        v1 = np.full(N1, float(speed_vec(np.array(e))))
        p0, p1 = build_vec(pose[:2][None], pose[2] + th1, s1, L1, a1)
        valid = in_ws_vec(p0) & in_ws_vec(p1)
        idx = np.nonzero(valid)[0]
        if len(idx) == 0:
            return super().plan(tip_xy, t_pose, n=n, e=e, explore=explore)
        th1, s1, L1, a1, v1 = th1[idx], s1[idx], L1[idx], a1[idx], v1[idx]
        pose1 = apply_vec(np.broadcast_to(pose, (len(idx), 3)), self.wm.predict(np.stack([th1, s1, L1, a1, v1], 1)))
        score1 = cost_vec(pose1, e) + PUSH_PEN * e                      # Folge aus einem Schub
        # zweite Schuebe: N2 pro erstem Schub
        M, N2 = len(idx), self.n2
        e1 = ease_vec(pose1)
        l0, l1 = E.lerp(E.L_NEAR[0], E.L_FAR[0], e1), E.lerp(E.L_NEAR[1], E.L_FAR[1], e1)
        th2 = rng.uniform(-math.pi, math.pi, (M, N2)); s2 = rng.uniform(-0.04, 0.04, (M, N2))
        L2 = l0[:, None] + rng.uniform(0, 1, (M, N2)) * (l1 - l0)[:, None]; a2 = rng.uniform(*E.A_RANGE, (M, N2))
        v2 = np.broadcast_to(speed_vec(e1)[:, None], (M, N2))
        q0, q1 = build_vec(pose1[:, None, :2], pose1[:, None, 2] + th2, s2, L2, a2)
        ok2 = in_ws_vec(q0) & in_ws_vec(q1)
        d2 = self.wm.predict(np.stack([th2, s2, L2, a2, v2], -1).reshape(-1, 5)).reshape(M, N2, 3)
        pose2 = apply_vec(np.broadcast_to(pose1[:, None, :], (M, N2, 3)), d2)
        score2 = np.where(ok2, cost_vec(pose2, e) + PUSH_PEN * e * 2, np.inf)
        # Kandidaten nachpruefen
        cands, mscore = [], []
        flat = np.argsort(score2, axis=None)[: self.n_verify]
        for f in flat:
            i, j = divmod(int(f), N2)
            if np.isfinite(score2[i, j]):
                cands.append([(th1[i], s1[i], L1[i], a1[i]), (th2[i, j], s2[i, j], L2[i, j], a2[i, j])])
                mscore.append(score2[i, j])
        for i in np.argsort(score1)[: self.n_verify]:
            cands.append([(th1[i], s1[i], L1[i], a1[i])])
            mscore.append(score1[i])
        best, best_c = None, 1e9
        if NO_VERIFY:                      # Auswahl allein nach dem Weltmodell (kein Nachpruefen im free-Simulator)
            k = int(np.argmin(mscore)) if mscore else None
            if k is not None:
                best, best_c = cands[k], float(mscore[k])
        else:
            for pars in cands:
                c = self._eval_seq(st, pose, pars, e)
                if c is not None and c < best_c:
                    best, best_c = pars, c
        if best is None:
            return super().plan(tip_xy, t_pose, n=n, e=e, explore=explore)
        th, s, L, a = best[0]
        return E.build(pose, pose[2] + th, s, L, a), best_c


if REACH_W > 0:
    _path = "outputs/wm/reach_tab.npy"
    if os.path.exists(_path):
        REACH_TAB = np.load(_path)
    else:
        REACH_TAB = _build_reach_table(); np.save(_path, REACH_TAB)
    _orig_cost = E.cost

    def _cost_reach(pose, e=1.0):
        return _orig_cost(pose, e) + REACH_W * e * (1 - min(1.0, float(reach_frac(np.asarray(pose))) / REACH_REF))
    E.cost = _cost_reach


def _load_map():
    """Anteil geloester Laeufe je (x, y)-Zelle der Loesbarkeits-Karte (alter Experte, Arm; 3-cm-Raster, 2 Laeufe/Zelle)."""
    import glob, json
    xs = np.round(np.arange(0.09, 0.331, 0.03), 3); ys = np.round(np.arange(-0.15, 0.151, 0.03), 3)
    cell = {}
    for f in sorted(glob.glob("outputs/solv/scan_*.jsonl")):
        for l in open(f):
            r = json.loads(l); cell.setdefault((round(r["x"], 3), round(r["y"], 3)), []).append(r["ok"])
    g = np.zeros((len(xs), len(ys)))
    for i, x in enumerate(xs):
        for j, y in enumerate(ys):
            v = cell.get((round(float(x), 3), round(float(y), 3)), [])
            g[i, j] = np.mean(v) if v else 0.0
    return g


def map_frac(p):
    """Bilinear interpolierter Loesbarkeitsanteil an der T-Position p (x, y, ...)."""
    p = np.asarray(p, float)
    fx = np.clip((p[..., 0] - 0.09) / 0.03, 0, MAP_GRID.shape[0] - 1.0001)
    fy = np.clip((p[..., 1] + 0.15) / 0.03, 0, MAP_GRID.shape[1] - 1.0001)
    i, j = fx.astype(int), fy.astype(int); u, v = fx - i, fy - j
    return (MAP_GRID[i, j] * (1 - u) * (1 - v) + MAP_GRID[i + 1, j] * u * (1 - v)
            + MAP_GRID[i, j + 1] * (1 - u) * v + MAP_GRID[i + 1, j + 1] * u * v)


if MAP_W > 0:
    MAP_GRID = _load_map()
