#!/usr/bin/env python3
"""Planer v3: Beam-Search ueber mehrere Schuebe (Tiefe DEPTH) mit dem gelernten Weltmodell, ohne Nachpruefen.
Auswahl: Schubfolge mit den niedrigsten Kosten (Kosten + Strafe je Schub) auf irgendeiner Tiefe; ausgefuehrt wird ihr
erster Schub, dann wird neu geplant. Weit vom Ziel (e > E_MIN); nah am Ziel gilt der alte Planer.
Einstellungen per Umgebungsvariable: DEPTH (4), BEAM (300), N1 (3000), N2 (100), WM_PATH."""
import math, os
import numpy as np
import expert as E
import expert_v2 as X

DEPTH = int(os.environ.get("DEPTH", 4)); BEAM = int(os.environ.get("BEAM", 300))
N1 = int(os.environ.get("N1", 3000)); N2 = int(os.environ.get("N2", 100))


class PlannerV3(X.PlannerV2):
    def plan(self, tip_xy, t_pose, n=None, e=None, explore=False):
        e = E.ease(t_pose) if e is None else e
        if explore or e < X.E_MIN:
            return X.PlannerV2.plan(self, tip_xy, t_pose, n=n, e=e, explore=explore)
        rng = self.rng
        pose = np.asarray(t_pose, float)
        Ls = (E.lerp(E.L_NEAR[0], E.L_FAR[0], e), E.lerp(E.L_NEAR[1], E.L_FAR[1], e))

        def sample(m, e_vec):
            th = rng.uniform(-math.pi, math.pi, m); s = rng.uniform(-0.04, 0.04, m)
            L = rng.uniform(Ls[0], Ls[1], m); a = rng.uniform(*E.A_RANGE, m)
            v = np.broadcast_to(X.speed_vec(e_vec), (m,)) if np.ndim(e_vec) else np.full(m, float(X.speed_vec(np.array(e_vec))))
            return th, s, L, a, v

        th, s, L, a, v = sample(N1, e)
        p0, p1 = X.build_vec(pose[:2][None], pose[2] + th, s, L, a)
        ok = X.in_ws_vec(p0) & X.in_ws_vec(p1)
        if not ok.any():
            return X.PlannerV2.plan(self, tip_xy, t_pose, n=n, e=e, explore=explore)
        th, s, L, a, v = th[ok], s[ok], L[ok], a[ok], v[ok]
        st = X.apply_vec(np.broadcast_to(pose, (len(th), 3)), self.wm.predict(np.stack([th, s, L, a, v], 1)))
        sc = X.cost_vec(st, e) + X.PUSH_PEN * e
        root = np.arange(len(th))                       # Wurzel-Schub jedes Strahls
        best_c, best_root = float(sc.min()), int(root[sc.argmin()])
        keep = np.argsort(sc)[:BEAM]; st, root = st[keep], root[keep]
        for k in range(2, DEPTH + 1):
            M = len(st)
            e1 = X.ease_vec(st)
            l0, l1 = E.lerp(E.L_NEAR[0], E.L_FAR[0], e1), E.lerp(E.L_NEAR[1], E.L_FAR[1], e1)
            th2 = rng.uniform(-math.pi, math.pi, (M, N2)); s2 = rng.uniform(-0.04, 0.04, (M, N2))
            L2 = l0[:, None] + rng.uniform(0, 1, (M, N2)) * (l1 - l0)[:, None]; a2 = rng.uniform(*E.A_RANGE, (M, N2))
            v2 = np.broadcast_to(X.speed_vec(e1)[:, None], (M, N2))
            q0, q1 = X.build_vec(st[:, None, :2], st[:, None, 2] + th2, s2, L2, a2)
            ok2 = X.in_ws_vec(q0) & X.in_ws_vec(q1)
            d2 = self.wm.predict(np.stack([th2, s2, L2, a2, v2], -1).reshape(-1, 5)).reshape(M, N2, 3)
            st2 = X.apply_vec(np.broadcast_to(st[:, None, :], (M, N2, 3)), d2)
            sc2 = np.where(ok2, X.cost_vec(st2, e) + X.PUSH_PEN * e * k, np.inf).reshape(-1)
            if not np.isfinite(sc2).any():
                break
            j = int(sc2.argmin())
            if sc2[j] < best_c:
                best_c, best_root = float(sc2[j]), int(root[j // N2])
            keep = np.argsort(sc2)[:BEAM]; keep = keep[np.isfinite(sc2[keep])]
            st = st2.reshape(-1, 3)[keep]; root = root[keep // N2]
        return E.build(pose, pose[2] + th[best_root], s[best_root], L[best_root], a[best_root]), best_c
