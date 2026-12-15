#!/usr/bin/env python3
"""Planer v4: waehlt den Schub, der nach dem Arm-Weltmodell zur besten Folgelage fuehrt, bewertet mit der Wertfunktion
V (outputs/value/V_arm.npy, siehe value_iter.py): Score = 1 Schub + V(Folgelage) + kleiner Kosten-Tiebreak.
Weit vom Ziel (e > E_MIN); nah am Ziel gilt der alte Planer. Einstellungen: N4 (Kandidaten, 4000), W_TIE (0.05), WM_PATH."""
import math, os
import numpy as np
import expert as E
import expert_v2 as X
import value_iter as VI

N4 = int(os.environ.get("N4", 4000)); W_TIE = float(os.environ.get("W_TIE", 0.05))
V = np.load(os.environ.get("VPATH", "outputs/value/V_arm.npy"))


def value(p):
    """Erwarteter Restwert (Schuebe) einer Lage, gemittelt ueber kleine Modellunsicherheit."""
    return VI.agg(V, p)


class PlannerV4(X.PlannerV2):
    last = None

    def plan(self, tip_xy, t_pose, n=None, e=None, explore=False):
        e = E.ease(t_pose) if e is None else e
        self.last = None
        if explore or e < X.E_MIN:
            return X.PlannerV2.plan(self, tip_xy, t_pose, n=n, e=e, explore=explore)
        rng = self.rng; pose = np.asarray(t_pose, float)
        m = int(N4 * ((n or self.n_cand) / self.n_cand))
        Ls = (E.lerp(E.L_NEAR[0], E.L_FAR[0], e), E.lerp(E.L_NEAR[1], E.L_FAR[1], e))
        th = rng.uniform(-math.pi, math.pi, m); s = rng.uniform(-0.04, 0.04, m)
        L = rng.uniform(Ls[0], Ls[1], m); a = rng.uniform(*E.A_RANGE, m)
        v = np.full(m, float(X.speed_vec(np.array(e))))
        p0, p1 = X.build_vec(pose[:2][None], pose[2] + th, s, L, a)
        ok = X.in_ws_vec(p0) & X.in_ws_vec(p1)
        if not ok.any():
            return X.PlannerV2.plan(self, tip_xy, t_pose, n=n, e=e, explore=explore)
        th, s, L, a, v = th[ok], s[ok], L[ok], a[ok], v[ok]
        nxt = X.apply_vec(np.broadcast_to(pose, (len(th), 3)), self.wm.predict(np.stack([th, s, L, a, v], 1)))
        c = X.cost_vec(nxt, e)
        score = 1.0 + value(nxt) + W_TIE * c
        j = int(np.argmin(score))
        self.last = dict(pred=nxt[j].copy(), vpred=float(value(nxt[j:j + 1])[0]), n_valid=int(len(th)),
                         vbest_all=float(np.min(value(nxt))), vmed=float(np.median(value(nxt))))
        return E.build(pose, pose[2] + th[j], s[j], L[j], a[j]), float(c[j])


def run_episode_v4(env, sess, planner, max_prims=40, max_steps=1500, verbose=False):
    """Episode wie E.run_episode, aber (1) Fortschritt wird am Wert V gemessen (in Sackgassen und der Feinphase an den Kosten),
    Ausweichen erst nach 3 statt 2 Schuben ohne Fortschritt im Wertmodus; (2) die 'gruendlicher suchen'-Nachsuche gibt es nur in der
    Feinphase, weil sie nach den alten Kosten statt nach V auswaehlen wuerde und den Schub des Planers ueberstimmen koennte."""
    fine_tries, stall, last_v, last_c = 0, 0, None, None
    for k in range(max_prims):
        pose = env.t_pose(); mt = env.metrics()
        if E.is_done(pose, mt["success"], fine_tries):
            break
        e = E.ease(pose)
        v_now = float(value(np.asarray(pose, float)[None])[0]); c_now = E.cost(pose, 0.0)
        vmode = v_now < VI.V_BIG - 0.5 and e >= X.E_MIN
        if vmode:
            progressed = last_v is None or v_now < last_v - 0.3
        else:
            progressed = last_c is None or c_now < last_c - 0.05
        stall = 0 if (progressed or k == 0) else stall + 1
        last_v, last_c = v_now, c_now
        explored = False
        if stall >= (3 if vmode else 2):
            prim, c = planner.plan(env.tip_pos()[:2], pose, n=5 * planner.n_cand, e=e, explore=True)
            explored = prim is not None
            if explored:
                stall = 0
        else:
            prim, c = planner.plan(env.tip_pos()[:2], pose, e=e)
        if e < X.E_MIN and not explored and (prim is None or c > E.cost(pose, e) - 0.02):
            prim2, c2 = planner.plan(env.tip_pos()[:2], pose, n=4 * planner.n_cand, e=e)
            if prim2 is not None and (prim is None or c2 < c):
                prim, c = prim2, c2
        if prim is None:
            continue
        fine_tries += e < 0.4

        def step_fn(xy, lift, sess=sess):
            sess.lift = lift
            sess.tick([], target=np.asarray(xy, float))

        E.run_primitive(env, prim, step_fn, slow=E.push_speed(e))
        if env.n_steps >= max_steps:
            break
    if sess.recording and env.metrics()["success"]:
        for _ in range(8):
            sess.lift = True
            sess.tick([], target=env.tip_pos()[:2].copy())
        sess.stop(save=True, reason="Ziel erreicht")
