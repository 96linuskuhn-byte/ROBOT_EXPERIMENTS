#!/usr/bin/env python3
"""Weltmodell bei Schubfolgen: Wie waechst der Fehler, wenn das Modell 1, 2, 3 Schuebe hintereinander vorhersagt?
Wahrheit = Simulator (jeder Schub wie in den Trainingsdaten: T ruht, Stab startet am Schubanfang).
Modell = MLP aus worldmodel_train.py (40 000 Einzelschuebe), Schub fuer Schub auf die eigene Vorhersage angewendet."""
import math, sys, time
import numpy as np
import push_t as P
import expert as E
import worldmodel_train as W

N_SEQ, N_PUSH = 300, 3
rng = np.random.default_rng(4242)
t0 = time.time()
Xtr, Ytr = W.load("outputs/wm/train_*.npz")
model = W.train(Xtr, Ytr, epochs=150)
print(f"Modell trainiert ({len(Xtr)} Schuebe, {time.time() - t0:.0f}s)", flush=True)


def apply(pose, d):             # d = (dx_mm, dy_mm, dth_grad) in T-Koordinaten -> neue Weltlage
    c, s = math.cos(pose[2]), math.sin(pose[2])
    dx, dy = d[0] / 1000, d[1] / 1000
    return np.array([pose[0] + c * dx - s * dy, pose[1] + s * dx + c * dy, P.wrap_pi(pose[2] + math.radians(d[2]))])


def draw_push(pose):
    for _ in range(500):
        th_rel, s, L, a, v = rng.uniform(-math.pi, math.pi), rng.uniform(-0.05, 0.05), rng.uniform(0.015, 0.09), rng.uniform(0.052, 0.09), rng.uniform(0.06, 0.35)
        p0, p1 = E.build(pose, pose[2] + th_rel, s, L, a)
        if E.in_ws(p0) and E.in_ws(p1):
            return (th_rel, s, L, a, v), (p0, p1)
    return None, None


env = P.PushTEnv("free", seed=1, render=False, vmax=0.25)
err = [[] for _ in range(N_PUSH)]
for q in range(N_SEQ):
    start = np.array([rng.uniform(*P.T_SPAWN_X), rng.uniform(*P.T_SPAWN_Y), rng.uniform(-math.pi, math.pi)])
    true_pose, model_pose = start.copy(), start.copy()
    for k in range(N_PUSH):
        par, prim = draw_push(true_pose)
        if par is None:
            break
        # Wahrheit: Simulator ab der wahren Lage
        env.reset(t_pose=tuple(true_pose), tip_xy=prim[0])
        E.run_primitive(env, prim, lambda xy, lift: env.step(xy, lift), slow=par[4])
        true_pose = np.array(env.t_pose())
        # Modell: gleiche Schubparameter (relativ zum T), auf die eigene Vorhersage angewendet
        d = model(np.array([par], np.float32))[0]
        model_pose = apply(model_pose, d)
        e_pos = math.hypot(model_pose[0] - true_pose[0], model_pose[1] - true_pose[1]) * 1000
        e_ang = abs(math.degrees(P.wrap_pi(model_pose[2] - true_pose[2])))
        moved = math.hypot(true_pose[0] - start[0], true_pose[1] - start[1]) * 1000
        err[k].append((e_pos, e_ang, moved))
    if (q + 1) % 50 == 0:
        print(f"{q + 1}/{N_SEQ} Folgen  [{time.time() - t0:.0f}s]", flush=True)

print("\nFehler des Modells gegen den Simulator (Folge: Modell rechnet auf eigener Vorhersage weiter)")
for k in range(N_PUSH):
    a = np.array(err[k])
    print(f"nach {k + 1} Schub{'en' if k else ' '}: Positionsfehler Ø {a[:, 0].mean():5.2f} mm  Median {np.median(a[:, 0]):5.2f}  90% {np.percentile(a[:, 0], 90):6.2f} | "
          f"Winkelfehler Ø {a[:, 1].mean():5.2f}°  Median {np.median(a[:, 1]):5.2f}  90% {np.percentile(a[:, 1], 90):6.2f} | Verschiebung gesamt Ø {a[:, 2].mean():.0f} mm (n={len(a)})")
