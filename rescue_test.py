"""Rettbarkeits-Test: Der Experte startet von den Endlagen des T, in denen die Policy gescheitert ist.
Schafft er es von dort, war die Lage rettbar; sonst vermutlich eine Sackgasse (innerhalb der Grenzen des Experten)."""
import math, sys, numpy as np
import push_t as P
import expert as E

rows = np.load("outputs/percep/diag_rows.npy")
ep, x, y, yaw = rows[:, 0], rows[:, 2], rows[:, 3], rows[:, 4]
poses = []
for e in range(10):
    i = np.where(ep == e)[0][-1]
    poses.append((e, float(x[i]), float(y[i]), float(yaw[i])))
env = P.PushTEnv("arm", seed=7, render=False, vmax=E.VMAX); env.random_tip = True
sess = P.Session(env, None, max_steps=10**9, auto_end_hold=10**9, render_idle=False)
planner = E.Planner(7, 300, E.VMAX)
for e, px, py, pth in poses:
    res = []
    for t in range(2):                                   # zwei Versuche mit anderem Stab-Start
        sess.new_scene(); env.reset(t_pose=(px, py, pth)); sess.steps, sess.succ_run = 0, 0
        E.run_episode(env, sess, planner)
        mt = env.metrics(); res.append((mt["success"], mt["pos_err"] * 100, math.degrees(mt["ang_err"])))
    d0 = math.hypot(px - 0.21, py) * 100
    print(f"Ep {e}: Start x={px*100:5.1f} y={py*100:5.1f} (Abstand {d0:4.1f} cm) -> Experte: " +
          " | ".join(f"{'OK' if s else 'FEHL'} {p:.1f}cm {a:.0f}°" for s, p, a in res), flush=True)
