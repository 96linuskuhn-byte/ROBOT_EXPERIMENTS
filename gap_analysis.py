#!/usr/bin/env python3
"""Plan gegen Ausfuehrung: Jeder Schub des Experten (v2, Arm-Modus, 20 schwierige Lagen) wird zusaetzlich im
free-Modus aus derselben Lage simuliert. Verglichen wird die T-Lage nach dem Schub (free = Planungsmodell, arm = echt)."""
import json, math
import numpy as np
import push_t as P
import expert as E
import expert_v2

poses = [tuple(p) for p in json.load(open("outputs/hard20.json"))][:20]
env = P.PushTEnv("arm", seed=777, render=False, vmax=E.VMAX); env.random_tip = True
sess = P.Session(env, None, max_steps=10**9, auto_end_hold=10**9, render_idle=False)
planner = expert_v2.PlannerV2(7, 300, E.VMAX)
F = P.PushTEnv("free", seed=1, render=False, vmax=E.VMAX)
orig = E.run_primitive
log = []


def wrapped(env_, prim, step_fn, max_steps=400, slow=None):
    real = getattr(step_fn, "__name__", "") == "step_fn"
    if real:
        before = np.array(env_.t_pose())
        F.reset(t_pose=tuple(before), tip_xy=tuple(env_.tip_pos()[:2]))
        orig(F, prim, lambda xy, lift: F.step(xy, lift), slow=slow)
        pred = np.array(F.t_pose())
    n = orig(env_, prim, step_fn, max_steps, slow)
    if real:
        act = np.array(env_.t_pose())
        d = math.hypot(*(act[:2] - pred[:2])) * 1000
        da = abs(math.degrees(P.wrap_pi(act[2] - pred[2])))
        log.append((cur[0], before, pred, act, d, da))
    return n


E.run_primitive = wrapped
FAIL = {2, 10, 12}
for i, pose in enumerate(poses):
    cur = [i]
    sess.new_scene(); env.reset(t_pose=pose); sess.steps, sess.succ_run = 0, 0
    E.run_episode(env, sess, planner)

d = np.array([l[4] for l in log]); da = np.array([l[5] for l in log])
print(f"alle {len(log)} Schuebe: Abweichung Plan/Arm Position Ø {d.mean():.1f} mm (Median {np.median(d):.1f}, 90% {np.percentile(d, 90):.1f}, max {d.max():.0f}), "
      f"Winkel Ø {da.mean():.1f}° (Median {np.median(da):.1f}, 90% {np.percentile(da, 90):.1f}, max {da.max():.0f})")
ok = [l for l in log if l[0] not in FAIL]
print(f"  Laeufe mit Erfolg ({len(ok)} Schuebe): Position Ø {np.mean([l[4] for l in ok]):.1f} mm; Fehlschlaege ({len(log)-len(ok)} Schuebe): Position Ø {np.mean([l[4] for l in log if l[0] in FAIL]):.1f} mm")
for ep in sorted(FAIL):
    print(f"\nLage {ep}: Schub  vorher(x,y,yaw) -> Plan(x,y,yaw) | tatsaechlich(x,y,yaw) | Abweichung")
    for k, l in enumerate([l for l in log if l[0] == ep]):
        b, p, a = l[1], l[2], l[3]
        print(f"  {k}: ({b[0]:.3f},{b[1]:+.3f},{math.degrees(b[2]):+4.0f}) -> ({p[0]:.3f},{p[1]:+.3f},{math.degrees(p[2]):+4.0f}) | ({a[0]:.3f},{a[1]:+.3f},{math.degrees(a[2]):+4.0f}) | {l[4]:5.1f} mm {l[5]:5.1f}°")
