#!/usr/bin/env python3
"""Protokoll eines Laufs mit Planer v4 (Arm, Lage hard[14]): je Schub Phase, Lage vorher, Vorhersage, echte Lage, Werte.
    .venv/bin/python outlier_trace.py <seed>        (N4 / W_TIE / WM_PATH / NO_VERIFY per Umgebungsvariable)"""
import json, math, sys
import numpy as np
import push_t as P
import expert as E
import expert_v4 as X4

seed = int(sys.argv[1])
pose0 = tuple(json.load(open("outputs/hard20.json"))[14])
env = P.PushTEnv("arm", seed=777, render=False, vmax=E.VMAX); env.random_tip = True
sess = P.Session(env, None, max_steps=10**9, auto_end_hold=10**9, render_idle=False)
planner = X4.PlannerV4(seed, 300, E.VMAX)
rec, pend = [], {}
orig_plan, orig_run = planner.plan, E.run_primitive


def plan(tip_xy, t_pose, n=None, e=None, explore=False):
    r = orig_plan(tip_xy, t_pose, n=n, e=e, explore=explore)
    pend.update(pose=np.array(t_pose), e=E.ease(t_pose) if e is None else e, explore=explore, last=planner.last,
                n=n, prim=r[0] is not None)
    return r


def run(env_, prim, step_fn, max_steps=400, slow=None):
    real = getattr(step_fn, "__name__", "") == "step_fn"
    if real:
        before = np.array(env_.t_pose())
    k = orig_run(env_, prim, step_fn, max_steps, slow)
    if real:
        rec.append(dict(before=before, after=np.array(env_.t_pose()), **{x: pend.get(x) for x in ("e", "explore", "last", "n")}))
    return k


planner.plan = plan; E.run_primitive = run
sess.new_scene(); env.reset(t_pose=pose0); sess.steps, sess.succ_run = 0, 0
E.run_episode(env, sess, planner)
mt = env.metrics(); ok = bool(mt["success"])
V = lambda p: float(X4.value(np.asarray(p, float)[None])[0])
fmt = lambda p: f"({p[0]*100:5.1f},{p[1]*100:5.1f},{math.degrees(p[2]):5.0f}°)"
print(f"Seed {seed}: {'ERFOLG' if ok else 'FEHLSCHLAG'}  Ende {mt['pos_err']*100:.1f} cm / {math.degrees(mt['ang_err']):.0f}°")
print(" k phase    e   Lage vorher (x,y,yaw)     V_vor  Vorhersage             V_vorh  echt nachher           V_echt  Fehler")
for k, r in enumerate(rec):
    ph = "explore" if r["explore"] else ("fein" if r["last"] is None else "v4")
    pred = r["last"]["pred"] if r["last"] else None
    err = ""
    if pred is not None:
        d = math.hypot(*(r["after"][:2] - pred[:2])) * 1000; da = abs(math.degrees(P.wrap_pi(r["after"][2] - pred[2]))); err = f"{d:4.0f} mm {da:3.0f}°"
    print(f"{k:2d} {ph:7s} {r['e']:.2f} {fmt(r['before'])} {V(r['before']):6.1f}  "
          f"{fmt(pred) if pred is not None else '          -          '} {r['last']['vpred'] if r['last'] else float('nan'):6.1f}  "
          f"{fmt(r['after'])} {V(r['after']):6.1f}  {err}")
