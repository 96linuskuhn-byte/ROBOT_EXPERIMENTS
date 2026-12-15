#!/usr/bin/env python3
"""Rendert die Fehlschlaege des neuen Planers (expert_v2, Arm-Modus, 20 schwierige Lagen) als MP4.
Gleiche Reihenfolge und Seeds wie compare_experts.py, damit dieselben Laeufe entstehen.
    PUSH_PEN=0.15 .venv/bin/python fail_videos_v2.py"""
import json, math, time
from pathlib import Path
import av
import numpy as np
from PIL import Image, ImageDraw
import push_t as P
import expert as E
import expert_v2

OUT = Path("outputs/fail_videos_v2"); OUT.mkdir(parents=True, exist_ok=True)
poses = [tuple(p) for p in json.load(open("outputs/hard20.json"))][:20]
env = P.PushTEnv("arm", seed=777, render=True, vmax=E.VMAX); env.random_tip = True
sess = P.Session(env, None, max_steps=10**9, auto_end_hold=10**9, render_idle=True)
planner = expert_v2.PlannerV2(7, 300, E.VMAX)
pushes = [0]
orig = E.run_primitive
def counting(*a, **k):
    if getattr(a[2], "__name__", "") == "step_fn":
        pushes[0] += 1
    return orig(*a, **k)
E.run_primitive = counting


def write(frames, path):
    with av.open(str(path), "w") as c:
        s = c.add_stream("libx264", rate=20)
        s.width, s.height, s.pix_fmt = frames[0].shape[1], frames[0].shape[0], "yuv420p"
        s.options = {"crf": "20"}
        for f in frames:
            for p in s.encode(av.VideoFrame.from_ndarray(f, format="rgb24")):
                c.mux(p)
        for p in s.encode():
            c.mux(p)


for i, pose in enumerate(poses):
    sess.new_scene(); env.reset(t_pose=pose); sess.steps, sess.succ_run = 0, 0
    pushes[0] = 0; frames = []
    tick = sess.tick
    def tick_rec(*a, **k):
        r = tick(*a, **k)
        o = sess.obs
        img = Image.fromarray(np.hstack([o["front"], o["wrist"]]))
        m = env.metrics()
        ImageDraw.Draw(img).text((6, 4), f"Schritt {len(frames)}  Fehler {m['pos_err']*100:.1f} cm / {math.degrees(m['ang_err']):.0f} Grad", fill=(255, 255, 255))
        frames.append(np.array(img))
        return r
    sess.tick = tick_rec
    E.run_episode(env, sess, planner)
    sess.tick = tick
    mt = env.metrics()
    ok = bool(mt["success"])
    print(f"{i:2d}: {'OK  ' if ok else 'FEHL'} {mt['pos_err']*100:.2f}cm {math.degrees(mt['ang_err']):.1f}°  Schuebe={pushes[0]} Schritte={env.n_steps}", flush=True)
    if not ok and frames:
        frames += [frames[-1]] * 20
        p = OUT / f"fehlschlag_lage{i:02d}_{mt['pos_err']*100:.0f}cm_{math.degrees(mt['ang_err']):.0f}grad.mp4"
        write(frames, p); print("   ->", p, flush=True)
