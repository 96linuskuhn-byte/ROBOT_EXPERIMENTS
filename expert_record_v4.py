#!/usr/bin/env python3
"""Nimmt Experten-Demos mit dem Planer v4 (Arm-Weltmodell + Wertfunktion) auf. Wie expert.py, nur anderer Planer/Ablauf.
Nur erfolgreiche Episoden werden gespeichert.
    .venv/bin/python expert_record_v4.py --episodes 100 --max-attempts 150 --seed 500 --dataset-root datasets/expert_arm_v5"""
import os
os.environ.setdefault("WM_PATH", "outputs/wm_arm/model_arm.pt")
os.environ.setdefault("NO_VERIFY", "1")
import argparse, math, time
import push_t as P
import expert as E
import expert_v4

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=100)
    ap.add_argument("--max-attempts", type=int, default=150)
    ap.add_argument("--seed", type=int, default=500)
    ap.add_argument("--dataset-root", required=True)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args()

    env = P.PushTEnv("arm", seed=a.seed, render=True, vmax=E.VMAX)
    env.random_tip = True
    rec = P.Recorder(env, a.dataset_root, "local/expert_arm_v5", "tip_xy", a.resume)
    sess = P.Session(env, rec, max_steps=10**9, auto_end_hold=10**9, render_idle=False)
    planner = expert_v4.PlannerV4(a.seed, 300, E.VMAX)
    tries, t0 = 0, time.time()
    while sess.saved < a.episodes and tries < a.max_attempts:
        tries += 1
        sess.new_scene(); sess.steps, sess.succ_run = 0, 0
        sess.recording = True
        expert_v4.run_episode_v4(env, sess, planner)
        if sess.recording:
            sess.stop(save=False, reason="Experte erfolglos")
        print(f"Versuch {tries}: gespeicherte Erfolgs-Episoden {sess.saved}/{a.episodes}  [{time.time() - t0:.0f}s]", flush=True)
    rec.close()
    print(f"fertig: {sess.saved} Erfolge in {tries} Versuchen, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
