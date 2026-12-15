#!/usr/bin/env python3
"""Experten-Uebernahme: Der Planer v4 startet aus den gesammelten Policy-Zustaenden (T-Lage + Stabspitze) und loest die Aufgabe.
Nur erfolgreiche Uebernahmen werden gespeichert; Misserfolge landen als total_fail im Protokoll.
    .venv/bin/python dagger_record.py --snaps outputs/dagger/snaps_3000.json [...] --dataset-root datasets/expert_arm_v5_dagger [--limit N] [--shard i/n]"""
import os
os.environ.setdefault("WM_PATH", "outputs/wm_arm/model_arm.pt")
os.environ.setdefault("NO_VERIFY", "1")
import argparse, json, time
import push_t as P
import expert as E
import expert_v4


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snaps", nargs="+", required=True); ap.add_argument("--dataset-root", required=True)
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--seed", type=int, default=900)
    ap.add_argument("--shard", default="0/1"); ap.add_argument("--resume", action="store_true"); ap.add_argument("--start", type=int, default=0, help="bei --resume: erste noch nicht bearbeitete Zustands-Nummer des Shards")
    a = ap.parse_args()
    snaps = [s for f in a.snaps for s in json.load(open(f))]
    i, n = map(int, a.shard.split("/")); snaps = snaps[i::n]
    if a.limit:
        snaps = snaps[:a.limit]
    env = P.PushTEnv("arm", seed=a.seed, render=True, vmax=E.VMAX)
    rec = P.Recorder(env, a.dataset_root, "local/expert_arm_v5_dagger", "tip_xy", a.resume)
    sess = P.Session(env, rec, max_steps=10**9, auto_end_hold=10**9, render_idle=False)
    planner = expert_v4.PlannerV4(a.seed, 300, E.VMAX)
    log = open(os.path.join(a.dataset_root, "dagger_log.jsonl"), "a")
    t0, fails = time.time(), 0
    for j, s in enumerate(snaps):
        if j < a.start:
            continue
        sess.obs = env.reset(t_pose=tuple(s["t"]), tip_xy=tuple(s["tip"]))
        sess.target = env.cmd.copy(); sess.lift = False; sess.mode = "manual"
        sess.steps, sess.succ_run, sess.recording = 0, 0, True
        expert_v4.run_episode_v4(env, sess, planner)
        saved = not sess.recording
        if sess.recording:
            sess.stop(save=False, reason="total_fail"); fails += 1
        log.write(json.dumps(dict(idx=j, ep=s["ep"], step=s["step"], seed=s["seed"], policy_success=s["policy_success"],
                                   t=s["t"], tip=s["tip"], expert_success=saved)) + "\n"); log.flush()
        print(f"Zustand {j + 1}/{len(snaps)}: {'gespeichert' if saved else 'total_fail'}  gespeichert {sess.saved}  total_fail {fails}  [{time.time() - t0:.0f}s]", flush=True)
    rec.close()
    print(f"fertig: {sess.saved} gespeichert, {fails} total_fail von {len(snaps)}, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
