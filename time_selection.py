#!/usr/bin/env python3
"""Misst die Zeit pro Auswahl "beste von N" (ziehen / Zwilling / bewerten) und einzelne Simulatorschritte.
    .venv/bin/python time_selection.py <ckpt> [--states 6] [--reps 3]
Zeitbudget am echten Roboter: n_action_steps Schritte bei 20 Hz (Checkpoint v5: 32 Schritte = 1600 ms); die Auswahl kann waehrend der Ausfuehrung der vorigen Folge laufen."""
import argparse, time
import numpy as np
import push_t as P
from pusht.types import MID_LIFT
from pusht.robot import SimRobot
from pusht.pose import NetPose
from pusht.proposer import PolicyProposer
from pusht.twin import SnapshotTwin, SyncedTwin
from pusht.scoring import ValueScorer


def med(x): return float(np.median(x)) * 1000


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("ckpt")
    ap.add_argument("--states", type=int, default=6); ap.add_argument("--reps", type=int, default=3); ap.add_argument("--seed", type=int, default=6000)
    a = ap.parse_args()
    env = P.PushTEnv("arm", seed=a.seed, vmax=0.35); robot = SimRobot(env)
    est = NetPose(); prop = PolicyProposer(a.ckpt, 10); scorer = ValueScorer(0.3)
    twins = {"snapshot": SnapshotTwin(env), "synced": SyncedTwin()}
    # Einzelschritte
    obs = robot.reset(); x = obs.tip[:2].copy()
    env.render_obs = True; t = []
    for _ in range(30): t0 = time.perf_counter(); robot.act(x, False); t.append(time.perf_counter() - t0)
    env.render_obs = False; u = []
    for _ in range(60): t0 = time.perf_counter(); robot.act(x, False); u.append(time.perf_counter() - t0)
    env.render_obs = True
    t_per = []; obs = robot.act(x, False)
    for _ in range(20): t0 = time.perf_counter(); est.estimate(obs); t_per.append(time.perf_counter() - t0)
    print(f"Simulatorschritt mit Rendern: {med(t):.1f} ms, ohne Rendern: {med(u):.1f} ms;  Wahrnehmungsnetz: {med(t_per):.1f} ms")
    # Zustaende aus laufender Policy
    states = []; K = prop.n_steps; budget = K * 50
    obs = robot.reset(); prop.reset(); chunk = []
    for k in range((a.states + 1) * K):
        pose = est.estimate(obs); prop.observe(obs.state, pose)
        if not chunk:
            chunk = list(prop.sample(1)[0])
            if k > 0: states.append((obs, pose))
        act = chunk.pop(0); obs = robot.act(act[:2], act[2] > MID_LIFT)
    print(f"{len(states)} Zustaende, je {a.reps} Wiederholungen; Folge = {K} Schritte, Budget {budget} ms\n")
    print(f"{'N':>3} {'Zwilling':>9} {'ziehen':>8} {'Zwilling':>9} {'bewerten':>9} {'gesamt':>8}   (ms, Median)")
    for n in (1, 4, 8, 16, 32):
        for name, tw in twins.items():
            if n == 1 and name == "synced": continue
            rs = []
            for ob, pose in states:
                # Beobachtungshistorie fuer diesen Zustand setzen, der Simulator steht danach wieder im Zustand 'ob' nicht -> nur Zeitmessung
                prop.observe(ob.state, pose)
                for _ in range(a.reps):
                    t0 = time.perf_counter(); acts = prop.sample(n); t1 = time.perf_counter()
                    if n > 1:
                        fin = tw.evaluate(ob, pose, acts); t2 = time.perf_counter(); scorer(fin); t3 = time.perf_counter()
                    else:
                        t2 = t3 = t1
                    rs.append((t1 - t0, t2 - t1, t3 - t2))
            r = np.array(rs)
            print(f"{n:>3} {name if n > 1 else '-':>9} {med(r[:, 0]):8.0f} {med(r[:, 1]):9.0f} {med(r[:, 2]):9.1f} {med(r.sum(1)):8.0f}")


if __name__ == "__main__":
    main()
