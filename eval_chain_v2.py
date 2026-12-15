#!/usr/bin/env python3
"""Auswertung der Kette mit den getrennten Bausteinen aus chain_runtime.py (Ergebnisse wie eval_chain_bon.py bei --twin snapshot).

    .venv/bin/python eval_chain_v2.py <ckpt> --n 16 --twin snapshot|synced --pose net|exact|noisy --episodes 60 --seed 6000

--twin snapshot : Vorausspielen im selben Simulator (Orakel).  --twin synced : eigener Zwilling, gestellt aus Gelenkwinkeln + Lageschaetzung.
--pose noisy    : exakte Lage + Rauschen (--noise-mm, --noise-deg, --drop).
--config datei.json setzt Standardwerte (siehe configs/); jeder Lauf schreibt outputs/runs/<zeit>_<label>/meta.json + result.json."""
import argparse, math, time
from pathlib import Path
import numpy as np

import push_t as P
from pusht.types import MID_LIFT
from pusht.robot import SimRobot
from pusht.pose import NetPose, TruePose, NoisyPose
from pusht.proposer import PolicyProposer
from pusht.twin import SnapshotTwin, SyncedTwin
from pusht.scoring import ValueScorer
from pusht.selection import BestOfN
from pusht import runmeta
from eval_chain import frame_of, write_video


def build(a):
    env = P.PushTEnv("arm", seed=a.seed, vmax=0.35)
    robot = SimRobot(env)
    est = {"net": lambda: NetPose(), "exact": lambda: TruePose(),
           "noisy": lambda: NoisyPose(a.noise_mm, a.noise_deg, a.drop, seed=a.seed)}[a.pose]()
    prop = PolicyProposer(a.ckpt, a.ddim_steps)
    twin = None if a.n == 1 else (SnapshotTwin(env) if a.twin == "snapshot" else SyncedTwin())
    ctrl = BestOfN(prop, twin, ValueScorer(a.w_fine), a.n)
    return robot, est, prop, ctrl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt", nargs="?", default=None, help="Checkpoint-Ordner (pretrained_model); alternativ in der Config")
    ap.add_argument("--config", default=None, help="JSON mit Standardwerten, z.B. configs/eval_best_of_16_oracle.json")
    ap.add_argument("--label", default="eval_chain"); ap.add_argument("--run-dir", default=None)
    ap.add_argument("--episodes", type=int, default=60)
    ap.add_argument("--max-steps", type=int, default=400); ap.add_argument("--seed", type=int, default=6000)
    ap.add_argument("--ddim-steps", type=int, default=10); ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--w-fine", type=float, default=0.3); ap.add_argument("--video-dir", default=None)
    ap.add_argument("--twin", default="snapshot", choices=["snapshot", "synced"])
    ap.add_argument("--pose", default="net", choices=["net", "exact", "noisy"])
    ap.add_argument("--noise-mm", type=float, default=1.5); ap.add_argument("--noise-deg", type=float, default=1.5)
    ap.add_argument("--drop", type=float, default=0.0)
    a = runmeta.apply_config(ap)
    if not a.ckpt:
        ap.error("Checkpoint fehlt (Argument oder Config)")
    run_dir = runmeta.start_run(vars(a), a.run_dir, a.label)
    robot, est, prop, ctrl = build(a)
    ok, t0, res, perr, sel, tm = 0, time.time(), [], [], [], []
    for ep in range(a.episodes):
        obs = robot.reset(); prop.reset()
        hold, best, chunk = 0, 1e9, []
        frames = [frame_of(dict(front=obs.front, wrist=obs.wrist, metrics=obs.metrics), 0)] if a.video_dir else None
        for k in range(a.max_steps):
            pose = est.estimate(obs)
            tp = obs.truth
            perr.append((math.hypot(pose[0] - tp[0], pose[1] - tp[1]) * 1000,
                         abs(math.degrees(math.atan2(pose[3] * math.cos(tp[2]) - pose[2] * math.sin(tp[2]),
                                                     pose[2] * math.cos(tp[2]) + pose[3] * math.sin(tp[2]))))))
            prop.observe(obs.state, pose)
            if not chunk:
                s = ctrl.select(obs, pose)
                chunk = list(s.chunk)
                tm.append((s.t_sample, s.t_twin, s.t_score))
                if a.n > 1:
                    sel.append((s.score_best, s.score_median))
            act = chunk.pop(0)
            obs = robot.act(act[:2], act[2] > MID_LIFT)
            if frames is not None:
                frames.append(frame_of(dict(front=obs.front, wrist=obs.wrist, metrics=obs.metrics), k + 1))
            mt = obs.metrics
            best = min(best, mt["pos_err"])
            hold = hold + 1 if mt["success"] else 0
            if hold >= 10:
                break
        mt = obs.metrics
        ok += hold >= 10
        if frames is not None and hold < 10:
            Path(a.video_dir).mkdir(parents=True, exist_ok=True)
            write_video(frames + [frames[-1]] * 20, Path(a.video_dir) / f"ep{ep:02d}_fehlschlag_{mt['pos_err'] * 100:.0f}cm_{math.degrees(mt['ang_err']):.0f}grad.mp4")
        res.append((hold >= 10, mt["pos_err"], mt["ang_err"], k + 1))
        print(f"Episode {ep}: success={hold >= 10} pos={mt['pos_err'] * 100:.1f}cm ang={math.degrees(mt['ang_err']):.0f}° "
              f"beste_pos={best * 100:.1f}cm schritte={k + 1}", flush=True)
    pe = np.mean([r[1] for r in res]) * 100
    tm = np.array(tm)
    extra = f"  Auswahl: Ø Score beste {np.mean([s[0] for s in sel]):.2f} vs. Median {np.mean([s[1] for s in sel]):.2f}" if sel else ""
    print(f"\nErfolgsquote (beste von {a.n}, Zwilling {a.twin}, Lage {a.pose}): {ok}/{a.episodes}  mittlerer Positionsfehler am Ende: {pe:.1f} cm  ({time.time() - t0:.0f}s)"
          f"  Lagefehler Ø {np.mean([e[0] for e in perr]):.2f} mm / {np.mean([e[1] for e in perr]):.2f}°{extra}")
    runmeta.finish_run(run_dir, {"erfolge": int(ok), "episoden": a.episodes, "positionsfehler_cm": float(pe), "dauer_s": round(time.time() - t0),
                                 "lagefehler_mm": float(np.mean([e[0] for e in perr])), "lagefehler_grad": float(np.mean([e[1] for e in perr])),
                                 "episoden_ergebnis": [dict(erfolg=bool(r[0]), pos_cm=r[1] * 100, schritte=r[3]) for r in res]})
    print(f"Zeit pro Auswahl (Median): ziehen {np.median(tm[:, 0]) * 1000:.0f} ms, Zwilling {np.median(tm[:, 1]) * 1000:.0f} ms, bewerten {np.median(tm[:, 2]) * 1000:.1f} ms")


if __name__ == "__main__":
    main()
