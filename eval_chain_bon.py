#!/usr/bin/env python3
"""Kette Bild -> Wahrnehmung -> T-Lage -> Policy, aber mit "beste von N": Alle n_action_steps Schritte zieht die Policy N Aktionsfolgen
(verschiedenes Rauschen), jede wird im Simulator (gesicherter Zustand) vorausgespielt und mit der Wertfunktion V bewertet; die beste
wird ausgefuehrt.  Bewertung: Score = V(T-Lage nach der Folge) + W_FINE * (Positionsfehler/1 cm + Winkelfehler/10 Grad).
Hinweis: Die Bewertung nutzt die exakte T-Lage aus dem Simulator (Orakel) -- das testet die Obergrenze, nicht den Realbetrieb.

    .venv/bin/python eval_chain_bon.py <ckpt> --n 16 --episodes 60 --seed 6000 [--w-fine 0.3] [--video-dir D]
--n 1 entspricht der normalen Auswertung (nur andere Zufallszahlen)."""
import argparse, math, os, time
from pathlib import Path
import numpy as np, torch, mujoco

os.environ.setdefault("WM_PATH", "outputs/wm_arm/model_arm.pt")
import push_t as P
from eval_policy import load
from eval_chain import load_percep, perceive, frame_of, write_video
from expert_v4 import value
from lerobot.policies.utils import populate_queues

OBS_KEYS = ("observation.state", "observation.environment_state")


class Snapshot:
    def __init__(self, env):
        self.env = env; self.d = mujoco.MjData(env.model)

    def save(self):
        e = self.env
        mujoco.mj_copyData(self.d, e.model, e.data)
        self.s = (e.cmd.copy(), float(e.cmd_z), np.array(e.q_ik, float), int(e.n_steps))

    def restore(self):
        e = self.env
        mujoco.mj_copyData(e.data, e.model, self.d)
        e.cmd = self.s[0].copy(); e.cmd_z = self.s[1]; e.q_ik = self.s[2].copy(); e.n_steps = self.s[3]


def score_pose(pose, w_fine):
    v = float(value(np.asarray(pose, float)[None])[0])
    pe = math.hypot(pose[0] - P.GOAL[0], pose[1] - P.GOAL[1]); ae = abs(P.wrap_pi(pose[2] - P.GOAL[2]))
    return v + w_fine * (pe / 0.01 + ae / math.radians(10)), v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt"); ap.add_argument("--episodes", type=int, default=60)
    ap.add_argument("--max-steps", type=int, default=400); ap.add_argument("--seed", type=int, default=6000)
    ap.add_argument("--ddim-steps", type=int, default=10); ap.add_argument("--n", type=int, default=16)
    ap.add_argument("--w-fine", type=float, default=0.3); ap.add_argument("--video-dir", default=None)
    a = ap.parse_args()
    cfg, policy, pre, post = load(a.ckpt, a.ddim_steps)
    net = load_percep()
    env = P.PushTEnv("arm", seed=a.seed, vmax=0.35)
    snap = Snapshot(env)
    mid = (P.TIP_Z + P.LIFT_Z) / 2
    ok, t0, res, perr, picks = 0, time.time(), [], [], []
    for ep in range(a.episodes):
        obs = env.reset(); policy.reset()
        hold, best, chunk = 0, 1e9, []
        frames = [frame_of(obs, 0)] if a.video_dir else None
        for k in range(a.max_steps):
            tp = obs["t_pose"]
            pose, th = perceive(net, obs["front"])
            perr.append((math.hypot(pose[0] - tp[0], pose[1] - tp[1]) * 1000,
                         abs(math.degrees(math.atan2(math.sin(th - tp[2]), math.cos(th - tp[2]))))))
            batch = {"observation.state": torch.from_numpy(obs["state"])[None],
                     "observation.environment_state": torch.from_numpy(pose)[None]}
            with torch.no_grad():
                batch = pre(batch)
                policy._queues = populate_queues(policy._queues, batch)
                if not chunk:
                    stack = {kk: torch.stack(list(policy._queues[kk]), dim=1).expand(a.n, -1, -1).contiguous() for kk in OBS_KEYS}
                    acts = post(policy.diffusion.generate_actions(stack)).cpu().numpy()      # (N, n_action_steps, 3)
                    if a.n == 1:
                        j = 0
                    else:
                        snap.save(); env.render_obs = False; sc = []
                        for i in range(a.n):
                            for st in acts[i]:
                                env.step(st[:2], lift=bool(st[2] > mid))
                            sc.append(score_pose(env.t_pose(), a.w_fine)[0]); snap.restore()
                        env.render_obs = True
                        j = int(np.argmin(sc)); picks.append((sc[j], float(np.median(sc))))
                    chunk = list(acts[j])
            act = chunk.pop(0)
            obs, _ = env.step(act[:2], lift=bool(act[2] > mid))
            if frames is not None:
                frames.append(frame_of(obs, k + 1))
            mt = obs["metrics"]
            best = min(best, mt["pos_err"])
            hold = hold + 1 if mt["success"] else 0
            if hold >= 10:
                break
        mt = obs["metrics"]
        ok += hold >= 10
        if frames is not None and hold < 10:
            Path(a.video_dir).mkdir(parents=True, exist_ok=True)
            write_video(frames + [frames[-1]] * 20, Path(a.video_dir) / f"ep{ep:02d}_fehlschlag_{mt['pos_err'] * 100:.0f}cm_{math.degrees(mt['ang_err']):.0f}grad.mp4")
        res.append((hold >= 10, mt["pos_err"], mt["ang_err"], k + 1))
        print(f"Episode {ep}: success={hold >= 10} pos={mt['pos_err'] * 100:.1f}cm ang={math.degrees(mt['ang_err']):.0f}° "
              f"beste_pos={best * 100:.1f}cm schritte={k + 1}", flush=True)
    pe = np.mean([r[1] for r in res]) * 100
    sel = f"  Auswahl: Ø Score beste {np.mean([p[0] for p in picks]):.2f} vs. Median {np.mean([p[1] for p in picks]):.2f}" if picks else ""
    print(f"\nErfolgsquote (beste von {a.n}): {ok}/{a.episodes}  mittlerer Positionsfehler am Ende: {pe:.1f} cm  ({time.time() - t0:.0f}s)"
          f"  Wahrnehmungsfehler Ø {np.mean([e[0] for e in perr]):.2f} mm / {np.mean([e[1] for e in perr]):.2f}°{sel}")


if __name__ == "__main__":
    main()
