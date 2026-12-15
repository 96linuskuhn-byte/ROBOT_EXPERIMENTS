#!/usr/bin/env python3
"""Wertet eine trainierte Policy im Simulator aus (Arm-Modus, zufaellige T-Lagen).

    .venv/bin/python eval_policy.py outputs/<lauf>/checkpoints/<step>/pretrained_model --episodes 20 [--gif outputs/eval.gif]

Die Policy sieht NUR Kamerabilder und Gelenkzustand (kein Zugriff auf die T-Lage)."""
import argparse
import math
import time

import numpy as np
import torch
from PIL import Image

import push_t as P
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import get_policy_class, make_pre_post_processors


def load(ckpt, ddim_steps=None):
    cfg = PreTrainedConfig.from_pretrained(ckpt)
    if ddim_steps:      # schnellere Inferenz: DDIM mit wenigen Entrauschungsschritten (ohne neues Training)
        cfg.noise_scheduler_type, cfg.num_inference_steps = "DDIM", ddim_steps
    cfg.device = "mps" if torch.backends.mps.is_available() else "cpu"
    policy = get_policy_class(cfg.type).from_pretrained(ckpt, config=cfg).eval()
    pre, post = make_pre_post_processors(cfg, pretrained_path=ckpt)
    return cfg, policy, pre, post


def obs_to_batch(obs, cfg):
    b = {
        "observation.images.front": torch.from_numpy(obs["front"]).permute(2, 0, 1).float().div(255)[None],
        "observation.images.wrist": torch.from_numpy(obs["wrist"]).permute(2, 0, 1).float().div(255)[None],
        "observation.state": torch.from_numpy(obs["state"])[None],
    }
    if "observation.environment_state" in cfg.input_features:
        b["observation.environment_state"] = torch.from_numpy(obs["t_pose"])[None]
    return b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--episodes", type=int, default=20)
    ap.add_argument("--max-steps", type=int, default=600)
    ap.add_argument("--ddim-steps", type=int, default=None, help="DDIM mit N Entrauschungsschritten statt DDPM mit 100")
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--gif", default=None, help="Episode (siehe --gif-episode) als GIF speichern")
    ap.add_argument("--gif-episode", type=int, default=0, help="welche Episode aufgenommen wird; nur diese wird gespielt")
    a = ap.parse_args()
    cfg, policy, pre, post = load(a.ckpt, a.ddim_steps)
    env = P.PushTEnv("arm", seed=a.seed, vmax=0.35)
    ok, t0, res = 0, time.time(), []
    for ep in range(a.episodes):
        obs = env.reset()
        if a.gif and ep != a.gif_episode:
            continue          # Startlage wird gezogen (gleiche Zufallsfolge), aber nicht gespielt
        policy.reset()
        hold, best, frames = 0, 1e9, []
        for k in range(a.max_steps):
            with torch.no_grad():
                act = post(policy.select_action(pre(obs_to_batch(obs, cfg)))).squeeze().cpu().numpy()
            obs, _ = env.step(act[:2], lift=bool(act[2] > (P.TIP_Z + P.LIFT_Z) / 2))
            if a.gif and ep == a.gif_episode:
                frames.append(np.hstack([obs["front"], obs["wrist"]]))
            mt = obs["metrics"]
            best = min(best, mt["pos_err"])
            hold = hold + 1 if mt["success"] else 0
            if hold >= 10:
                break
        mt = obs["metrics"]
        ok += hold >= 10
        res.append((hold >= 10, mt["pos_err"], mt["ang_err"], k + 1))
        print(f"Episode {ep}: success={hold >= 10} pos={mt['pos_err'] * 100:.1f}cm ang={math.degrees(mt['ang_err']):.0f}° "
              f"beste_pos={best * 100:.1f}cm schritte={k + 1}", flush=True)
        if a.gif and ep == a.gif_episode and frames:
            ims = [Image.fromarray(f).quantize(colors=128) for f in frames[::2]]
            ims[0].save(a.gif, save_all=True, append_images=ims[1:], duration=100, loop=0, optimize=True)
    pe = np.mean([r[1] for r in res]) * 100
    print(f"\nErfolgsquote: {ok}/{a.episodes}  mittlerer Positionsfehler am Ende: {pe:.1f} cm  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
