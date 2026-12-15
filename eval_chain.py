#!/usr/bin/env python3
"""Wertet die Kette Bild -> Wahrnehmungsnetz -> T-Lage -> Policy -> Aktion im Simulator aus (Arm-Modus).

    .venv/bin/python eval_chain.py outputs/run_chain/checkpoints/<step>/pretrained_model --episodes 10 [--pose perceived|exact]

Die Policy sieht nur Gelenkwinkel und eine T-Lage (x, y, cos, sin). Bei --pose perceived stammt die Lage aus dem
Wahrnehmungsnetz (Frontkamerabild); bei --pose exact aus dem Simulator (nur zum Vergleich)."""
import argparse, math, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torchvision
from PIL import Image

import push_t as P
import percep_train as PT
from eval_policy import load


def load_percep():
    net = torchvision.models.resnet18(); net.fc = nn.Linear(512, 4)
    net.load_state_dict(torch.load("outputs/percep/model_mix.pt", map_location="cpu"))
    return net.to(PT.dev).eval()


def perceive(net, front):
    im = np.array(Image.fromarray(front).resize((160, 120), Image.BILINEAR))
    p = PT.predict(net, im[None])[0]
    th = math.atan2(p[2], p[3])
    return np.array([p[0] * 0.05, p[1] * 0.05, math.cos(th), math.sin(th)], np.float32), th


def write_video(frames, path):
    import av
    with av.open(str(path), "w") as c:
        st = c.add_stream("libx264", rate=20)
        st.width, st.height, st.pix_fmt = frames[0].shape[1], frames[0].shape[0], "yuv420p"
        st.options = {"crf": "20"}
        for f in frames:
            for p in st.encode(av.VideoFrame.from_ndarray(f, format="rgb24")):
                c.mux(p)
        for p in st.encode():
            c.mux(p)


def frame_of(obs, k):
    from PIL import ImageDraw
    im = Image.fromarray(np.hstack([obs["front"], obs["wrist"]]))
    mt = obs["metrics"]
    ImageDraw.Draw(im).text((6, 6), f"Schritt {k}  Fehler {mt['pos_err'] * 100:.1f} cm / {math.degrees(mt['ang_err']):.0f} Grad", fill=(255, 255, 255))
    return np.array(im)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt"); ap.add_argument("--episodes", type=int, default=10)
    ap.add_argument("--max-steps", type=int, default=400); ap.add_argument("--seed", type=int, default=2000)
    ap.add_argument("--video-dir", default=None, help="Ordner: Videos (MP4) der gescheiterten Episoden")
    ap.add_argument("--all-videos", action="store_true", help="auch Videos der erfolgreichen Episoden")
    ap.add_argument("--ddim-steps", type=int, default=10); ap.add_argument("--pose", default="perceived", choices=["perceived", "exact"])
    a = ap.parse_args()
    cfg, policy, pre, post = load(a.ckpt, a.ddim_steps)
    net = load_percep()
    env = P.PushTEnv("arm", seed=a.seed, vmax=0.35)
    ok, t0, res, perr = 0, time.time(), [], []
    for ep in range(a.episodes):
        obs = env.reset(); policy.reset()
        hold, best = 0, 1e9
        frames = [frame_of(obs, 0)] if a.video_dir else None
        for k in range(a.max_steps):
            tp = obs["t_pose"]
            if a.pose == "perceived":
                pose, th = perceive(net, obs["front"])
                perr.append((math.hypot(pose[0] - tp[0], pose[1] - tp[1]) * 1000,
                             abs(math.degrees(math.atan2(math.sin(th - tp[2]), math.cos(th - tp[2]))))))
            else:
                pose = np.array([tp[0], tp[1], math.cos(tp[2]), math.sin(tp[2])], np.float32)
            batch = {"observation.state": torch.from_numpy(obs["state"])[None],
                     "observation.environment_state": torch.from_numpy(pose)[None]}
            with torch.no_grad():
                act = post(policy.select_action(pre(batch))).squeeze().cpu().numpy()
            obs, _ = env.step(act[:2], lift=bool(act[2] > (P.TIP_Z + P.LIFT_Z) / 2))
            if frames is not None:
                frames.append(frame_of(obs, k + 1))
            mt = obs["metrics"]
            best = min(best, mt["pos_err"])
            hold = hold + 1 if mt["success"] else 0
            if hold >= 10:
                break
        mt = obs["metrics"]
        ok += hold >= 10
        if frames is not None and (hold < 10 or a.all_videos):
            Path(a.video_dir).mkdir(parents=True, exist_ok=True)
            write_video(frames + [frames[-1]] * 20, Path(a.video_dir) / f"ep{ep:02d}_{'erfolg' if hold >= 10 else 'fehlschlag'}_{mt['pos_err'] * 100:.0f}cm_{math.degrees(mt['ang_err']):.0f}grad.mp4")
        res.append((hold >= 10, mt["pos_err"], mt["ang_err"], k + 1))
        print(f"Episode {ep}: success={hold >= 10} pos={mt['pos_err'] * 100:.1f}cm ang={math.degrees(mt['ang_err']):.0f}° "
              f"beste_pos={best * 100:.1f}cm schritte={k + 1}", flush=True)
    pe = np.mean([r[1] for r in res]) * 100
    extra = f"  Wahrnehmungsfehler im Betrieb: Ø {np.mean([e[0] for e in perr]):.2f} mm / {np.mean([e[1] for e in perr]):.2f}°" if perr else ""
    print(f"\nErfolgsquote ({a.pose}): {ok}/{a.episodes}  mittlerer Positionsfehler am Ende: {pe:.1f} cm  ({time.time() - t0:.0f}s){extra}")


if __name__ == "__main__":
    main()
