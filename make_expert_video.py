"""Rendert Demos des aktuellen Experten (Arm-Modus) als MP4 (H.264) und GIF.
Links Frontkamera, rechts Handgelenkkamera, exakt der Ablauf der Aufnahme (expert.run_episode).

    .venv/bin/python make_expert_video.py [anzahl] [seed]"""
import sys
import av
import numpy as np
from PIL import Image
import push_t as P
import expert as E


def main(n_demos=1, seed=21, out="outputs/expert_videos"):
    from pathlib import Path
    Path(out).mkdir(parents=True, exist_ok=True)
    env = P.PushTEnv("arm", seed=seed, vmax=E.VMAX)
    env.random_tip = True
    sess = P.Session(env, None, max_steps=10**9, render_idle=True)
    planner = E.Planner(seed, 80, E.VMAX)
    made, tries = 0, 0
    while made < n_demos and tries < 10:
        tries += 1
        sess.new_scene()
        frames = []
        tick = sess.tick

        def tick_rec(*a, **k):
            r = tick(*a, **k)
            o = sess.obs
            frames.append(np.hstack([o["front"], o["wrist"]]))
            return r

        sess.tick = tick_rec
        E.run_episode(env, sess, planner)
        sess.tick = tick
        mt = env.metrics()
        if not mt["success"]:
            print(f"Versuch {tries}: nicht erfolgreich, verworfen", flush=True)
            continue
        for _ in range(20):                    # eine Sekunde Standbild am Ende
            frames.append(frames[-1])
        made += 1
        mp4 = f"{out}/expert_demo_{made}.mp4"
        with av.open(mp4, "w") as c:
            s = c.add_stream("libx264", rate=20)
            s.width, s.height, s.pix_fmt = frames[0].shape[1], frames[0].shape[0], "yuv420p"
            s.options = {"crf": "20"}
            for f in frames:
                for p in s.encode(av.VideoFrame.from_ndarray(f, format="rgb24")):
                    c.mux(p)
            for p in s.encode():
                c.mux(p)
        imgs = [Image.fromarray(f).quantize(colors=128, method=Image.Quantize.MEDIANCUT) for f in frames[::2]]
        gif = f"{out}/expert_demo_{made}.gif"
        imgs[0].save(gif, save_all=True, append_images=imgs[1:], duration=100, loop=0, optimize=True)
        print(f"{mp4}  {len(frames)} Frames ({len(frames) / 20:.1f} s), Endfehler {mt['pos_err'] * 100:.2f} cm / "
              f"{np.degrees(mt['ang_err']):.1f}°", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1, int(sys.argv[2]) if len(sys.argv) > 2 else 21)
