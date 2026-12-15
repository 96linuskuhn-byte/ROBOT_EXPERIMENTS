"""Rendert Experten-Demos (Arm-Modus) als GIF: links Frontkamera, rechts Handgelenkkamera."""
import sys
import numpy as np
from PIL import Image
import push_t as P
import expert as E


def main(n_demos=3, seed=7):
    env = P.PushTEnv("arm", seed=seed, vmax=E.VMAX)
    sess = P.Session(env, None, max_steps=10**9, render_idle=True)
    planner = E.Planner(seed, 400, E.VMAX)
    made = 0
    while made < n_demos:
        sess.new_scene()
        frames = []

        def step_fn(xy, lift):
            sess.lift = lift
            sess.tick([], target=np.asarray(xy, float))
            o = sess.obs
            frames.append(np.hstack([o["front"], o["wrist"]]))

        for _ in range(40):
            if env.metrics()["success"]:
                break
            prim, c = planner.plan(env.tip_pos()[:2], env.t_pose())
            if prim is None:
                continue
            E.run_primitive(env, prim, step_fn)
        if not env.metrics()["success"] or len(frames) > 400:
            continue
        made += 1
        imgs = [Image.fromarray(f).quantize(colors=128, method=Image.Quantize.MEDIANCUT) for f in frames[::2]]
        path = f"outputs/demo_gifs/demo_{made}.gif"
        imgs[0].save(path, save_all=True, append_images=imgs[1:], duration=100, loop=0, optimize=True)
        print(path, len(frames), "Frames", flush=True)


if __name__ == "__main__":
    main()
