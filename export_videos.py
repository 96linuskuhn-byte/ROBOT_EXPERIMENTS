#!/usr/bin/env python3
"""Wandelt die AV1-Videos des Datensatzes in H.264 um (abspielbar in QuickTime/Vorschau).
Pro Episode eine Datei: links Frontkamera, rechts Handgelenkkamera.

    .venv/bin/python export_videos.py [datasets/expert_arm] [ausgabeordner]"""
import sys
from pathlib import Path

import av
import numpy as np


def frames(path):
    with av.open(str(path)) as c:
        return [f.to_ndarray(format="rgb24") for f in c.decode(video=0)]


def main(ds="datasets/expert_arm", out="outputs/demos_h264"):
    ds, out = Path(ds), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    fronts = sorted((ds / "videos/observation.images.front/chunk-000").glob("file-*.mp4"))
    for f in fronts:
        w = ds / "videos/observation.images.wrist/chunk-000" / f.name
        a, b = frames(f), frames(w)
        n = min(len(a), len(b))
        target = out / f"episode_{int(f.stem.split('-')[1]):03d}.mp4"
        with av.open(str(target), "w") as o:
            s = o.add_stream("libx264", rate=20)
            s.width, s.height, s.pix_fmt = a[0].shape[1] * 2, a[0].shape[0], "yuv420p"
            s.options = {"crf": "20"}
            for i in range(n):
                fr = av.VideoFrame.from_ndarray(np.hstack([a[i], b[i]]), format="rgb24")
                for p in s.encode(fr):
                    o.mux(p)
            for p in s.encode():
                o.mux(p)
    print(f"{len(fronts)} Videos in {out}")


if __name__ == "__main__":
    main(*sys.argv[1:])
