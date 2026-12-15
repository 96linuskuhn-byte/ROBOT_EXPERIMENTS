#!/usr/bin/env python3
"""Erzeugt Bilder + exakte T-Lage fuer das Wahrnehmungsnetz (Arm-Modus, Frontkamera).

Zufaellige T-Lage (breiter als der Demo-Bereich) und zufaellige Stabposition, Arm per IK dorthin.
    .venv/bin/python percep_data.py <anzahl> <seed> <ausgabe.npz>"""
import sys, time, math
import numpy as np
import push_t as P

n, seed, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
env = P.PushTEnv("arm", seed=seed, render=True, img_size=(120, 160), vmax=0.5)
rng = np.random.default_rng(seed)
IM, TP = [], []
t0 = time.time()
for i in range(n):
    pose = np.array([rng.uniform(0.15, 0.27), rng.uniform(-0.09, 0.09), rng.uniform(-math.pi, math.pi)])
    for _ in range(50):                                  # Stab irgendwo im Arbeitsbereich, nicht im T
        tip = np.array([rng.uniform(0.15, 0.27), rng.uniform(-0.11, 0.11)])
        if math.hypot(tip[0] - pose[0], tip[1] - pose[1]) > 0.075:
            break
    env.reset(t_pose=pose, tip_xy=tip)
    for _ in range(6):                                   # Arm einschwingen lassen
        env.step(tip, rng.random() < 0.5)
    obs = env.observe(render=True)
    IM.append(obs["front"]); TP.append(env.t_pose())
    if (i + 1) % 500 == 0:
        print(f"{i+1}/{n} {time.time()-t0:.0f}s", flush=True)
np.savez_compressed(out, im=np.array(IM, dtype=np.uint8), t=np.array(TP, dtype=np.float32))
