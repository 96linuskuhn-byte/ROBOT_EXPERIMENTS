#!/usr/bin/env python3
"""Wahrnehmungsnetz: Frontkamerabild -> T-Lage (x, y, Winkel). ResNet18 (ImageNet) + neuer Ausgabekopf.
Training auf Simulationsbildern mit exakter Lage; Test (a) auf neuen Simulationsbildern, (b) auf Frames der
Experten-Demos (die Verteilung, die die Policy sieht)."""
import glob, math, sys, time
import numpy as np, torch, torch.nn as nn, torchvision
from PIL import Image

torch.manual_seed(0)
dev = "mps" if torch.backends.mps.is_available() else "cpu"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1); STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def load(pattern):
    ims, ts = [], []
    for f in sorted(glob.glob(pattern)):
        d = np.load(f); ims.append(d["im"]); ts.append(d["t"])
    return np.concatenate(ims), np.concatenate(ts)


def targets(t):
    return np.stack([t[:, 0] * 1000 / 50, t[:, 1] * 1000 / 50, np.sin(t[:, 2]), np.cos(t[:, 2])], 1).astype(np.float32)  # x,y in 50 mm


def prep(ims_u8):
    x = torch.from_numpy(ims_u8).permute(0, 3, 1, 2).float() / 255
    return (x - MEAN) / STD


def metrics(p, t):
    pos = np.hypot((p[:, 0] - t[:, 0]) * 50, (p[:, 1] - t[:, 1]) * 50)
    da = np.arctan2(p[:, 2], p[:, 3]) - np.arctan2(t[:, 2], t[:, 3])
    ang = np.degrees(np.abs(np.arctan2(np.sin(da), np.cos(da))))
    return pos, ang


def predict(net, ims, bs=128):
    net.eval(); out = []
    with torch.no_grad():
        for i in range(0, len(ims), bs):
            out.append(net(prep(ims[i:i + bs]).to(dev)).cpu().numpy())
    return np.concatenate(out)


def show(name, p, t):
    pos, ang = metrics(p, t)
    print(f"{name:34s} Position Ø {pos.mean():5.2f} mm (Median {np.median(pos):5.2f}, 90% {np.percentile(pos,90):5.2f}) | "
          f"Winkel Ø {ang.mean():5.2f}° (Median {np.median(ang):5.2f}, 90% {np.percentile(ang,90):5.2f})", flush=True)


def demo_frames(stride=3, cache="outputs/percep/demo_frames.npz"):
    import os
    if os.path.exists(cache):
        d = np.load(cache); return d["im"], d["t"], d["ep"]
    from lerobot.datasets import LeRobotDataset
    ds = LeRobotDataset("local/expert_arm_v4", root="datasets/expert_arm_v4")
    ims, ts, eps = [], [], []
    for j in range(0, len(ds), stride):
        it = ds[j]
        im = (it["observation.images.front"].permute(1, 2, 0).numpy() * 255).astype(np.uint8)
        ims.append(np.array(Image.fromarray(im).resize((160, 120), Image.BILINEAR)))
        ts.append(it["observation.environment_state"].numpy()); eps.append(int(it["episode_index"]))
    out = (np.array(ims), np.array(ts, dtype=np.float32), np.array(eps))
    np.savez_compressed(cache, im=out[0], t=out[1], ep=out[2])
    return out


def run(name, Xtr, Ttr, Xsim, Tsim, Xdemo, Tdemo, epochs):
    print(f"\n=== {name}: Train {len(Xtr)} Bilder ===", flush=True)
    net = torchvision.models.resnet18(weights=torchvision.models.ResNet18_Weights.IMAGENET1K_V1)
    net.fc = nn.Linear(512, 4); net = net.to(dev)
    ytr = torch.tensor(targets(Ttr))
    opt = torch.optim.AdamW(net.parameters(), 5e-4, weight_decay=1e-4)
    steps = epochs * (len(Xtr) // 64)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 1e-3, total_steps=steps, pct_start=0.15)
    t0 = time.time()
    for ep in range(epochs):
        net.train(); perm = np.random.permutation(len(Xtr)); tot = 0
        for i in range(0, len(perm) - 63, 64):
            ix = perm[i:i + 64]
            x = prep(Xtr[ix]); x = x * (1 + 0.1 * torch.randn(len(ix), 1, 1, 1)) + 0.1 * torch.randn(len(ix), 3, 1, 1)
            loss = nn.functional.smooth_l1_loss(net(x.to(dev)), ytr[ix].to(dev), beta=0.1)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tot += loss.item()
        if ep % 4 == 3 or ep == epochs - 1:
            print(f"Epoche {ep+1}/{epochs}  Loss {tot/(len(perm)//64):.4f}  {time.time()-t0:.0f}s", flush=True)
    torch.save(net.state_dict(), f"outputs/percep/model_{name}.pt")
    show("  neue Simulationsbilder", predict(net, Xsim), targets(Tsim))
    show("  neue Demo-Episoden (nie gesehen)", predict(net, Xdemo), targets(Tdemo))


if __name__ == "__main__":
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    Xs, Ts = load("outputs/percep/train_*.npz"); Xsim, Tsim = load("outputs/percep/test_99.npz")
    Xd, Td, Ed = demo_frames()
    eps = np.unique(Ed); rng = np.random.default_rng(0); rng.shuffle(eps)
    te = np.isin(Ed, eps[:20]); tr = ~te
    print(f"Zufallsbilder {len(Xs)}, Demo-Frames {len(Xd)} (Train {tr.sum()} aus 80 Episoden, Test {te.sum()} aus 20 Episoden), Geraet {dev}", flush=True)
    mode = sys.argv[2] if len(sys.argv) > 2 else "both"
    if mode in ("both", "mix"):
        run("mix", np.concatenate([Xs, Xd[tr]]), np.concatenate([Ts, Td[tr]]), Xsim, Tsim, Xd[te], Td[te], epochs)
    if mode in ("both", "sim"):
        run("sim", Xs, Ts, Xsim, Tsim, Xd[te], Td[te], epochs)
