import math, sys
import numpy as np, torch, torch.nn as nn
torch.manual_seed(0); np.random.seed(0)
d = np.load(sys.argv[1] if len(sys.argv) > 1 else "outputs/probe_feats.npz")
F, S, T, EP = d["F"], d["S"], d["T"], d["EP"]
tgt = np.stack([T[:, 0] * 1000, T[:, 1] * 1000, np.sin(T[:, 2]) * 100, np.cos(T[:, 2]) * 100], 1).astype(np.float32)  # mm, mm, +-100
eps = np.unique(EP); rng = np.random.default_rng(0); rng.shuffle(eps)
te_eps = set(eps[: len(eps) // 5]); te = np.array([e in te_eps for e in EP]); tr = ~te
print(f"Frames: {len(F)}  Train {tr.sum()}  Test {te.sum()} (ganze Episoden getrennt)")
print(f"T-Lage im Test: x {T[te,0].min()*1000:.0f}..{T[te,0].max()*1000:.0f} mm, y {T[te,1].min()*1000:.0f}..{T[te,1].max()*1000:.0f} mm")

def fit_eval(X, name, hidden=256, epochs=300):
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    x = torch.tensor((X - mu) / sd, dtype=torch.float32); y = torch.tensor(tgt)
    ymu, ysd = y[tr].mean(0), y[tr].std(0)
    net = nn.Sequential(nn.Linear(X.shape[1], hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 4)) if hidden else nn.Linear(X.shape[1], 4)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    xt, yt = x[tr], ((y - ymu) / ysd)[tr]
    for ep in range(epochs):
        perm = torch.randperm(len(xt))
        for i in range(0, len(xt), 256):
            ix = perm[i:i + 256]
            loss = nn.functional.mse_loss(net(xt[ix]), yt[ix]); opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    with torch.no_grad():
        p = (net(x[te]) * ysd + ymu).numpy()
    t = tgt[te]
    pos = np.hypot(p[:, 0] - t[:, 0], p[:, 1] - t[:, 1])
    ang = np.degrees(np.abs(np.arctan2(np.sin(np.arctan2(p[:,2], p[:,3]) - np.arctan2(t[:,2], t[:,3])), np.cos(np.arctan2(p[:,2], p[:,3]) - np.arctan2(t[:,2], t[:,3])))))
    print(f"{name:42s} Position Ø {pos.mean():5.1f} mm (Median {np.median(pos):5.1f}, 90% {np.percentile(pos,90):5.1f}) | Winkel Ø {ang.mean():5.1f}° (Median {np.median(ang):5.1f}, 90% {np.percentile(ang,90):5.1f})")

# Grundlinie: immer die mittlere Lage raten
m = tgt[tr].mean(0); pos = np.hypot(tgt[te][:,0]-m[0], tgt[te][:,1]-m[1])
print(f"{'Grundlinie: mittlere Lage raten':42s} Position Ø {pos.mean():5.1f} mm | Winkel: ~90° (zufaellig)")
fit_eval(S, "nur Gelenkwinkel (6)")
fit_eval(F[:, :64], "nur Frontkamera-Zahlen (64)")
fit_eval(F[:, 64:], "nur Handgelenk-Zahlen (64)")
fit_eval(F, "beide Kameras (128)")
fit_eval(np.concatenate([F, S], 1), "beide Kameras + Gelenkwinkel")
fit_eval(np.concatenate([F, S], 1), "  dasselbe, nur linear (kein Netz)", hidden=0)
