#!/usr/bin/env python3
"""Fortschrittspanel: Demo-Aufnahme, Training, Auswertung.

    .venv/bin/python progress.py            # einmal ausgeben
    .venv/bin/python progress.py --watch    # alle 10 s neu zeichnen
    .venv/bin/python progress.py --json     # Rohdaten
"""
import argparse
import json
import re
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REC_LOG = HERE / "outputs" / "expert_arm_rec.log"
REC_METRICS = HERE / "datasets" / "expert_arm" / "push_t_episode_metrics.jsonl"
TRAIN_LOG = HERE / "outputs" / "run50.log"
TRAIN_DIR = HERE / "outputs" / "run50"
REC_TARGET = 100


def num(x):
    return int(float(x[:-1]) * 1000) if x.endswith("K") else int(float(x))


def running(pat):
    return subprocess.run(["pgrep", "-f", pat], capture_output=True).returncode == 0


def rec_status():
    d = dict(target=REC_TARGET, saved=0, attempts=0, frames=0, elapsed=0.0, running=running("expert.py --mode arm"))
    if REC_LOG.exists():
        t = REC_LOG.read_text(errors="ignore")
        m = re.findall(r"Versuch (\d+): gespeicherte Erfolgs-Episoden (\d+)/\d+\s+\[(\d+)s\]", t)
        if m:
            d["attempts"], d["saved"], d["elapsed"] = int(m[-1][0]), int(m[-1][1]), float(m[-1][2])
    if REC_METRICS.exists():
        rows = [json.loads(x) for x in REC_METRICS.read_text().splitlines() if x.strip()]
        d["frames"] = sum(r["frames"] for r in rows)
        d["mean_len"] = d["frames"] / len(rows) if rows else 0
        d["mean_pos_cm"] = 100 * sum(r["pos_err"] for r in rows) / len(rows) if rows else 0
        d["lengths"] = [r["frames"] for r in rows]
    d["yield"] = d["saved"] / d["attempts"] if d["attempts"] else 0
    d["rate"] = d["elapsed"] / d["saved"] if d["saved"] else 0
    d["eta"] = (d["target"] - d["saved"]) * d["rate"] if d["running"] else 0
    return d


def train_status():
    d = dict(step=0, total=0, loss=[], running=running("lerobot-train"), ckpts=[])
    if TRAIN_LOG.exists():
        t = TRAIN_LOG.read_text(errors="ignore").replace("\r", "\n")
        for m in re.finditer(r"step:(\S+) smpl:\S+ ep:\S+ epch:(\S+) loss:(\S+) grdn:(\S+) lr:(\S+) .*?step_s:(\S+)", t):
            d["loss"].append((num(m.group(1)), float(m.group(3))))
            d["epoch"], d["grad"], d["lr"], d["step_s"] = float(m.group(2)), float(m.group(4)), m.group(5), float(m.group(6))
        tq = re.findall(r"(\d+)/(\d+) \[", t)
        d["total"] = int(tq[-1][1]) if tq else 0
        d["tqdm_step"] = int(tq[-1][0]) if tq else 0
    if d["loss"]:
        d["step"] = d.get("tqdm_step") or d["loss"][-1][0]
    if d["total"] and d.get("step_s"):
        d["eta"] = (d["total"] - d["step"]) * d["step_s"]
    if TRAIN_DIR.exists():
        d["ckpts"] = sorted(p.name for p in (TRAIN_DIR / "checkpoints").glob("0*"))
    return d


def bar(frac, w=30):
    n = int(round(max(0, min(1, frac)) * w))
    return "█" * n + "░" * (w - n)


def fmt_t(s):
    s = int(s)
    return f"{s // 3600}h {s % 3600 // 60:02d}m" if s >= 3600 else f"{s // 60}m {s % 60:02d}s"


def spark(vals, w=40):
    if not vals:
        return ""
    blocks = "▁▂▃▄▅▆▇█"
    step = max(1, len(vals) // w)
    v = [sum(vals[i:i + step]) / len(vals[i:i + step]) for i in range(0, len(vals), step)]
    lo, hi = min(v), max(v)
    return "".join(blocks[int((x - lo) / (hi - lo + 1e-9) * 7)] for x in v)


def panel():
    r, t = rec_status(), train_status()
    L = ["┌─ 1  Demo-Aufnahme (Experte, Arm-Modus) " + ("● läuft" if r["running"] else "○ fertig/gestoppt")]
    L.append(f"│ Demos      {bar(r['saved'] / r['target'])} {r['saved']}/{r['target']}")
    L.append(f"│ Versuche   {r['attempts']}   Erfolgsquote {100 * r['yield']:.0f} %   {r['rate']:.1f} s pro Demo   Rest ≈ {fmt_t(r['eta'])}")
    if r["frames"]:
        L.append(f"│ Frames     {r['frames']}   Ø {r['mean_len']:.0f} pro Demo (20 Hz = {r['mean_len'] / 20:.1f} s)   Ø Endfehler {r['mean_pos_cm']:.2f} cm")
        L.append(f"│ Länge      {spark(r['lengths'])}")
    L.append("├─ 2  Training (Diffusion-Policy, Kamerabilder, 50 Demos)  " + ("● läuft" if t["running"] else "○ gestoppt/fertig"))
    if t["total"]:
        L.append(f"│ Schritte   {bar(t['step'] / t['total'])} {t['step']}/{t['total']}   Rest ≈ {fmt_t(t.get('eta', 0))}")
    if t["loss"]:
        ls = [x[1] for x in t["loss"]]
        L.append(f"│ Loss       jetzt {ls[-1]:.3f}   Start {ls[0]:.3f}   Min {min(ls):.3f}   (Ziel: fallend, wird nie 0)")
        L.append(f"│ Verlauf    {spark(ls)}")
        L.append(f"│ Epochen    {t.get('epoch', 0):.2f}   Gradient {t.get('grad', 0):.1f}   Lernrate {t.get('lr', '?')}   {t.get('step_s', 0):.2f} s/Schritt")
    L.append(f"│ Checkpoints {', '.join(t['ckpts']) or 'noch keine'}")
    L.append("└─ 3  Auswertung im Simulator:  noch nicht gelaufen (`eval_policy.py <checkpoint>` → Erfolgsquote)")
    return "\n".join(L)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--watch", action="store_true")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    if a.json:
        print(json.dumps(dict(rec=rec_status(), train=train_status()), default=str))
    elif a.watch:
        while True:
            print("\033[2J\033[H" + panel() + f"\n\n{time.strftime('%H:%M:%S')}  (Strg+C beendet)", flush=True)
            time.sleep(10)
    else:
        print(panel())
