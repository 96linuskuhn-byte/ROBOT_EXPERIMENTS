#!/usr/bin/env python3
"""Erreichbarkeit: Anteil zufaelliger Schuebe, deren Anfahr- und Endpunkt im Arbeitsbereich liegen (in_ws),
plus Dreh-Schub-Suche mit dem Weltmodell: gibt es einen Schub, nach dem die Erreichbarkeit deutlich besser ist?"""
import json, math, sys
import numpy as np
import expert as E
import expert_v2 as V
import push_t as P

rng = np.random.default_rng(5)
WM = V.WM()


def reach(pose, n=4000):
    th = rng.uniform(-math.pi, math.pi, n); s = rng.uniform(-0.04, 0.04, n)
    L = np.full(n, 0.05); a = rng.uniform(*E.A_RANGE, n)
    p0, p1 = V.build_vec(np.asarray(pose[:2])[None], pose[2] + th, s, L, a)
    ok = V.in_ws_vec(p0) & V.in_ws_vec(p1)
    return float(ok.mean())


def rotation_search(pose, n=6000):
    th = rng.uniform(-math.pi, math.pi, n); s = rng.uniform(-0.04, 0.04, n)
    L = rng.uniform(0.015, 0.09, n); a = rng.uniform(*E.A_RANGE, n); v = rng.uniform(0.06, 0.35, n)
    p0, p1 = V.build_vec(np.asarray(pose[:2])[None], pose[2] + th, s, L, a)
    ok = V.in_ws_vec(p0) & V.in_ws_vec(p1)
    idx = np.nonzero(ok)[0]
    if len(idx) == 0:
        return None
    new = V.apply_vec(np.broadcast_to(np.asarray(pose, float), (len(idx), 3)), WM.predict(np.stack([th, s, L, a, v], 1)[idx]))
    r_after = np.array([reach(q, 600) for q in new])
    c_before = V.cost_vec(np.asarray(pose, float), 1.0)
    c_after = V.cost_vec(new, 1.0)
    return len(idx), r_after, c_before, c_after


poses = [tuple(p) for p in json.load(open("outputs/hard20.json"))]
FAIL = {2, 10, 12, 16, 17}
print("Anteil gueltiger Schuebe (Anfahrpunkt und Endpunkt im Arbeitsbereich), Startlagen:")
for i, q in enumerate(poses):
    r = reach(q)
    print(f"  Lage {i:2d} x={q[0]:.3f} y={q[1]:+.3f} yaw={math.degrees(q[2]):+5.0f}  gueltig {r*100:5.1f} %  {'FEHL' if i in FAIL else ''}")
if len(sys.argv) > 1:
    ends = json.load(open(sys.argv[1]))
    print("\nStart- und Endlage der Laeufe (Anteil gueltiger Schuebe):")
    for i, (st, en, ok) in enumerate(ends):
        print(f"  Lage {i:2d} {'OK  ' if ok else 'FEHL'} Start {reach(st)*100:5.1f} %  Ende x={en[0]:.3f} y={en[1]:+.3f} yaw={math.degrees(en[2]):+4.0f} -> {reach(en)*100:5.1f} %")
print("\nDreh-Schub-Suche (ein Schub, Weltmodell): beste erreichbare Erreichbarkeit nach einem Schub, Kosten vorher -> nachher")
for i in sorted(FAIL):
    res = rotation_search(poses[i])
    if res is None:
        print(f"  Lage {i:2d}: kein gueltiger Schub"); continue
    n, r_after, c0, c1 = res
    j = np.argmax(r_after)
    best_cost_ok = np.argmin(np.where(r_after > 0.4, c1, 1e9))
    print(f"  Lage {i:2d}: {n} gueltige Schuebe; jetzt {reach(poses[i])*100:4.1f} %; nach einem Schub max {r_after.max()*100:4.1f} %, Ø {r_after.mean()*100:4.1f} %; "
          f"Kosten jetzt {c0:.2f}, nach bestem Schub mit >40 % Erreichbarkeit {c1[best_cost_ok]:.2f}" if (r_after > 0.4).any() else
          f"  Lage {i:2d}: {n} gueltige Schuebe; jetzt {reach(poses[i])*100:4.1f} %; nach einem Schub max {r_after.max()*100:4.1f} % (nie ueber 40 %)")
