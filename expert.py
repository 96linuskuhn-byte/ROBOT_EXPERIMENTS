#!/usr/bin/env python3
"""Skript-Experte fuer Push-T (v2): erzeugt Demos ohne Mensch.

Der Experte plant "Schiebe-Primitive" (Stab hebt ab, faehrt hinter das T, senkt sich, schiebt ein Stueck,
hebt wieder ab). Jede Entscheidung wird per Simulation einer Kopie (free-Modus, schnell) optimiert:

  1. Zufaellige Kandidaten durchprobieren, dann den besten Schub per CEM nachschleifen (Varianten der
     besten Kandidaten, mehrere Runden).
  2. Kosten = Abstand zum Ziel + kleine Strafe pro Regelschritt (direktere, kuerzere Demos).
  3. Praezisions-Phase: ist das T schon nah am Ziel, wird mit strenger Kostenfunktion und kurzen Schuben
     nachjustiert, bis der Fehler deutlich unter der Erfolgstoleranz liegt.

    .venv/bin/python expert.py --mode free --episodes 20 --no-record       # nur Erfolgsquote testen
    .venv/bin/python expert.py --mode arm --episodes 50 --dataset-root datasets/expert_arm
"""
from __future__ import annotations

import argparse
import math
import time

import mujoco
import numpy as np

import push_t as P

VMAX = 0.35
APPROACH = 0.07      # Abstand des Startpunkts hinter dem T-Schwerpunkt (ausserhalb des T)
# Sanftheit haengt stufenlos von der Naehe zum Ziel ab: e = 0 (am Ziel, ganz sanft) ... 1 (weit weg, grob)
L_NEAR, L_FAR = (0.015, 0.05), (0.05, 0.09)   # Schublaenge nah / fern
VMIN_PUSH = 0.06                  # Schiebetempo ganz nah am Ziel (m/s); fern: VMAX
EASE_POS, EASE_ANG = 0.08, 0.8    # ab diesem Abstand (8 cm bzw. ca. 46 Grad) gilt volle Groebe (e = 1)
A_RANGE = (0.052, 0.09)           # Anfahrabstand hinter dem T (m): kleiner = erreicht Randlagen besser
STEP_PEN = 0.0015                 # Kostenstrafe pro Regelschritt (fern; nah ~0)
DONE_POS, DONE_ANG = 0.006, 0.10  # "fertig": deutlich strenger als die Erfolgstoleranz (1 cm, 10 Grad)
CEM_ROUNDS, CEM_ELITES = 3, 8


def ease(pose):
    """Groebe 0..1 aus dem Abstand zum Ziel: 0 = am Ziel (sanft), 1 = weit weg (grob)."""
    pe = math.hypot(pose[0] - P.GOAL[0], pose[1] - P.GOAL[1])
    ae = abs(P.wrap_pi(pose[2] - P.GOAL[2]))
    return float(min(1.0, max(pe / EASE_POS, ae / EASE_ANG)))


def lerp(a, b, e):
    return a + (b - a) * e


def push_speed(e):
    """Schiebetempo: nah am Ziel langsam, fern schnell (None = Standardtempo)."""
    return None if e > 0.95 else VMIN_PUSH + (VMAX - VMIN_PUSH) * e ** 1.5


SAFE_X, SAFE_Y = (0.15, 0.265), 0.10   # T-Schwerpunkt ausserhalb davon: Stab erreicht die Punkte hinter dem T nicht mehr
EDGE_PEN = 60.0                          # Kostenstrafe pro Meter ausserhalb (1 cm -> 0.6)


def cost(pose, e=1.0):
    """Abstand zum Ziel; die Skalen werden mit e stufenlos feiner (e=1: 5 cm / 0.8 rad, e=0: 1 cm / 0.17 rad).
    Dazu eine Strafe, wenn das T aus dem gut erreichbaren Bereich geschoben wird (Sackgasse)."""
    pe = math.hypot(pose[0] - P.GOAL[0], pose[1] - P.GOAL[1])
    ae = abs(P.wrap_pi(pose[2] - P.GOAL[2]))
    out = max(0.0, pose[0] - SAFE_X[1]) + max(0.0, SAFE_X[0] - pose[0]) + max(0.0, abs(pose[1]) - SAFE_Y)
    return pe / lerp(0.01, 0.05, e) + ae / lerp(0.17, 0.8, e) + EDGE_PEN * out


def in_ws(p):
    # etwas enger als der Arbeitsbereich: am Rand erreicht der Arm die Punkte nicht mehr genau (Reichweitentest)
    return 0.145 <= p[0] <= 0.28 and -0.118 <= p[1] <= 0.118


def build(pose, th, s, L, a=APPROACH):
    """Primitiv aus (Richtung th, seitlicher Versatz s, Laenge L, Anfahrabstand a) relativ zur T-Lage.
    Der Endpunkt haengt nicht von a ab; ein kleineres a hilft am Arbeitsbereichsrand, hinter das T zu kommen."""
    d = np.array([math.cos(th), math.sin(th)])
    perp = np.array([-d[1], d[0]])
    p0 = pose[:2] + s * perp - a * d
    p1 = pose[:2] + s * perp + (L - 0.04) * d
    return p0, p1


def run_primitive(env, prim, step_fn, max_steps=400, slow=None):
    """Fuehrt ein Primitiv aus. step_fn(target_xy, lift) macht einen Regelschritt in env. Gibt Schrittzahl zurueck."""
    p0, p1 = prim
    cur = env.tip_pos()[:2].copy()
    wps = [(cur, True), (p0, True), (p0, False), (p1, False), (p1, True)]
    n = 0
    vmax0 = env.vmax
    for i, (xy, lift) in enumerate(wps):
        zt = P.LIFT_Z if lift else P.TIP_Z
        env.vmax = slow if (slow and i == 3) else vmax0       # nur die Schiebestrecke langsam
        for _ in range(160 if (slow and i == 3) else 80):
            step_fn(xy, lift)
            n += 1
            tip = env.tip_pos()
            if np.linalg.norm(tip[:2] - xy) < 0.005 and abs(tip[2] - zt) < 0.006:
                break
        if n > max_steps:
            break
    env.vmax = vmax0
    return n


class Planner:
    def __init__(self, seed=0, n_cand=40, vmax=0.25):
        self.env = P.PushTEnv("free", seed=seed, render=False, vmax=vmax)
        self.rng = np.random.default_rng(seed)
        self.snap = mujoco.MjData(self.env.model)
        self.n_cand = n_cand

    def _save(self):
        mujoco.mj_copyData(self.snap, self.env.model, self.env.data)
        return self.env.cmd.copy(), self.env.cmd_z

    def _restore(self, st):
        mujoco.mj_copyData(self.env.data, self.env.model, self.snap)
        self.env.cmd, self.env.cmd_z = st[0].copy(), st[1]

    def _eval(self, st, pose, par, e):
        p0, p1 = build(pose, *par)
        if not (in_ws(p0) and in_ws(p1)):
            return None
        self._restore(st)
        env = self.env
        n = run_primitive(env, (p0, p1), lambda xy, lift: env.step(xy, lift), slow=push_speed(e))
        end = env.t_pose()
        moved = math.hypot(end[0] - pose[0], end[1] - pose[1]) + 0.05 * abs(P.wrap_pi(end[2] - pose[2]))
        return cost(end, e) + STEP_PEN * e * n, (p0, p1), moved

    def plan(self, tip_xy, t_pose, n=None, e=None, explore=False):
        """Gibt (primitiv, auswahlkosten) zurueck."""
        env = self.env
        env.reset(t_pose=tuple(t_pose), tip_xy=tuple(tip_xy))
        st = self._save()
        e = ease(t_pose) if e is None else e
        Ls = (lerp(L_NEAR[0], L_FAR[0], e), lerp(L_NEAR[1], L_FAR[1], e))
        results = []                         # (kosten, parameter, primitiv)

        def consider(par):
            r = self._eval(st, t_pose, par, e)
            if r is not None:
                results.append((r[0], par, r[1], r[2]))

        for _ in range(n or self.n_cand):
            consider((self.rng.uniform(-math.pi, math.pi), self.rng.uniform(-0.04, 0.04),
                      self.rng.uniform(Ls[0], Ls[1]), self.rng.uniform(A_RANGE[0], A_RANGE[1])))
        # CEM: Varianten der besten Kandidaten
        sig_th, sig_s, sig_L = lerp(0.08, 0.25, e), lerp(0.004, 0.008, e), lerp(0.004, 0.012, e)
        for _ in range(CEM_ROUNDS):
            results.sort(key=lambda r: r[0])
            elites = results[:CEM_ELITES]
            if not elites:
                break
            for _ in range((n or self.n_cand) // 3):
                th, s, L, a = elites[self.rng.integers(len(elites))][1]
                consider((th + self.rng.normal(0, sig_th), float(np.clip(s + self.rng.normal(0, sig_s), -0.05, 0.05)),
                          float(np.clip(L + self.rng.normal(0, sig_L), Ls[0] - 0.01 * e, Ls[1] + 0.02)),
                          float(np.clip(a + self.rng.normal(0, 0.006), A_RANGE[0] - 0.005, A_RANGE[1] + 0.01))))
        if not results:
            return None, 1e9
        if explore:      # Stillstand: einen der besten Schuebe waehlen, der das T wirklich bewegt (auch bergauf)
            moving = sorted((r for r in results if r[3] > 0.01), key=lambda r: r[0])[:10]
            if moving:
                r = moving[self.rng.integers(len(moving))]
                return r[2], r[0]
        best = min(results, key=lambda r: r[0])
        return best[2], best[0]


def is_done(pose, success, fine_tries):
    pe = math.hypot(pose[0] - P.GOAL[0], pose[1] - P.GOAL[1])
    ae = abs(P.wrap_pi(pose[2] - P.GOAL[2]))
    if pe < DONE_POS and ae < DONE_ANG:
        return True
    return success and fine_tries >= 5      # Praezision nicht erreichbar: Erfolg genuegt


def run_episode(env, sess, planner, max_prims=40, max_steps=1500, verbose=False):
    """Eine Episode mit dem Experten. Bei Aufnahme wird sie am Ende mit sess.stop gespeichert."""
    fine_tries, stall, last = 0, 0, None
    for k in range(max_prims):
        pose = env.t_pose()
        mt = env.metrics()
        if is_done(pose, mt["success"], fine_tries):
            break
        e = ease(pose)
        cur = cost(pose, 0.0)                # Stillstand immer auf der feinen Skala messen
        stall = stall + 1 if (last is not None and cur > last - 0.05) else 0
        last = cur
        explored = False
        if stall >= 2:                      # Stillstand: ausweichen
            prim, c = planner.plan(env.tip_pos()[:2], pose, n=5 * planner.n_cand, e=e, explore=True)
            explored = prim is not None
            if explored:
                stall = 0
        else:
            prim, c = planner.plan(env.tip_pos()[:2], pose, e=e)
        if not explored and (prim is None or c > cost(pose, e) - 0.02):     # kein Gewinn: einmal gruendlicher suchen
            prim2, c2 = planner.plan(env.tip_pos()[:2], pose, n=4 * planner.n_cand, e=e)
            if prim2 is not None and (prim is None or c2 < c):
                prim, c = prim2, c2
        if prim is None:
            continue
        fine_tries += e < 0.4

        def step_fn(xy, lift, sess=sess):
            sess.lift = lift
            sess.tick([], target=np.asarray(xy, float))

        run_primitive(env, prim, step_fn, slow=push_speed(e))
        if verbose:
            print(f"  primitiv {k} (e={e:.2f}): Kosten {cost(pose, e):.2f} -> geplant {c:.2f} "
                  f"-> real {cost(env.t_pose(), e):.2f}")
        if env.n_steps >= max_steps:
            break
    if sess.recording and env.metrics()["success"]:
        for _ in range(8):                  # kurz ruhig halten, dann speichern
            sess.lift = True
            sess.tick([], target=env.tip_pos()[:2].copy())
        sess.stop(save=True, reason="Ziel erreicht")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["free", "arm"], default="free")
    ap.add_argument("--episodes", type=int, default=10, help="Anzahl ERFOLGREICHER Episoden")
    ap.add_argument("--max-attempts", type=int, default=0, help="max. Versuche (0 = 3x episodes)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--cands", type=int, default=80)
    ap.add_argument("--no-record", action="store_true")
    ap.add_argument("--dataset-root", default=None)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()

    env = P.PushTEnv(a.mode, seed=a.seed, render=not a.no_record, vmax=VMAX)
    env.random_tip = True
    rec = None
    if not a.no_record:
        root = a.dataset_root or str(P.HERE / "datasets" / f"expert_{a.mode}")
        rec = P.Recorder(env, root, f"local/expert_{a.mode}", "tip_xy", a.resume)
    sess = P.Session(env, rec, max_steps=10**9, auto_end_hold=10**9, render_idle=False)
    planner = Planner(a.seed, a.cands, VMAX)
    tries, ok, t0 = 0, 0, time.time()
    max_tries = a.max_attempts or 3 * a.episodes
    while ok < a.episodes and tries < max_tries:
        tries += 1
        sess.new_scene()
        sess.steps, sess.succ_run = 0, 0
        if rec is not None:
            sess.recording = True
        run_episode(env, sess, planner, verbose=a.verbose)
        mt = env.metrics()
        if rec is None:
            ok += mt["success"]
            print(f"Versuch {tries}: success={mt['success']} pos={mt['pos_err'] * 100:.2f}cm ang={math.degrees(mt['ang_err']):.1f}° "
                  f"schritte={env.n_steps}  [{time.time() - t0:.0f}s]", flush=True)
            continue
        if sess.recording:               # nicht erfolgreich beendet -> verwerfen
            sess.stop(save=False, reason="Experte erfolglos")
        else:
            ok = sess.saved
        print(f"Versuch {tries}: gespeicherte Erfolgs-Episoden {sess.saved}/{a.episodes}  [{time.time() - t0:.0f}s]", flush=True)
    if rec is not None:
        rec.close()
    print(f"fertig: {ok} Erfolge in {tries} Versuchen, {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
