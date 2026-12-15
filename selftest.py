#!/usr/bin/env python3
"""Headless-Tests fuer push_t.py:  .venv/bin/python selftest.py --mode free|arm [--export]"""
import argparse, math, shutil, sys, tempfile
from pathlib import Path
import numpy as np
import push_t as P


def check(name, ok, info=""):
    print(f"[{'OK ' if ok else 'FAIL'}] {name} {info}")
    if not ok:
        check.failed += 1
check.failed = 0


def run_to(env, xy, n=200, tol=0.002):
    for _ in range(n):
        obs, _ = env.step(np.array(xy))
        if np.linalg.norm(env.tip_pos()[:2] - xy) < tol and np.linalg.norm(env.cmd - xy) < 1e-6:
            break
    return obs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", default="free")
    ap.add_argument("--export", action="store_true")
    a = ap.parse_args()
    env = P.PushTEnv(a.mode, seed=1)

    # 1) Erfolgsmetrik
    env.reset(t_pose=(*P.GOAL[:2], P.GOAL[2]))
    m = env.metrics(); check("Metrik: T auf Ziel = Erfolg", m["success"], f"{m}")
    env.reset(t_pose=(P.GOAL[0] + 0.03, P.GOAL[1], P.GOAL[2]))
    check("Metrik: 3 cm daneben = kein Erfolg", not env.metrics()["success"])
    env.reset(t_pose=(*P.GOAL[:2], P.GOAL[2] + math.radians(25)))
    check("Metrik: 25 Grad daneben = kein Erfolg", not env.metrics()["success"])
    env.reset(t_pose=(*P.GOAL[:2], P.GOAL[2] + math.pi - 0.02))
    check("Metrik: Winkel-Wrap (~180 Grad)", abs(env.metrics()["ang_err"] - (math.pi - 0.02)) < 1e-6)

    # 2) Zufallsstart: unterschiedliche Lagen, T bleibt auf dem Tisch
    poses = []
    for _ in range(5):
        env.reset(); poses.append(env.t_pose())
        assert abs(env.data.qpos[env.t_qadr + 2] - P.T_HALF_H) < 2e-3
    check("Reset: zufaellige T-Lagen", len({round(float(p[0]), 4) for p in poses}) == 5)

    # 3) Spitze folgt Ziel, Spitzenhoehe
    env.reset(t_pose=(0.17, 0.08, 0.0), tip_xy=(0.21, -0.10))
    run_to(env, np.array([0.25, 0.10]))
    tip = env.tip_pos()
    check("Spitze erreicht Ziel", np.linalg.norm(tip[:2] - [0.25, 0.10]) < 0.003, f"tip={tip}")
    check("Spitzenhoehe knapp ueber Tisch", 0.003 < tip[2] < 0.010, f"z={tip[2] * 1000:.1f} mm")
    if a.mode == "arm":
        R = env.data.xmat[env.ik.body].reshape(3, 3)
        tilt = math.degrees(math.acos(np.clip(R[2, 2], -1, 1)))
        check("Stabachse senkrecht", tilt < 1.5, f"Kippwinkel {tilt:.2f} Grad")

    # 4) Schiebetest. Bei yaw=0 liegt der Balken lang in x (Mitte y~+0.017), der Steg zeigt nach -y.
    env.reset(t_pose=(0.21, 0.0, 0.0), tip_xy=(0.21, 0.09))
    t0 = env.t_pose().copy()
    run_to(env, np.array([0.21, 0.00]), n=300)
    t1 = env.t_pose()
    check("Schieben: T wird in -y verschoben", t1[1] < t0[1] - 0.03, f"dy={(t1[1] - t0[1]) * 100:.1f} cm")
    check("Schieben: zentrischer Stoss dreht kaum", abs(P.wrap_pi(t1[2] - t0[2])) < 0.2,
          f"dyaw={math.degrees(P.wrap_pi(t1[2] - t0[2])):.1f} Grad")
    run_to(env, np.array([0.22, 0.12]))
    check("T bleibt nach Stoss auf dem Tisch", abs(env.data.qpos[env.t_qadr + 2] - P.T_HALF_H) < 3e-3)
    # exzentrischer Stoss -> Drehung
    env.reset(t_pose=(0.21, 0.0, 0.0), tip_xy=(0.25, 0.09))
    t0 = env.t_pose().copy()
    run_to(env, np.array([0.25, 0.0]), n=300)
    t1 = env.t_pose()
    check("Schieben: exzentrischer Stoss dreht das T", abs(P.wrap_pi(t1[2] - t0[2])) > 0.15,
          f"dyaw={math.degrees(P.wrap_pi(t1[2] - t0[2])):.1f} Grad")

    # 4b) Heben: ueber das T fahren, ohne es zu bewegen, dann wieder senken
    env.reset(t_pose=(0.21, 0.0, 0.0), tip_xy=(0.21, 0.09))
    t0 = env.t_pose().copy()
    for _ in range(40):
        env.step(np.array([0.21, 0.09]), lift=True)
    check("Heben: Spitze oben", abs(env.tip_pos()[2] - P.LIFT_Z) < 0.004, f"z={env.tip_pos()[2] * 1000:.0f} mm")
    for _ in range(80):
        env.step(np.array([0.21, -0.09]), lift=True)
    check("Heben: T bleibt beim Ueberfahren liegen", np.linalg.norm(env.t_pose()[:2] - t0[:2]) < 2e-3)
    for _ in range(40):
        env.step(np.array([0.21, -0.09]), lift=False)
    check("Senken: Spitze wieder unten", abs(env.tip_pos()[2] - P.TIP_Z) < 0.003, f"z={env.tip_pos()[2] * 1000:.1f} mm")

    # 5) Kameras
    o = env.observe()
    check("Kamerabilder", o["front"].shape == (240, 320, 3) and o["wrist"].shape == (240, 320, 3)
          and o["front"].std() > 5 and o["wrist"].std() > 5)

    # 5b) Tastenlogik (ohne Viewer): Pfeile verschieben das Ziel, Grenzen werden eingehalten
    tp = P.Teleop(step=0.01)
    tgt = np.array([0.21, 0.0])
    for k in (P.KEY_UP, P.KEY_UP, P.KEY_LEFT, P.KEY_RIGHT, P.KEY_RIGHT, P.KEY_DOWN):
        tp.callback(k)
    cmds = tp.poll(tgt)
    check("Teleop: Pfeiltasten", np.allclose(tgt, [0.21 + 0.01, -0.01]) and cmds == [], f"target={tgt}")
    for _ in range(100):
        tp.callback(P.KEY_UP)
    tp.poll(tgt)
    check("Teleop: Arbeitsbereich begrenzt", abs(tgt[0] - P.WS_X[1]) < 1e-9)
    class FakeHeld:  # simuliert gehaltene Taste "hoch" + "links"
        available = True
        def direction(self): return np.array([1.0, 1.0]) / math.sqrt(2)
    th = P.Teleop(speed=0.2, held=FakeHeld())
    tgt2 = np.array([0.18, 0.0])
    for _ in range(10):
        th.poll(tgt2, 0.05)
    check("Teleop: gehaltene Taste = gleichmaessige Bewegung", np.allclose(tgt2, [0.18 + 0.1 / math.sqrt(2)] * 1 + [0.1 / math.sqrt(2)]) , f"target={tgt2}")
    th.callback(P.KEY_UP); before = tgt2.copy(); th.poll(tgt2, 0.0)
    check("Teleop: Einzelereignis springt bei Tastenzustand nicht", np.allclose(before, tgt2))
    hk = P.HeldKeys(); check("HeldKeys: CoreGraphics verfuegbar", hk.available and not hk.direction().any() or not hk.available)
    ts = P.Teleop(held=FakeHeld(), params=lambda: (0.15, 0.2))
    tg = np.zeros(2)
    ts.poll(tg, 0.05); v1 = np.linalg.norm(ts.vel)
    for _ in range(20):
        ts.poll(tg, 0.05)
    check("Glaettung: Geschwindigkeit steigt sanft an", 0 < v1 < 0.5 * 0.2 and abs(np.linalg.norm(ts.vel) - 0.2) < 0.005,
          f"v1={v1:.3f}, v_end={np.linalg.norm(ts.vel):.3f}")
    # Slider im Control-Panel: ctrl-Wert wird gelesen und ueberlebt den Reset
    env.data.ctrl[env.ui_ids["ui_smoothing"]] = 0.5
    env.data.ctrl[env.ui_ids["ui_speed"]] = 1.0
    tau, spd = env.teleop_params()
    check("Slider werden gelesen", abs(tau - 0.3) < 1e-9 and abs(spd - 0.30) < 1e-9, f"tau={tau}, v={spd}")
    env.reset()
    check("Slider ueberleben Reset", abs(env.teleop_params()[0] - 0.3) < 1e-9)
    env.data.ctrl[env.ui_ids["ui_smoothing"]] = 0.25; env.data.ctrl[env.ui_ids["ui_speed"]] = 0.3
    for k in (P.KEY_ENTER, P.KEY_BACKSLASH, P.KEY_COMMA, P.KEY_DELETE, P.KEY_SPACE):
        tp.callback(k)
    check("Teleop: Kommandotasten", tp.poll(tgt) == ["toggle", "discard", "reset", "discard", "lift"])

    # 6) Aufnahme + LeRobot-Export (optional, langsam)
    if a.export:
        tmp = Path(tempfile.mkdtemp()) / f"ds_{a.mode}"
        rec = P.Recorder(env, tmp, f"local/test_{a.mode}", "tip_xy")
        sess = P.Session(env, rec, max_steps=40)
        sess.new_scene()
        n_saved = []
        for ep in range(3):
            sess.command("toggle")
            for k in range(30):
                sess.tick([], target=np.array([0.21 + 0.03 * math.sin(k / 5), 0.0]))
            if ep == 1:
                sess.command("discard")
            else:
                sess.command("toggle")
        # automatisches Episodenende bei Erfolg (T liegt auf dem Ziel, Stab weit weg)
        sess.command("toggle")
        env.set_t_pose(*P.GOAL); mujoco_forward = __import__("mujoco").mj_forward; mujoco_forward(env.model, env.data)
        for _ in range(sess.auto_end_hold + 2):
            sess.tick([], target=np.array([0.21, -0.10]))
        check("Auto-Ende bei Erfolg: Episode gespeichert", not sess.recording and sess.rec.ds.num_episodes == 3)
        sess.rec.close()
        from lerobot.datasets import LeRobotDataset
        ds = LeRobotDataset(f"local/test_{a.mode}", root=tmp)
        check("Export: 3 Episoden (1 verworfen)", ds.num_episodes == 3, f"episodes={ds.num_episodes}")
        check("Export: Frames (2x30 + Auto-Ende)", ds.num_frames == 60 + sess.auto_end_hold, f"frames={ds.num_frames}")
        item = ds[0]
        print({k: tuple(v.shape) if hasattr(v, "shape") else v for k, v in item.items()})
        check("Export: Bild/State/Action vorhanden", all(k in item for k in
              ("observation.images.front", "observation.images.wrist", "observation.state", "action")))
        print("Metriken:", (tmp / "push_t_episode_metrics.jsonl").read_text().strip())
        print("Dataset in", tmp)
    print("FAILED:" if check.failed else "ALL PASSED", check.failed or "")
    sys.exit(1 if check.failed else 0)


if __name__ == "__main__":
    main()
