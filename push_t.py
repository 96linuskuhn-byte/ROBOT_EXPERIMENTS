#!/usr/bin/env python3
"""Push-T in MuJoCo: SO-101 (MuJoCo Menagerie, robotstudio_so101) mit Stab statt Greifer.

Start (Viewer braucht mjpython auf macOS):
    .venv/bin/mjpython push_t.py --mode free      # frei schwebender Zylinder, zum Testen
    .venv/bin/mjpython push_t.py --mode arm       # SO-101 mit IK

Tasten im Viewer:
    Pfeiltasten       Stabspitze in XY bewegen, solange gehalten (hoch = von Roboter weg, +x)
    Enter             Episode starten / stoppen und speichern
    Backslash \\ oder Entf   laufende Episode verwerfen (neue zufaellige T-Lage)
    Regler 'ui_smoothing' / 'ui_speed' im Control-Panel rechts (nur diese beiden anfassen)
    Leertaste         Stab heben / senken (ueber das T fahren)
    M                 T verschieben: Pfeile bewegen das T, Komma/Punkt drehen es; nochmal M beendet
    P                 Policy-Lauf starten / abbrechen (mit --policy <Checkpoint>)
    Komma ,           Reset mit neuer zufaelliger T-Lage (nur wenn keine Episode laeuft)
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import time
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
DEFAULT_MENAGERIE = Path(os.environ.get("MENAGERIE_PATH", Path.home() / "Developer" / "mujoco_menagerie"))
TASK = "Push the T-shaped block onto the green target pose."

# ---- Geometrie (Meter) -----------------------------------------------------------------------
BAR_HALF = (0.04, 0.01)    # T-Balken: 8 cm x 2 cm
STEM_HALF = (0.01, 0.03)   # T-Steg:   2 cm x 6 cm
T_HALF_H = 0.015           # T ist 3 cm hoch
ROD_R = 0.005              # Stabradius
ROD_LEN = 0.07
TIP_Z = 0.006              # Spitze 6 mm ueber der Tischflaeche (Tisch bei z=0)
LIFT_Z = 0.06              # angehobene Spitze: 3 cm ueber der Oberkante des T
VZ_MAX = 0.15              # max. Hubgeschwindigkeit in m/s
# Arbeitsbereich der Stabspitze (aus dem Reichweitentest des SO-101, siehe selftest.py)
WS_X = (0.14, 0.28)
WS_Y = (-0.12, 0.12)
GOAL = (0.21, 0.0, 0.0)    # x, y, yaw des gruenen Ziel-T
T_SPAWN_X = (0.165, 0.255)
T_SPAWN_Y = (-0.075, 0.075)
HOME_XY = (0.21, -0.10)

# ---- Erfolgsmetrik ---------------------------------------------------------------------------
POS_TOL = 0.010            # 1 cm
ANG_TOL = math.radians(10)

UI_SLIDERS = ("ui_smoothing", "ui_speed")
ARM_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
IK_JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex"]  # wrist_roll fest auf 0


def wrap_pi(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def t_geom_offsets() -> tuple[float, float]:
    """y-Mittelpunkte von Balken und Steg, so dass der Schwerpunkt im Koerperursprung liegt."""
    a1 = 4 * BAR_HALF[0] * BAR_HALF[1]
    a2 = 4 * STEM_HALF[0] * STEM_HALF[1]
    gap = BAR_HALF[1] + STEM_HALF[1]            # y1 - y2
    y1 = a2 * gap / (a1 + a2)
    return y1, y1 - gap


def lookat_xyaxes(pos, target, up=(0, 0, 1)):
    f = np.asarray(target, float) - np.asarray(pos, float)
    f /= np.linalg.norm(f)
    x = np.cross(f, up)
    x /= np.linalg.norm(x)
    y = np.cross(x, f)
    return list(x) + list(y)


# ---- Szene -----------------------------------------------------------------------------------
def build_spec(mode: str, menagerie: Path) -> mujoco.MjSpec:
    if mode == "arm":
        spec = mujoco.MjSpec.from_file(str(menagerie / "robotstudio_so101" / "so101.xml"))
    else:
        spec = mujoco.MjSpec()
        spec.option.timestep = 0.005
        spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        spec.option.impratio = 10
        spec.compiler.autolimits = True
    spec.modelname = f"push_t_{mode}"
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
    spec.visual.headlight.diffuse = [0.6, 0.6, 0.6]
    spec.visual.headlight.specular = [0, 0, 0]
    spec.visual.global_.offwidth = 640
    spec.visual.global_.offheight = 480

    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.35, 0.5, 0.65], rgb2=[0.05, 0.05, 0.08], width=512, height=512)
    spec.add_texture(name="tabletex", type=mujoco.mjtTexture.mjTEXTURE_2D,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER, mark=mujoco.mjtMark.mjMARK_EDGE,
                     rgb1=[0.55, 0.47, 0.36], rgb2=[0.50, 0.43, 0.33], markrgb=[0.4, 0.34, 0.26],
                     width=300, height=300)
    mat = spec.add_material(name="tablemat", texrepeat=[6, 6], texuniform=True, reflectance=0.05)
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "tabletex"

    wb = spec.worldbody
    wb.add_light(pos=[0.2, 0, 1.5], dir=[0, 0, -1], type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL)
    wb.add_geom(name="floor", type=mujoco.mjtGeom.mjGEOM_PLANE, size=[0, 0, 0.05], pos=[0, 0, -0.04],
                rgba=[0.15, 0.17, 0.2, 1], contype=0, conaffinity=0)
    # Tisch: Oberflaeche bei z=0; der Roboter steht auf dem Tisch. contype/conaffinity=2: nur T und Stab
    # kollidieren damit (Roboterteile haben 1/1 und sind vom Tisch/T entkoppelt).
    wb.add_geom(name="table", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.38, 0.30, 0.02], pos=[0.2, 0, -0.02],
                material="tablemat", contype=2, conaffinity=2, friction=[0.8, 0.005, 0.0001],
               solref=[0.01, 1])

    y1, y2 = t_geom_offsets()
    # Zielmarkierung, nur optisch
    gx, gy, gth = GOAL
    goal = wb.add_body(name="goal", pos=[gx, gy, 0.0], quat=[math.cos(gth / 2), 0, 0, math.sin(gth / 2)])
    for nm, hs, y in (("goal_bar", BAR_HALF, y1), ("goal_stem", STEM_HALF, y2)):
        goal.add_geom(name=nm, type=mujoco.mjtGeom.mjGEOM_BOX, size=[hs[0], hs[1], 0.0005], pos=[0, y, 0.0005],
                      rgba=[0.1, 0.85, 0.2, 1], contype=0, conaffinity=0)

    # frei bewegliches T
    tb = wb.add_body(name="T", pos=[0.2, 0.0, T_HALF_H])
    tb.add_freejoint(name="T_free")
    for nm, hs, y in (("T_bar", BAR_HALF, y1), ("T_stem", STEM_HALF, y2)):
        tb.add_geom(name=nm, type=mujoco.mjtGeom.mjGEOM_BOX, size=[hs[0], hs[1], T_HALF_H], pos=[0, y, 0],
                    rgba=[0.35, 0.45, 0.85, 1], density=300, contype=2, conaffinity=2,
                    friction=[0.5, 0.005, 0.0001], condim=3, solref=[0.01, 1])

    # feste Kamera schraeg von oben, vom Roboter aus gesehen von der Gegenseite
    cam_pos = [0.52, 0.0, 0.34]
    wb.add_camera(name="front", pos=cam_pos, xyaxes=lookat_xyaxes(cam_pos, [0.2, 0.0, 0.0]), fovy=45)

    # Debug-Slider: Dummy-Aktuatoren (Kraft 0, Gravitation kompensiert). Der Viewer zeigt sie im
    # Control-Panel rechts als Schieberegler; ihr ctrl-Wert wird in PushTEnv.teleop_params gelesen.
    for nm in UI_SLIDERS:
        ub = wb.add_body(name=nm + "_b", pos=[0, 0, -0.5], mass=1.0, inertia=[1e-3, 1e-3, 1e-3],
                         explicitinertial=True, gravcomp=1)
        ub.add_joint(name=nm + "_j", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1], damping=10)
        spec.add_actuator(name=nm, target=nm + "_j", trntype=mujoco.mjtTrn.mjTRN_JOINT, gear=[0] * 6,
                          ctrllimited=mujoco.mjtLimited.mjLIMITED_TRUE, ctrlrange=[0, 1])

    if mode == "arm":
        grip = spec.body("gripper")
        tip = np.array([0.012, -0.000218, -0.098127])  # = gripperframe im Koerper "gripper"
        grip.add_geom(name="rod", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[ROD_R, 0, 0],
                      fromto=list(tip + [0, 0, ROD_LEN]) + list(tip),
                      rgba=[0.85, 0.2, 0.2, 1], contype=2, conaffinity=2, friction=[0.6, 0.005, 0.0001], solref=[0.01, 1],
                      mass=0.0)
        # Stab ist rein kinematisch Teil des Greiferkoerpers; Masse 0 -> geerbt vom Geom-Dichteverhalten,
        # daher Dichte klein halten:
        spec.geom("rod").density = 200
        spec.geom("rod").mass = 0
    else:
        rod = wb.add_body(name="rod", mocap=True, pos=[HOME_XY[0], HOME_XY[1], TIP_Z + ROD_LEN / 2])
        rod.add_geom(name="rod", type=mujoco.mjtGeom.mjGEOM_CYLINDER, size=[ROD_R, ROD_LEN / 2, 0],
                     rgba=[0.85, 0.2, 0.2, 1], contype=2, conaffinity=2, friction=[0.6, 0.005, 0.0001],
                     solref=[0.01, 1])
        cp = [0.0, -0.10, 0.12]
        rod.add_camera(name="wrist_cam", pos=cp, xyaxes=lookat_xyaxes(cp, [0, 0.02, -ROD_LEN / 2]), fovy=60)
    return spec


class ArmIK:
    """Gedaempfte Least-Squares-IK (mj_jac): Spitzenposition + senkrechte Stabachse."""

    def __init__(self, model, rot_weight=0.5, damping=0.02):
        self.m = model
        self.d = mujoco.MjData(model)
        self.site = model.site("gripperframe").id
        self.body = model.body("gripper").id
        jn = [model.joint(n) for n in IK_JOINTS]
        self.qadr = np.array([j.qposadr[0] for j in jn])
        self.dof = np.array([j.dofadr[0] for j in jn])
        self.lo = np.array([j.range[0] for j in jn])
        self.hi = np.array([j.range[1] for j in jn])
        self.roll_adr = model.joint("wrist_roll").qposadr[0]
        self.rw, self.lam = rot_weight, damping
        self.jp = np.zeros((3, model.nv))
        self.jr = np.zeros((3, model.nv))

    def solve(self, target, q0, iters=60, tol_p=2e-4, tol_a=2e-3):
        """target: xyz der Spitze; q0: Start (4 Gelenke). Gibt (q, pos_fehler, achsfehler) zurueck."""
        m, d = self.m, self.d
        q = np.clip(np.asarray(q0, float).copy(), self.lo, self.hi)
        down = np.array([0.0, 0.0, -1.0])
        d.qpos[self.roll_adr] = 0.0
        for _ in range(iters):
            d.qpos[self.qadr] = q
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            ep = target - d.site_xpos[self.site]
            axis = -d.xmat[self.body].reshape(3, 3)[:, 2]   # Stab zeigt in -z des Greiferkoerpers
            ew = np.cross(axis, down)
            if np.linalg.norm(ep) < tol_p and np.linalg.norm(ew) < tol_a:
                break
            mujoco.mj_jacSite(m, d, self.jp, self.jr, self.site)
            J = np.vstack([self.jp[:, self.dof], self.rw * self.jr[:, self.dof]])
            e = np.concatenate([ep, self.rw * ew])
            dq = J.T @ np.linalg.solve(J @ J.T + self.lam**2 * np.eye(6), e)
            n = np.abs(dq).max()
            if n > 0.3:
                dq *= 0.3 / n
            q = np.clip(q + dq, self.lo, self.hi)
        d.qpos[self.qadr] = q
        mujoco.mj_kinematics(m, d)
        ep = target - d.site_xpos[self.site]
        axis = -d.xmat[self.body].reshape(3, 3)[:, 2]
        return q, float(np.linalg.norm(ep)), float(np.linalg.norm(np.cross(axis, down)))


class PushTEnv:
    def __init__(self, mode="free", seed=None, img_size=(240, 320), fps=20, menagerie=DEFAULT_MENAGERIE,
                 vmax=0.25, render=True, smoothing=0.55, speed=0.35):
        self.mode, self.fps = mode, fps
        self.rng = np.random.default_rng(seed)
        self.spec = build_spec(mode, Path(menagerie))
        self.model = self.spec.compile()
        self.data = mujoco.MjData(self.model)
        m = self.model
        self.substeps = max(1, round(1.0 / fps / m.opt.timestep))
        self.ctrl_dt = self.substeps * m.opt.timestep
        self.vmax = vmax
        self.ui_ids = {n: m.actuator(n).id for n in UI_SLIDERS}
        self.ui_vals = {"ui_smoothing": smoothing, "ui_speed": speed}
        self.t_body = m.body("T").id
        self.t_qadr = m.joint("T_free").qposadr[0]
        t_dof = m.joint("T_free").dofadr[0]
        m.dof_damping[t_dof:t_dof + 3] = 0.3      # quasi-statisches Schieben
        m.dof_damping[t_dof + 3:t_dof + 6] = 5e-4
        self.img_h, self.img_w = img_size
        self.render_obs = True   # False: step() rendert nicht (spart ~27 ms pro Schritt)
        self.renderer = mujoco.Renderer(m, self.img_h, self.img_w) if render else None
        self.cmd = np.array(HOME_XY, float)
        self.cmd_z = TIP_Z
        self.n_steps = 0
        self.random_tip = False   # True: reset() startet den Stab an zufaelliger Stelle (Experten-Aufnahme)
        if mode == "arm":
            self.ik = ArmIK(m)
            self.arm_qadr = np.array([m.joint(n).qposadr[0] for n in ARM_JOINTS])
            self.act_id = np.array([m.actuator(n).id for n in ARM_JOINTS])
            self.site = m.site("gripperframe").id
            self.q_ik = np.zeros(4)
        else:
            self.mocap = m.body("rod").mocapid[0]
        self.reset()

    # -- Zustand ------------------------------------------------------------------------------
    def tip_pos(self) -> np.ndarray:
        if self.mode == "arm":
            return self.data.site_xpos[self.site].copy()
        p = self.data.mocap_pos[self.mocap].copy()
        p[2] -= ROD_LEN / 2
        return p

    def t_pose(self) -> np.ndarray:
        q = self.data.qpos[self.t_qadr:self.t_qadr + 7]
        w, x, y, z = q[3:]
        yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        return np.array([q[0], q[1], yaw])

    def set_t_pose(self, x, y, yaw):
        a = self.t_qadr
        self.data.qpos[a:a + 7] = [x, y, T_HALF_H, math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        self.data.qvel[:] = 0 if self.mode == "free" else self.data.qvel
        dof = self.model.joint("T_free").dofadr[0]
        self.data.qvel[dof:dof + 6] = 0

    def metrics(self) -> dict:
        x, y, th = self.t_pose()
        pe = math.hypot(x - GOAL[0], y - GOAL[1])
        ae = abs(wrap_pi(th - GOAL[2]))
        score = math.exp(-((pe / (3 * POS_TOL)) ** 2) - (ae / (3 * ANG_TOL)) ** 2)
        return dict(pos_err=pe, ang_err=ae, success=bool(pe < POS_TOL and ae < ANG_TOL), score=score)

    def random_t_pose(self, avoid_home=True):
        for _ in range(200):
            x = self.rng.uniform(*T_SPAWN_X)
            y = self.rng.uniform(*T_SPAWN_Y)
            th = self.rng.uniform(-math.pi, math.pi)
            far = math.hypot(x - GOAL[0], y - GOAL[1]) > 0.05 or abs(wrap_pi(th - GOAL[2])) > 0.8
            if far and (not avoid_home or math.hypot(x - HOME_XY[0], y - HOME_XY[1]) > 0.06):
                return x, y, th
        return 0.2, 0.05, 1.0

    def reset(self, t_pose=None, tip_xy=None):
        m, d = self.model, self.data
        if hasattr(self, "cmd_z") and hasattr(self, "_ui_ready"):
            self.ui_vals = {n: float(d.ctrl[i]) for n, i in self.ui_ids.items()}   # Slider ueberleben den Reset
        mujoco.mj_resetData(m, d)
        self.n_steps = 0
        for n, i in self.ui_ids.items():
            d.ctrl[i] = self.ui_vals[n]
        self._ui_ready = True
        tpose = self.random_t_pose(avoid_home=not self.random_tip) if t_pose is None else t_pose
        if tip_xy is None and self.random_tip:        # nur fuer die Aufnahme: Stab startet an zufaelliger Stelle
            for _ in range(200):
                tip_xy = (self.rng.uniform(0.15, 0.27), self.rng.uniform(-0.11, 0.11))
                if math.hypot(tip_xy[0] - tpose[0], tip_xy[1] - tpose[1]) > 0.09:
                    break
            else:
                tip_xy = None
        self.cmd = np.array(HOME_XY if tip_xy is None else tip_xy, float)
        self.cmd_z = TIP_Z
        if self.mode == "arm":
            q, *_ = self.ik.solve(np.array([*self.cmd, TIP_Z]), np.array([0.0, 0.3, 0.8, 0.5]), iters=300)
            self.q_ik = q
            d.qpos[self.arm_qadr[:4]] = q
            d.qpos[self.arm_qadr[4]] = 0.0
            d.ctrl[self.act_id[:4]] = q
            d.ctrl[self.act_id[4]] = 0.0
            d.ctrl[self.act_id[5]] = 0.0
        else:
            d.mocap_pos[self.mocap] = [*self.cmd, TIP_Z + ROD_LEN / 2]
        self.set_t_pose(*tpose)
        mujoco.mj_forward(m, d)
        for _ in range(40):  # T setzt sich auf den Tisch, Arm schwingt ein
            mujoco.mj_step(m, d)
        d.qvel[:] = 0
        mujoco.mj_forward(m, d)
        return self.observe(render=True)

    def teleop_params(self):
        """(Zeitkonstante in s, Geschwindigkeit in m/s) aus den Debug-Slidern im Viewer.

        ui_smoothing 0..1 -> Zeitkonstante 0..0.6 s (0 = direkt, 1 = traege)
        ui_speed     0..1 -> 0.04..0.30 m/s"""
        sm = float(np.clip(self.data.ctrl[self.ui_ids["ui_smoothing"]], 0, 1))
        sp = float(np.clip(self.data.ctrl[self.ui_ids["ui_speed"]], 0, 1))
        return 0.6 * sm, 0.04 + 0.26 * sp

    # -- Schritt ------------------------------------------------------------------------------
    def step(self, target_xy, lift=False):
        """target_xy: gewuenschte Spitzen-XY, lift: Stab oben (LIFT_Z) oder unten (TIP_Z).
        Gibt (obs, commanded_xyz) zurueck."""
        target = np.clip(target_xy, [WS_X[0], WS_Y[0]], [WS_X[1], WS_Y[1]])
        delta = target - self.cmd
        n = np.linalg.norm(delta)
        lim = self.vmax * self.ctrl_dt
        if n > lim:
            delta *= lim / n
        prev, self.cmd = self.cmd.copy(), self.cmd + delta
        prev_z = self.cmd_z
        self.n_steps += 1
        z_goal = LIFT_Z if lift else TIP_Z
        self.cmd_z += float(np.clip(z_goal - self.cmd_z, -VZ_MAX * self.ctrl_dt, VZ_MAX * self.ctrl_dt))
        m, d = self.model, self.data
        if self.mode == "arm":
            q, ep, _ = self.ik.solve(np.array([*self.cmd, self.cmd_z]), self.q_ik)
            self.q_ik = q
            q_prev = d.ctrl[self.act_id[:4]].copy()
            d.ctrl[self.act_id[4]] = 0.0
            d.ctrl[self.act_id[5]] = 0.0
        for i in range(self.substeps):
            if self.mode == "arm":   # weiche Rampe statt Stufe im Sollwert
                d.ctrl[self.act_id[:4]] = q_prev + (i + 1) / self.substeps * (q - q_prev)
            if self.mode == "free":
                p = prev + (i + 1) / self.substeps * (self.cmd - prev)
                z = prev_z + (i + 1) / self.substeps * (self.cmd_z - prev_z)
                d.mocap_pos[self.mocap] = [*p, z + ROD_LEN / 2]
            mujoco.mj_step(m, d)
        return self.observe(), np.array([*self.cmd, self.cmd_z])

    def render(self, cam: str) -> np.ndarray:
        self.renderer.update_scene(self.data, camera=cam)
        return self.renderer.render().copy()

    def observe(self, render=None) -> dict:
        d = self.data
        if self.mode == "arm":
            state = d.qpos[self.arm_qadr].astype(np.float32)
        else:
            state = self.tip_pos().astype(np.float32)
        obs = dict(state=state, tip=self.tip_pos().astype(np.float32), t_pose=self.t_pose().astype(np.float32),
                   ctrl=d.ctrl[self.act_id].astype(np.float32) if self.mode == "arm" else None,
                   metrics=self.metrics())
        if self.renderer is not None and (self.render_obs if render is None else render):
            obs["front"] = self.render("front")
            obs["wrist"] = self.render("wrist_cam")
        return obs


# ---- LeRobot-Export --------------------------------------------------------------------------
class Recorder:
    def __init__(self, env: PushTEnv, root: Path, repo_id: str, action_space="tip_xy", resume=False):
        from lerobot.datasets import LeRobotDataset  # lazy: Import ist langsam (torch)

        self.env, self.root, self.action_space = env, Path(root), action_space
        h, w = env.img_h, env.img_w
        vid = lambda: dict(dtype="video", shape=(h, w, 3), names=["height", "width", "channels"])
        if env.mode == "arm":
            state_names = ARM_JOINTS
        else:
            state_names = ["tip_x", "tip_y", "tip_z"]
        act_names = ARM_JOINTS if (env.mode == "arm" and action_space == "joint") else ["tip_x", "tip_y", "tip_z"]
        features = {
            "observation.images.front": vid(),
            "observation.images.wrist": vid(),
            "observation.state": dict(dtype="float32", shape=(len(state_names),), names=state_names),
            "observation.environment_state": dict(dtype="float32", shape=(3,), names=["t_x", "t_y", "t_yaw"]),
            "action": dict(dtype="float32", shape=(len(act_names),), names=act_names),
        }
        files = [p for p in self.root.rglob("*") if p.is_file()] if self.root.exists() else []
        if files and all(p.relative_to(self.root).parts[0] == "meta" and p.suffix == ".json" for p in files):
            import shutil
            shutil.rmtree(self.root)    # nur json-Reste (Start ohne gespeicherte Episode) werden entfernt
        if self.root.exists() and any(self.root.iterdir()):
            if not resume:
                raise SystemExit(f"{self.root} existiert schon. --resume zum Anhaengen oder anderen --dataset-root waehlen.")
            self.ds = LeRobotDataset.resume(repo_id, root=self.root, image_writer_threads=4)
        else:
            self.ds = LeRobotDataset.create(repo_id, fps=env.fps, features=features, root=self.root,
                                            robot_type=f"so101_pushT_{env.mode}", use_videos=True,
                                            image_writer_threads=4)
        self.repo_id = repo_id
        self.n = 0
        self.metrics_path = self.root / "push_t_episode_metrics.jsonl"

    def add(self, obs: dict, cmd_xy: np.ndarray):  # cmd = Ziel-Spitze (x, y, z)
        if self.env.mode == "arm" and self.action_space == "joint":
            action = obs["next_ctrl"]
        else:
            action = cmd_xy.astype(np.float32)
        self.ds.add_frame({
            "observation.images.front": obs["front"],
            "observation.images.wrist": obs["wrist"],
            "observation.state": obs["state"],
            "observation.environment_state": obs["t_pose"],
            "action": action,
            "task": TASK,
        })
        self.n += 1

    def save(self, metrics: dict, info: dict | None = None) -> int:
        from lerobot.datasets import LeRobotDataset

        idx = self.ds.num_episodes
        self.ds.save_episode()
        # Datensatz nach JEDER Episode abschliessen und neu oeffnen: danach ist alles Gespeicherte auf der
        # Platte vollstaendig lesbar, auch wenn das Programm hart beendet wird (kill, Absturz).
        self.ds.finalize()
        self.ds = LeRobotDataset.resume(self.repo_id, root=self.root, image_writer_threads=4)
        with open(self.metrics_path, "a") as f:
            f.write(json.dumps(dict(episode_index=idx, frames=self.n, **metrics, **(info or {}))) + "\n")
        self.n = 0
        return idx

    def discard(self):
        self.ds.clear_episode_buffer()
        self.n = 0

    def close(self):
        self.ds.finalize()


# ---- Teleop ----------------------------------------------------------------------------------
KEY_RIGHT, KEY_LEFT, KEY_DOWN, KEY_UP = 262, 263, 264, 265
KEY_ENTER, KEY_KP_ENTER, KEY_DELETE, KEY_BACKSLASH, KEY_COMMA, KEY_SPACE = 257, 335, 261, 92, 44, 32
KEY_P, KEY_M, KEY_COMMA_ROT, KEY_PERIOD_ROT = 80, 77, 44, 46   # P = Policy, M = T bewegen, ,/. = T drehen


class HeldKeys:
    """Gehaltene Pfeiltasten unter macOS (CoreGraphics, ohne Zusatzrechte).

    Der MuJoCo-Viewer meldet nur einzelne Tastenereignisse, kein Halten. Fuer weiche Bewegung
    wird der echte Tastenzustand abgefragt, aber nur solange das Viewer-Fenster (dieser Prozess)
    im Vordergrund ist. Ohne macOS bleibt `available` False (dann Schritt pro Tastenereignis)."""

    MAC_CODES = {KEY_LEFT: 123, KEY_RIGHT: 124, KEY_DOWN: 125, KEY_UP: 126}
    MAC_ROT = {KEY_COMMA_ROT: 43, KEY_PERIOD_ROT: 47}   # macOS-Tastencodes fuer , und .

    def __init__(self):
        self.available = False
        self._focus, self._thread_started = True, False
        try:
            import ctypes
            import ctypes.util
            cg = ctypes.CDLL(ctypes.util.find_library("CoreGraphics"))
            cg.CGEventSourceKeyState.argtypes = [ctypes.c_int32, ctypes.c_uint16]
            cg.CGEventSourceKeyState.restype = ctypes.c_bool
            self._cg = cg
            self.available = True
        except Exception:
            pass

    def _poll_focus(self):
        import subprocess
        while True:
            try:
                out = subprocess.run(["lsappinfo", "front"], capture_output=True, text=True, timeout=1).stdout
                info = subprocess.run(["lsappinfo", "info", "-only", "pid", out.strip()], capture_output=True,
                                      text=True, timeout=1).stdout
                self._focus = f"={os.getpid()}" in info.replace(" ", "")
            except Exception:
                self._focus = True
            time.sleep(0.4)

    def _has_focus(self) -> bool:
        if not self._thread_started:      # Abfrage laeuft in eigenem Thread, blockiert die Regelschleife nie
            import threading
            self._thread_started = True
            threading.Thread(target=self._poll_focus, daemon=True).start()
        return self._focus

    def rotation(self) -> float:
        """+1 solange `,` gehalten wird (gegen den Uhrzeigersinn), -1 bei `.`."""
        if not self.available or not self._has_focus():
            return 0.0
        return float(self._cg.CGEventSourceKeyState(1, self.MAC_ROT[KEY_COMMA_ROT])) - float(
            self._cg.CGEventSourceKeyState(1, self.MAC_ROT[KEY_PERIOD_ROT]))

    def direction(self) -> np.ndarray:
        """Einheitsrichtung (+x vorwaerts, +y links) der gerade gehaltenen Pfeiltasten."""
        if not self.available or not self._has_focus():
            return np.zeros(2)
        down = {k: self._cg.CGEventSourceKeyState(1, c) for k, c in self.MAC_CODES.items()}
        v = np.array([float(down[KEY_UP]) - float(down[KEY_DOWN]), float(down[KEY_LEFT]) - float(down[KEY_RIGHT])])
        n = np.linalg.norm(v)
        return v / n if n else v


class Teleop:
    """Pfeiltasten gehalten = Stab faehrt mit konstanter Geschwindigkeit, Loslassen = Stopp.

    Blickrichtung des Viewers ist +x (hinter dem Roboter): hoch = +x, rechts = -y.
    Ohne Tastenzustand-Abfrage (nicht macOS) bewegt jedes Tastenereignis das Ziel um `step`."""

    def __init__(self, step=0.006, speed=0.20, held: HeldKeys | None = None, params=None):
        self.events = collections.deque()
        self.step, self.speed = step, speed
        self.held = held
        self.params = params      # () -> (tau, speed); None = direkt, feste Geschwindigkeit
        self.vel = np.zeros(2)

    def callback(self, key: int):
        self.events.append(key)

    def poll(self, target: np.ndarray, dt: float = 0.05, drive_rod: bool = True):
        cmds = []
        self.cmd_dir, self.cmd_rot = np.zeros(2), 0.0
        use_held = self.held is not None and self.held.available
        while self.events:
            k = self.events.popleft()
            if not use_held:
                if k == KEY_UP:
                    target[0] += self.step
                elif k == KEY_DOWN:
                    target[0] -= self.step
                elif k == KEY_LEFT:
                    target[1] += self.step
                elif k == KEY_RIGHT:
                    target[1] -= self.step
            if k in (KEY_ENTER, KEY_KP_ENTER):
                cmds.append("toggle")
            elif k in (KEY_DELETE, KEY_BACKSLASH):
                cmds.append("discard")
            elif k == KEY_COMMA:
                cmds.append("reset")
            elif k == KEY_SPACE:
                cmds.append("lift")
            elif k == KEY_P:
                cmds.append("policy")
            elif k == KEY_M:
                cmds.append("tmove")
        if use_held and not drive_rod:
            self.cmd_dir, self.cmd_rot = self.held.direction(), self.held.rotation()
            self.vel[:] = 0.0
        elif use_held:
            tau, speed = self.params() if self.params else (0.0, self.speed)
            alpha = 1.0 if tau <= 1e-6 else 1.0 - math.exp(-dt / tau)   # Tiefpass auf die Geschwindigkeit
            self.vel += alpha * (self.held.direction() * speed - self.vel)
            target += self.vel * dt
        np.clip(target, [WS_X[0], WS_Y[0]], [WS_X[1], WS_Y[1]], out=target)
        return cmds


class PolicyRunner:
    """Laedt einen trainierten LeRobot-Checkpoint; die Policy sieht NUR Kamerabilder und Gelenkzustand."""

    def __init__(self, ckpt, ddim_steps=10):
        import torch
        from lerobot.configs.policies import PreTrainedConfig
        from lerobot.policies.factory import get_policy_class, make_pre_post_processors

        self.torch = torch
        cfg = PreTrainedConfig.from_pretrained(ckpt)
        cfg.device = "mps" if torch.backends.mps.is_available() else "cpu"
        if ddim_steps:   # schnellere Inferenz ohne neues Training
            cfg.noise_scheduler_type, cfg.num_inference_steps = "DDIM", ddim_steps
        self.cfg = cfg
        self.policy = get_policy_class(cfg.type).from_pretrained(ckpt, config=cfg).eval()
        self.pre, self.post = make_pre_post_processors(cfg, pretrained_path=ckpt)
        # Kette: Policy ohne Bilder, T-Lage kommt aus dem Wahrnehmungsnetz (Frontkamera)
        self.chain = "observation.environment_state" in cfg.input_features
        self.percep_err = None
        if self.chain:
            import torch.nn as nn, torchvision
            import percep_train as PT
            self.PT = PT
            net = torchvision.models.resnet18(); net.fc = nn.Linear(512, 4)
            net.load_state_dict(torch.load(HERE / "outputs" / "percep" / "model_mix.pt", map_location="cpu"))
            self.percep = net.to(PT.dev).eval()

    def reset(self):
        self.policy.reset()

    def perceive(self, front):
        from PIL import Image
        im = np.array(Image.fromarray(front).resize((160, 120), Image.BILINEAR))
        p = self.PT.predict(self.percep, im[None])[0]
        th = math.atan2(p[2], p[3])
        return np.array([p[0] * 0.05, p[1] * 0.05, math.cos(th), math.sin(th)], np.float32), th

    def act(self, obs) -> np.ndarray:
        t = self.torch
        if self.chain:
            pose, th = self.perceive(obs["front"])
            tx, ty, tyaw = obs["t_pose"]
            self.percep_err = (math.hypot(pose[0] - tx, pose[1] - ty) * 1000,
                               abs(math.degrees(math.atan2(math.sin(th - tyaw), math.cos(th - tyaw)))))
            batch = {"observation.state": t.from_numpy(obs["state"])[None],
                     "observation.environment_state": t.from_numpy(pose)[None]}
            with t.no_grad():
                return self.post(self.policy.select_action(self.pre(batch))).squeeze().cpu().numpy()
        batch = {
            "observation.images.front": t.from_numpy(obs["front"]).permute(2, 0, 1).float().div(255)[None],
            "observation.images.wrist": t.from_numpy(obs["wrist"]).permute(2, 0, 1).float().div(255)[None],
            "observation.state": t.from_numpy(obs["state"])[None],
        }
        with t.no_grad():
            return self.post(self.policy.select_action(self.pre(batch))).squeeze().cpu().numpy()


class Session:
    """Episodenlogik, unabhaengig vom Viewer (damit headless testbar)."""

    def __init__(self, env: PushTEnv, rec: Recorder | None, max_steps=600, auto_end_hold=10, render_idle=True,
                 runner=None):
        self.env, self.rec = env, rec
        self.recording = False
        self.max_steps, self.auto_end_hold = max_steps, auto_end_hold
        self.steps = 0
        self.succ_run = 0
        self.target = env.cmd.copy()
        self.lift = False
        self.obs = env.observe(render=True)
        self.saved = 0
        self.render_idle = render_idle
        self.runner = runner
        self.mode = "manual"          # manual | tmove | policy
        self.p_steps = 0
        self.p_hold = 0

    def log(self, msg):
        print(msg, flush=True)

    def command(self, c: str):
        if c == "toggle":
            if self.recording:
                self.stop(save=True, reason="manuell")
            else:
                self.start()
        elif c == "discard":
            if self.recording:
                self.stop(save=False, reason="verworfen")
            self.new_scene()
        elif c == "lift":
            self.lift = not self.lift
        elif c == "tmove":
            if self.mode == "tmove":
                self.mode = "manual"
                self.log("T-Modus aus: Pfeile steuern wieder den Stab")
            elif self.mode == "manual" and not self.recording:
                self.mode, self.lift = "tmove", True
                self.log("T-Modus: Pfeile bewegen das T, , und . drehen es (Stab hebt ab). Taste M beendet.")
        elif c == "policy":
            if self.mode == "policy":
                self.stop_policy("abgebrochen")
            elif self.recording:
                self.log("Policy-Lauf nicht waehrend einer Aufnahme.")
            elif self.runner is None:
                self.log("Kein Checkpoint geladen: mit --policy <pfad> starten.")
            else:
                self.mode = "policy"
                self.runner.reset()
                self.p_steps = self.p_hold = 0
                self.env.render_obs = True
                self.obs = self.env.observe(render=True)   # aktuelle Kamerabilder fuer den ersten Chunk
                self.log("▶ Kette: Frontbild → Wahrnehmung → T-Lage → Policy. P bricht ab." if getattr(self.runner, "chain", False) else "▶ Policy-Lauf (nur Kamerabilder + Gelenkzustand). P bricht ab.")
        elif c == "reset" and not self.recording and self.mode == "manual":
            self.new_scene()

    def stop_policy(self, reason):
        self.mode = "manual"
        self.target = self.env.cmd.copy()
        self.lift = self.env.cmd_z > (TIP_Z + LIFT_Z) / 2
        mt = self.obs["metrics"]
        pe = getattr(self.runner, "percep_err", None)
        self.log(f"■ Policy-Lauf beendet ({reason}) nach {self.p_steps} Schritten: success={mt['success']}, "
                 f"Positionsfehler={mt['pos_err'] * 100:.1f} cm, Winkelfehler={math.degrees(mt['ang_err']):.1f}°"
                 + (f" | Wahrnehmung zuletzt: {pe[0]:.1f} mm / {pe[1]:.1f}°" if pe else ""))

    def new_scene(self):
        self.obs = self.env.reset()
        self.target = self.env.cmd.copy()
        self.lift = False
        self.mode = "manual"

    def start(self):
        if self.rec is None:
            self.log("Kein Dataset aktiv (--no-record).")
            return
        self.new_scene()
        self.recording, self.steps, self.succ_run = True, 0, 0
        self.log("● Episode gestartet")

    def stop(self, save: bool, reason: str):
        self.recording = False
        if not self.rec:
            return
        mt = self.obs["metrics"]
        if save and self.steps > 0:
            self.log("Speichere Episode (Video-Encoding) ...")
            idx = self.rec.save(mt, dict(end_reason=reason))
            self.saved += 1
            self.log(f"■ Episode {idx} gespeichert ({reason}): {self.steps} Frames, success={mt['success']}, "
                     f"Positionsfehler={mt['pos_err'] * 100:.1f} cm, Winkelfehler={math.degrees(mt['ang_err']):.1f}°")
            self.new_scene()
        else:
            self.rec.discard()
            self.log(f"✖ Episode verworfen ({reason})")

    def tick(self, key_cmds, target=None, aux=None):
        """Ein Regelschritt. aux = (richtung, drehung) fuer den T-Modus. Gibt (obs, cmd_xyz) zurueck."""
        for c in key_cmds:
            self.command(c)
        tgt = self.target if target is None else target
        prev_obs = self.obs
        self.env.render_obs = self.recording or self.render_idle or self.mode == "policy"
        if self.mode == "tmove" and aux is not None:
            x, y, th = self.env.t_pose()
            x = float(np.clip(x + aux[0][0] * 0.08 * self.env.ctrl_dt, T_SPAWN_X[0] - 0.02, T_SPAWN_X[1] + 0.02))
            y = float(np.clip(y + aux[0][1] * 0.08 * self.env.ctrl_dt, T_SPAWN_Y[0] - 0.02, T_SPAWN_Y[1] + 0.02))
            self.env.set_t_pose(x, y, wrap_pi(th + aux[1] * 1.2 * self.env.ctrl_dt))
            mujoco.mj_forward(self.env.model, self.env.data)
        if self.mode == "policy":
            a = self.runner.act(prev_obs)
            tgt, lift = a[:2], bool(a[2] > (TIP_Z + LIFT_Z) / 2)
        else:
            lift = self.lift
        obs, cmd = self.env.step(tgt, lift)
        if self.mode == "policy":
            self.obs = obs
            self.p_steps += 1
            self.p_hold = self.p_hold + 1 if obs["metrics"]["success"] else 0
            if self.p_hold >= self.auto_end_hold:
                self.stop_policy("Ziel erreicht")
            elif self.p_steps >= 600:
                self.stop_policy("Zeitlimit")
            return obs, cmd
        if self.env.mode == "arm":
            obs["next_ctrl"] = obs["ctrl"]
        self.obs = obs
        if self.recording:
            # (Beobachtung vor dem Schritt, Aktion) = ein Trainingsbeispiel
            if self.env.mode == "arm":
                prev_obs["next_ctrl"] = obs["ctrl"]
            self.rec.add(prev_obs, cmd)
            self.steps += 1
            self.succ_run = self.succ_run + 1 if obs["metrics"]["success"] else 0
            if self.succ_run >= self.auto_end_hold:
                self.stop(True, "Ziel erreicht")
            elif self.steps >= self.max_steps:
                self.stop(True, "Zeitlimit")
        return obs, cmd


KEY_V, KEY_B = 86, 66      # V = Kamera frei <-> feste Frontkamera, B = aktuelle freie Ansicht speichern


def cam_free_from_fixed(env, cam):
    """Setzt die freie Viewer-Kamera exakt auf die Pose der festen Frontkamera (Ausgangspunkt zum Drehen)."""
    cid = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, "front")
    pos, fwd = env.data.cam_xpos[cid].copy(), -env.data.cam_xmat[cid].reshape(3, 3)[:, 2]
    dist = float(np.linalg.norm(pos - np.array([0.2, 0.0, 0.0])))
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = pos + fwd * dist
    cam.distance = dist
    cam.azimuth = math.degrees(math.atan2(fwd[1], fwd[0]))
    cam.elevation = math.degrees(math.asin(fwd[2]))


def save_camera_view(cam, path):
    """Speichert die freie Ansicht als Parameter und als MuJoCo-<camera>-Zeile (pos, xyaxes)."""
    az, el = math.radians(cam.azimuth), math.radians(cam.elevation)
    fwd = np.array([math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)])
    pos = np.array(cam.lookat) - cam.distance * fwd
    right = np.cross(fwd, [0, 0, 1.0]); right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    xml = (f'<camera name="front" pos="{pos[0]:.3f} {pos[1]:.3f} {pos[2]:.3f}" '
           f'xyaxes="{right[0]:.3f} {right[1]:.3f} {right[2]:.3f} {up[0]:.3f} {up[1]:.3f} {up[2]:.3f}" fovy="45"/>')
    entry = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), azimuth=cam.azimuth, elevation=cam.elevation,
                 distance=cam.distance, lookat=[float(v) for v in cam.lookat], pos=[float(v) for v in pos], camera_xml=xml)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(entry) + "\n")
    return entry


def run_viewer(args, env: PushTEnv, session: Session, teleop: Teleop):
    import mujoco.viewer

    cam_q = collections.deque()

    def key_cb(key):
        (cam_q if key in (KEY_V, KEY_B) else teleop.events).append(key)

    viewer = mujoco.viewer.launch_passive(env.model, env.data, key_callback=key_cb,
                                          show_left_ui=False, show_right_ui=True)
    viewer.cam.lookat[:] = [0.2, 0.0, 0.0]
    viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 0.75, 0.0, -50
    front_id = mujoco.mj_name2id(env.model, mujoco.mjtObj.mjOBJ_CAMERA, "front")
    viewer.cam.type, viewer.cam.fixedcamid = mujoco.mjtCamera.mjCAMERA_FIXED, front_id   # Start: Sicht der Frontkamera
    if getattr(args, "free_camera", False):
        cam_free_from_fixed(env, viewer.cam)
    marker = viewer.user_scn
    marker.ngeom = 2
    for i in range(2):
        mujoco.mjv_initGeom(marker.geoms[i], mujoco.mjtGeom.mjGEOM_SPHERE, [0.012, 0, 0], [0, 0, 0],
                            np.eye(3).flatten(), [0.3, 0.3, 0.3, 1])
    print(__doc__)
    font, grid = mujoco.mjtFontScale.mjFONTSCALE_150, mujoco.mjtGridPos
    viewer.set_texts([(font, grid.mjGRID_TOPLEFT,
                       "Pfeiltasten\nLeertaste\nP\nM  dann Pfeile, Komma / Punkt\nEnter\n\\  oder  Entf\n,  (Komma)\nV\nB",
                       "Stab bewegen (gehalten)\nStab heben / senken\nPolicy-Lauf starten / abbrechen\nT verschieben / drehen (an/aus)\nEpisode starten / stoppen+speichern\n"
                       "Episode verwerfen\nReset, neue T-Lage\nKamera frei drehen (Maus) / zurueck zur Frontkamera\nfreie Ansicht speichern (outputs/camera_views.jsonl)")])
    last_shown = 0.0
    nxt = time.perf_counter()
    try:
        while viewer.is_running():
            with viewer.lock():
                while cam_q:
                    k = cam_q.popleft()
                    if k == KEY_V:
                        if viewer.cam.type == mujoco.mjtCamera.mjCAMERA_FIXED:
                            cam_free_from_fixed(env, viewer.cam)
                            print("\nKamera: frei (Maus dreht/zoomt/verschiebt). V = zurueck zur Frontkamera, B = Ansicht speichern")
                        else:
                            viewer.cam.type, viewer.cam.fixedcamid = mujoco.mjtCamera.mjCAMERA_FIXED, front_id
                            print("\nKamera: feste Frontkamera")
                    elif k == KEY_B:
                        if viewer.cam.type == mujoco.mjtCamera.mjCAMERA_FIXED:
                            print("\nErst V druecken (freie Kamera), dann Ansicht drehen und B speichern.")
                        else:
                            e = save_camera_view(viewer.cam, HERE / "outputs" / "camera_views.jsonl")
                            print(f"\nAnsicht gespeichert: az={e['azimuth']:.0f} el={e['elevation']:.0f} dist={e['distance']:.2f} "
                                  f"pos={[round(v, 2) for v in e['pos']]}\n{e['camera_xml']}")
                cmds = teleop.poll(session.target, env.ctrl_dt, drive_rod=session.mode == "manual")
                session.tick(cmds, aux=(teleop.cmd_dir, teleop.cmd_rot))
                rec = session.recording
                marker.geoms[0].pos[:] = [0.05, 0.28, 0.02]
                marker.geoms[0].rgba[:] = [1, 0, 0, 1] if rec else [0.3, 0.3, 0.3, 1]
                marker.geoms[1].pos[:] = [GOAL[0], GOAL[1], 0.06]
                succ = session.obs["metrics"]["success"]
                marker.geoms[1].rgba[:] = [0.1, 1, 0.2, 1] if succ else [0, 0, 0, 0]
            viewer.sync()
            now = time.time()
            if now - last_shown > 1.0:
                mt = session.obs["metrics"]
                print(f"\r{'REC' if session.recording else 'idle'} step={session.steps:4d} "
                      f"pos_err={mt['pos_err'] * 100:5.1f}cm ang_err={math.degrees(mt['ang_err']):6.1f}° "
                      f"score={mt['score']:.2f} {'SUCCESS' if mt['success'] else '       '}", end="", flush=True)
                last_shown = now
            nxt += env.ctrl_dt
            dt = nxt - time.perf_counter()
            if dt > 0:
                time.sleep(dt)
            else:
                nxt = time.perf_counter()
    finally:
        viewer.close()


def make_session(args, headless_render=True):
    env = PushTEnv(args.mode, seed=args.seed, img_size=(args.img_h, args.img_w), fps=args.fps,
                   menagerie=args.menagerie, smoothing=args.smoothing, speed=args.speed)
    rec = None
    if not args.no_record:
        root = Path(args.dataset_root) if args.dataset_root else HERE / "datasets" / f"push_t_{args.mode}"
        rec = Recorder(env, root, args.repo_id or f"local/push_t_{args.mode}", args.action_space, args.resume)
    runner = PolicyRunner(args.policy, args.ddim_steps) if args.policy else None
    return env, Session(env, rec, max_steps=args.max_steps, render_idle=False, runner=runner), Teleop(held=HeldKeys(), params=env.teleop_params)


def parser():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--mode", choices=["free", "arm"], default="arm")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--fps", type=int, default=20)
    p.add_argument("--img-h", type=int, default=240)
    p.add_argument("--img-w", type=int, default=320)
    p.add_argument("--max-steps", type=int, default=600)
    p.add_argument("--menagerie", default=str(DEFAULT_MENAGERIE))
    p.add_argument("--dataset-root", default=None)
    p.add_argument("--repo-id", default=None)
    p.add_argument("--action-space", choices=["tip_xy", "joint"], default="tip_xy",
                   help="Aktion = Ziel-Spitzenposition (Standard, wie Push-T) oder Gelenk-Sollwerte (nur arm)")
    p.add_argument("--resume", action="store_true", help="an bestehendes Dataset anhaengen")
    p.add_argument("--smoothing", type=float, default=0.55, help="Start-Wert Slider ui_smoothing (0..1)")
    p.add_argument("--speed", type=float, default=0.35, help="Start-Wert Slider ui_speed (0..1)")
    p.add_argument("--policy", default=None, help="Checkpoint-Ordner (pretrained_model) fuer den Policy-Lauf (Taste P)")
    p.add_argument("--ddim-steps", type=int, default=10, help="Entrauschungsschritte der Policy (DDIM); 0 = wie trainiert")
    p.add_argument("--no-record", action="store_true", help="nur Teleop, nichts speichern")
    p.add_argument("--free-camera", action="store_true", help="Viewer startet mit der frei drehbaren Kamera (V wechselt zur Frontkamera)")
    return p


def main():
    import signal
    import threading

    args = parser().parse_args()
    env, session, teleop = make_session(args)
    if threading.current_thread() is threading.main_thread():
        for sig in (signal.SIGTERM, signal.SIGHUP):
            signal.signal(sig, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        run_viewer(args, env, session, teleop)
    finally:
        print()
        if session.rec:
            if session.recording:
                session.rec.discard()
                print("Laufende Episode beim Beenden verworfen.")
            session.rec.close()
            print(f"Dataset: {session.rec.root} ({session.saved} Episoden in dieser Sitzung)")


if __name__ == "__main__":
    main()
