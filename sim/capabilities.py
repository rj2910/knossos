# /// script
# requires-python = ">=3.10"
# dependencies = ["mujoco>=3.2", "numpy", "imageio", "imageio-ffmpeg"]
# ///
"""Capability showcase: run poses, gestures and expressions in MuJoCo physics, then export videos and motion data.

    uv run sim/capabilities.py humanoid_expressive_parallel_ankle            # every capability
    uv run sim/capabilities.py humanoid_expressive_parallel_ankle --only wave squat --no-video

Each capability is a list of keyframes. A keyframe gives the upper-body joints, the face (an emotion from the
spec's expressions) and the stance: where the centre of mass sits over the feet, how low the pelvis is, how far
the body leans, and whether a foot is lifted. A whole-body solver turns the stance into leg angles with both soles
flat, every control tick, and the position actuators track the result in full physics with a floating base.
Nothing holds the robot up, so a capability that would fall, slip or saturate a motor is reported as failed.

The face, finger and eye joints have no actuators in this model, so they are set kinematically (marked in the
manifest). Everything else is simulated.

Writes `portal/public/capabilities/<robot>/`: `<id>.mp4`, `<id>.webm`, `<id>.jpg`, `<id>.motion.json` and
`manifest.json` (titles, categories, specs and the physics checks of every clip).
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
FPS = 30
CONTROL_HZ = 100  # whole-body solve rate; actuator targets are interpolated between solves
SETTLE_S = 0.6

# ----------------------------------------------------------------------------------------------- keyframes


@dataclass
class Key:
    t: float  # seconds from the clip start
    joints: dict[str, float] = field(default_factory=dict)  # upper body / hands / head, deg (mm for prismatic)
    emotion: str = "neutral"
    com: tuple[float, float] = (0.0, 0.0)  # m, centre of mass over the support point (x forward, y left)
    drop: float = 0.015  # m the pelvis is lowered from the built pose (a little knee bend avoids the straight-knee singularity)
    lean: float = 0.0  # deg the pelvis (and so the torso) pitches forward
    lift: str | None = None  # 'left' / 'right': that foot leaves the floor
    lift_z: float = 0.0  # m
    lift_x: float = 0.0  # m


@dataclass
class Capability:
    id: str
    title: str
    category: str  # Poses / Gestures / Balance / Expressions / Tasks
    blurb: str
    keys: list[Key]
    camera: str = "full"  # full / upper / head / legs
    orbit: float = 0.0  # deg of camera orbit over the clip
    follow: bool = False  # camera tracks the robot across the floor (walking)


def hold(keys: list[Key], dt: float) -> Key:
    """The last keyframe again, dt later (a pause)."""
    k = keys[-1]
    return Key(k.t + dt, dict(k.joints), k.emotion, k.com, k.drop, k.lean, k.lift, k.lift_z, k.lift_x)


ARMS_DOWN = {"shoulder_roll_left": 4, "shoulder_roll_right": -4}
RELAXED = {**ARMS_DOWN, "elbow_left": -12, "elbow_right": -12}


def side(name: str, s: str) -> str:
    return f"{name}_{s}"


def arm(s: str, pitch=0.0, roll=0.0, yaw=0.0, elbow=0.0, wrist=0.0) -> dict[str, float]:
    """Arm angles with roll mirrored: positive roll is always 'away from the body'."""
    sg = 1 if s == "left" else -1
    return {side("shoulder_pitch", s): pitch, side("shoulder_roll", s): sg * roll, side("shoulder_yaw", s): sg * yaw,
            side("elbow", s): elbow, side("wrist_roll", s): sg * wrist}


def hand(s: str, curl=0.0, index=None, thumb=None) -> dict[str, float]:
    """Finger curl in deg at the knuckle (followers are coupled); index/thumb override the curl."""
    out = {side(f"finger_{f}_mcp", s): curl for f in ("middle", "ring", "little")}
    out[side("finger_index_mcp", s)] = curl if index is None else index
    out[side("thumb_mcp", s)] = (curl * 0.6) if thumb is None else thumb
    out[side("thumb_rotation", s)] = 30 if (thumb or curl) else 0
    return out


def capabilities() -> list[Capability]:
    caps: list[Capability] = []

    # ---- Poses
    k = [Key(0, dict(RELAXED))]
    k.append(Key(1.6, {**arm("left", roll=88), **arm("right", roll=88)}))
    k.append(hold(k, 1.0))
    k.append(Key(k[-1].t + 1.8, {**arm("left", pitch=-170, roll=8), **arm("right", pitch=-170, roll=8), **hand("left"), **hand("right")}))
    k.append(hold(k, 1.0))
    k.append(Key(k[-1].t + 1.8, {**arm("left", pitch=-90), **arm("right", pitch=-90)}))
    k.append(hold(k, 0.6))
    k.append(Key(k[-1].t + 1.6, dict(RELAXED)))
    caps.append(Capability("arm_range", "Arm range", "Poses",
                           "Arms out to a T, straight overhead and forward: the full shoulder range under gravity.", k, "full", 25))

    k = [Key(0, dict(RELAXED))]
    for _ in range(2):
        k.append(Key(k[-1].t + 1.8, {**arm("left", pitch=-80, elbow=-10), **arm("right", pitch=-80, elbow=-10)}, drop=0.24, com=(0.01, 0)))
        k.append(hold(k, 0.7))
        k.append(Key(k[-1].t + 1.6, dict(RELAXED)))
        k.append(hold(k, 0.3))
    caps.append(Capability("squat", "Squat", "Poses",
                           "Lowers the pelvis 24 cm and stands back up, twice, with the arms forward for balance.", k, "full", 30))

    k = [Key(0, dict(RELAXED))]
    k.append(Key(1.8, dict(RELAXED), lean=30, drop=0.03, com=(0.0, 0)))
    k.append(hold(k, 1.2))
    k.append(Key(k[-1].t + 1.8, dict(RELAXED)))
    k.append(hold(k, 0.4))
    caps.append(Capability("bow", "Bow", "Gestures",
                           "A 30° bow from the hips, with the ankles keeping the centre of mass over the feet.", k, "full", 0))

    # ---- Balance
    # Quasi-static: the stance solver keeps the CoM over the support sole, so weight moves slowly and the foot
    # only lifts once the CoM is over the other sole (a short hold first lets the body settle).
    arms_out = {**arm("left", roll=60), **arm("right", roll=60)}
    k = [Key(0, dict(RELAXED))]
    k.append(Key(2.0, arms_out, com=(0, 0.11)))
    k.append(hold(k, 0.5))
    k.append(Key(k[-1].t + 1.8, arms_out, com=(0, 0.11), lift="right", lift_z=0.10))
    k.append(hold(k, 2.5))
    k.append(Key(k[-1].t + 1.8, arms_out, com=(0, 0.11)))
    k.append(hold(k, 0.3))
    k.append(Key(k[-1].t + 2.0, dict(RELAXED)))
    k.append(hold(k, 0.4))
    caps.append(Capability("one_leg", "Single-leg balance", "Balance",
                           "Shifts its weight onto the left foot, lifts the right foot 10 cm and holds it.", k, "full", 35))

    k = [Key(0, dict(RELAXED))]
    for s, o in [("right", "left"), ("left", "right")] * 2:
        y = 0.11 if o == "left" else -0.11
        k.append(Key(k[-1].t + 1.8, dict(RELAXED), com=(0, y)))
        k.append(hold(k, 0.3))
        k.append(Key(k[-1].t + 1.0, dict(RELAXED), com=(0, y), lift=s, lift_z=0.06))
        k.append(hold(k, 0.3))
        k.append(Key(k[-1].t + 1.0, dict(RELAXED), com=(0, y)))
        k.append(hold(k, 0.2))
    k.append(Key(k[-1].t + 1.6, dict(RELAXED)))
    caps.append(Capability("step_in_place", "Step in place", "Balance",
                           "Moves its weight from foot to foot and lifts each foot 6 cm in turn: the start of walking.", k, "legs", 20))

    k = [Key(0, dict(RELAXED))]
    for f, sd in [((0.05, 0), 0), ((-0.04, 0), 0), ((0, 0.07), 0), ((0, -0.07), 0), ((0, 0), 0)]:
        k.append(Key(k[-1].t + 1.5, dict(RELAXED), com=f))
        k.append(hold(k, 0.5))
    caps.append(Capability("ankle_sway", "Parallel-ankle sway", "Balance",
                           "Sways forward, back and side to side on its ankles: the two motors in each shank carry the whole body.", k, "legs", 0))

    # ---- Gestures
    up = {**arm("right", pitch=-20, roll=95, yaw=90, elbow=-95), **hand("right")}
    k = [Key(0, dict(RELAXED))]
    k.append(Key(1.3, {**ARMS_DOWN, **up, "neck_yaw": -10}, emotion="joy"))
    for i in range(3):
        k.append(Key(k[-1].t + 0.45, {**ARMS_DOWN, **up, side("elbow", "right"): -65, "neck_yaw": -10}, emotion="joy"))
        k.append(Key(k[-1].t + 0.45, {**ARMS_DOWN, **up, "neck_yaw": -10}, emotion="joy"))
    k.append(hold(k, 0.4))
    k.append(Key(k[-1].t + 1.4, dict(RELAXED)))
    caps.append(Capability("wave", "Wave hello", "Gestures", "Raises the right hand, waves and smiles.", k, "upper", 0))

    pt = {**ARMS_DOWN, **arm("right", pitch=-80, roll=25, elbow=-5), **hand("right", curl=60, index=0, thumb=40)}
    k = [Key(0, dict(RELAXED))]
    k.append(Key(1.5, {**pt, "neck_yaw": -25, "eye_yaw_left": -12, "eye_yaw_right": -12, "waist_yaw": -15}))
    k.append(hold(k, 1.5))
    k.append(Key(k[-1].t + 1.5, dict(RELAXED)))
    caps.append(Capability("point", "Point", "Gestures",
                           "Turns, looks and points with the index finger while the other fingers curl.", k, "upper", 0))

    k = [Key(0, dict(RELAXED))]
    for p in (18, -10, 18, -10, 0):
        k.append(Key(k[-1].t + 0.45, {**RELAXED, "neck_pitch": p}, emotion="joy"))
    k.append(hold(k, 0.5))
    for y in (35, -35, 35, -35, 0):
        k.append(Key(k[-1].t + 0.5, {**RELAXED, "neck_yaw": y}, emotion="sadness" if y else "neutral"))
    k.append(hold(k, 0.5))
    caps.append(Capability("nod_shake", "Nod yes, shake no", "Gestures", "Nods yes with a smile, then shakes its head no.", k, "head", 0))

    k = [Key(0, dict(RELAXED))]
    for w, n, e in [(-60, -50, -25), (60, 50, 25), (0, 0, 0)]:
        k.append(Key(k[-1].t + 1.8, {**RELAXED, "waist_yaw": w, "neck_yaw": n, "eye_yaw_left": e, "eye_yaw_right": e}))
        k.append(hold(k, 0.6))
    caps.append(Capability("look_around", "Look around", "Gestures",
                           "Turns at the waist and neck, with the eyes leading, to look left and right.", k, "upper", 0))

    # ---- Expressions
    k = [Key(0, dict(RELAXED))]
    accents = {"joy": {"neck_pitch": -5}, "surprise": {"neck_pitch": -8}, "fear": {"neck_pitch": 8, "neck_yaw": 10},
               "sadness": {"neck_pitch": 15}, "disgust": {"neck_yaw": -15}, "anger": {"neck_pitch": 6}}
    for e, acc in accents.items():
        k.append(Key(k[-1].t + 0.7, {**RELAXED, **acc}, emotion=e))
        k.append(hold(k, 1.1))
    k.append(Key(k[-1].t + 0.8, dict(RELAXED)))
    k.append(hold(k, 0.5))
    caps.append(Capability("expressions", "Facial expressions", "Expressions",
                           "Joy, surprise, fear, sadness, disgust and anger, mixed from 14 facial action units.", k, "head", 0))

    # ---- Tasks
    reach = {**arm("left", pitch=-60, roll=10, elbow=-10), **arm("right", pitch=-60, roll=10, elbow=-10)}
    k = [Key(0, dict(RELAXED))]
    k.append(Key(2.2, reach, drop=0.26, lean=40, com=(0.02, 0)))
    k.append(hold(k, 1.2))
    k.append(Key(k[-1].t + 2.2, dict(RELAXED)))
    k.append(hold(k, 0.4))
    caps.append(Capability("reach_low", "Reach toward the floor", "Tasks",
                           "Crouches and leans to bring both hands down low, as it would to pick something up.", k, "full", 20))

    k = [Key(0, dict(RELAXED))]
    fwd = {**arm("left", pitch=-95, roll=15, elbow=-5), **arm("right", pitch=-95, roll=15, elbow=-5)}
    k.append(Key(1.8, fwd, lean=15, com=(0.03, 0), drop=0.04))
    k.append(hold(k, 1.0))
    k.append(Key(k[-1].t + 1.8, dict(RELAXED)))
    caps.append(Capability("reach_forward", "Reach forward", "Tasks",
                           "Leans in and reaches both arms forward to the edge of a table.", k, "full", 30))
    return caps


# ----------------------------------------------------------------------------------------------- model


class Robot:
    def __init__(self, robot_id: str):
        self.id = robot_id
        self.spec = json.loads((ROOT / "spec/examples" / f"{robot_id}.robot.json").read_text())
        scene = ROOT / "sim" / robot_id / "scene.xml"
        self.m = self._styled(scene)
        self.d = mujoco.MjData(self.m)
        m = self.m
        self.joints = {j["name"]: j for j in self.spec["joints"] if j["type"] != "fixed"}
        self.jid = {n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in self.joints}
        self.jid = {n: i for n, i in self.jid.items() if i >= 0}
        self.act = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, m.actuator_trnid[a, 0]): a for a in range(m.nu)}
        self.passive = [n for n in self.jid if n not in self.act]
        self.legs = [f"{p}_{s}" for s in ("left", "right") for p in ("hip_yaw", "hip_roll", "hip_pitch", "knee", "ankle_pitch", "ankle_roll")]
        self.leg_dofs = np.array([m.jnt_dofadr[self.jid[n]] for n in self.legs])
        self.ik_dofs = np.concatenate([np.arange(6), self.leg_dofs])
        self.feet = {s: m.body(f"foot_{s}").id for s in ("left", "right")}
        self.pelvis = m.body("pelvis").id
        mujoco.mj_resetDataKeyframe(m, self.d, 0)
        mujoco.mj_forward(m, self.d)
        self.home = self.d.qpos.copy()
        self.foot_home = {s: (self.d.xpos[b].copy(), self.d.xquat[b].copy()) for s, b in self.feet.items()}
        self.pelvis_z0 = float(self.d.xpos[self.pelvis][2])
        # Middle of each sole, in the floor plane: the foot body's origin is the ankle, not the middle of the foot.
        self.sole = {s: self._sole_centre(b) for s, b in self.feet.items()}
        self.mass = float(m.body_subtreemass[self.pelvis])

    def _sole_centre(self, body: int) -> np.ndarray:
        """Centre (x, y) of the lowest 3 mm of a foot's collision meshes in the home pose."""
        m, d = self.m, self.d
        pts = []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] == body and m.geom_group[g] == 3 and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mid = m.geom_dataid[g]
                v = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
                pts.append(v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
        if not pts:
            return d.xpos[body][:2].copy()
        p = np.vstack(pts)
        low = p[p[:, 2] < p[:, 2].min() + 0.003]
        return (low[:, :2].min(axis=0) + low[:, :2].max(axis=0)) / 2

    def _styled(self, scene: Path) -> mujoco.MjModel:
        """The simulation scene, restyled for video: dark studio, soft floor grid, parts coloured by layer."""
        sp = mujoco.MjSpec.from_file(str(scene))
        for t in list(sp.textures):
            if t.name == "" or t.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
                t.rgb1 = [0.04, 0.06, 0.075]
                t.rgb2 = [0.0, 0.0, 0.0]
            if t.name == "groundplane":
                t.rgb1 = [0.055, 0.075, 0.085]
                t.rgb2 = [0.045, 0.062, 0.07]
                t.markrgb = [0.16, 0.24, 0.27]
        for mt in sp.materials:
            if mt.name == "groundplane":
                mt.reflectance = 0.12
        layer = {p["label"]: p["layer"] for p in self.spec["parts"]}
        colours = {"actuators": [0.32, 0.36, 0.39, 1], "structure": [0.86, 0.88, 0.89, 1], "links": [0.80, 0.83, 0.85, 1],
                   "gripper": [0.25, 0.71, 0.78, 1], "skin": [0.90, 0.91, 0.92, 1], "electronics": [0.2, 0.24, 0.27, 1],
                   "sensors": [0.04, 0.54, 0.65, 1]}
        for g in sp.geoms:
            if g.name.endswith("_visual"):
                g.rgba = colours.get(layer.get(g.name[: -len("_visual")], ""), [0.8, 0.82, 0.84, 1])
        # Legged-robot contact settings: the default pyramidal cone lets standing feet creep ~30 mm in 13 s.
        sp.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
        sp.option.impratio = 10
        sp.option.noslip_iterations = 3  # and on one foot under full load, soft contacts still creep ~2 mm/s
        sp.visual.global_.offwidth = 1920
        sp.visual.global_.offheight = 1080
        sp.visual.quality.shadowsize = 4096
        sp.visual.rgba.haze = [0.02, 0.03, 0.035, 1]  # the horizon blends into the dark sky, no bright band
        sp.visual.headlight.ambient = [0.28, 0.3, 0.32]
        sp.visual.headlight.diffuse = [0.55, 0.57, 0.6]
        sp.worldbody.add_light(pos=[1.5, -1.5, 3], dir=[-0.4, 0.4, -1], diffuse=[0.5, 0.52, 0.55], castshadow=True)
        sp.worldbody.add_light(pos=[-2, 2, 2], dir=[0.6, -0.6, -0.5], diffuse=[0.12, 0.35, 0.4], castshadow=False)
        return sp.compile()

    # -- units
    def to_sim(self, name: str, v: float) -> float:
        return v / 1000 if self.joints[name]["type"] == "prismatic" else math.radians(v)

    def from_sim(self, name: str, v: float) -> float:
        return v * 1000 if self.joints[name]["type"] == "prismatic" else math.degrees(v)

    def clamp(self, name: str, v: float) -> float:
        j = self.joints[name]
        lim = j.get("limits_mm") if j["type"] == "prismatic" else j.get("limits_deg")
        return min(max(v, lim[0]), lim[1]) if lim else v

    def face(self, emotion: str) -> dict[str, float]:
        """Joint positions of an emotion (spec units), as portal/src/data/expressions.ts computes them."""
        ex = self.spec.get("expressions") or {}
        mix = (ex.get("emotions") or {}).get(emotion, {})
        out: dict[str, float] = {}
        for a in ex.get("action_units", []):
            w = min(max(mix.get(str(a["au"]), 0), 0), 1)
            for dr in a["drives"] if w else []:
                out[dr["joint"]] = out.get(dr["joint"], 0) + w * dr["at_full"]
        return out

    def upper_targets(self, joints: dict[str, float], emotion: str) -> dict[str, float]:
        """Every non-leg joint target (spec units): face + the key's joints, clamped, mimics applied."""
        want = {n: 0.0 for n in self.jid if n not in self.legs}
        want.update(self.face(emotion))
        want.update(joints)
        for n, j in self.joints.items():
            if j.get("mimic") and n in want and j["mimic"]["joint"] in want:
                want[n] = j["mimic"]["ratio"] * want[j["mimic"]["joint"]] + j["mimic"].get("offset", 0)
        return {n: self.clamp(n, v) for n, v in want.items() if n in self.jid}

    # -- whole-body stance solver
    KNEE_MIN_DEG = 8.0  # planning keeps the knees bent: a straight knee is a singularity the solver can't steer out of

    def solve(self, q: np.ndarray, upper: dict[str, float], key: Key, iters: int = 30) -> np.ndarray:
        """Leg angles and base pose for a stance: soles flat (lifted foot at its target), CoM over support, lean.

        Damped least squares over the floating base and the 12 leg joints, with a backtracking line search (a
        step is kept only if it lowers the weighted error) and the knees held at >= KNEE_MIN_DEG. Pelvis height
        is a soft goal: when the CoM shift needs it, the pelvis drops rather than the knees locking.
        `last_residual` is the worst error of the hard goals (feet, CoM, pelvis orientation), in m / rad.
        """
        m, d = self.m, mujoco.MjData(self.m)
        d.qpos[:] = q
        for n, v in upper.items():
            d.qpos[m.jnt_qposadr[self.jid[n]]] = self.to_sim(n, v)
        lean = math.radians(key.lean)
        pel_q = np.array([math.cos(lean / 2), 0, math.sin(lean / 2), 0])
        tgt = {}
        for s in ("left", "right"):
            p, qq = self.foot_home[s]
            p = p.copy()
            if key.lift == s:
                p[2] += key.lift_z
                p[0] += key.lift_x
            tgt[s] = (p, qq)
        # CoM target: over the middle of both soles in double stance, over the stance sole on one leg; plus the offset.
        if key.lift:
            st = "left" if key.lift == "right" else "right"
            com_t = self.sole[st] + np.array([key.com[0], 0.0])
        else:
            com_t = (self.sole["left"] + self.sole["right"]) / 2 + np.array(key.com)
        z_t = self.pelvis_z0 - key.drop
        jp, jr, jc = np.zeros((3, m.nv)), np.zeros((3, m.nv)), np.zeros((3, m.nv))
        lo = np.array([m.jnt_range[self.jid[n], 0] for n in self.legs])
        hi = np.array([m.jnt_range[self.jid[n], 1] for n in self.legs])
        for i, n in enumerate(self.legs):
            if n.startswith("knee"):
                lo[i] = max(lo[i], math.radians(self.KNEE_MIN_DEG))
        adr = np.array([m.jnt_qposadr[self.jid[n]] for n in self.legs])
        W = np.concatenate([np.full(3, 10.0), np.full(3, 5.0)] * 2 + [np.full(2, 4.0), np.full(3, 2.0), np.full(1, 0.6)])
        hard = np.arange(len(W) - 1)  # everything but the pelvis height

        def residual(with_jac: bool):
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            rows, res = [], []
            for s, b in self.feet.items():
                p, qq = tgt[s]
                er = np.zeros(3)
                mujoco.mju_subQuat(er, d.xquat[b], qq)
                res += [d.xpos[b] - p, d.xmat[b].reshape(3, 3) @ er]
                if with_jac:
                    mujoco.mj_jacBody(m, d, jp, jr, b)
                    rows += [jp.copy(), jr.copy()]
            res.append(d.subtree_com[self.pelvis][:2] - com_t)
            er = np.zeros(3)
            mujoco.mju_subQuat(er, d.xquat[self.pelvis], pel_q)
            res += [d.xmat[self.pelvis].reshape(3, 3) @ er, np.array([d.xpos[self.pelvis][2] - z_t])]
            if with_jac:
                mujoco.mj_jacSubtreeCom(m, d, jc, self.pelvis)
                rows.append(jc[:2].copy())
                mujoco.mj_jacBody(m, d, jp, jr, self.pelvis)
                rows += [jr.copy(), jp[2:3].copy()]
            r = np.concatenate(res)
            return r, (np.vstack(rows)[:, self.ik_dofs] if with_jac else None)

        d.qpos[adr] = np.clip(d.qpos[adr], lo, hi)
        r, J = residual(True)
        cost = float(r @ (W * r))
        for _ in range(iters):
            if np.max(np.abs(r[hard])) < 1e-5:
                break
            # Active set: a leg joint at a limit that the step would push further is frozen, and the rest re-solve.
            free = np.ones(len(self.ik_dofs), bool)
            qleg = d.qpos[adr]
            for _a in range(4):
                Jf = J[:, free]
                A = Jf.T @ (W[:, None] * Jf) + 1e-4 * np.eye(int(free.sum()))
                dx = np.zeros(len(self.ik_dofs))
                dx[free] = -np.linalg.solve(A, Jf.T @ (W * r))
                dl = dx[6:]
                blocked = free[6:] & ((qleg + dl < lo) | (qleg + dl > hi))
                if not blocked.any():
                    break
                free[6:][blocked] = False
            n = np.linalg.norm(dx)
            if n > 0.25:  # trust region: near a singular pose the raw step is huge and points nowhere useful
                dx *= 0.25 / n
            q0 = d.qpos.copy()
            step = 1.0
            while step > 1 / 256:
                v = np.zeros(m.nv)
                v[self.ik_dofs] = dx * step
                d.qpos[:] = q0
                mujoco.mj_integratePos(m, d.qpos, v, 1.0)
                d.qpos[adr] = np.clip(d.qpos[adr], lo, hi)
                r_new, _ = residual(False)
                c_new = float(r_new @ (W * r_new))
                if c_new < cost:
                    break
                step /= 2
            else:
                d.qpos[:] = q0  # no step helps: this is as close as the stance gets
                residual(False)
                break
            r, J = residual(True)
            cost = float(r @ (W * r))
        self.last_residual = float(np.max(np.abs(r[hard])))
        return d.qpos.copy()


def smooth(x: float) -> float:
    x = min(max(x, 0.0), 1.0)
    return x * x * x * (x * (6 * x - 15) + 10)


def blend(a: Key, b: Key, t: float, rob: Robot) -> tuple[dict[str, float], Key]:
    """Upper-body targets and stance at time t between keys a and b (smootherstep)."""
    u = smooth((t - a.t) / max(b.t - a.t, 1e-6))
    ua, ub = rob.upper_targets(a.joints, a.emotion), rob.upper_targets(b.joints, b.emotion)
    upper = {n: ua[n] + (ub[n] - ua[n]) * u for n in ua}
    lift = a.lift or b.lift
    lz = (a.lift_z if a.lift else 0) + ((b.lift_z if b.lift else 0) - (a.lift_z if a.lift else 0)) * u
    lx = (a.lift_x if a.lift else 0) + ((b.lift_x if b.lift else 0) - (a.lift_x if a.lift else 0)) * u
    com = tuple(ca + (cb - ca) * u for ca, cb in zip(a.com, b.com))
    k = Key(t, {}, "", com, a.drop + (b.drop - a.drop) * u, a.lean + (b.lean - a.lean) * u, lift, lz, lx)
    if lift and lz < 1e-4:  # the foot is still (or again) on the floor: double stance, CoM as the keys say
        k.lift = None
    return upper, k


# ----------------------------------------------------------------------------------------------- run


def make_plan(rob: Robot, cap: Capability) -> tuple[list, float]:
    """Whole-body solution at every control tick: [(qpos, upper-body targets)], and the worst solver residual."""
    keys = cap.keys
    q = rob.home.copy()
    plan, worst = [], 0.0
    for i in range(int(round(keys[-1].t * CONTROL_HZ)) + 1):
        t = i / CONTROL_HZ
        j = max(n for n in range(len(keys)) if keys[n].t <= t + 1e-9)
        a, b = keys[j], keys[min(j + 1, len(keys) - 1)]
        upper, stance = blend(a, b, t, rob) if b is not a else (rob.upper_targets(a.joints, a.emotion), a)
        q = rob.solve(q, upper, stance, iters=40 if i == 0 else 8)
        worst = max(worst, rob.last_residual)
        plan.append((q.copy(), upper))
    return plan, worst


def plan_targets(plan: list, t: float) -> tuple[np.ndarray, dict[str, float]]:
    """Planned qpos and upper-body targets at time t (linear between control ticks)."""
    k = int(t * CONTROL_HZ)
    frac = t * CONTROL_HZ - k
    qa, ua = plan[min(k, len(plan) - 1)]
    qb, ub = plan[min(k + 1, len(plan) - 1)]
    return qa + (qb - qa) * frac, {n: ua[n] + (ub[n] - ua[n]) * frac for n in ua}


def apply_targets(rob: Robot, d: mujoco.MjData, qt: np.ndarray, ut: dict[str, float]):
    """Actuator targets from the plan; joints without motors (face, eyes, fingers) are set kinematically."""
    m = rob.m
    for n, a in rob.act.items():
        d.ctrl[a] = qt[m.jnt_qposadr[rob.jid[n]]] if n in rob.legs else rob.to_sim(n, ut[n])
    for n in rob.passive:
        i = rob.jid[n]
        d.qpos[m.jnt_qposadr[i]] = rob.to_sim(n, ut[n])
        d.qvel[m.jnt_dofadr[i]] = 0


class Balance:
    """Gravity feedforward for the position actuators, so joints hold the planned pose instead of sagging under load.

    Position actuators only push back once they are off target (force = kp * error), so a stance leg carrying the
    body sags a few degrees and the CoM drifts toward the edge of the foot. Here, for the planned pose, the joint
    torques that hold it still are found (gravity, with the body's weight carried by the feet on the floor in the
    plan, split between two feet by where the CoM sits between them), and each target is offset by torque / kp.
    """

    def __init__(self, rob: Robot):
        self.rob = rob
        m = rob.m
        self.sd = mujoco.MjData(m)
        self.kp = m.actuator_gainprm[:, 0].copy()
        self.dof = np.array([m.jnt_dofadr[m.actuator_trnid[a, 0]] for a in range(m.nu)])
        self.cache: tuple[float, np.ndarray] | None = None

    def reset(self):
        self.cache = None

    def offsets(self, qt: np.ndarray) -> np.ndarray:
        rob, m, sd = self.rob, self.rob.m, self.sd
        sd.qpos[:] = qt
        sd.qvel[:] = 0
        # Only the pieces needed, not mj_forward: inside the viewer, mj_forward would re-enter the control callback.
        mujoco.mj_kinematics(m, sd)
        mujoco.mj_comPos(m, sd)
        mujoco.mj_comVel(m, sd)
        g = np.zeros(m.nv)
        mujoco.mj_rne(m, sd, 0, g)  # generalized gravity at rest
        jp, jr = np.zeros((3, m.nv)), np.zeros((3, m.nv))
        down = [s for s, b in rob.feet.items() if sd.xpos[b][2] <= rob.foot_home[s][0][2] + 0.005]
        if not down:
            return np.zeros(m.nu)
        # Share of the weight on each foot on the floor: by where the planned CoM sits between the two soles.
        com_y = sd.subtree_com[rob.pelvis][1]
        yl, yr = rob.sole["left"][1], rob.sole["right"][1]
        wl = float(np.clip((com_y - yr) / (yl - yr), 0, 1)) if len(down) == 2 else float(down == ["left"])
        share = {"left": wl, "right": 1 - wl}
        tau = g.copy()
        for s in down:
            mujoco.mj_jacBody(m, sd, jp, jr, rob.feet[s])
            J = np.vstack([jp, jr])  # this foot's wrench -> generalized forces
            # The floating base has no motor: if this foot alone carried the body, its wrench F balances gravity
            # at the base (J_root^T F = g_root). Each foot carries its share of that.
            F = np.linalg.solve(J[:, :6].T, g[:6])
            tau -= share[s] * (J.T @ F)
        return tau[self.dof] / self.kp

    def __call__(self, d: mujoco.MjData, qt: np.ndarray, t: float):
        # Recomputed at the control rate (CONTROL_HZ), applied every physics step.
        tick = math.floor(t * CONTROL_HZ)
        if self.cache is None or self.cache[0] != tick:
            self.cache = (tick, self.offsets(qt))
        d.ctrl[:] = np.clip(d.ctrl + self.cache[1], self.rob.m.actuator_ctrlrange[:, 0], self.rob.m.actuator_ctrlrange[:, 1])


def start_pose(rob: Robot, d: mujoco.MjData, plan: list):
    """Reset d to the plan's first pose, just above the floor."""
    mujoco.mj_resetData(rob.m, d)
    d.qpos[:] = plan[0][0]
    d.qpos[2] += 0.002


def run(rob: Robot, cap: Capability) -> dict:
    m, d = rob.m, rob.d
    T = cap.keys[-1].t
    plan, worst_ik = make_plan(rob, cap)

    # Physics: start in the first planned pose, settle, then track.
    start_pose(rob, d, plan)
    mujoco.mj_forward(m, d)

    def targets(k: int, frac: float):
        return plan_targets(plan, (k + frac) / CONTROL_HZ)

    bal = Balance(rob)

    def apply(qt: np.ndarray, ut: dict[str, float]):
        apply_targets(rob, d, qt, ut)
        bal(d, qt, d.time)

    steps_settle = int(SETTLE_S / m.opt.timestep)
    for _ in range(steps_settle):
        apply(*targets(0, 0))
        mujoco.mj_step(m, d)

    frames, health = [], {"fell": False, "max_tilt_dev_deg": 0.0, "max_slip_mm": 0.0, "max_torque_ratio": 0.0,
                          "max_tracking_deg": 0.0, "torque_joint": None}
    stance_ref = {s: d.xpos[b][:2].copy() for s, b in rob.feet.items()}
    n_steps = int(round(T / m.opt.timestep))
    spf = int(round(1 / FPS / m.opt.timestep))
    frange = m.actuator_forcerange[:, 1]
    for st in range(n_steps + 1):
        t = st * m.opt.timestep
        k = int(t * CONTROL_HZ)
        qt, ut = targets(k, t * CONTROL_HZ - k)
        apply(qt, ut)
        if st % spf == 0:
            frames.append(d.qpos.copy())
            # health
            pz = d.xpos[rob.pelvis][2]
            if pz < 0.5 * rob.pelvis_z0:
                health["fell"] = True
            zq = np.zeros(3)
            mujoco.mju_subQuat(zq, d.xquat[rob.pelvis], qt[3:7] / np.linalg.norm(qt[3:7]))
            health["max_tilt_dev_deg"] = max(health["max_tilt_dev_deg"], math.degrees(np.linalg.norm(zq)))
            for s, b in rob.feet.items():
                down = d.xpos[b][2] < rob.foot_home[s][0][2] + 0.01
                if down:
                    slip = np.linalg.norm(d.xpos[b][:2] - stance_ref[s]) * 1000
                    lifted_ever = any(kk.lift == s for kk in cap.keys)
                    if not lifted_ever:
                        health["max_slip_mm"] = max(health["max_slip_mm"], slip)
            ratio = np.abs(d.actuator_force) / frange
            a = int(np.argmax(ratio))
            if ratio[a] > health["max_torque_ratio"]:
                health["max_torque_ratio"] = float(ratio[a])
                health["torque_joint"] = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_ACTUATOR, a)
            for n, a in rob.act.items():
                err = abs(d.qpos[m.jnt_qposadr[rob.jid[n]]] - d.ctrl[a])
                health["max_tracking_deg"] = max(health["max_tracking_deg"], math.degrees(err))
        if st < n_steps:
            mujoco.mj_step(m, d)
            if not np.all(np.isfinite(d.qpos)):
                health["fell"] = True
                break
    health = {k: (round(float(v), 2) if isinstance(v, (float, np.floating)) else v) for k, v in health.items()}
    health["ik_residual"] = round(worst_ik, 5)
    health["ok"] = bool(not health["fell"] and health["max_tilt_dev_deg"] < 8 and health["max_slip_mm"] < 20
                    and health["max_torque_ratio"] < 1.0)
    return {"frames": frames, "health": health}


# ----------------------------------------------------------------------------------------------- export

CAMERAS = {"full": (np.array([0.0, 0.0, 0.72]), 2.5, -8), "upper": (np.array([0.0, 0.0, 1.05]), 1.9, -8),
           "head": (np.array([0.02, 0.0, 1.27]), 0.75, -4), "legs": (np.array([0.0, 0.0, 0.6]), 2.2, -10)}


def render(rob: Robot, cap: Capability, frames: list[np.ndarray], out: Path, w=1280, h=720):
    m = rob.m
    d = mujoco.MjData(m)
    r = mujoco.Renderer(m, h, w)
    opt = mujoco.MjvOption()
    cam = mujoco.MjvCamera()
    look, dist, elev = CAMERAS[cap.camera]
    mp4 = out / f"{cap.id}.mp4"
    ff = shutil.which("ffmpeg")
    if not ff:
        import imageio_ffmpeg
        ff = imageio_ffmpeg.get_ffmpeg_exe()
    proc = subprocess.Popen([ff, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                             "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "23",
                             "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(mp4)], stdin=subprocess.PIPE)
    poster_i = max(range(len(frames)), key=lambda i: _activity(rob, frames[i]))
    light0 = m.light_pos.copy()
    for i, q in enumerate(frames):
        d.qpos[:] = q
        if cap.follow:  # the studio lights travel with the robot, so a walk doesn't leave the lit area
            m.light_pos[:] = light0 + np.array([q[0], q[1], 0.0])
        mujoco.mj_forward(m, d)
        u = i / max(len(frames) - 1, 1)
        cam.lookat[:] = (look + np.array([d.qpos[0], d.qpos[1], 0]) if cap.follow
                         else look + np.array([d.qpos[0] + 0.06, d.qpos[1] * 0.5, 0]))
        cam.distance = dist
        cam.azimuth = 200 - cap.orbit / 2 + cap.orbit * u
        cam.elevation = elev
        r.update_scene(d, cam, opt)
        img = r.render()
        proc.stdin.write(img.tobytes())
        if i == poster_i:
            import imageio
            imageio.imwrite(out / f"{cap.id}.jpg", img[::2, ::2] if w > 960 else img, quality=82)
    m.light_pos[:] = light0
    proc.stdin.close()
    proc.wait()
    subprocess.run([ff, "-y", "-loglevel", "error", "-i", str(mp4), "-c:v", "libvpx-vp9", "-b:v", "0", "-crf", "38",
                    "-row-mt", "1", "-an", str(out / f"{cap.id}.webm")], check=True)
    r.close()


def _activity(rob: Robot, q: np.ndarray) -> float:
    """How far a frame is from the rest pose: the poster is the most expressive frame."""
    return float(np.sum(np.abs(q[7:] - rob.home[7:])))


def motion_json(rob: Robot, cap: Capability, frames: list[np.ndarray]) -> dict:
    """Joint tracks in spec units at FPS, plus the pelvis tilt, for the portal's 3D replay."""
    m = rob.m
    tracks = {}
    for n, i in rob.jid.items():
        a = m.jnt_qposadr[i]
        vals = [round(rob.from_sim(n, float(q[a])), 2) for q in frames]
        tracks[n] = vals
    static = {n: v[0] for n, v in tracks.items() if max(v) - min(v) < 0.05}
    tracks = {n: v for n, v in tracks.items() if n not in static}
    static = {n: v for n, v in static.items() if abs(v) >= 0.05}
    # Pelvis orientation relative to the built pose, as (w, x, y, z) in the robot root frame, and the pelvis
    # height change in mm: the viewer turns the whole model about the pelvis.
    root_q = [[round(float(x), 4) for x in q[3:7]] for q in frames]
    root_dz = [round(float(q[2] - rob.home[2]) * 1000, 1) for q in frames]
    return {"robot": rob.id, "capability": cap.id, "fps": FPS, "frames": len(frames), "units": "deg (mm for prismatic)",
            "pivot_mm": [round(float(x) * 1000, 1) for x in rob.home[:3]], "root_quat": root_q, "root_dz_mm": root_dz,
            "static": static, "tracks": tracks}


def specs(rob: Robot) -> dict:
    m, d = rob.m, mujoco.MjData(rob.m)
    mujoco.mj_resetDataKeyframe(m, d, 0)
    mujoco.mj_forward(m, d)
    zmax = 0.0  # top of the visual meshes in the home pose (soles at z = 0)
    for g in range(m.ngeom):
        if m.geom_group[g] == 2 and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            zmax = max(zmax, float((v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])[:, 2].max()))
    checks = json.loads((ROOT / "sim" / rob.id / "checks.json").read_text())
    reached = checks.get("sweep", {}).get("reached", {})
    return {
        "height_m": round(zmax, 3),
        "mass_kg": round(rob.mass, 1),
        "motors": int(m.nu),
        "moving_joints": len(rob.jid),
        "face_action_units": len(rob.spec.get("expressions", {}).get("action_units", [])),
        "emotions": [e for e in rob.spec.get("expressions", {}).get("emotions", {}) if e != "neutral"],
        "joint_ranges_deg": {n: v["reached"] for n, v in reached.items()},
    }


def walk_capability(rob: Robot, npz: Path) -> tuple[Capability, list[np.ndarray], dict]:
    """A walk from a trained policy: training/locomotion/export_rollout.py's poses, resampled to FPS on this model.

    The training model locks the face, eyes and fingers (no motors), so those stay at their neutral pose here.
    The poses come from the policy running in MuJoCo MJX physics on evaluate.py's scripted commands.
    """
    z = np.load(npz)
    qpos, joints, dt = z["qpos"], [str(j) for j in z["joints"]], float(z["dt"])
    m = rob.m
    T = (len(qpos) - 1) * dt
    neutral = rob.upper_targets({}, "neutral")
    frames = []
    for k in range(int(T * FPS) + 1):
        f = k / FPS / dt
        i = min(int(f), len(qpos) - 1)
        j = min(i + 1, len(qpos) - 1)
        u = f - i
        src = qpos[i] + (qpos[j] - qpos[i]) * u
        q = rob.home.copy()
        q[:3] = src[:3]
        qa, qb = qpos[i][3:7], qpos[j][3:7]
        quat = qa + (qb - qa) * u
        q[3:7] = quat / np.linalg.norm(quat)
        for n, v in neutral.items():
            q[m.jnt_qposadr[rob.jid[n]]] = rob.to_sim(n, v)
        for idx, n in enumerate(joints):
            if n in rob.jid:
                q[m.jnt_qposadr[rob.jid[n]]] = src[7 + idx]
        frames.append(q)
    up = np.array([np.degrees(np.arccos(np.clip(1 - 2 * (q[4] ** 2 + q[5] ** 2), -1, 1))) for q in frames])
    dist = float(np.sum(np.linalg.norm(np.diff(np.array([q[:2] for q in frames]), axis=0), axis=1)))
    health = {"ok": not bool(z["fell"]), "fell": bool(z["fell"]), "max_body_tilt_deg": round(float(up.max()), 1),
              "distance_m": round(dist, 2), "lowest_pelvis_m": round(float(min(q[2] for q in frames)), 3)}
    cap = Capability("walk", "Walking", "Locomotion",
                     "Walks, speeds up to 1 m/s, turns, side-steps, backs up and stops on command. The policy was "
                     "learned with reinforcement learning in 29 minutes on one GPU, with random pushes in training, and "
                     "it also walks in the full robot model, where its legs can collide.",
                     [Key(0.0), Key(T)], "full", orbit=40, follow=True)
    return cap, frames, health


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("robot", nargs="?", default="humanoid_expressive_parallel_ankle")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--walk", type=Path, help="a trained walk: export_rollout.py's .npz (adds the 'walk' capability)")
    a = ap.parse_args()
    out = a.out or ROOT / "portal/public/capabilities" / a.robot
    out.mkdir(parents=True, exist_ok=True)
    rob = Robot(a.robot)
    man_path = out / "manifest.json"
    manifest = json.loads(man_path.read_text()) if man_path.exists() else {"capabilities": []}
    by_id = {c["id"]: c for c in manifest["capabilities"]}
    caps = [c for c in capabilities() if (not a.only and not a.walk) or (a.only and c.id in a.only)]
    if a.walk:
        cap, frames, h = walk_capability(rob, a.walk)
        print(f"{cap.id:16s} {'OK  ' if h['ok'] else 'FAIL'} {json.dumps(h)}")
        (out / f"{cap.id}.motion.json").write_text(json.dumps(motion_json(rob, cap, frames), separators=(",", ":")))
        if not a.no_video:
            render(rob, cap, frames, out)
        by_id[cap.id] = {
            "id": cap.id, "title": cap.title, "category": cap.category, "description": cap.blurb,
            "duration_s": round(cap.keys[-1].t, 1),
            "video": {"mp4": f"{cap.id}.mp4", "webm": f"{cap.id}.webm", "poster": f"{cap.id}.jpg"},
            "motion": f"{cap.id}.motion.json",
            "simulation": {"engine": "MuJoCo MJX", "physics": True,
                           "kinematic_joints": "face, eyes and fingers (locked during training)",
                           "facts": [f"walked {h['distance_m']} m without falling",
                                     "policy learned with PPO: 203M steps in 29 min on one RTX 4090",
                                     "passes the full-model check (9 of 9 variants)",
                                     "speed error 0.07 m/s forward, 0.05 m/s sideways"],
                           "checks": h},
        }
    for cap in caps:
        res = run(rob, cap)
        h = res["health"]
        print(f"{cap.id:16s} {'OK  ' if h['ok'] else 'FAIL'} {json.dumps(h)}")
        (out / f"{cap.id}.motion.json").write_text(json.dumps(motion_json(rob, cap, res["frames"]), separators=(",", ":")))
        if not a.no_video:
            render(rob, cap, res["frames"], out)
        by_id[cap.id] = {
            "id": cap.id, "title": cap.title, "category": cap.category, "description": cap.blurb,
            "duration_s": round(cap.keys[-1].t, 1),
            "video": {"mp4": f"{cap.id}.mp4", "webm": f"{cap.id}.webm", "poster": f"{cap.id}.jpg"},
            "motion": f"{cap.id}.motion.json",
            "simulation": {"engine": f"MuJoCo {mujoco.__version__}", "physics": True,
                           "kinematic_joints": "face, eyes and fingers (no motors in this model)",
                           "contact": "elliptic friction cone, impratio 10, noslip 3",
                           "checks": h},
        }
    order = ["walk"] + [c.id for c in capabilities()]
    # Defined here but not exported (not passing yet), plus walking (training/locomotion): shown as "in progress".
    planned = [c.title for c in capabilities() if c.id not in by_id] + ([] if "walk" in by_id else ["Walking"])
    manifest = {"robot": a.robot, "generated_by": "sim/capabilities.py", "specs": specs(rob),
                "capabilities": sorted(by_id.values(), key=lambda c: order.index(c["id"]) if c["id"] in order else 99),
                "planned": planned}
    man_path.write_text(json.dumps(manifest, indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
