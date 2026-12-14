"""Robot config, model fetch and model build, shared by every script here.

A robot is one TOML file in robots/. This module turns it into a MuJoCo model ready for
training (feet-only contacts, no visual meshes, motor actuators on every hinge, a "home"
keyframe standing on the floor) or for rendering (same physics, with meshes and a lit floor).

Third-party models (RoboParty RP1, GPL-3.0) are downloaded into third_party/, which is
git-ignored. They are only ever transformed in memory; nothing derived is written to git.
"""

from __future__ import annotations

import io
import json
import re
import tarfile
import tomllib
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent.parent
THIRD_PARTY = HERE / "third_party"


# --------------------------------------------------------------------------- config


def load_config(path: str | Path) -> dict:
    path = Path(path)
    if not path.is_absolute() and not path.exists():
        path = HERE / path
    with open(path, "rb") as f:
        cfg = tomllib.load(f)
    cfg["_path"] = str(path)
    return cfg


# --------------------------------------------------------------------------- fetch


def fetch(cfg: dict, quiet: bool = False) -> Path:
    """Return the path of the robot's MJCF, downloading it first if needed."""
    src = cfg["source"]
    kind = src["kind"]
    if kind == "local":
        p = Path(src["mjcf"])
        return p if p.is_absolute() else (REPO_ROOT / p)
    if kind == "spec":
        spec_path = REPO_ROOT / src["spec"]
        spec = json.loads(spec_path.read_text())
        mjcf = spec.get("assets", {}).get("mjcf")
        if not mjcf:
            raise SystemExit(f"{spec_path} has no assets.mjcf yet (arrives in Wave 2).")
        return REPO_ROOT / mjcf
    if kind != "github_tarball":
        raise SystemExit(f"unknown source kind {kind!r}")

    repo, commit = src["repo"], src["commit"]
    dest = THIRD_PARTY / f"{repo.split('/')[-1]}-{commit}"
    mjcf = dest / src["mjcf"]
    if mjcf.exists():
        return mjcf
    url = f"https://codeload.github.com/{repo}/tar.gz/{commit}"
    if not quiet:
        print(f"fetching {repo}@{commit[:10]} ({src.get('licence', 'licence unknown')}) -> {dest}")
    THIRD_PARTY.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=120) as r:
        data = r.read()
    with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as tar:
        tar.extractall(THIRD_PARTY, filter="data")
    (dest / "FETCHED_BY_DAEDALUS.txt").write_text(
        f"Fetched from https://github.com/{repo} at {commit}.\n"
        f"Licence: {src.get('licence', 'see upstream')}. Not part of Daedalus; never commit.\n"
    )
    if not mjcf.exists():
        raise SystemExit(f"{mjcf} not found in the downloaded tarball")
    return mjcf


# --------------------------------------------------------------------------- build


@dataclass
class Robot:
    """A compiled model plus the indices the env and tests need."""

    cfg: dict
    model: mujoco.MjModel
    joint_names: list[str]          # every actuated hinge, in actuator order
    policy_idx: np.ndarray          # indices into joint_names the policy drives
    qpos_adr: np.ndarray            # qpos address per actuated joint
    qvel_adr: np.ndarray            # qvel address per actuated joint
    kp: np.ndarray
    kd: np.ndarray
    effort: np.ndarray              # torque limit per actuator
    default_q: np.ndarray           # default joint angle per actuated joint
    home_qpos: np.ndarray           # full qpos standing on the floor
    root_body: int
    foot_bodies: np.ndarray
    foot_geoms: np.ndarray
    floor_geom: int
    n_substeps: int
    meta: dict = field(default_factory=dict)

    @property
    def policy_joint_names(self) -> list[str]:
        return [self.joint_names[i] for i in self.policy_idx]


def _pd_for(name: str, cfg: dict) -> dict:
    for rule in cfg.get("pd", []):
        if re.search(rule["match"], name):
            return rule
    raise SystemExit(f"no [[pd]] rule matches joint {name!r}")


def _lowest_point(m: mujoco.MjModel, d: mujoco.MjData, g: int) -> float:
    z, R, s = d.geom_xpos[g][2], d.geom_xmat[g].reshape(3, 3), m.geom_size[g]
    t = m.geom_type[g]
    if t == mujoco.mjtGeom.mjGEOM_SPHERE:
        return z - s[0]
    if t == mujoco.mjtGeom.mjGEOM_CAPSULE:
        return z - abs(R[2, 2]) * s[1] - s[0]
    if t == mujoco.mjtGeom.mjGEOM_BOX:
        return z - np.abs(R[2]) @ s
    return z - m.geom_rbound[g]


def build(cfg: dict, for_training: bool = True) -> Robot:
    """Compile the robot. for_training strips meshes and keeps only foot-floor contacts."""
    mjcf = fetch(cfg, quiet=True)
    spec = mujoco.MjSpec.from_file(str(mjcf))
    mc = cfg["model"]
    foot_re = re.compile(mc["foot_geoms"])

    # Actuator torque limits from the MJCF, before we replace the actuators.
    mjcf_effort = {}
    for a in spec.actuators:
        if a.ctrlrange[1] > a.ctrlrange[0]:
            mjcf_effort[a.target] = float(max(abs(a.ctrlrange[0]), abs(a.ctrlrange[1])))
    for a in list(spec.actuators):
        spec.delete(a)
    for s in list(spec.sensors):  # we read state directly; sensor noise is ours
        spec.delete(s)

    # Contacts: only feet touch the floor. Everything else is contact-free (fast in MJX;
    # falls are detected from root height and tilt instead).
    for g in list(spec.geoms):
        is_visual_mesh = g.type == mujoco.mjtGeom.mjGEOM_MESH and g.contype == 0 and g.conaffinity == 0
        if is_visual_mesh:
            if for_training:
                spec.delete(g)
            continue
        if foot_re.search(g.name or ""):
            g.contype, g.conaffinity, g.condim = 1, 0, 3
        else:
            g.contype, g.conaffinity = 0, 0
    if for_training:
        for mesh in list(spec.meshes):
            spec.delete(mesh)

    # Floor.
    floor = spec.worldbody.add_geom()
    floor.name = "floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [0, 0, 0.05]
    floor.contype, floor.conaffinity, floor.condim = 0, 1, 3
    floor.friction = [1.0, 0.005, 0.0001]
    if not for_training:
        tex = spec.add_texture(name="grid", type=mujoco.mjtTexture.mjTEXTURE_2D,
                               builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                               rgb1=[0.16, 0.24, 0.26], rgb2=[0.10, 0.16, 0.18],
                               width=300, height=300, mark=mujoco.mjtMark.mjMARK_EDGE,
                               markrgb=[0.5, 0.7, 0.7])
        mat = spec.add_material(name="grid")
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "grid"
        mat.texrepeat = [1, 1]
        mat.texuniform = True
        floor.material = "grid"
        light = spec.worldbody.add_light()
        light.pos, light.dir = [0, 0, 4], [0, 0, -1]
        light.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
        spec.visual.global_.offwidth, spec.visual.global_.offheight = 1280, 720

    # Motor actuators on every hinge joint (PD is computed by us, at the physics rate).
    hinges = [j for j in spec.joints if j.type == mujoco.mjtJoint.mjJNT_HINGE]
    for j in hinges:
        rule = _pd_for(j.name, cfg)
        eff = rule.get("effort", mjcf_effort.get(j.name))
        if eff is None:
            raise SystemExit(f"no torque limit for {j.name}: add effort to its [[pd]] rule")
        a = spec.add_actuator(name=j.name, target=j.name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.ctrlrange = [-eff, eff]
        a.ctrllimited = mujoco.mjtLimited.mjLIMITED_TRUE

    spec.option.timestep = mc["timestep"]
    if for_training:
        # MJX-friendly solver settings (as in MuJoCo Playground's locomotion envs).
        spec.option.iterations = 5
        spec.option.ls_iterations = 8
        spec.option.disableflags |= mujoco.mjtDisableBit.mjDSBL_EULERDAMP

    m = spec.compile()

    names = [m.actuator(i).name for i in range(m.nu)]
    jids = [m.joint(n).id for n in names]
    qpos_adr = np.array([m.jnt_qposadr[j] for j in jids])
    qvel_adr = np.array([m.jnt_dofadr[j] for j in jids])
    rules = [_pd_for(n, cfg) for n in names]
    pol_re = re.compile(mc["policy_joints"])
    policy_idx = np.array([i for i, n in enumerate(names) if pol_re.search(n)])
    if len(policy_idx) == 0:
        raise SystemExit("policy_joints matches no joint")
    default_q = np.array([cfg.get("default_pose", {}).get(n, 0.0) for n in names])
    unknown = set(cfg.get("default_pose", {})) - set(names)
    if unknown:
        raise SystemExit(f"default_pose names unknown joints: {sorted(unknown)}")

    # Home pose: default angles, root placed so the lowest foot point sits on the floor.
    root = m.body(mc["root_body"]).id
    if m.body_jntnum[root] != 1 or m.jnt_type[m.body_jntadr[root]] != mujoco.mjtJoint.mjJNT_FREE:
        raise SystemExit(f"root body {mc['root_body']} must carry the free joint")
    d = mujoco.MjData(m)
    qpos = m.qpos0.copy()
    qpos[0:3], qpos[3:7] = [0, 0, 0], [1, 0, 0, 0]
    qpos[qpos_adr] = default_q
    d.qpos[:] = qpos
    mujoco.mj_kinematics(m, d)
    foot_geoms = np.array([g for g in range(m.ngeom) if foot_re.search(m.geom(g).name or "")])
    if len(foot_geoms) == 0:
        raise SystemExit("foot_geoms matches no geom")
    lowest = min(_lowest_point(m, d, g) for g in foot_geoms)
    qpos[2] = -lowest + 0.001
    home = qpos

    return Robot(
        cfg=cfg, model=m, joint_names=names, policy_idx=policy_idx,
        qpos_adr=qpos_adr, qvel_adr=qvel_adr,
        kp=np.array([r["kp"] for r in rules], dtype=float),
        kd=np.array([r["kd"] for r in rules], dtype=float),
        effort=np.array([m.actuator_ctrlrange[i, 1] for i in range(m.nu)]),
        default_q=default_q, home_qpos=home, root_body=root,
        foot_bodies=np.array([m.body(b).id for b in mc["foot_bodies"]]),
        foot_geoms=foot_geoms, floor_geom=m.geom("floor").id,
        n_substeps=int(round(mc["ctrl_dt"] / mc["timestep"])),
        meta={"mjcf": str(mjcf), "mass": float(m.body_subtreemass[root])},
    )


def pd_torque(robot: Robot, q_target: np.ndarray, d: mujoco.MjData) -> np.ndarray:
    q = d.qpos[robot.qpos_adr]
    qd = d.qvel[robot.qvel_adr]
    return np.clip(robot.kp * (q_target - q) - robot.kd * qd, -robot.effort, robot.effort)
