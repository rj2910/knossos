# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = [
#   "mujoco==4.1.0", "mujoco-mjx==4.1.0", "brax @ git+https://github.com/google/brax@e92ec419b7c03679733dd6d4f0a62ce9caa41125",
#   "jax==0.12.1", "numpy",
# ]
# ///
"""Sim-to-sim check: run a trained walking policy in plain MuJoCo (CPU) on models other than the training one.

    uv run sim2sim.py <run folder> --robot robots/<name>.toml [--png-dir out/]

The policy is trained in MJX on a simplified model (feet-only contacts, box soles, frozen face and hands). Here
the same observations, actions and PD law (env.py) drive:
  training   the training model itself, stepped on CPU: should match the MJX evaluation (sanity check)
  full       the robot's full MJCF scene (sim/<id>/scene.xml): every collision hull, self-collisions, mesh feet,
             the face/eye/finger joints present (held at their neutral pose), the scene's contact settings
  full-*     the full model with one thing changed: default soft contacts, weaker motors, less friction,
             a sideways shove, a 20 ms action delay
on evaluate.py's scripted 21 s command sequence. A variant passes if the robot does not fall; tracking errors,
distance, peak torque and new self-contacts are reported. Writes <run>/sim2sim.json.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import jax
import mujoco
import numpy as np

from evaluate import SCRIPT, network_factory
from robot import REPO_ROOT, build, load_config, scale_to_mass


def load_policy(run: Path, obs_size: dict, act_size: int):
    from brax.io import model as brax_model
    from brax.training.acme import running_statistics
    from brax.training.agents.ppo import networks as ppo_networks

    meta = json.loads((run / "run.json").read_text())
    normalize = running_statistics.normalize if meta["ppo"].get("normalize_observations", True) else (lambda x, y: x)
    nets = network_factory(meta["ppo"])(obs_size, act_size, preprocess_observations_fn=normalize)
    params = brax_model.load_params(str(run / "policy_latest.params"))
    return jax.jit(ppo_networks.make_inference_fn(nets)(params, deterministic=True)), meta


def full_model(robot, cfg: dict, timestep: float, default_contacts: bool, friction: float | None,
               self_collision: bool = True, feet_only: bool = False):
    """The full scene with motor actuators on the training robot's joints (the PD law is applied here).

    Diagnostics: self_collision=False keeps every robot-floor contact but no robot-robot ones; feet_only=True
    lets only the feet (their real mesh hulls) touch the floor, as in training but with mesh feet.
    """
    rid = cfg["name"]
    spec = mujoco.MjSpec.from_file(str(REPO_ROOT / "sim" / rid / "scene.xml"))
    if not self_collision or feet_only:
        feet = set(cfg["model"]["foot_bodies"])
        for g in spec.geoms:
            if g.name == "floor":
                g.contype, g.conaffinity = 0, 1
            elif g.contype or g.conaffinity:
                touches = not feet_only or (g.parent.name in feet)
                g.contype, g.conaffinity = (1 if touches else 0), 0
    for a in list(spec.actuators):
        spec.delete(a)
    for name in robot.joint_names:
        a = spec.add_actuator(name=name, target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.ctrlrange = [-1e6, 1e6]  # torques are clipped to the effort by the PD law, as in training
    spec.option.timestep = timestep
    if default_contacts:
        spec.option.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
        spec.option.impratio = 1
        spec.option.noslip_iterations = 0
    if friction is not None:
        for g in spec.geoms:
            if g.name == "floor":
                g.friction = [friction, 0.005, 0.0001]
    return scale_to_mass(spec.compile(), cfg["model"].get("total_mass_kg"))  # same total as training


class Runner:
    def __init__(self, robot, task: dict, policy, m: mujoco.MjModel, n_sub: int, strength=1.0, delay=0,
                 push=None, hold_others=True):
        self.r, self.m, self.policy, self.n_sub = robot, m, policy, n_sub
        self.d = mujoco.MjData(m)
        self.task = task
        self.names = robot.joint_names
        self.qadr = np.array([m.jnt_qposadr[m.joint(n).id] for n in self.names])
        self.vadr = np.array([m.jnt_dofadr[m.joint(n).id] for n in self.names])
        self.act = np.array([m.actuator(n).id for n in self.names])
        self.pol = robot.policy_idx
        self.kp, self.kd, self.eff = robot.kp * strength, robot.kd * strength, robot.effort * strength
        self.q0 = robot.default_q
        self.root = m.body(robot.cfg["model"]["root_body"]).id
        self.feet = np.array([m.body(b).id for b in robot.cfg["model"]["foot_bodies"]])
        self.delay, self.push = delay, push
        # Joints the policy model doesn't have (face, eyes, fingers in the full model): held where they start.
        known = set(self.names)
        self.others = [(m.jnt_qposadr[j], m.jnt_dofadr[j]) for j in range(m.njnt)
                       if m.jnt_type[j] in (2, 3) and m.joint(j).name not in known] if hold_others else []

    def reset(self):
        m, d, r = self.m, self.d, self.r
        mujoco.mj_resetData(m, d)
        if m.nkey:
            mujoco.mj_resetDataKeyframe(m, d, 0)
        d.qpos[3:7] = [1, 0, 0, 0]
        d.qpos[self.qadr] = self.q0
        d.qpos[:3] = [0, 0, 2.0]
        mujoco.mj_kinematics(m, d)
        low = min(self._lowest(g) for g in range(m.ngeom)
                  if m.geom_bodyid[g] in self.feet and m.geom_contype[g] | m.geom_conaffinity[g])
        d.qpos[2] -= low - 0.001
        mujoco.mj_forward(m, d)
        self.others_q = [d.qpos[a] for a, _ in self.others]
        self.foot_z0 = d.xpos[self.feet, 2].copy()
        self.h0 = d.qpos[2]
        self.phase = np.array([0.0, 0.5])
        self.last_act = np.zeros(len(self.pol))
        self.buf = [np.zeros(len(self.pol))] * (self.delay + 1)
        self.hist = None  # the actor's last obs_history frames, oldest first (env.py); filled by the first obs()
        home_pairs = self._pairs()
        self.home_pairs = home_pairs

    def _lowest(self, g):
        m, d = self.m, self.d
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid]: m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            return float((v @ d.geom_xmat[g].reshape(3, 3).T)[:, 2].min() + d.geom_xpos[g][2])
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
            return float(d.geom_xpos[g][2] - np.abs(d.geom_xmat[g].reshape(3, 3)[2]) @ m.geom_size[g])
        return float(d.geom_xpos[g][2] - m.geom_rbound[g])

    def _pairs(self):
        m, d = self.m, self.d
        out = set()
        for c in d.contact[: d.ncon]:
            b1, b2 = m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]
            if b1 and b2:  # robot part against robot part (the floor is world body 0)
                out.add(tuple(sorted((m.body(b1).name, m.body(b2).name))))
        return out

    def _rot(self):
        """Root orientation from qpos, as env.py does. d.xmat is from the last kinematics pass, made at the start of
        mj_step, so after a step it lags qpos by one physics step (training reads qpos)."""
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, self.d.qpos[3:7])
        return R.reshape(3, 3)

    def obs(self, cmd):
        d = self.d
        R = self._rot()
        q = d.qpos[self.qadr] - self.q0
        qd = d.qvel[self.vadr]
        gyro = d.qvel[3:6]
        grav = R.T @ np.array([0.0, 0.0, -1.0])
        clock = np.array([math.sin(2 * math.pi * self.phase[0]), math.cos(2 * math.pi * self.phase[0])])
        actor = np.concatenate([gyro * 0.25, grav, cmd, q[self.pol], (qd * 0.05)[self.pol], self.last_act, clock])
        foot_z = d.xpos[self.feet, 2] - self.foot_z0
        strength = np.ones(len(self.names))
        critic = np.concatenate([gyro * 0.25, grav, cmd, q[self.pol], (qd * 0.05)[self.pol],
                                 self.last_act, clock, R.T @ d.qvel[0:3], [d.qpos[2] - self.h0],
                                 (foot_z < 0.015).astype(np.float32), foot_z, strength])
        actor = actor.astype(np.float32)
        h = int(self.task.get("obs_history", 1))
        if h > 1:  # as env.py: every slot holds the first frame, then each step drops the oldest
            self.hist = np.tile(actor, h) if self.hist is None else np.concatenate([self.hist[len(actor):], actor])
            actor = self.hist
        return {"state": actor, "privileged_state": critic.astype(np.float32)}

    def run(self, dt: float, gait_hz: float, scale: float, fall_h: float, tilt_cos: float, seed=0):
        m, d = self.m, self.d
        self.reset()
        rng = jax.random.PRNGKey(seed)
        log = {"cmd": [], "v": [], "w": [], "xy": [], "tau_ratio": 0.0, "new_pairs": set()}
        t = 0.0
        for dur, vx, vy, wz in SCRIPT:
            cmd = np.array([vx, vy, wz], dtype=np.float32)
            for _ in range(int(round(dur / dt))):
                rng, k = jax.random.split(rng)
                o = self.obs(cmd)
                a, _ = self.policy(o, k)
                a = np.clip(np.asarray(a), -1.0, 1.0)
                self.buf = [a] + self.buf[:-1]
                applied = self.buf[self.delay]
                q_tgt = self.q0.copy()
                q_tgt[self.pol] += scale * applied
                if self.push and abs(t - self.push[0]) < 1e-9:
                    d.qvel[1] += self.push[1]
                for _ in range(self.n_sub):
                    q, qd = d.qpos[self.qadr], d.qvel[self.vadr]
                    tau = np.clip(self.kp * (q_tgt - q) - self.kd * qd, -self.eff, self.eff)
                    log["tau_ratio"] = max(log["tau_ratio"], float(np.max(np.abs(tau) / self.eff)))
                    d.ctrl[self.act] = tau
                    for (qa, va), v in zip(self.others, self.others_q):
                        d.qpos[qa], d.qvel[va] = v, 0.0
                    mujoco.mj_step(m, d)
                self.phase = np.mod(self.phase + dt * gait_hz, 1.0)
                self.last_act = a
                t += dt
                R = self._rot()
                log["cmd"].append(cmd)
                log["v"].append(R.T @ d.qvel[0:3])
                log["w"].append(d.qvel[3:6].copy())
                log["xy"].append(d.qpos[:2].copy())
                log["new_pairs"] |= self._pairs() - self.home_pairs
                up = R.T @ np.array([0, 0, -1.0])
                if d.qpos[2] < fall_h or up[2] > -tilt_cos or not np.all(np.isfinite(d.qpos)):
                    return self._summary(log, fell=True, t=t)
        return self._summary(log, fell=False, t=t)

    def _summary(self, log, fell, t):
        cmd, v, w = np.array(log["cmd"]), np.array(log["v"]), np.array(log["w"])
        xy = np.array(log["xy"])
        moving = np.linalg.norm(cmd, axis=1) > 0
        return {
            "fell": fell, "seconds": round(t, 2),
            "err_vx": round(float(np.mean(np.abs(v[:, 0] - cmd[:, 0]))), 3),
            "err_vy": round(float(np.mean(np.abs(v[:, 1] - cmd[:, 1]))), 3),
            "err_wz": round(float(np.mean(np.abs(w[:, 2] - cmd[:, 2]))), 3),
            "speed_moving": round(float(np.mean(np.linalg.norm(v[moving, :2], axis=1))), 3) if moving.any() else 0.0,
            "distance_m": round(float(np.sum(np.linalg.norm(np.diff(xy, axis=0), axis=1))), 2),
            "peak_torque_of_limit": round(log["tau_ratio"], 2),
            "new_self_contacts": sorted(f"{a} / {b}" for a, b in log["new_pairs"]),
        }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--robot", required=True)
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    cfg = load_config(a.robot)
    robot = build(cfg, for_training=True)
    meta = json.loads((a.run / "run.json").read_text())
    task = meta["task"]
    obs_size = {"state": ((len(robot.policy_idx) * 3 + 11) * int(task.get("obs_history", 1)),), "privileged_state": (len(robot.policy_idx) * 3 + 11 + 3 + 1 + 2 + 2 + len(robot.joint_names),)}
    policy, _ = load_policy(a.run, obs_size, len(robot.policy_idx))
    dt = cfg["model"]["ctrl_dt"]
    args = dict(dt=dt, gait_hz=task["gait_hz"], scale=task["action_scale"], fall_h=cfg["model"]["fall_height"],
                tilt_cos=task["max_tilt_cos"])
    full_ts = 0.002
    variants = {
        "training": lambda: Runner(robot, task, policy, robot.model, robot.n_substeps),
        "full": lambda: Runner(robot, task, policy, full_model(robot, cfg, full_ts, False, None), int(round(dt / full_ts))),
        "full-default-contacts": lambda: Runner(robot, task, policy, full_model(robot, cfg, full_ts, True, None), int(round(dt / full_ts))),
        "full-weak-motors-85pct": lambda: Runner(robot, task, policy, full_model(robot, cfg, full_ts, False, None), int(round(dt / full_ts)), strength=0.85),
        "full-low-friction-0.5": lambda: Runner(robot, task, policy, full_model(robot, cfg, full_ts, False, 0.5), int(round(dt / full_ts))),
        "full-shove-0.5mps-at-8s": lambda: Runner(robot, task, policy, full_model(robot, cfg, full_ts, False, None), int(round(dt / full_ts)), push=(8.0, 0.5)),
        "full-no-self-collision": lambda: Runner(robot, task, policy, full_model(robot, cfg, full_ts, False, None, self_collision=False), int(round(dt / full_ts))),
        "full-feet-only-contacts": lambda: Runner(robot, task, policy, full_model(robot, cfg, full_ts, False, None, feet_only=True), int(round(dt / full_ts))),
        "full-delay-20ms": lambda: Runner(robot, task, policy, full_model(robot, cfg, full_ts, False, None), int(round(dt / full_ts)), delay=1),
    }
    results = {}
    for name, make in variants.items():
        if a.only and name not in a.only:
            continue
        res = make().run(**args)
        results[name] = res
        print(f"{name:26s} {'FELL' if res['fell'] else 'ok  '} {json.dumps({k: v for k, v in res.items() if k != 'new_self_contacts'})}")
        if res["new_self_contacts"]:
            print(f"{'':26s} new self-contacts: {', '.join(res['new_self_contacts'][:6])}{' ...' if len(res['new_self_contacts']) > 6 else ''}")
    (a.run / "sim2sim.json").write_text(json.dumps(results, indent=2))
    print(f"wrote {a.run / 'sim2sim.json'}")


if __name__ == "__main__":
    main()
