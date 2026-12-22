"""Velocity-tracking ("joystick") walking task for a biped, on MuJoCo MJX, as a Brax env.

The policy gets a command (forward speed vx, sideways speed vy, turn rate wz) and outputs
joint-angle offsets from the default pose for the legs; a PD law turns those into torques at
the physics rate. Nothing here is robot-specific: everything comes from robot.Robot, so a
different biped is a different robots/*.toml.

Domain randomisation (all on by default, ranges in TaskConfig):
  friction        floor friction coefficient                      (per env, model field)
  mass            every link mass scaled, plus extra payload on the root (per env, model)
  motor strength  per-joint scale on kp, kd and torque limit       (per env, sampled at reset)
  pushes          random root velocity kicks every few seconds     (during the episode)
  latency         actions applied 0..max_delay policy steps late   (per env, sampled at reset)
plus joint friction/armature scaling and observation noise.
"""

from __future__ import annotations

import copy
import dataclasses
import re
from dataclasses import dataclass, field

import jax
import jax.numpy as jp
import numpy as np
from brax.envs.base import Env, State
from mujoco import mjx

from motors import MotorLimits, limited_torque
from robot import Robot, limit_torque


@dataclass
class RewardScales:
    tracking_lin_vel: float = 1.5
    tracking_ang_vel: float = 0.8
    lin_vel_z: float = -2.0
    ang_vel_xy: float = -0.05
    orientation: float = -5.0
    base_height: float = -10.0
    torques: float = -2.0e-6     # run 1 used -2e-5: it dominated the penalties
    action_rate: float = -0.01
    dof_pos_limits: float = -1.0
    pose: float = -0.5            # keeps the joints matched by pose_joints near default
    feet_slip: float = -0.25
    feet_air_time: float = 2.0
    gait_phase: float = 1.0       # foot contacts follow a periodic left/right clock
    feet_clearance: float = -20.0  # swing foot near the target height
    termination: float = -200.0
    alive: float = 1.5           # run 1 used 0.25: staying up earned too little
    feet_distance: float = 0.0    # penalty (m) when the feet come closer sideways than feet_min_spacing; off by default
    energy: float = 0.0           # mechanical power, sum |torque x speed| (W); off by default


@dataclass
class TaskConfig:
    episode_length: int = 1000
    action_scale: float = 0.25
    # Commands: uniform in these ranges, resampled every resample_s; a fraction is "stand still".
    vx: tuple = (-0.5, 1.0)
    vy: tuple = (-0.4, 0.4)
    wz: tuple = (-1.0, 1.0)
    resample_s: float = 5.0
    stand_prob: float = 0.1
    tracking_sigma: float = 0.25
    gait_hz: float = 1.5
    swing_height: float = 0.08
    air_time_target: float = 0.3
    pose_joints: str = "hip_(roll|yaw)|ankle_roll"
    max_tilt_cos: float = 0.5     # terminate if gravity_z in body frame is above -this
    feet_min_spacing: float = 0.16  # m, sideways distance between the feet in the root frame (feet_distance reward)
    stance_frac: float = 0.5      # share of the gait cycle each foot is on the floor (< 0.5: a run, with flight)
    # Actor observation history (K1 lesson 1): the last obs_history frames, oldest first; at reset every slot holds
    # the first frame. 1 (the default) is exactly the single-frame observation of earlier runs. The critic sees one frame.
    obs_history: int = 1
    # Motor limits: multiply each joint's torque limit and its `velocity` ([[pd]] key; joints without one have no
    # speed limit). Above 1 relaxes them, to find out what a skill needs (demand capture).
    effort_scale: float = 1.0
    velocity_scale: float = 1.0
    motor_limits: bool = False    # legs: the real motors' torque-speed lines, ankles at their crank motors (motors.py)
    bus_voltage: float = 48.0     # with motor_limits: motor speeds scale with it (a 12S pack near empty, under load: 40)
    torque_margin: float = 0.0    # with motor_limits: 0.15 keeps 15 % in hand
    ankle_crank_cap_nm: float = 0.0  # with motor_limits: each ankle crank motor capped at this torque, N.m (0: none; 52.5: push-off cap)
    # Domain randomisation.
    randomize: bool = True
    friction: tuple = (0.4, 1.25)
    mass_scale: tuple = (0.9, 1.1)
    payload_kg: tuple = (-1.0, 3.0)
    joint_friction_scale: tuple = (0.5, 2.0)
    armature_scale: tuple = (1.0, 1.05)
    # Opt-in: the joints matched by this regex get an armature drawn per env from armature_range (kg m², absolute,
    # one draw shared by all matched joints: they use the same motor, whose inertia is the unknown), in place of the
    # model's value x armature_scale. Empty: off. For a motor whose published inertia is in doubt (K1 follow-ups:
    # humanoid_dynamic's X12-320, 0.07-0.52).
    armature_joints: str = ""
    armature_range: tuple = (0.0, 0.0)
    motor_strength: tuple = (0.85, 1.15)
    max_delay_steps: int = 1      # 0..1 policy steps of action latency (0-20 ms at 50 Hz)
    push_interval_s: tuple = (5.0, 10.0)
    push_vel: float = 0.6         # m/s, max root velocity kick
    obs_noise: float = 1.0        # multiplies the per-term noise below
    # Shaped per-step reward is clipped at 0 (legged_gym's only_positive_rewards); the
    # termination penalty is added after the clip, so falling is always worse than standing.
    only_positive_rewards: bool = True
    # Curriculum: for this many policy steps per env (train.py sets it from a global step
    # count), no pushes and gentle commands.
    curriculum_steps_per_env: int = 0
    easy_vx: tuple = (0.0, 0.5)
    easy_vy: tuple = (-0.2, 0.2)
    easy_wz: tuple = (-0.5, 0.5)
    rewards: RewardScales = field(default_factory=RewardScales)
    rewards_cls = RewardScales    # not a field: the class from_dict builds

    @classmethod
    def from_dict(cls, d: dict | None) -> "TaskConfig":
        d = dict(d or {})
        rewards = cls.rewards_cls(**d.pop("rewards", {}))
        out = cls(**{k: tuple(v) if isinstance(v, list) else v for k, v in d.items()})
        out.rewards = rewards
        return out


def _quat_to_mat(q):
    w, x, y, z = q
    return jp.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


class Joystick(Env):
    def __init__(self, robot: Robot, task: TaskConfig | None = None, impl: str = "jax"):
        self.robot = robot
        self.task = task or TaskConfig()
        self.impl = impl
        m = robot.model
        if self.task.effort_scale != 1.0:  # the model's own control limits must not clip the relaxed torque
            m = copy.copy(m)
            m.actuator_ctrlrange[:] *= self.task.effort_scale
        self._motors = MotorLimits(robot, self.task.bus_voltage, self.task.torque_margin, self.task.ankle_crank_cap_nm) if self.task.motor_limits else None
        if self._motors is not None:  # motors.py limits the legs, not the model's control ranges
            m = copy.copy(m)
            m.actuator_ctrlrange[self._motors.legs] = [-1e4, 1e4]
        self.sys = mjx.put_model(m, impl=impl)
        self._dt = robot.cfg["model"]["ctrl_dt"]
        self._n_sub = robot.n_substeps
        self._h = float(m.opt.timestep)
        self._qadr = jp.array(robot.qpos_adr)
        self._vadr = jp.array(robot.qvel_adr)
        self._pol = jp.array(robot.policy_idx)
        self._kp, self._kd = jp.array(robot.kp), jp.array(robot.kd)
        self._eff = jp.array(robot.effort * self.task.effort_scale)
        self._vmax = jp.array(robot.velocity * self.task.velocity_scale) if np.isfinite(robot.velocity).any() else None
        self._q0 = jp.array(robot.default_q)
        self._home = jp.array(robot.home_qpos)
        self._root = robot.root_body
        self._feet = jp.array(robot.foot_bodies)
        self._floor = robot.floor_geom
        self._na = len(robot.policy_idx)
        jids = [m.joint(n).id for n in robot.joint_names]
        rng = m.jnt_range[jids]
        mid, half = rng.mean(1), (rng[:, 1] - rng[:, 0]) / 2
        self._soft_lo = jp.array(mid - 0.9 * half)
        self._soft_hi = jp.array(mid + 0.9 * half)
        arm_re = re.compile(self.task.armature_joints) if self.task.armature_joints else None
        self._arm_dofs = np.array([robot.qvel_adr[i] for i, n in enumerate(robot.joint_names)
                                   if arm_re is not None and arm_re.search(n)], dtype=int)
        if arm_re is not None and not len(self._arm_dofs):
            raise ValueError(f"armature_joints {self.task.armature_joints!r} matches no joint")
        if arm_re is not None and not 0.0 < self.task.armature_range[0] <= self.task.armature_range[1]:
            raise ValueError(f"armature_range {self.task.armature_range} must be 0 < low <= high")
        pose_re = re.compile(self.task.pose_joints)
        self._pose_w = jp.array([1.0 if pose_re.search(n) else 0.0 for n in robot.joint_names])
        self._h0 = float(robot.home_qpos[2])
        # Foot heights at home, for contact detection that works on any collision backend.
        import mujoco
        d = mujoco.MjData(m)
        d.qpos[:] = robot.home_qpos
        mujoco.mj_kinematics(m, d)
        self._foot_z0 = jp.array(d.xpos[robot.foot_bodies, 2])
        self._resample_steps = int(round(self.task.resample_s / self._dt))

    # ------------------------------------------------------------------ brax API

    @property
    def observation_size(self):
        n = self._na
        actor = 3 + 3 + 3 + 3 * n + 2
        critic = actor + 3 + 1 + 2 + 2 + len(self.robot.joint_names)
        return {"state": (actor * self.task.obs_history,), "privileged_state": (critic,)}

    @property
    def action_size(self) -> int:
        return self._na

    @property
    def backend(self) -> str:
        return "mjx"

    unclipped = ("termination",)  # rewards that only_positive_rewards doesn't cut off at zero

    def reset(self, rng: jax.Array) -> State:
        t = self.task
        rng, k1, k2, k3, k4, k5, k6, k7 = jax.random.split(rng, 8)
        qpos = self._home
        yaw = jax.random.uniform(k1, (), minval=-jp.pi, maxval=jp.pi)
        qpos = qpos.at[3:7].set(jp.array([jp.cos(yaw / 2), 0, 0, jp.sin(yaw / 2)]))
        dq = jax.random.uniform(k2, (len(self.robot.joint_names),), minval=-0.05, maxval=0.05)
        qpos = qpos.at[self._qadr].add(dq)
        qvel = jp.zeros(self.sys.nv).at[0:6].set(jax.random.uniform(k3, (6,), minval=-0.1, maxval=0.1))
        qpos = self._place(qpos, jax.random.fold_in(k1, 1))
        data = mjx.make_data(self.sys)
        data = data.replace(qpos=qpos, qvel=qvel)
        data = mjx.forward(self.sys, data)

        rand = t.randomize
        strength = jax.random.uniform(k4, (len(self.robot.joint_names),), minval=t.motor_strength[0],
                                      maxval=t.motor_strength[1]) if rand else jp.ones(len(self.robot.joint_names))
        delay = jax.random.randint(k5, (), 0, t.max_delay_steps + 1) if rand else jp.array(0)
        info = {
            "rng": rng,
            "step": jp.array(0),
            "command": self._sample_command(k6, jp.array(True)),
            "last_act": jp.zeros(self._na),
            "act_buf": jp.zeros((t.max_delay_steps + 1, self._na)),
            "delay": delay,
            "strength": strength,
            "next_push": self._next_push(k7, jp.array(0)),
            "air_time": jp.zeros(2),
            "last_contact": jp.ones(2, dtype=bool),
            "feet_xy": data.xpos[self._feet, :2],
            "phase": jp.array([0.0, 0.5]),
            "tau": jp.zeros(len(self.robot.joint_names)),
            "power": jp.array(0.0),          # mean over the last policy step, W
            "com_z": jp.full(2, data.subtree_com[self._root, 2]),  # at the last two physics steps
            "grf": jp.array(0.0),            # largest ground force in the last policy step, body weights
            "com_acc": jp.zeros(self._n_sub),  # vertical, at the physics steps of the last policy step
            "grf_mean": jp.array(0.0),       # largest ground force averaged over ctrl_dt, body weights
            "total_steps": jp.array(0),  # never reset; drives the curriculum
        }
        info["command"] = self._command_now(data, info["command"])
        metrics = {f"reward/{k}": jp.array(0.0) for k in dataclasses.asdict(t.rewards)}
        metrics.update({"vel_err": jp.array(0.0), "yaw_err": jp.array(0.0), "cmd_speed": jp.array(0.0),
                        "curriculum": jp.array(0.0)})
        obs = self._obs(data, info, jax.random.PRNGKey(0), noise=False)
        if self.task.obs_history > 1:
            obs = dict(obs, state=jp.tile(obs["state"], self.task.obs_history))
        return State(data, obs, jp.array(0.0), jp.array(0.0), metrics, info)

    def step(self, state: State, action: jax.Array) -> State:
        t = self.task
        info = dict(state.info)
        rng, k_cmd, k_push, k_pushv, k_obs, k_fresh = jax.random.split(info["rng"], 6)
        action = jp.clip(action, -1.0, 1.0)
        easy = info["total_steps"] < t.curriculum_steps_per_env

        # Brax's AutoResetWrapper restores only pipeline_state and obs after a fall; it zeroes
        # info["steps"] (from EpisodeWrapper). So on the first step of an episode, reset the
        # per-episode parts of info here (run 1 carried them over from the fallen episode).
        if "steps" in info:
            info = self._maybe_reset_info(info, info["steps"] == 0, state.pipeline_state, k_fresh, easy)

        # Latency: apply the action from `delay` policy steps ago.
        buf = jp.roll(info["act_buf"], 1, axis=0).at[0].set(action)
        applied = buf[info["delay"]]
        q_tgt = self._q0.at[self._pol].add(t.action_scale * applied)

        # Push: kick the root's horizontal velocity at random intervals.
        data = state.pipeline_state
        do_push = (info["step"] == info["next_push"]) & t.randomize & ~easy
        ang = jax.random.uniform(k_push, (), minval=-jp.pi, maxval=jp.pi)
        mag = jax.random.uniform(k_pushv, (), minval=0.0, maxval=t.push_vel)
        kick = jp.array([jp.cos(ang), jp.sin(ang)]) * mag * do_push
        data = data.replace(qvel=data.qvel.at[0:2].add(kick))
        info["next_push"] = jp.where(do_push, self._next_push(k_push, info["step"]), info["next_push"])

        kp, kd, eff = self._kp * info["strength"], self._kd * info["strength"], self._eff * info["strength"]

        def substep(d, _):
            q, qd = d.qpos[self._qadr], d.qvel[self._vadr]
            if self._motors is not None:
                tau = limited_torque(kp * (q_tgt - q) - kd * qd, q, qd, eff, self._vmax, self._motors, info["strength"], jp)
                d = mjx.step(self.sys, d.replace(ctrl=tau))
                return d, (tau, jp.sum(jp.abs(tau * qd)), d.subtree_com[self._root, 2])
            tau = jp.clip(kp * (q_tgt - q) - kd * qd, -eff, eff)
            if self._vmax is not None:
                tau = limit_torque(tau, qd, eff, self._vmax, jp)
            d = mjx.step(self.sys, d.replace(ctrl=tau))
            return d, (tau, jp.sum(jp.abs(tau * qd)), d.subtree_com[self._root, 2])

        data, (taus, powers, com_z) = jax.lax.scan(substep, data, None, length=self._n_sub)
        info["tau"] = taus[-1]
        info["power"] = jp.mean(powers)
        z = jp.concatenate([info["com_z"], com_z])  # ground force from the centre of mass's vertical acceleration
        acc = (z[2:] - 2 * z[1:-1] + z[:-2]) / self._h ** 2
        info["grf"] = jp.max(acc) / 9.81 + 1.0
        c = jp.cumsum(jp.concatenate([jp.zeros(1), info["com_acc"], acc]))  # every policy-step-long window that ends now
        info["grf_mean"] = jp.max(c[self._n_sub + 1:] - c[1:-self._n_sub]) / self._n_sub / 9.81 + 1.0
        info["com_acc"] = acc
        info["com_z"] = z[-2:]

        # Gait clock and foot contact (from foot height, backend-independent).
        info["phase"] = jp.mod(info["phase"] + self._dt * t.gait_hz, 1.0)
        foot_z = data.xpos[self._feet, 2] - self._foot_z0
        contact = foot_z < 0.015
        first_contact = (info["air_time"] > 0) & contact & ~info["last_contact"]

        rewards = self._rewards(data, info, action, contact, first_contact, foot_z)
        info["air_time"] = (info["air_time"] + self._dt) * ~contact
        info["last_contact"] = contact
        info["feet_xy"] = data.xpos[self._feet, :2]

        # Termination.
        up = self._gravity(data)
        fallen = (data.qpos[2] < self.robot.cfg["model"]["fall_height"]) | (up[2] > -t.max_tilt_cos)
        bad = jp.any(~jp.isfinite(data.qpos)) | jp.any(~jp.isfinite(data.qvel))
        done = fallen | bad
        rewards["termination"] = done.astype(jp.float32)
        rewards["alive"] = 1.0 - done.astype(jp.float32)

        scales = dataclasses.asdict(t.rewards)
        shaped = sum(rewards[k] * scales[k] for k in scales if k not in self.unclipped)
        if t.only_positive_rewards:
            shaped = jp.maximum(shaped, 0.0)
        reward = (shaped + sum(rewards[k] * scales[k] for k in self.unclipped)) * self._dt
        reward = jp.where(bad, -1.0, reward)

        # Command resampling and bookkeeping.
        info["step"] = info["step"] + 1
        resample = jp.mod(info["step"], self._resample_steps) == 0
        info["command"] = jp.where(resample, self._sample_command(k_cmd, easy), info["command"])
        info["command"] = self._command_now(data, info["command"])
        info["total_steps"] = info["total_steps"] + 1
        info["last_act"] = action
        info["act_buf"] = buf
        info["rng"] = rng

        metrics = dict(state.metrics)
        for k in scales:
            metrics[f"reward/{k}"] = rewards[k] * scales[k] * self._dt
        v = self._local_linvel(data)
        cmd = self._vel_command(info)
        metrics["vel_err"] = jp.linalg.norm(v[:2] - cmd[:2])
        metrics["yaw_err"] = jp.abs(self._local_angvel(data)[2] - cmd[2])
        metrics["cmd_speed"] = jp.linalg.norm(info["command"][:2])
        metrics["curriculum"] = easy.astype(jp.float32)

        # A NaN state ends the episode (bad -> done) and its observation is zeroed.
        obs = self._obs(data, info, k_obs, noise=True)
        if self.task.obs_history > 1:
            # state.obs holds the previous history; after a fall Brax's AutoResetWrapper has put the reset
            # observation (the first frame, tiled) there, so a new episode starts with a clean history.
            frame = obs["state"].shape[0]
            obs = dict(obs, state=jp.concatenate([state.obs["state"][frame:], obs["state"]]))
        obs = jax.tree.map(lambda x: jp.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0), obs)
        return state.replace(pipeline_state=data, obs=obs, reward=reward, done=done.astype(jp.float32),
                             metrics=metrics, info=info)

    # ------------------------------------------------------------------ pieces

    def _place(self, qpos, rng):
        """Hook for other tasks: change the starting pose."""
        return qpos

    def _command_now(self, data, command):
        """Hook for other tasks: command slots that follow the robot's state."""
        return command

    def _vel_command(self, info):
        """(vx, vy, wz) to track; other tasks use the command slots for something else."""
        return info["command"]

    def _sample_command(self, rng, easy):
        t = self.task
        k1, k2, k3, k4 = jax.random.split(rng, 4)
        lo = jp.where(easy, jp.array([t.easy_vx[0], t.easy_vy[0], t.easy_wz[0]]), jp.array([t.vx[0], t.vy[0], t.wz[0]]))
        hi = jp.where(easy, jp.array([t.easy_vx[1], t.easy_vy[1], t.easy_wz[1]]), jp.array([t.vx[1], t.vy[1], t.wz[1]]))
        cmd = lo + (hi - lo) * jax.random.uniform(k1, (3,))
        return jp.where(jax.random.uniform(k4) < t.stand_prob, jp.zeros(3), cmd)

    def _maybe_reset_info(self, info, fresh, data, rng, easy):
        t = self.task
        k1, k2, k3, k4 = jax.random.split(rng, 4)
        n = len(self.robot.joint_names)
        new = {
            "command": self._sample_command(k1, easy),
            "last_act": jp.zeros(self._na),
            "act_buf": jp.zeros((t.max_delay_steps + 1, self._na)),
            "air_time": jp.zeros(2),
            "last_contact": jp.ones(2, dtype=bool),
            "feet_xy": data.xpos[self._feet, :2],
            "phase": jp.array([0.0, 0.5]),
            "com_z": jp.full(2, data.subtree_com[self._root, 2]),
            "com_acc": jp.zeros(self._n_sub),
            "step": jp.array(0),
            "next_push": self._next_push(k2, jp.array(0)),
        }
        if t.randomize:
            new["strength"] = jax.random.uniform(k3, (n,), minval=t.motor_strength[0], maxval=t.motor_strength[1])
            new["delay"] = jax.random.randint(k4, (), 0, t.max_delay_steps + 1)
        out = dict(info)
        for k, v in new.items():
            out[k] = jp.where(fresh, v, info[k])
        return out

    def _next_push(self, rng, step):
        lo, hi = (int(s / self._dt) for s in self.task.push_interval_s)
        return step + jax.random.randint(rng, (), lo, hi)

    def _rot(self, data):
        return _quat_to_mat(data.qpos[3:7])

    def _gravity(self, data):
        return self._rot(data).T @ jp.array([0.0, 0.0, -1.0])

    def _local_linvel(self, data):
        return self._rot(data).T @ data.qvel[0:3]

    def _local_angvel(self, data):
        return data.qvel[3:6]  # free-joint angular velocity is already in the body frame

    def _obs(self, data, info, rng, noise: bool):
        t = self.task
        q = data.qpos[self._qadr] - self._q0
        qd = data.qvel[self._vadr]
        gyro = self._local_angvel(data)
        grav = self._gravity(data)
        ks = jax.random.split(rng, 4)
        s = t.obs_noise * float(noise and t.randomize)
        n_gyro = s * 0.2 * jax.random.uniform(ks[0], (3,), minval=-1, maxval=1)
        n_grav = s * 0.05 * jax.random.uniform(ks[1], (3,), minval=-1, maxval=1)
        n_q = s * 0.01 * jax.random.uniform(ks[2], q.shape, minval=-1, maxval=1)
        n_qd = s * 1.5 * jax.random.uniform(ks[3], qd.shape, minval=-1, maxval=1)
        clock = jp.array([jp.sin(2 * jp.pi * info["phase"][0]), jp.cos(2 * jp.pi * info["phase"][0])])
        actor = jp.concatenate([
            (gyro + n_gyro) * 0.25,
            grav + n_grav,
            info["command"],
            (q + n_q)[self._pol],
            ((qd + n_qd) * 0.05)[self._pol],
            info["last_act"],
            clock,
        ])
        foot_z = data.xpos[self._feet, 2] - self._foot_z0
        critic = jp.concatenate([
            gyro * 0.25, grav, info["command"], q[self._pol], (qd * 0.05)[self._pol], info["last_act"], clock,
            self._local_linvel(data), jp.array([data.qpos[2] - self._h0]),
            (foot_z < 0.015).astype(jp.float32), foot_z, info["strength"],
        ])
        return {"state": actor, "privileged_state": critic}

    def _rewards(self, data, info, action, contact, first_contact, foot_z):
        t = self.task
        cmd = self._vel_command(info)
        v = self._local_linvel(data)
        w = self._local_angvel(data)
        grav = self._gravity(data)
        q = data.qpos[self._qadr]
        moving = jp.linalg.norm(cmd) > 0.1

        # Expected stance from the clock: left in stance for the first half, right offset by half.
        if t.stance_frac == 0.5:
            stance = jp.sin(2 * jp.pi * info["phase"]) >= 0
            swing = jp.clip(jp.sin(2 * jp.pi * info["phase"]) * -1, 0, 1)
        else:
            stance = info["phase"] < t.stance_frac
            swing = jp.sin(jp.pi * jp.clip((info["phase"] - t.stance_frac) / (1 - t.stance_frac), 0, 1))
        stance = jp.where(moving, stance, jp.ones(2, dtype=bool))
        swing_target = t.swing_height * swing
        feet_v = (data.xpos[self._feet, :2] - info["feet_xy"]) / self._dt
        # Sideways spacing of the feet in the root frame (first foot body = left): a gait whose feet cross or
        # overlap is only possible in a model without leg-to-leg contacts (run 2's sim-to-sim failure).
        spacing = (self._rot(data).T @ (data.xpos[self._feet[0]] - data.xpos[self._feet[1]]))[1]

        return {
            "tracking_lin_vel": jp.exp(-jp.sum((cmd[:2] - v[:2]) ** 2) / t.tracking_sigma),
            "tracking_ang_vel": jp.exp(-((cmd[2] - w[2]) ** 2) / t.tracking_sigma),
            "lin_vel_z": v[2] ** 2,
            "ang_vel_xy": jp.sum(w[:2] ** 2),
            "orientation": jp.sum(grav[:2] ** 2),
            "base_height": (data.qpos[2] - self._h0) ** 2,
            "torques": jp.sum(info["tau"] ** 2),
            "action_rate": jp.sum((action - info["last_act"]) ** 2),
            "dof_pos_limits": jp.sum(jp.clip(self._soft_lo - q, 0) + jp.clip(q - self._soft_hi, 0)),
            "pose": jp.sum(self._pose_w * (q - self._q0) ** 2),
            "feet_slip": jp.sum(contact * jp.sum(feet_v ** 2, axis=1)),
            "feet_air_time": jp.sum((info["air_time"] - t.air_time_target) * first_contact) * moving,
            "gait_phase": jp.mean((contact == stance).astype(jp.float32)),
            "feet_clearance": jp.sum(~stance * (foot_z - swing_target) ** 2) * moving,
            "feet_distance": jp.clip(t.feet_min_spacing - spacing, 0.0),
            "energy": info["power"],
        }


def domain_randomizer(env: Joystick):
    """Brax randomization_fn: per-env friction, masses, payload, joint friction, armature."""
    t = env.task
    floor, root = env._floor, env._root
    arm_dofs = jp.array(env._arm_dofs) if len(env._arm_dofs) else None

    def randomize(model, rng):
        @jax.vmap
        def one(key):
            k1, k2, k3, k4, k5, k6 = jax.random.split(key, 6)
            fr = model.geom_friction.at[floor, 0].set(
                jax.random.uniform(k1, minval=t.friction[0], maxval=t.friction[1]))
            mass = model.body_mass * jax.random.uniform(k2, model.body_mass.shape,
                                                        minval=t.mass_scale[0], maxval=t.mass_scale[1])
            mass = mass.at[root].add(jax.random.uniform(k3, minval=t.payload_kg[0], maxval=t.payload_kg[1]))
            fl = model.dof_frictionloss * jax.random.uniform(k4, model.dof_frictionloss.shape,
                                                             minval=t.joint_friction_scale[0],
                                                             maxval=t.joint_friction_scale[1])
            arm = model.dof_armature * jax.random.uniform(k5, model.dof_armature.shape,
                                                          minval=t.armature_scale[0], maxval=t.armature_scale[1])
            if arm_dofs is not None:
                arm = arm.at[arm_dofs].set(jax.random.uniform(k6, minval=t.armature_range[0],
                                                              maxval=t.armature_range[1]))
            return fr, mass, fl, arm

        fr, mass, fl, arm = one(rng)
        fields = {"geom_friction": fr, "body_mass": mass, "dof_frictionloss": fl, "dof_armature": arm}
        in_axes = jax.tree.map(lambda x: None, model)
        in_axes = in_axes.tree_replace({k: 0 for k in fields})
        return model.tree_replace(fields), in_axes

    return randomize
