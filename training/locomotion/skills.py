"""Skills beyond walking: a squat jump and a drop landing, on the same trainer, robot files and motor limits as env.py.

A robot TOML opts in with [skills.<name>] tables. A skill's `kind` picks the task:
  joystick   env.Joystick (walking; running is the same task with faster commands and stance_frac < 0.5)
  jump       jump on the spot to the commanded height, over and over: a clock runs through stand, crouch, push, flight,
             landing and recovery, and the pelvis follows a reference height and speed worked out from the height
  drop       start with the feet in the air at a random height, land softly and stay standing (sees_height: the policy
             is told its height and falling speed, which a real robot must estimate)
Every other key overrides [task]; [skills.<name>.rewards] overrides [task.rewards]; [skills.<name>.ppo] overrides the
gpu preset. Observations, actions, PD law, randomisation and motor limits are those of env.py.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import jax
import jax.numpy as jp

from env import Joystick, RewardScales, TaskConfig

G = 9.81


@dataclass
class SkillRewards(RewardScales):
    ref_height: float = 0.0      # pelvis height follows the jump reference
    ref_speed: float = 0.0       # pelvis vertical speed follows it
    feet_lift: float = 0.0       # feet clear of the floor in flight, up to the commanded height
    hard_landing: float = 0.0    # ground force above grf_max, body weights
    joint_speed: float = 0.0     # leg joint speeds squared, while standing is expected
    uneven_legs: float = 0.0     # squared left-right difference of the hip pitch, knee and ankle pitch angles (rad^2)
    twisted_stance: float = 0.0  # hip yaw and roll torque squared, shares of rated, with both feet down: planted feet that
                                 # landed turned make the two legs push against each other through the floor


@dataclass
class SkillTask(TaskConfig):
    kind: str = "jump"
    period_s: float = 3.0               # one jump cycle
    jump_height: tuple = (0.10, 0.28)   # m, rise of the pelvis from take-off to apex
    easy_jump_height: tuple = (0.04, 0.12)
    crouch_at_s: float = 0.4            # the crouch starts here in the cycle
    crouch_s: float = 0.5               # and takes this long
    crouch_m: float = 0.15              # pelvis drop before the push
    land_tau_s: float = 0.12            # landing: time to the deepest point
    drop_height: tuple = (0.05, 0.32)   # m, feet above the floor at the start
    hip_rated_nm: tuple = (60.0, 85.0)  # rated torque of hip yaw and hip roll (twisted_stance)
    sees_height: bool = False           # drop: the command slots hold fall_command()
    grf_max: float = 3.0                # body weights
    landing_counts_fully: bool = False  # jump: penalise landings as the drop does (Drop._rewards); the drop always does
    rewards: SkillRewards = field(default_factory=SkillRewards)
    rewards_cls = SkillRewards


def jump_reference(t, h, task: SkillTask, xp=jp):
    """(pelvis height offset, vertical speed, in flight) at cycle time t for a jump of height h. h < 2 cm: stand."""
    v0 = xp.sqrt(2 * G * xp.maximum(h, 0.02))
    c, t0 = task.crouch_m, task.crouch_at_s
    t1 = t0 + task.crouch_s                 # deepest crouch
    t2 = t1 + 2 * c / v0                    # take-off, at standing height: constant acceleration over the crouch depth
    t3 = t2 + 2 * v0 / G                    # touch-down
    u = xp.clip((t - t0) / task.crouch_s, 0, 1)
    a = v0 * v0 / (2 * c)
    tp, tf, tl = t - t1, t - t2, t - t3
    e = xp.exp(-tl / task.land_tau_s)
    z = xp.where(t < t1, -c * (1 - xp.cos(xp.pi * u)) / 2, xp.where(
        t < t2, -c + a * tp * tp / 2, xp.where(t < t3, v0 * tf - G * tf * tf / 2, -v0 * tl * e)))
    v = xp.where(t < t1, -c * xp.pi / (2 * task.crouch_s) * xp.sin(xp.pi * u), xp.where(
        t < t2, a * tp, xp.where(t < t3, v0 - G * tf, -v0 * (1 - tl / task.land_tau_s) * e)))
    on = h >= 0.02
    return xp.where(on, z, 0.0), xp.where(on, v, 0.0), on & (t >= t2) & (t < t3)


def fall_command(foot_height, speed, xp=jp):
    """What a drop policy is told (TaskConfig.sees_height): height of the lower foot above the floor (m) and the pelvis's
    vertical speed (m/s). Without them it can't start bending the knees before touch-down."""
    return xp.array([xp.maximum(foot_height, 0.0), speed, 0.0])


class Skill(Joystick):
    """Shared by jump and drop: stay on the spot and upright, and land within the ground-force limit."""

    def __init__(self, robot, task=None, impl: str = "jax"):
        super().__init__(robot, task, impl)
        names = robot.joint_names
        self._pairs = jp.array([[names.index(f"{j}_{s}") for j in ("hip_pitch", "knee", "ankle_pitch")] for s in ("left", "right")]) \
            if self.task.rewards.uneven_legs else None
        self._twist = None
        if self.task.rewards.twisted_stance:
            idx = [names.index(f"{j}_{s}") for j in ("hip_yaw", "hip_roll") for s in ("left", "right")]
            self._twist = jp.array(idx), jp.array([self.task.hip_rated_nm[0]] * 2 + [self.task.hip_rated_nm[1]] * 2)
        if self.task.landing_counts_fully:
            self.unclipped = ("termination", "hard_landing")

    def _vel_command(self, info):
        return jp.zeros(3)

    def _rewards(self, data, info, action, contact, first_contact, foot_z):
        t = self.task
        out = super()._rewards(data, info, action, contact, first_contact, foot_z)
        qd = data.qvel[self._vadr]
        out.update(ref_height=jp.array(0.0), ref_speed=jp.array(0.0), feet_lift=jp.array(0.0),
                   hard_landing=jp.clip(info["grf"] - t.grf_max, 0.0, 10.0), joint_speed=jp.sum(qd[self._pol] ** 2),
                   uneven_legs=jp.array(0.0), twisted_stance=jp.array(0.0))
        if self._twist is not None:
            out["twisted_stance"] = jp.all(contact) * jp.sum((info["tau"][self._twist[0]] / self._twist[1]) ** 2)
        if self._pairs is not None:
            q = data.qpos[self._qadr]
            out["uneven_legs"] = jp.sum((q[self._pairs[0]] - q[self._pairs[1]]) ** 2)
        return out


class Jump(Skill):
    def _sample_command(self, rng, easy):
        t = self.task
        k1, k2 = jax.random.split(rng)
        lo = jp.where(easy, t.easy_jump_height[0], t.jump_height[0])
        hi = jp.where(easy, t.easy_jump_height[1], t.jump_height[1])
        h = lo + (hi - lo) * jax.random.uniform(k1)
        return jp.array([1.0, 0.0, 0.0]) * jp.where(jax.random.uniform(k2) < t.stand_prob, 0.0, h)

    def _rewards(self, data, info, action, contact, first_contact, foot_z):
        t = self.task
        out = super()._rewards(data, info, action, contact, first_contact, foot_z)
        h = info["command"][0]
        z, v, flight = jump_reference(info["phase"][0] * t.period_s, h, t)
        out["ref_height"] = jp.exp(-((data.qpos[2] - self._h0 - z) ** 2) / 0.01)
        out["ref_speed"] = jp.exp(-((data.qvel[2] - v) ** 2) / 0.5)
        out["gait_phase"] = jp.mean((contact == ~flight).astype(jp.float32))
        out["feet_lift"] = flight * jp.clip(jp.min(foot_z) / jp.maximum(h, 0.02), 0.0, 1.0)
        out["joint_speed"] = out["joint_speed"] * (info["phase"][0] * t.period_s < t.crouch_at_s)
        if t.landing_counts_fully:
            out["hard_landing"] = jp.clip(info["grf_mean"] - t.grf_max, 0.0, 10.0) ** 2
        return out


class Drop(Skill):
    """The landing penalty must not be cut off by only_positive_rewards: the impact lasts one or two policy steps, so a
    clipped one costs no more than the rewards of those steps, however hard the landing (the first GPU run)."""

    unclipped = ("termination", "hard_landing")

    def _command_now(self, data, command):
        if not self.task.sees_height:
            return command
        return fall_command(jp.min(data.xpos[self._feet, 2] - self._foot_z0), data.qvel[2], jp)

    def _rewards(self, data, info, action, contact, first_contact, foot_z):
        out = super()._rewards(data, info, action, contact, first_contact, foot_z)
        # Squared, averaged over ctrl_dt: the impulse is fixed, so this rewards spreading it out.
        out["hard_landing"] = jp.clip(info["grf_mean"] - self.task.grf_max, 0.0, 10.0) ** 2
        return out

    def _place(self, qpos, rng):
        lo, hi = self.task.drop_height
        return qpos.at[2].add(lo + (hi - lo) * jax.random.uniform(rng))

    def _sample_command(self, rng, easy):
        return jp.zeros(3)


KINDS = {"joystick": Joystick, "jump": Jump, "drop": Drop}


def skill_table(cfg: dict, skill: str | None) -> dict:
    """The [task] table with a skill's overrides merged in, as one dict (with `kind`, without `ppo`)."""
    base = dict(cfg.get("task") or {})
    if skill is None:
        return {"kind": "joystick", **base}
    if skill not in cfg.get("skills", {}):
        raise SystemExit(f"{cfg['name']} has no [skills.{skill}]; it has: {', '.join(cfg.get('skills', {})) or 'none'}")
    over = {k: v for k, v in cfg["skills"][skill].items() if k != "ppo"}
    rewards = {**base.pop("rewards", {}), **over.pop("rewards", {})}
    return {"kind": "joystick", **base, **over, "rewards": rewards}


def make_task(table: dict) -> tuple[str, TaskConfig]:
    table = dict(table)
    kind = table.get("kind", "joystick")
    if kind == "joystick":
        table.pop("kind", None)
        return kind, TaskConfig.from_dict(table)
    task = SkillTask.from_dict(table)
    task.resample_s = task.period_s     # a new height at each cycle
    if kind == "jump":
        task.gait_hz = 1.0 / task.period_s
    else:
        task.gait_hz = 0.0              # no clock
    return kind, task


def make_env(kind: str, robot, task: TaskConfig, impl: str = "jax") -> Joystick:
    return KINDS[kind](robot, task, impl=impl)
