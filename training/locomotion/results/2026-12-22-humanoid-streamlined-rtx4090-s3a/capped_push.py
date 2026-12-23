# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = [
#   "mujoco==4.1.0", "mujoco-mjx==4.1.0", "brax @ git+https://github.com/google/brax@e92ec419b7c03679733dd6d4f0a62ce9caa41125",
#   "jax==0.12.1", "numpy",
# ]
# ///
"""walk_checks.py's push test, with the motor limits training used: each leg motor's torque-speed line and both crank
motors of each parallel ankle (and the waist) limited at <cap> N.m (motors.py MotorLimits, as env.py builds it). The
robot gets only what the motors give. walk_checks.py push clips only to the joint efforts.

Same protocol as walk_checks.py push (held speed, a 0.1 s push on the pelvis at 4.0 s or half a gait cycle later, in
the robot's own heading, up 4.6 s after it), with 400 N added: 5 speeds x 4 forces x 4 sides x 2 moments + 5
undisturbed = 165 runs per weight. Per run: the share of time each ankle crank asked for more than the cap (sat at it)
and the share both cranks of one ankle did.

    uv run --script results/2026-12-22-humanoid-streamlined-rtx4090-s3a/capped_push.py . <run folder> <cap N.m> \
        <out.json> [--jobs 3]              (from training/locomotion; cap 0 = motor lines only, no at-cap shares)
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

SPEEDS = (0.25, 0.33, 0.50, 0.67, 1.00)
FORCES = (100, 200, 300, 400)
SIDES = {"front": (1, 0), "back": (-1, 0), "left": (0, 1), "right": (0, -1)}
MASSES = (46.0, 46.24, 46.48, 46.72, 46.96, 47.2)
PUSH_AT, PUSH_S, AFTER_S = 4.0, 0.1, 4.6


def one_mass(args):
    loco, run, cap, mass = args
    sys.path.insert(0, loco)
    import jax
    import mujoco
    from motors import MotorLimits
    from robot import scale_to_mass
    from walk_checks import _setup
    sim2sim, cfg, robot, task, policy = _setup(Path(run), str(Path(loco) / "robots/humanoid_streamlined.toml"))
    motors = MotorLimits(robot, task.get("bus_voltage", 48.0), task.get("torque_margin", 0.0), cap)
    ones = np.ones(len(robot.joint_names))
    # Only the two ankles (the waist is a transmission too, but is not pushed off): index into motors.ankles
    ank = [k for k, a in enumerate(motors.ankles) if robot.joint_names[a[0][1]].startswith("ankle")]

    def cranks(k, q, tau):
        i, mid, half, coef, _ = motors.ankles[k]
        J = (motors._terms(np.clip((q[i] - mid) / half, -1.0, 1.0), np) @ coef).reshape(2, 2)
        return np.abs(np.linalg.solve(J.T, tau[i]))

    dt, ts = cfg["model"]["ctrl_dt"], 0.002
    m = scale_to_mass(sim2sim.full_model(robot, cfg, ts, False, None), mass)
    half = 0.5 / task["gait_hz"]
    cases = [(v, 0, "none", 0.0) for v in SPEEDS]
    cases += [(v, f, s, PUSH_AT + k * half) for v in SPEEDS for f in FORCES for s in SIDES for k in (0, 1)]
    runners = [sim2sim.Runner(robot, task, policy, m, int(round(dt / ts))) for _ in cases]
    for r in runners:
        r.reset()
    alive = np.ones(len(cases), bool)
    fell_at = [None] * len(cases)
    at_cap = np.zeros((len(cases), 2 * len(ank)))   # substeps each crank asked > cap
    both = np.zeros(len(cases))                     # substeps both cranks of one ankle did
    steps = np.zeros(len(cases))
    t_end = PUSH_AT + half + AFTER_S
    key = jax.random.PRNGKey(0)
    fall_h, tilt_cos, scale = cfg["model"]["fall_height"], task["max_tilt_cos"], task["action_scale"]
    t = 0.0
    for _ in range(int(round(t_end / dt))):
        idx = np.flatnonzero(alive)
        if not len(idx):
            break
        obs = [runners[i].obs(np.array([cases[i][0], 0.0, 0.0], np.float32)) for i in idx]
        batch = {k: np.stack([o[k] for o in obs]) for k in obs[0]}
        act, _ = policy(batch, key)
        act = np.clip(np.asarray(act), -1.0, 1.0)
        for a, i in zip(act, idx):
            r, (v, f, side, at) = runners[i], cases[i]
            d = r.d
            q_tgt = r.q0.copy()
            q_tgt[r.pol] += scale * a
            for sub in range(r.n_sub):
                ts_now = t + sub * ts
                if f and at <= ts_now < at + PUSH_S:
                    R = d.xmat[r.root].reshape(3, 3)
                    fwd = R[:2, 0] / max(np.linalg.norm(R[:2, 0]), 1e-9)
                    left = np.array([-fwd[1], fwd[0]])
                    sx, sy = SIDES[side]
                    d.xfrc_applied[r.root, :2] = f * (sx * fwd + sy * left)
                else:
                    d.xfrc_applied[r.root, :2] = 0.0
                q, qd = d.qpos[r.qadr], d.qvel[r.vadr]
                asked = np.clip(r.kp * (q_tgt - q) - r.kd * qd, -r.eff, r.eff)
                given = motors.clip(asked, q, qd, ones)
                tau = asked.copy()
                tau[motors.legs] = given[motors.legs]
                d.ctrl[r.act] = tau
                over = np.concatenate([cranks(k, q, asked) > cap for k in ank])
                at_cap[i] += over
                both[i] += any(over[2 * j] and over[2 * j + 1] for j in range(len(ank)))
                steps[i] += 1
                for (qa, va), q_hold in zip(r.others, r.others_q):
                    d.qpos[qa], d.qvel[va] = q_hold, 0.0
                mujoco.mj_step(m, d)
            r.phase = np.mod(r.phase + dt * task["gait_hz"], 1.0)
            r.last_act = a
            R = d.xmat[r.root].reshape(3, 3)
            up = R.T @ np.array([0, 0, -1.0])
            if d.qpos[2] < fall_h or up[2] > -tilt_cos or not np.all(np.isfinite(d.qpos)):
                alive[i], fell_at[i] = False, round(t + dt, 2)
        t += dt
    return [dict(mass_kg=mass, speed=v, force_n=f, side=s, at_s=round(at, 3), fell_at=fell_at[i],
                 crank_at_cap_pct=round(100 * float(at_cap[i].max() / steps[i]), 2) if cap > 0 else None,
                 both_at_cap_pct=round(100 * float(both[i] / steps[i]), 2) if cap > 0 else None)
            for i, (v, f, s, at) in enumerate(cases)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("loco")
    ap.add_argument("run")
    ap.add_argument("cap", type=float)
    ap.add_argument("out", type=Path)
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    loco = str(Path(a.loco).resolve())
    with ProcessPoolExecutor(a.jobs, mp_context=get_context("spawn")) as ex:
        rows = [r for part in ex.map(one_mass, [(loco, str(Path(a.run).resolve()), a.cap, mk) for mk in MASSES])
                for r in part]
    out = {"protocol": {"speeds_mps": SPEEDS, "forces_n": FORCES, "sides": list(SIDES), "push_s": PUSH_S,
                        "push_at_s": [PUSH_AT, "and half a gait cycle later"], "after_s": AFTER_S, "masses_kg": MASSES,
                        "model": "full scene.xml, 500 Hz", "motor_limits": "motors.py MotorLimits", "crank_cap_nm": a.cap},
           "run": Path(a.run).name, "runs": rows}
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    up = sum(r["fell_at"] is None for r in rows)
    print(f"{Path(a.run).name}: {up}/{len(rows)} stayed up; wrote {a.out}")


if __name__ == "__main__":
    main()
