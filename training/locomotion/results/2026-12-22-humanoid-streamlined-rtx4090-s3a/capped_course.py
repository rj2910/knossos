# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = [
#   "mujoco==4.1.0", "mujoco-mjx==4.1.0", "brax @ git+https://github.com/google/brax@e92ec419b7c03679733dd6d4f0a62ce9caa41125",
#   "jax==0.12.1", "numpy",
# ]
# ///
"""The 21 s course on the full model with the motor limits training used: each leg motor's torque-speed line and,
for the parallel ankles, the limit at the two crank motors, capped at <cap> N.m (motors.py MotorLimits, as env.py
builds it). sim2sim.py and walk_checks.py apply only the joint effort limits, so the crank torques they report are
what the PD law asks for. Here the robot gets only what the motors (and the cap) give.

Per crank motor: the torque asked for (before the limits), the torque given, and the share of time the ask was over
the cap, i.e. the crank sat at the cap.

    uv run --script results/2026-12-22-humanoid-streamlined-rtx4090-s3a/capped_course.py . <run folder> <cap N.m> \
        [strength] [out.json] [shove <t s>:<dv m/s>]            (from training/locomotion; cap 0 = motor lines only)

A shove adds dv to the pelvis's sideways (world y) speed at t s, as sim2sim.py's shove variant does; 0.1 s of F newtons
on the 46.3 kg robot is dv = F x 0.1 / 46.3 (200 N: 0.43, 300 N: 0.65, 400 N: 0.86 m/s).
"""
import json
import sys
from pathlib import Path

LOCO, RUN, CAP = Path(sys.argv[1]), Path(sys.argv[2]), float(sys.argv[3])
STRENGTH = float(sys.argv[4]) if len(sys.argv) > 4 else 1.0
OUT = Path(sys.argv[5]) if len(sys.argv) > 5 and sys.argv[5] != "-" else None
SHOVE = tuple(float(x) for x in sys.argv[6].split(":")) if len(sys.argv) > 6 else None
sys.path.insert(0, str(LOCO))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import sim2sim  # noqa: E402
from motors import MotorLimits  # noqa: E402
from robot import build, load_config  # noqa: E402

cfg = load_config(str(LOCO / "robots/humanoid_streamlined.toml"))
robot = build(cfg, for_training=True)
task = json.loads((RUN / "run.json").read_text())["task"]
n = len(robot.policy_idx)
obs_size = {"state": ((n * 3 + 11) * int(task.get("obs_history", 1)),),
            "privileged_state": (n * 3 + 11 + 3 + 1 + 2 + 2 + len(robot.joint_names),)}
policy, _ = sim2sim.load_policy(RUN, obs_size, n)
dt, ts = cfg["model"]["ctrl_dt"], 0.002
m = sim2sim.full_model(robot, cfg, ts, False, None)
r = sim2sim.Runner(robot, task, policy, m, int(round(dt / ts)))
motors = MotorLimits(robot, task.get("bus_voltage", 48.0), task.get("torque_margin", 0.0), CAP)
strength = np.full(len(robot.joint_names), STRENGTH)
names = {i: robot.joint_names[i] for i in range(len(robot.joint_names))}

rec = {k: [] for k in range(len(motors.ankles))}
shoved = [False]
real_step = mujoco.mj_step


def crank(i, mid, half, coef, q, tau):
    """Joint torques (roll, pitch) -> the two crank motor torques, J^-T tau, with motors.py's fitted Jacobian."""
    J = (motors._terms(np.clip((q[i] - mid) / half, -1.0, 1.0), np) @ coef).reshape(2, 2)
    return np.linalg.solve(J.T, tau[i])


def step(mm, d):
    if SHOVE and not shoved[0] and d.time >= SHOVE[0]:
        d.qvel[1] += SHOVE[1]
        shoved[0] = True
    q, qd = d.qpos[r.qadr], d.qvel[r.vadr]
    asked = d.ctrl[r.act].copy()                    # the PD law's torque, clipped to the joint efforts (sim2sim)
    given = motors.clip(asked, q, qd, strength)     # what the motors give
    full = asked.copy()
    full[motors.legs] = given[motors.legs]
    d.ctrl[r.act] = full
    for k, (i, mid, half, coef, _) in enumerate(motors.ankles):
        rec[k].append((crank(i, mid, half, coef, q, asked), crank(i, mid, half, coef, q, given), given[i]))
    real_step(mm, d)


mujoco.mj_step = step
try:
    res = r.run(dt=dt, gait_hz=task["gait_hz"], scale=task["action_scale"], fall_h=cfg["model"]["fall_height"],
                tilt_cos=task["max_tilt_cos"])
finally:
    mujoco.mj_step = real_step

out = {"run": RUN.name, "cap_nm": CAP, "strength": STRENGTH, "shove": SHOVE, "shove_applied": shoved[0], "fell": res["fell"], "seconds": res["seconds"],
       "distance_m": res["distance_m"], "err_vx": res.get("err_vx"), "ankles": {}}
for k, (i, *_rest) in enumerate(motors.ankles):
    asked = np.abs(np.array([a for a, _, _ in rec[k]]))
    given = np.abs(np.array([g for _, g, _ in rec[k]]))
    joint = np.abs(np.array([j for _, _, j in rec[k]]))
    side = names[i[1]].replace("ankle_pitch_", "")
    out["ankles"][side] = {
        "pitch_moment_peak_nm": round(float(joint[:, 1].max()), 1),
        "cranks": [{
            "asked_peak_nm": round(float(asked[:, c].max()), 1),
            "given_peak_nm": round(float(given[:, c].max()), 1),
            "given_p99_nm": round(float(np.percentile(given[:, c], 99)), 1),
            "time_at_cap_pct": round(100 * float((asked[:, c] > CAP).mean()), 2) if CAP > 0 else None,
        } for c in range(2)],
        "both_at_cap_pct": round(100 * float(((asked[:, 0] > CAP) & (asked[:, 1] > CAP)).mean()), 2) if CAP > 0 else None,
    }
print(json.dumps(out))
if OUT:
    OUT.write_text(json.dumps(out, indent=1) + "\n")
