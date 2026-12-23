# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = [
#   "mujoco==4.1.0", "mujoco-mjx==4.1.0", "brax @ git+https://github.com/google/brax@e92ec419b7c03679733dd6d4f0a62ce9caa41125",
#   "jax==0.12.1", "numpy",
# ]
# ///
"""Where the knees pass their motor's no-load speed (X10-200: 80 rpm = 8.38 rad/s) on the 21 s course, full model.

For every stretch of time a knee is past no-load: when it starts and how long it lasts, the peak speed, the gait phase,
whether that foot is on the ground, whether the knee is bending or straightening, and the knee torque the PD law asks
for and the motor gives. If the torque given is zero or opposes the motion (braking) while the speed is past no-load, the motor is
not driving the knee there: the leg is being carried past it (back-driven) by the hip's swing and the shank's momentum.

mode "lines": the motor limits training used (motors.py MotorLimits, crank cap 52.5). Past no-load the line gives no
torque in the direction of motion, only braking, so any overspeed here is back-driven by construction.
mode "none": joint efforts only, as gait_stats.py / sim2sim.py.

    uv run --script results/2026-12-22-humanoid-streamlined-rtx4090-s3a/knee_speed.py . <run folder> lines|none [out.json]
"""
import json
import sys
from pathlib import Path

LOCO, RUN, MODE = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
OUT = Path(sys.argv[4]) if len(sys.argv) > 4 else None
sys.path.insert(0, str(LOCO))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import sim2sim  # noqa: E402
from motors import MotorLimits  # noqa: E402
from robot import build, load_config  # noqa: E402

NO_LOAD, RATED = 80 * 2 * np.pi / 60, 74 * 2 * np.pi / 60   # X10-200, rad/s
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
motors = MotorLimits(robot, 48.0, 0.0, 52.5) if MODE == "lines" else None
ones = np.ones(len(robot.joint_names))
col = {nm: i for i, nm in enumerate(robot.joint_names)}
SIDES = ("left", "right")
K = [col[f"knee_{s}"] for s in SIDES]
H = [col[f"hip_pitch_{s}"] for s in SIDES]
log = []
real_step = mujoco.mj_step


def on_ground(d, body):
    return any(m.geom_bodyid[c.geom1] == body or m.geom_bodyid[c.geom2] == body for c in d.contact[:d.ncon])


def step(mm, d):
    q, qd = d.qpos[r.qadr], d.qvel[r.vadr]
    asked = d.ctrl[r.act].copy()
    given = asked
    if motors is not None:
        g = motors.clip(asked, q, qd, ones)
        given = asked.copy()
        given[motors.legs] = g[motors.legs]
        d.ctrl[r.act] = given
    log.append((d.time, r.phase.copy(), q[K].copy(), qd[K].copy(), asked[K].copy(), given[K].copy(), qd[H].copy(),
                [on_ground(d, b) for b in r.feet]))
    real_step(mm, d)


mujoco.mj_step = step
try:
    res = r.run(dt=dt, gait_hz=task["gait_hz"], scale=task["action_scale"], fall_h=cfg["model"]["fall_height"],
                tilt_cos=task["max_tilt_cos"])
finally:
    mujoco.mj_step = real_step

out = {"run": RUN.name, "mode": MODE, "fell": res["fell"], "no_load_rad_s": round(NO_LOAD, 3),
       "rated_rad_s": round(RATED, 3), "knees": {}}
for k, s in enumerate(SIDES):
    w = np.array([e[3][k] for e in log])
    over = np.abs(w) > NO_LOAD
    events = []
    i = 0
    while i < len(w):
        if not over[i]:
            i += 1
            continue
        j = i
        while j < len(w) and over[j]:
            j += 1
        seg = range(i, j)
        pk = max(seg, key=lambda x: abs(w[x]))
        e = log[pk]
        tau_a, tau_g = e[4][k], e[5][k]
        events.append({
            "t_s": round(log[i][0], 3), "ms": round(1000 * (j - i) * ts, 1), "peak_rad_s": round(float(w[pk]), 2),
            "phase": round(float(e[1][k]), 2), "foot_on_ground": bool(e[7][k]),
            "knee": "straightening" if w[pk] < 0 else "bending",  # sign convention checked against q below
            "q_rad": round(float(e[2][k]), 3), "hip_pitch_rad_s": round(float(e[6][k]), 2),
            "asked_nm": round(float(tau_a), 1), "given_nm": round(float(tau_g), 1),
            "torque_vs_motion": "none" if abs(tau_g) < 1e-6 else "braking" if tau_g * w[pk] < 0 else "driving",
            "driving_share": round(float(np.mean([log[x][5][k] * w[x] > 1e-6 for x in seg])), 2),
        })
        i = j
    out["knees"][s] = {"peak_rad_s": round(float(np.abs(w).max()), 2),
                       "over_rated_pct": round(100 * float((np.abs(w) > RATED).mean()), 2),
                       "over_no_load_pct": round(100 * float(over.mean()), 2),
                       "over_no_load_ms": round(1000 * float(over.sum()) * ts, 1),
                       "q_range_rad": [round(float(min(e[2][k] for e in log)), 3), round(float(max(e[2][k] for e in log)), 3)],
                       "events": events}
print(json.dumps(out, indent=1))
if OUT:
    OUT.write_text(json.dumps(out, indent=1) + "\n")
