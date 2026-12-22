# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = [
#   "mujoco==4.1.0", "mujoco-mjx==4.1.0", "brax @ git+https://github.com/google/brax@e92ec419b7c03679733dd6d4f0a62ce9caa41125",
#   "jax==0.12.1", "numpy",
# ]
# ///
"""S1 extra stats on the full model: foot spacing (as env.py measures it) and per-joint peak torque and speed.

    uv run --script results/2026-12-22-humanoid-streamlined-rtx4090-s1/gait_stats.py . <run folder>   (from training/locomotion)
"""
import json
import sys
from pathlib import Path

LOCO, RUN = Path(sys.argv[1]), Path(sys.argv[2])
sys.path.insert(0, str(LOCO))

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

import sim2sim  # noqa: E402
from robot import build, load_config  # noqa: E402

cfg = load_config(str(LOCO / "robots/humanoid_streamlined.toml"))
robot = build(cfg, for_training=True)
task = json.loads((RUN / "run.json").read_text())["task"]
n = len(robot.policy_idx)
obs_size = {"state": ((n * 3 + 11) * int(task.get("obs_history", 1)),), "privileged_state": (n * 3 + 11 + 3 + 1 + 2 + 2 + len(robot.joint_names),)}
policy, _ = sim2sim.load_policy(RUN, obs_size, n)
dt, ts = cfg["model"]["ctrl_dt"], 0.002
m = sim2sim.full_model(robot, cfg, ts, False, None)
r = sim2sim.Runner(robot, task, policy, m, int(round(dt / ts)))

rec = {"spacing": [], "moving": [], "tau": [], "qd": []}
real_step = mujoco.mj_step
cmd_now = [np.zeros(3)]
orig_obs = r.obs


def obs(cmd):
    cmd_now[0] = cmd
    return orig_obs(cmd)


def step(mm, d):
    real_step(mm, d)
    R = d.xmat[r.root].reshape(3, 3)
    rec["spacing"].append(float((R.T @ (d.xpos[r.feet[0]] - d.xpos[r.feet[1]]))[1]))
    rec["moving"].append(bool(np.linalg.norm(cmd_now[0]) > 0))
    rec["tau"].append(np.abs(d.ctrl[r.act]) / r.eff)
    rec["qd"].append(np.abs(d.qvel[r.vadr]))


r.obs = obs
mujoco.mj_step = step
res = r.run(dt=dt, gait_hz=task["gait_hz"], scale=task["action_scale"], fall_h=cfg["model"]["fall_height"],
            tilt_cos=task["max_tilt_cos"])
mujoco.mj_step = real_step

sp, mv = np.array(rec["spacing"]), np.array(rec["moving"])
tau, qd = np.array(rec["tau"]), np.array(rec["qd"])
names = robot.joint_names
leg = [i for i in robot.policy_idx]
RPM = 2 * np.pi / 60  # rated rpm from actuators/catalog.json; no-load only where the plan states it
LIM = {}
for nm in names:
    if "hip_pitch" in nm or "knee" in nm: LIM[nm] = (round(74 * RPM, 2), round(80 * RPM, 2))   # X10-200
    elif "hip_roll" in nm: LIM[nm] = (round(25 * RPM, 2), None)                                   # RH-25
    else: LIM[nm] = (round(127 * RPM, 2), None)   # X8-120 (hip yaw; ankles are virtual joints over 2 cranks)
out = {
    "fell": res["fell"],
    "spacing_m": {"min_moving": round(float(sp[mv].min()), 3), "median_moving": round(float(np.median(sp[mv])), 3),
                  "min_all": round(float(sp.min()), 3)},
    "joints": {names[i]: {"peak_tau_of_limit": round(float(tau[:, i].max()), 2),
                          "time_at_limit_pct": round(100 * float((tau[:, i] > 0.98).mean()), 2),
                          "p99_tau_of_limit": round(float(np.percentile(tau[:, i], 99)), 2),
                          "peak_speed_rad_s": round(float(qd[:, i].max()), 1),
                          "motor_rated_rad_s": LIM[names[i]][0], "motor_no_load_rad_s": LIM[names[i]][1],
                          "time_over_rated_pct": round(100 * float((qd[:, i] > LIM[names[i]][0]).mean()), 2),
                          "time_over_no_load_pct": (round(100 * float((qd[:, i] > LIM[names[i]][1]).mean()), 2)
                                                    if LIM[names[i]][1] else None)} for i in leg},
}
print(json.dumps(out, indent=1))
(RUN / "gait_stats.json").write_text(json.dumps(out, indent=2))
