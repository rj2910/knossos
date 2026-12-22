# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = [
#   "mujoco==4.1.0", "mujoco-mjx==4.1.0", "brax @ git+https://github.com/google/brax@e92ec419b7c03679733dd6d4f0a62ce9caa41125",
#   "jax==0.12.1", "numpy", "imageio[ffmpeg]", "pillow", "matplotlib",
# ]
# ///
"""Demand capture: what a trained skill asks of every leg motor (plan section 8, phase 4; input of phase 5's sizing).

    uv run demand.py runs/<run> [--full] [--no-video]
    uv run demand.py runs/<run> --bus-voltage 40 --margin 0.15 --tag 40v     # on the real motors, pack nearly empty

Runs the policy in plain MuJoCo (CPU) on the training model, or with --full on the robot's full collision model, and
logs torque and speed at every physics step. Ankle pitch and roll are turned into the two crank motors with the spec's
linkage (engine/ankle/rsu.py). The policy ran with relaxed limits, so a demand above a motor's real limit is a finding,
not an error. Writes into the run folder:
  demand.json   did the skill work, and per motor: peak and RMS torque, peak speed and power, and how far the worst
                moment is outside the motor's torque-speed line
  demand.npz    the full traces (t, motor_torque, motor_speed, joint torque, speed and angle, ground force, pelvis)

Torque-speed line: the catalog's `torque_speed` points where there are any (X12-320, 48 V); for the others straight lines
through (0, peak), (rated speed, rated torque) and (no-load speed, 0): an assumption, no curve is published.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import jax
import mujoco
import numpy as np

from motors import MotorLimits, limited_torque, line_points
from robot import REPO_ROOT, build, load_config
from sim2sim import Runner, full_model, load_policy
from skills import fall_command, make_task

sys.path.insert(0, str(REPO_ROOT / "engine" / "ankle"))
import rsu  # noqa: E402

LEG = ("hip_yaw", "hip_roll", "hip_pitch", "knee")
G = 9.81
DROP_LIMIT_BW = 5.0  # a drop passes up to this ground force, body weights averaged over 20 ms (user's decision, 2026-12-18)
JUMP_LIMIT_BW = 5.0  # and so does a jump's landing (2026-12-19)


def script(skill: str, kind: str, period: float, jump_m: float = 0.25, drop_s: float = 4.0):
    """[(seconds, command)]: what the robot is asked to do."""
    if kind == "jump":
        return [(period, (0.0, 0, 0))] + [(period, (jump_m, 0, 0))] * 4
    if kind == "drop":
        return [(drop_s, (0, 0, 0))]
    top = 1.5 if skill == "run" else 1.0
    return [(2, (0, 0, 0)), (3, (top / 2, 0, 0)), (10, (top, 0, 0)), (2, (0, 0, 0))]


def motor_line(a: dict, speed):
    """Torque available (N m) at |speed| (rad/s) on the actuator's torque-speed line."""
    x, y = np.array(line_points(a), float).T
    return np.interp(np.abs(speed), x * 2 * math.pi / 60, y)


def bearing_loads(m, d, joints):
    """Per joint: force along the joint axis (N, signed), force across it (N) and tilting moment (N m) that the parent puts on
    the child link, at the joint's anchor. Includes the motor's own mass on whichever side the model has it."""
    mujoco.mj_rnePostConstraint(m, d)
    out = []
    for j in joints:
        b = m.jnt_bodyid[j]
        moment, force = d.cfrc_int[b][:3], d.cfrc_int[b][3:]   # at the tree's centre of mass, world axes
        moment = moment + np.cross(d.subtree_com[m.body_rootid[b]] - d.xanchor[j], force)
        ax = d.xaxis[j]
        along = float(force @ ax)
        out.append((along, float(np.linalg.norm(force - along * ax)), float(np.linalg.norm(moment - (moment @ ax) * ax))))
    return out


def capture(run: Path, full: bool = False, video: bool = True, drop_m: float = 0.30,
            jump_m: float = 0.25, drop_s: float = 4.0, bus_voltage: float | None = None, margin: float = 0.0, tag: str = "",
            mass_kg: float | None = None, bearings: bool = False) -> dict:
    run = Path(run)
    meta = json.loads((run / "run.json").read_text())
    cfg = load_config(meta["robot_config"])
    skill, kind = meta.get("skill") or "walk", meta.get("kind", "joystick")
    _, task = make_task({"kind": kind, **meta["task"]})
    if bus_voltage:                                         # the real motors, whatever the policy was trained on
        task.effort_scale = task.velocity_scale = 1.0
        task.motor_limits, task.bus_voltage, task.torque_margin = True, bus_voltage, margin
    robot = build(cfg)
    na = len(robot.policy_idx)
    policy, _ = load_policy(run, {"state": (3 * na + 11,), "privileged_state": (3 * na + 19 + len(robot.joint_names),)}, na)

    dt, h = cfg["model"]["ctrl_dt"], 0.002 if full else cfg["model"]["timestep"]
    if full:
        m = full_model(robot, cfg, h, False, None)
    else:
        m = build(cfg).model
        m.actuator_ctrlrange[:] *= task.effort_scale
    motors_real = MotorLimits(robot, task.bus_voltage, task.torque_margin, task.ankle_crank_cap_nm) if task.motor_limits else None
    if motors_real is not None and not full:
        m.actuator_ctrlrange[motors_real.legs] = [-1e4, 1e4]
    if mass_kg:                                             # the sim leaves out the spec's fasteners, bearings and wiring
        s = mass_kg / float(m.body_mass.sum())
        m.body_mass[:] *= s
        m.body_inertia[:] *= s
        mujoco.mj_setConst(m, mujoco.MjData(m))
    strength = np.ones(len(robot.joint_names))
    direct = [f"{j}_{s}" for s in ("left", "right") for j in LEG]
    direct_id = [m.joint(n).id for n in direct]
    r = Runner(robot, meta["task"], policy, m, int(round(dt / h)))
    d = r.d
    r.reset()
    if kind == "drop":
        d.qpos[2] += drop_m
        mujoco.mj_forward(m, d)
    r.phase = np.array([0.0, 0.5])
    eff, vmax = robot.effort * task.effort_scale, robot.velocity * task.velocity_scale
    weight = float(m.body_subtreemass[r.root]) * G
    com0 = float(d.subtree_com[r.root][2]) - (drop_m if kind == "drop" else 0.0)
    out = {k: [] for k in ("t", "tau", "qd", "q", "grf", "root_z", "com_z", "foot_z", "vx", "cmd", "bear")}
    qposes, fell, t, rng = [], False, 0.0, jax.random.PRNGKey(0)
    for secs, cmd in script(skill, kind, getattr(task, "period_s", 0.0), jump_m, drop_s):
        cmd = np.array(cmd, dtype=np.float32)
        for _ in range(int(round(secs / dt))):
            rng, k = jax.random.split(rng)
            if kind == "drop" and task.sees_height:
                cmd = fall_command((d.xpos[r.feet, 2] - r.foot_z0).min(), d.qvel[2], np).astype(np.float32)
            a = np.clip(np.asarray(policy(r.obs(cmd), k)[0]), -1.0, 1.0)
            target = r.q0.copy()
            target[r.pol] += task.action_scale * a
            for _ in range(r.n_sub):
                q, qd = d.qpos[r.qadr].copy(), d.qvel[r.vadr].copy()
                tau = limited_torque(r.kp * (target - q) - r.kd * qd, q, qd, eff, vmax, motors_real, strength)
                d.ctrl[r.act] = tau
                for (qa, va), v in zip(r.others, r.others_q):
                    d.qpos[qa], d.qvel[va] = v, 0.0
                mujoco.mj_step(m, d)
                if bearings:
                    out["bear"].append(bearing_loads(m, d, direct_id))
                force, f6 = 0.0, np.zeros(6)
                for i, c in enumerate(d.contact[: d.ncon]):
                    if 0 in (m.geom_bodyid[c.geom1], m.geom_bodyid[c.geom2]):
                        mujoco.mj_contactForce(m, d, i, f6)
                        force += abs(c.frame[2]) * f6[0]
                t += h
                R = d.xmat[r.root].reshape(3, 3)
                for key, v in (("t", t), ("tau", tau), ("qd", qd), ("q", q), ("grf", force / weight), ("root_z", d.qpos[2]),
                               ("com_z", d.subtree_com[r.root][2] - com0), ("foot_z", (d.xpos[r.feet, 2] - r.foot_z0).min()),
                               ("vx", (R.T @ d.qvel[:3])[0]), ("cmd", cmd[0])):
                    out[key].append(v)
            r.phase = np.mod(r.phase + dt * task.gait_hz, 1.0)
            r.last_act = a
            qposes.append(d.qpos.copy())
            up = R.T @ np.array([0, 0, -1.0])
            if d.qpos[2] < cfg["model"]["fall_height"] or up[2] > -task.max_tilt_cos or not np.all(np.isfinite(d.qpos)):
                fell = True
                break
        if fell:
            break
    log = {k: np.array(v) for k, v in out.items()}

    # Joints -> motors.
    spec = json.loads((REPO_ROOT / cfg["source"]["spec"]).read_text())
    catalog = {a["id"]: a for a in json.loads((REPO_ROOT / "actuators" / "catalog.json").read_text())["actuators"]}
    actuator = {j["name"]: j.get("actuator") for j in spec["joints"]}
    col = {n: i for i, n in enumerate(robot.joint_names)}
    motors, ids = {}, {}
    for s in ("left", "right"):
        for j in LEG:
            n = f"{j}_{s}"
            motors[n], ids[n] = (log["tau"][:, col[n]], log["qd"][:, col[n]]), actuator[n]
    for tr in spec.get("transmissions", []):
        ank, nr, np_ = rsu.from_transmission(tr), tr["joints"]["roll"], tr["joints"]["pitch"]
        T, W = np.zeros((len(log["t"]), 2)), np.zeros((len(log["t"]), 2))
        lim = [m.jnt_range[m.joint(n).id] for n in (nr, np_)]
        for i in range(len(log["t"])):
            ro, pi = (float(np.clip(log["q"][i, col[n]], *l)) for n, l in zip((nr, np_), lim))  # soft stops overshoot
            J = np.array(ank.jacobian(ro, pi))
            W[i] = J @ [log["qd"][i, col[nr]], log["qd"][i, col[np_]]]
            T[i] = np.linalg.solve(J.T, [log["tau"][i, col[nr]], log["tau"][i, col[np_]]])
        for i, leg in enumerate(tr["legs"]):
            motors[leg["motor_joint"]], ids[leg["motor_joint"]] = (T[:, i], W[:, i]), leg["actuator"]

    active = np.abs(log["cmd"]) > 0 if kind != "drop" else np.ones(len(log["t"]), bool)
    if not active.any():
        active[:] = True
    rows = {}
    for n, (tau, w) in motors.items():
        a = catalog[ids[n]]
        tau, w = tau[active], w[active]
        push = tau * w > 0                                  # braking isn't limited by the back-EMF line
        use = np.abs(tau) / np.where(push, np.maximum(motor_line(a, w), 1e-3), a["peak_torque_nm"])
        rms = float(np.sqrt(np.mean(tau ** 2)))
        rows[n] = {"actuator": ids[n], "peak_torque_nm": round(float(np.abs(tau).max()), 1),
                   "peak_of_limit": round(float(np.abs(tau).max()) / a["peak_torque_nm"], 2),
                   "rms_torque_nm": round(rms, 1), "rms_of_rated": round(rms / a["rated_torque_nm"], 2),
                   "peak_speed_rad_s": round(float(np.abs(w).max()), 1),
                   "speed_of_rated": round(float(np.abs(w).max()) / (a["rated_speed_rpm"] * 2 * math.pi / 60), 2),
                   "peak_power_w": round(float((tau * w).max())),
                   "time_outside_line": round(float(np.mean(use > 1.0)), 4)}
    result = {"fell": fell, "seconds": round(float(log["t"][-1]), 2), "peak_ground_force_bw": round(float(log["grf"].max()), 2)}
    if kind == "jump":
        n = int(round(task.period_s / h))
        rise, lift = [], []
        for i in range(1, 5):
            c = slice(i * n, (i + 1) * n)
            if len(log["t"]) >= (i + 1) * n:
                # The flight is the longest stretch without ground contact: dropping into the crouch can unload the feet too.
                edge = np.flatnonzero(np.diff(np.r_[0, (log["grf"][c] < 1e-6).astype(int), 0]))
                s, e = max(zip(edge[::2], edge[1::2]), key=lambda r: r[1] - r[0], default=(0, 1))
                rise.append(float(log["com_z"][c][s:e].max() - log["com_z"][c][s]))
                lift.append(float(log["foot_z"][c].max()))
        n20 = int(round(0.02 / h))
        landing = round(float(np.convolve(log["grf"], np.ones(n20) / n20, "valid").max()), 2)
        result.update(peak_ground_force_20ms_bw=landing, limit_20ms_bw=JUMP_LIMIT_BW, high_enough=len(rise) == 4 and min(rise) >= 0.9 * 0.25)
        result.update(jumps=len(rise), com_rise_m=[round(x, 3) for x in rise], feet_lift_m=[round(x, 3) for x in lift],
                      worked=not fell and result["high_enough"] and landing <= JUMP_LIMIT_BW)
    elif kind == "drop":
        # Staying up isn't enough: the landing must also be soft. The peak of a single step is mostly the foot's first tap.
        n = int(round(0.02 / h))
        result.update(peak_ground_force_20ms_bw=round(float(np.convolve(log["grf"], np.ones(n) / n, "valid").max()), 2))
        result.update(drop_m=drop_m, limit_20ms_bw=DROP_LIMIT_BW,
                      worked=not fell and result["peak_ground_force_20ms_bw"] <= DROP_LIMIT_BW)
    else:
        top = log["cmd"] == log["cmd"].max()
        top &= log["t"] > log["t"][top][0] + 2.0            # after 2 s at full speed
        v = float(log["vx"][top].mean()) if top.any() else 0.0
        air = float((log["grf"][top] < 1e-6).mean()) if top.any() else 0.0
        result.update(target_m_s=float(log["cmd"].max()), speed_m_s=round(v, 2), flight_share=round(air, 3),
                      worked=not fell and v >= 0.9 * float(log["cmd"].max()) and (skill != "run" or air > 0.02))
    report = {"skill": skill, "kind": kind, "model": "full" if full else "training", "effort_scale": task.effort_scale,
              "velocity_scale": task.velocity_scale,
              "motor_limits": task.motor_limits, "bus_voltage": task.bus_voltage, "torque_margin": task.torque_margin, "mass_kg": round(weight / G, 1), "result": result, "motors": rows}
    stem = ("demand_full" if full else "demand") + (f"_{tag}" if tag else "")
    (run / f"{stem}.json").write_text(json.dumps(report, indent=1))
    names = list(motors)
    np.savez_compressed(run / f"{stem}.npz", t=log["t"], motors=names, joints=robot.joint_names,
                        motor_torque=np.stack([motors[n][0] for n in names], 1),
                        motor_speed=np.stack([motors[n][1] for n in names], 1),
                        joint_torque=log["tau"], joint_speed=log["qd"], joint_angle=log["q"], grf_bw=log["grf"],
                        root_z=log["root_z"], com_z=log["com_z"], vx=log["vx"], cmd=log["cmd"],
                        meta=json.dumps({k: v for k, v in report.items() if k != "motors"}),
                        **({"bearing_joints": direct, "bearing_load": log["bear"]} if bearings else {}))
    print(f"{skill}: {'worked' if result['worked'] else 'DID NOT WORK'} {json.dumps(result)}")
    print(f"{'motor':18s} {'peak N m':>9s} {'of limit':>8s} {'RMS':>6s} {'of rated':>8s} {'rad/s':>6s} {'of rated':>8s} {'W':>6s} {'outside':>8s}")
    for n, x in rows.items():
        print(f"{n:18s} {x['peak_torque_nm']:9.1f} {x['peak_of_limit']:8.2f} {x['rms_torque_nm']:6.1f} {x['rms_of_rated']:8.2f} "
              f"{x['peak_speed_rad_s']:6.1f} {x['speed_of_rated']:8.2f} {x['peak_power_w']:6d} {x['time_outside_line']:8.1%}")
    if video and not full and kind != "joystick":
        try:
            from evaluate import render
            render(run, cfg, np.array(qposes), ctrl_dt=dt)
        except Exception as e:  # no GL on this machine
            print("no video:", repr(e))
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run", type=Path)
    ap.add_argument("--full", action="store_true", help="the robot's full collision model at 500 Hz")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--jump-m", type=float, default=0.25, help="jump: the height asked for")
    ap.add_argument("--drop-s", type=float, default=4.0, help="drop: how long to watch, standing after the landing")
    ap.add_argument("--bus-voltage", type=float, help="run on the real motors (motors.py) at this voltage")
    ap.add_argument("--margin", type=float, default=0.0, help="with --bus-voltage: torque kept in hand, 0.15 = 15 %%")
    ap.add_argument("--tag", default="", help="suffix of the output files")
    ap.add_argument("--mass-kg", type=float, help="scale every body so that the robot weighs this much (the spec's estimate)")
    ap.add_argument("--bearings", action="store_true", help="also log the loads on the hip and knee bearings")
    a = ap.parse_args()
    capture(a.run, full=a.full, video=not a.no_video, jump_m=a.jump_m, drop_s=a.drop_s, bus_voltage=a.bus_voltage,
            margin=a.margin, tag=a.tag, mass_kg=a.mass_kg, bearings=a.bearings)
