# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = [
#   "mujoco==4.1.0", "mujoco-mjx==4.1.0", "brax @ git+https://github.com/google/brax@e92ec419b7c03679733dd6d4f0a62ce9caa41125",
#   "jax==0.12.1", "numpy",
# ]
# ///
"""Hardware-side checks of a trained walking policy on the full robot model (plain MuJoCo, CPU).

    uv run walk_checks.py push  <run folder> --robot robots/<name>.toml [--jobs 6]
    uv run walk_checks.py ankle <run folder> --robot robots/<name>.toml

push   The planned walker's push test (sim/walk_zmp.py `test`, handoff/streamlined/HANDOFF.md), on the policy: walk at
       a held speed, push the pelvis for 0.1 s with 100 / 200 / 300 N from the front, back, left and right (in the
       robot's own heading), at two moments half a gait cycle apart, at six weights from 46.0 to 47.2 kg. A run
       counts if the robot is still up 4.6 s after the push (sim2sim's fall test). Writes <run>/push_test.json.
ankle  evaluate.py's scripted 21 s course; each parallel ankle's virtual pitch/roll motion and torque is mapped to its
       two crank motors through the RSU Jacobian (engine/ankle/rsu.py, the spec's `rsu_ankle` transmissions):
       alpha_dot = J q_dot, tau_motor = J^-T tau_joint. Compared with the motor's peak, the push-off cap of half
       of peak (HANDOFF.md open item 1), rated torque and rated / no-load speed. Writes <run>/ankle_cranks.json.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent

SPEEDS = (0.25, 0.33, 0.50, 0.67, 1.00)
FORCES = (100, 200, 300)
SIDES = {"front": (1, 0), "back": (-1, 0), "left": (0, 1), "right": (0, -1)}  # direction of the force, robot frame
MASSES = (46.0, 46.24, 46.48, 46.72, 46.96, 47.2)
PUSH_AT, PUSH_S, AFTER_S = 4.0, 0.1, 4.6
# Streamlined humanoid's shin with both ankle crank motors at 105 N.m together, 7075-T6 at yield: (factor, crank torque N.m)
# (docs/plans/STREAMLINED_HUMANOID_PLAN.md, "Motor rings finished"; handoff/streamlined/HANDOFF.md open item 1). The torque is
# stored with it so that a corrected catalog peak (X8-120: 105 -> 120 N.m) does not change the reference load.
SHIN_FOS_STALL = {"humanoid_streamlined": (0.9, 105.0)}
# Push-off cap per ankle crank motor, N.m. Robots not listed use half of the catalog peak. The streamlined cap stays at 52.5,
# the earlier half-of-105 figure, now about 44 % of the X8-120's corrected 120 N.m peak (owner, 22 Dec).
CRANK_CAP_NM = {"humanoid_streamlined": 52.5}


def _setup(run: Path, robot_file: str):
    import sim2sim
    from robot import build, load_config
    cfg = load_config(robot_file)
    robot = build(cfg, for_training=True)
    task = json.loads((run / "run.json").read_text())["task"]
    n = len(robot.policy_idx)
    obs_size = {"state": ((n * 3 + 11) * int(task.get("obs_history", 1)),), "privileged_state": (n * 3 + 11 + 3 + 1 + 2 + 2 + len(robot.joint_names),)}
    policy, _ = sim2sim.load_policy(run, obs_size, n)
    return sim2sim, cfg, robot, task, policy


def _push_one_mass(args):
    run, robot_file, mass = args
    import jax
    import mujoco
    from robot import scale_to_mass
    sim2sim, cfg, robot, task, policy = _setup(Path(run), robot_file)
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
                d.ctrl[r.act] = np.clip(r.kp * (q_tgt - q) - r.kd * qd, -r.eff, r.eff)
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
    return [dict(mass_kg=mass, speed=v, force_n=f, side=s, at_s=round(at, 3), fell_at=fell_at[i])
            for i, (v, f, s, at) in enumerate(cases)]


def push(run: Path, robot_file: str, jobs: int):
    with ProcessPoolExecutor(jobs, mp_context=get_context("spawn")) as ex:
        rows = [r for part in ex.map(_push_one_mass, [(str(run), robot_file, mk) for mk in MASSES]) for r in part]
    table = {}
    for r in rows:
        k = (r["speed"], r["force_n"])
        up, n = table.get(k, (0, 0))
        table[k] = (up + (r["fell_at"] is None), n + 1)
    print("stayed up, share of runs (6 weights x 4 sides x 2 moments for pushes; 6 weights undisturbed)")
    print("force    " + "  ".join(f"{v:5.2f} m/s" for v in SPEEDS))
    summary = {}
    for f in (0, *FORCES):
        cells = []
        for v in SPEEDS:
            up, n = table[(v, f)]
            summary[f"{f} N @ {v:.2f} m/s"] = {"stayed_up": up, "runs": n, "share": round(up / n, 3)}
            cells.append(f"{100 * up / n:5.0f} %  ")
        print(f"{('none' if not f else f'{f} N'):8s} " + "  ".join(cells))
    by_side = {}
    for r in rows:
        if r["force_n"] == 200 and r["speed"] == 0.5:
            up, n = by_side.get(r["side"], (0, 0))
            by_side[r["side"]] = (up + (r["fell_at"] is None), n + 1)
    print("200 N at 0.50 m/s by side: " + ", ".join(f"{s} {u}/{n}" for s, (u, n) in by_side.items()))
    out = {"protocol": {"speeds_mps": SPEEDS, "forces_n": FORCES, "sides": list(SIDES), "push_s": PUSH_S,
                        "push_at_s": [PUSH_AT, "and half a gait cycle later"], "after_s": AFTER_S,
                        "masses_kg": MASSES, "model": "full scene.xml, 500 Hz"},
           "summary": summary, "runs": rows}
    (run / "push_test.json").write_text(json.dumps(out, indent=1))
    print(f"wrote {run / 'push_test.json'}")


def ankle(run: Path, robot_file: str):
    import mujoco
    sim2sim, cfg, robot, task, policy = _setup(run, robot_file)
    sys.path.insert(0, str(HERE.parents[1] / "engine" / "ankle"))
    import rsu
    spec = json.loads((HERE.parents[1] / cfg["source"]["spec"]).read_text()) if "source" in cfg else None
    if spec is None:
        from robot import REPO_ROOT
        spec = json.loads((REPO_ROOT / "spec" / "examples" / f"{cfg['name']}.robot.json").read_text())
    catalog = {a["id"]: a for a in _catalog()}
    ankles = [t for t in spec["transmissions"] if t["type"] == "rsu_ankle" and t["joints"]["pitch"].startswith("ankle")]
    dt, ts = cfg["model"]["ctrl_dt"], 0.002
    m = sim2sim.full_model(robot, cfg, ts, False, None)
    r = sim2sim.Runner(robot, task, policy, m, int(round(dt / ts)))
    jid = {n: i for i, n in enumerate(robot.joint_names)}
    rec = {t["name"]: {"q": [], "qd": [], "tau": []} for t in ankles}
    real_step = mujoco.mj_step

    def step(mm, d):
        real_step(mm, d)
        for t in ankles:
            ir, ip = jid[t["joints"]["roll"]], jid[t["joints"]["pitch"]]
            q, qd = d.qpos[r.qadr], d.qvel[r.vadr]
            rec[t["name"]]["q"].append((q[ir], q[ip]))
            rec[t["name"]]["qd"].append((qd[ir], qd[ip]))
            rec[t["name"]]["tau"].append((d.ctrl[r.act[ir]], d.ctrl[r.act[ip]]))

    mujoco.mj_step = step
    try:
        res = r.run(dt=dt, gait_hz=task["gait_hz"], scale=task["action_scale"], fall_h=cfg["model"]["fall_height"],
                    tilt_cos=task["max_tilt_cos"])
    finally:
        mujoco.mj_step = real_step
    out = {"fell": res["fell"], "seconds": res["seconds"], "ankles": {}}
    print(f"21 s course on the full model: {'FELL' if res['fell'] else 'no fall'}")
    for t in ankles:
        ank = rsu.from_transmission(t)
        q, qd, tau = (np.array(rec[t["name"]][k]) for k in ("q", "qd", "tau"))
        speed, torque = np.zeros((len(q), 2)), np.zeros((len(q), 2))
        for k in range(len(q)):
            J = np.array(ank.jacobian(float(q[k, 0]), float(q[k, 1])))
            speed[k] = J @ qd[k]
            torque[k] = ank.motor_torques(float(q[k, 0]), float(q[k, 1]), float(tau[k, 0]), float(tau[k, 1]))
        legs = {}
        for i, leg in enumerate(t["legs"]):
            a = catalog[leg["actuator"]]
            peak, rated = a["peak_torque_nm"], a.get("rated_torque_nm", a["peak_torque_nm"])
            cap = CRANK_CAP_NM.get(cfg["name"], peak / 2)
            w_rated = a["rated_speed_rpm"] * 2 * math.pi / 60
            w_nl = _no_load_rpm(a) * 2 * math.pi / 60 if _no_load_rpm(a) else None
            T, W = np.abs(torque[:, i]), np.abs(speed[:, i])
            legs[leg["motor_joint"]] = {
                "motor": leg["actuator"], "peak_nm": peak, "cap_nm": cap, "rated_nm": rated,
                "torque_peak_nm": round(float(T.max()), 1), "torque_p99_nm": round(float(np.percentile(T, 99)), 1),
                "torque_rms_nm": round(float(np.sqrt(np.mean(T ** 2))), 1),
                "time_over_cap_pct": round(100 * float((T > cap).mean()), 2),
                "time_over_rated_pct": round(100 * float((T > rated).mean()), 2),
                "speed_peak_rad_s": round(float(W.max()), 2), "rated_rad_s": round(w_rated, 2),
                "no_load_rad_s": round(w_nl, 2) if w_nl else None,
                "time_over_rated_speed_pct": round(100 * float((W > w_rated).mean()), 2),
            }
            g = legs[leg["motor_joint"]]
            print(f"  {leg['motor_joint']:14s} torque peak {g['torque_peak_nm']:6.1f}  p99 {g['torque_p99_nm']:5.1f}  "
                  f"rms {g['torque_rms_nm']:5.1f} N m (cap {cap:.1f}, rated {rated}, peak {peak}); over cap "
                  f"{g['time_over_cap_pct']} %   speed peak {g['speed_peak_rad_s']:5.2f} rad/s (rated {g['rated_rad_s']}, "
                  f"no-load {g['no_load_rad_s']})")
        # The shin overload in HANDOFF.md is both motors pulling hard together, so count that separately.
        caps = np.array([CRANK_CAP_NM.get(cfg["name"], catalog[leg["actuator"]]["peak_torque_nm"] / 2) for leg in t["legs"]])
        both = np.all(np.abs(torque) > caps, axis=1)
        both_min = np.min(np.abs(torque) / caps, axis=1)
        # The shin carries the ankle's pitch moment, so its load is the pitch torque as a share of the pitch torque both
        # cranks give at peak in the same pose (J^T (peak, peak)). One crank far over the cap with the other under it
        # can load the shin more than "both over the cap" suggests. SHIN_FOS_STALL: the shin's stress result at that load.
        fos, ref = SHIN_FOS_STALL.get(cfg["name"], (None, None))
        peaks = np.full(len(t["legs"]), ref, float) if ref else \
            np.array([catalog[leg["actuator"]]["peak_torque_nm"] for leg in t["legs"]], float)
        stall = np.array([abs((np.array(ank.jacobian(float(q[k, 0]), float(q[k, 1]))).T @ peaks)[1]) for k in range(len(q))])
        share = np.abs(tau[:, 1]) / stall
        out["ankles"][t["name"]] = {"virtual_peak_nm": {"roll": round(float(np.abs(tau[:, 0]).max()), 1),
                                                        "pitch": round(float(np.abs(tau[:, 1]).max()), 1)},
                                    "both_over_cap_pct": round(100 * float(both.mean()), 3),
                                    "both_peak_of_cap": round(float(both_min.max()), 2),
                                    "shin_load_of_stall_peak": round(float(share.max()), 3),
                                    "shin_load_of_stall_p99": round(float(np.percentile(share, 99)), 3),
                                    "shin_fos_est": round(fos / float(share.max()), 2) if fos else None,
                                    "motors": legs}
        print(f"  {t['name']}: both motors over the cap together {100 * float(both.mean()):.3f} % of the time; "
              f"the weaker of the two peaks at {float(both_min.max()):.2f} x cap")
        print(f"  {t['name']}: shin load peaks at {float(share.max()):.2f} of both cranks at the reference torque"
              + (f", so the shin is at about {fos / float(share.max()):.1f}x (linear from {fos}x at that load)" if fos else ""))
    (run / "ankle_cranks.json").write_text(json.dumps(out, indent=2))
    print(f"wrote {run / 'ankle_cranks.json'}")


def _catalog():
    c = json.loads((HERE.parents[1] / "actuators" / "catalog.json").read_text())
    items = c if isinstance(c, list) else c.get("actuators", c)
    return list(items.values()) if isinstance(items, dict) else items


def _no_load_rpm(a: dict):
    """The catalog keeps no-load speed in its notes ('no-load 158 rpm') for some motors."""
    import re
    hit = re.search(r"no-load (\d+) rpm", a.get("notes", ""))
    return int(hit.group(1)) if hit else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("check", choices=["push", "ankle"])
    ap.add_argument("run", type=Path)
    ap.add_argument("--robot", required=True)
    ap.add_argument("--jobs", type=int, default=6)
    a = ap.parse_args()
    if a.check == "push":
        push(a.run, a.robot, a.jobs)
    else:
        ankle(a.run, a.robot)


if __name__ == "__main__":
    sys.path.insert(0, str(HERE))
    main()
