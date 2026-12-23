"""S3a's deploy checks on theseus's runtime (rj2910/theseus), the way S2's were done (S2 results README, "Deploy checks").

Run it with the Python of a theseus checkout's venv (`uv venv && uv pip install -e '.[test]'` there), ICARUS_ROOT set to
an icarus checkout at the tag knossos pins (inputs.lock.json):

    ICARUS_ROOT=<icarus> <theseus>/.venv/bin/python deploy_checks.py <export folder> <parity trace .npz> <out folder>

The export folder holds export_sim2real.py's policy.onnx and policy_contract.json; the trace is theseus's
tools/record_parity_trace.py run on the same policy (Brax, env.py's observation, the training model).

parity      theseus tests/test_parity.py's replay on this policy: each recorded state goes into the runtime in motor
            space, as the hardware gives it; the runtime builds the observation from the contract, runs the ONNX and
            sets targets. Observation, action and target differences against the record. -> parity.json
run_1.0     DAMPING -> READY_POSE (3 s) -> WALK, 10 s in all at vx 1.0 m/s, simulated motors with their torque-speed
            lines and the MIT frame, guard rule "each" (as theseus-sim). -> run_mujoco.json
topspeed    for each forward command, one 10 s and one 14 s run like run_1.0; steady speed is the extra distance of
            the 14 s run over the extra 4 s, so the start-up cancels out. -> topspeed.json
"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

EXPORT, TRACE, OUT = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
SPEEDS = (0.5, 1.0, 1.2, 1.5, 1.8, -0.5, -0.8)


def parity():
    from theseus import Mode, Operator, RobotMap, Runtime, load
    from theseus.policy import WalkPolicy
    from theseus.run_mujoco import REPO
    from theseus.safety import Readings, SafetyConfig
    z = np.load(TRACE)
    c = load(EXPORT)
    rm = RobotMap.load(c, REPO / "robots" / f"{c.data['robot']}.json")
    rt = Runtime(c, rm, walk=WalkPolicy(c), safety=SafetyConfig(policy_blend_s=0.0))
    names = [str(n) for n in z["joint_names"]]
    default = {n: float(rm.info[n]["default_position"]) for n in rm.joints}

    def readings(k):
        q = {**default, **dict(zip(names, z["q"][k]))}
        qd = {**{n: 0.0 for n in rm.joints}, **dict(zip(names, z["qd"][k]))}
        mq, mqd = rm.motor_from_joint(q, qd)
        t = float(z["t"][k])
        return Readings(t_imu=t, quat_wxyz=z["quat"][k], gyro=z["gyro"][k], t_motors=t, q=mq, qd=mqd)

    rt.tick(0.0, readings(0))
    rt.modes.mode = Mode.WALK
    rt.walk.reset(0.0)
    rt.walk_from, rt.t_skill = dict(rt.default), 0.0
    frames, actions, targets = [], [], []
    for k in range(len(z["t"])):
        rt.tick(float(z["t"][k]), readings(k), Operator(None, tuple(z["command"][k])))
        frames.append(rt.walk.history.buf[-1].copy())
        actions.append(rt.walk.last_action.copy())
        targets.append([dict(zip(rt.walk.names, rt.walk.targets))[n] for n in c.joint_names])
    frames, actions, targets = np.array(frames), np.array(actions), np.array(targets)
    scale = float(c.data["action"]["scale"])
    want = np.array(c.field("default_position")) + scale * np.clip(z["action"], -1, 1)
    return {"steps": len(z["t"]), "inferences": rt.stats["inferences"], "rejected": rt.stats["rejected"],
            "latched": rt.modes.latched, "commands": sorted({tuple(map(float, x)) for x in z["command"]}),
            "max_observation_diff": float(np.abs(frames - z["frame"]).max()),
            "observation_diff_first_5_steps": float(np.abs(frames - z["frame"])[:5].max()),
            "max_action_diff": float(np.abs(actions - z["action"]).max()),
            "max_target_diff_rad": float(np.abs(targets - want).max()),
            "pass": bool(np.abs(frames - z["frame"]).max() < 1e-5 and np.abs(actions - z["action"]).max() < 1e-4
                         and not rt.modes.latched)}


def walk(args):
    vx, seconds = args
    import theseus.run_mujoco as rmj
    rmj.course = lambda t_walk: (lambda t: (vx, 0.0, 0.0))
    r = rmj.run(EXPORT, seconds=seconds, rule="each")
    return vx, seconds, r


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    p = parity()
    (OUT / "parity.json").write_text(json.dumps(p, indent=1) + "\n")
    print("parity", {k: v for k, v in p.items() if k != "commands"})
    jobs = [(1.0, 10.0)] + [(v, s) for v in SPEEDS for s in (10.0, 14.0)]
    with ProcessPoolExecutor(4) as ex:
        res = {(v, s): r for v, s, r in ex.map(walk, jobs)}
    run = res[(1.0, 10.0)]
    keep = ("seconds", "final_mode", "latched", "transitions", "stats", "guards", "watchdog_trips", "motor_line_cuts",
            "frame_clamps_in_motor", "gains_cut", "actual_crank_peak_nm", "actual_crank_over_cap_motor_steps",
            "actual_both_cranks_over_cap_steps", "max_crank_speed_rad_s", "min_base_z", "distance_x")
    (OUT / "run_mujoco.json").write_text(json.dumps({"command_vx": 1.0, **{k: run[k] for k in keep}}, indent=1) + "\n")
    print("run 1.0 m/s 10 s:", run["final_mode"], run["latched"], run["distance_x"], "m")
    top = {}
    for v in SPEEDS:
        a, b = res[(v, 10.0)], res[(v, 14.0)]
        top[str(v)] = {"steady_vx_m_s": round((b["distance_x"] - a["distance_x"]) / 4.0, 3),
                       "final_mode": b["final_mode"], "latched": a["latched"] + b["latched"],
                       "min_base_z": min(a["min_base_z"], b["min_base_z"]),
                       "commands_clipped": b["stats"]["commands_clipped"],
                       "crank_peak_nm": b["actual_crank_peak_nm"],
                       "guard_pushoff_cuts": {k: g["cuts"]["pushoff"] for k, g in b["guards"].items() if k.startswith("ankle")}}
        print(f"top speed {v:+.1f}: {top[str(v)]}")
    (OUT / "topspeed.json").write_text(json.dumps(top, indent=1) + "\n")


if __name__ == "__main__":
    main()
