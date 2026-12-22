# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = [
#   "mujoco==4.1.0", "mujoco-mjx==4.1.0", "brax @ git+https://github.com/google/brax@e92ec419b7c03679733dd6d4f0a62ce9caa41125",
#   "jax==0.12.1", "numpy", "onnx>=1.17", "onnxruntime>=1.20",
# ]
# ///
"""Export a trained policy for deployment: policy.onnx plus policy_contract.json (K1 lesson 2).

    uv run export_policy.py runs/<run>                  # policy_latest.params -> runs/<run>/export/
    uv run export_policy.py runs/<run> --params policy_000100000000.params --out some/folder

policy.onnx       one float32 input `obs` [1, obs_size], one float32 output `action` [1, n_joints] in [-1, 1].
                  The observation normaliser is folded in; the output is the deterministic action (tanh of the mean),
                  exactly what evaluate.py and sim2sim.py apply.
policy_contract.json
                  everything a runtime needs to build the input and use the output, at full float64 precision: the
                  policy's joints by name in policy order, each with default angle, kp, kd, torque limit, speed limit,
                  position limits and armature; the joints the policy does not drive (held at their default by PD);
                  control and physics rates; the action mapping (target = default + action_scale * action); the
                  observation layout term by term with scales and the history length; training's fall limits; the
                  sensors the policy assumes; the ONNX file's sha256.

The export is checked before anything is written: the ONNX graph and Brax's own inference function must agree on
256 random observations to 1e-5. deploy/contract.py loads both files and checks them against each other.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
CONTRACT_FORMAT = "daedalus.policy_contract"
CONTRACT_VERSION = 1


# --------------------------------------------------------------------------- observation layout

def observation_terms(task: dict, n: int) -> list[dict]:
    """One frame of the actor observation, in env.Joystick._obs order. Each value enters as (raw - offset) * scale."""
    kind = task.get("kind", "joystick")
    if task.get("sees_height"):
        cmd = {"name": "fall_command", "size": 3, "scale": 1.0,
               "meaning": "[lower foot height above the floor (m, >= 0), pelvis vertical speed (m/s), 0]"}
    elif kind == "jump":
        cmd = {"name": "jump_command", "size": 3, "scale": 1.0,
               "meaning": "[commanded rise of the pelvis (m), 0, 0]; 0 means stand"}
    else:
        cmd = {"name": "velocity_command", "size": 3, "scale": 1.0,
               "meaning": "[vx (m/s), vy (m/s), wz (rad/s)] in the heading frame",
               "ranges": {"vx": task.get("vx"), "vy": task.get("vy"), "wz": task.get("wz")}}
    return [
        {"name": "base_angular_velocity", "size": 3, "scale": 0.25, "frame": "root body", "unit": "rad/s",
         "source": "IMU gyro"},
        {"name": "projected_gravity", "size": 3, "scale": 1.0, "frame": "root body",
         "meaning": "unit gravity direction; [0, 0, -1] when upright", "source": "IMU orientation"},
        cmd,
        {"name": "joint_position", "size": n, "scale": 1.0, "offset": "default_position", "unit": "rad",
         "order": "joints"},
        {"name": "joint_velocity", "size": n, "scale": 0.05, "unit": "rad/s", "order": "joints"},
        {"name": "last_action", "size": n, "scale": 1.0, "meaning": "the previous output of this policy, clipped"},
        {"name": "gait_clock", "size": 2, "scale": 1.0, "meaning": "[sin(2 pi phase), cos(2 pi phase)]",
         "phase_rate_hz": task.get("gait_hz"), "phase_start": 0.0},
    ]


# --------------------------------------------------------------------------- Brax params -> numpy

def brax_policy_arrays(params, obs_key: str = "state"):
    """(mean, std, [(W, b), ...]) from a Brax PPO params tuple (normaliser, policy, value)."""
    norm, pol = params[0], params[1]
    mean, std = norm.mean, norm.std
    if isinstance(mean, dict):
        mean, std = mean[obs_key], std[obs_key]
    layers = pol["params"]
    names = sorted(layers, key=lambda k: int(k.split("_")[-1]))
    return (np.asarray(mean, np.float64), np.asarray(std, np.float64),
            [(np.asarray(layers[k]["kernel"], np.float64), np.asarray(layers[k]["bias"], np.float64)) for k in names])


def numpy_policy(obs, mean, std, layers, n_act):
    x = (obs - mean) / std
    for i, (w, b) in enumerate(layers):
        x = x @ w + b
        if i < len(layers) - 1:
            x = x / (1.0 + np.exp(-x))  # swish, Brax's default activation
    return np.tanh(x[..., :n_act])


def build_onnx(mean, std, layers, n_act):
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    f32 = lambda a: np.asarray(a, np.float32)  # noqa: E731
    inits = [numpy_helper.from_array(f32(mean), "obs_mean"), numpy_helper.from_array(f32(std), "obs_std")]
    nodes = [helper.make_node("Sub", ["obs", "obs_mean"], ["x_c"]), helper.make_node("Div", ["x_c", "obs_std"], ["h0"])]
    cur = "h0"
    for i, (w, b) in enumerate(layers):
        inits += [numpy_helper.from_array(f32(w), f"W{i}"), numpy_helper.from_array(f32(b), f"b{i}")]
        nodes += [helper.make_node("MatMul", [cur, f"W{i}"], [f"m{i}"]), helper.make_node("Add", [f"m{i}", f"b{i}"], [f"z{i}"])]
        if i < len(layers) - 1:
            nodes += [helper.make_node("Sigmoid", [f"z{i}"], [f"s{i}"]), helper.make_node("Mul", [f"z{i}", f"s{i}"], [f"h{i + 1}"])]
            cur = f"h{i + 1}"
        else:
            cur = f"z{i}"
    inits += [numpy_helper.from_array(np.array([0], np.int64), "sl_start"),
              numpy_helper.from_array(np.array([n_act], np.int64), "sl_end"),
              numpy_helper.from_array(np.array([1], np.int64), "sl_axis")]
    nodes += [helper.make_node("Slice", [cur, "sl_start", "sl_end", "sl_axis"], ["loc"]),
              helper.make_node("Tanh", ["loc"], ["action"])]
    graph = helper.make_graph(
        nodes, "daedalus_policy",
        [helper.make_tensor_value_info("obs", TensorProto.FLOAT, [1, len(mean)])],
        [helper.make_tensor_value_info("action", TensorProto.FLOAT, [1, n_act])], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], producer_name="daedalus-export")
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model


# --------------------------------------------------------------------------- contract

def make_contract(run: Path, meta: dict, robot, task: dict, onnx_sha: str, params_file: str, history: int) -> dict:
    m = robot.model
    n_all = len(robot.joint_names)
    pol = [int(i) for i in robot.policy_idx]

    def joint_entry(i):
        name = robot.joint_names[i]
        jid = m.joint(name).id
        v = float(robot.velocity[i]) * task.get("velocity_scale", 1.0)
        return {
            "name": name,
            "default_position": float(robot.default_q[i]),
            "kp": float(robot.kp[i]), "kd": float(robot.kd[i]),
            "effort_limit": float(robot.effort[i]) * task.get("effort_scale", 1.0),
            "velocity_limit": v if math.isfinite(v) else None,
            "position_limit": [float(x) for x in m.jnt_range[jid]] if m.jnt_limited[jid] else None,
            "armature": float(m.dof_armature[m.jnt_dofadr[jid]]),
        }

    terms = observation_terms(task, len(pol))
    frame = sum(t["size"] for t in terms)
    sensors = ["imu_gyro", "imu_orientation", "joint_position", "joint_velocity"]
    if task.get("sees_height"):
        sensors.append("foot_height_and_vertical_speed_estimate")
    cfg = robot.cfg
    return {
        "format": CONTRACT_FORMAT, "version": CONTRACT_VERSION,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "robot": cfg["name"], "skill": meta.get("skill"), "kind": meta.get("kind", "joystick"),
        "source": {"run": run.name, "params": params_file, "daedalus_commit": meta.get("daedalus_commit"),
                   "robot_config": Path(cfg["_path"]).name, "mjcf": cfg["source"].get("mjcf"),
                   "spec": cfg["source"].get("spec")},
        "onnx": {"file": "policy.onnx", "sha256": onnx_sha, "input": "obs", "output": "action",
                 "input_size": frame * history, "output_size": len(pol), "dtype": "float32",
                 "normaliser": "folded into the graph"},
        "timing": {"policy_dt": float(cfg["model"]["ctrl_dt"]), "physics_dt": float(cfg["model"]["timestep"]),
                   "pd": "joint-space PD at the physics rate: tau = clip(kp (target - q) - kd qd, +-effort_limit)"},
        "joints": [joint_entry(i) for i in pol],
        "held_joints": [joint_entry(i) for i in range(n_all) if i not in pol],
        "action": {"size": len(pol), "clip": [-1.0, 1.0], "scale": float(task["action_scale"]),
                   "target": "default_position + scale * clip(action)", "latency_trained_steps": [0, task.get("max_delay_steps", 0)]},
        "observation": {"frame_size": frame, "history": history, "size": frame * history,
                        "history_layout": "frames concatenated oldest first, newest last; at start every slot holds "
                                          "the first frame", "terms": terms},
        "limits_in_training": {"max_tilt_deg": math.degrees(math.acos(task.get("max_tilt_cos", 0.5))),
                               "fall_height_m": float(cfg["model"]["fall_height"]),
                               "motor_limits": bool(task.get("motor_limits")),
                               "bus_voltage": task.get("bus_voltage"), "torque_margin": task.get("torque_margin")},
        "sensors": sensors,
    }


# --------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--params", default="policy_latest.params")
    ap.add_argument("--out", type=Path, help="default: <run>/export")
    ap.add_argument("--robot", help="robot TOML (default: the one in run.json)")
    a = ap.parse_args()

    import jax
    import onnxruntime as ort
    from brax.io import model as brax_model
    from brax.training.acme import running_statistics
    from brax.training.agents.ppo import networks as ppo_networks

    from evaluate import network_factory
    from robot import build, load_config

    meta = json.loads((a.run / "run.json").read_text())
    cfg = load_config(a.robot or meta["robot_config"])
    robot = build(cfg)
    task = dict(meta["task"])
    task.setdefault("kind", meta.get("kind", "joystick"))
    history = int(task.get("obs_history", 1))
    n = len(robot.policy_idx)
    if meta.get("policy_joints") and meta["policy_joints"] != robot.policy_joint_names:
        sys.exit(f"policy joints in run.json differ from the robot file now: {meta['policy_joints']} vs "
                 f"{robot.policy_joint_names}")

    params = brax_model.load_params(str(a.run / a.params))
    mean, std, layers = brax_policy_arrays(params)
    frame = sum(t["size"] for t in observation_terms(task, n))
    if mean.shape[0] != frame * history:
        sys.exit(f"normaliser size {mean.shape[0]} != observation layout {frame} x history {history}")
    if layers[-1][0].shape[1] != 2 * n:
        sys.exit(f"policy output {layers[-1][0].shape[1]} != 2 x {n} joints")

    # Reference: Brax's own inference function, as evaluate.py builds it.
    obs_size = {"state": (frame * history,), "privileged_state": (int(np.asarray(params[0].mean["privileged_state"]).shape[0]),)} \
        if isinstance(params[0].mean, dict) else frame * history
    normalize = running_statistics.normalize if meta["ppo"].get("normalize_observations", True) else (lambda x, y: x)
    nets = network_factory(meta["ppo"])(obs_size, n, preprocess_observations_fn=normalize)
    infer = jax.jit(ppo_networks.make_inference_fn(nets)(params, deterministic=True))

    model = build_onnx(mean, std, layers, n)
    sess = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(0)
    worst_onnx = worst_np = 0.0
    for k in range(256):
        o = (mean + std * rng.normal(size=mean.shape) * (3.0 if k % 2 else 1.0)).astype(np.float32)
        ref = np.asarray(infer({"state": o[None], "privileged_state": np.zeros((1,) + obs_size["privileged_state"], np.float32)}
                               if isinstance(obs_size, dict) else o[None], jax.random.PRNGKey(0))[0])[0]
        got = sess.run(["action"], {"obs": o[None]})[0][0]
        worst_onnx = max(worst_onnx, float(np.max(np.abs(got - ref))))
        worst_np = max(worst_np, float(np.max(np.abs(numpy_policy(o.astype(np.float64), mean, std, layers, n) - ref))))
    print(f"ONNX vs Brax: max |diff| {worst_onnx:.2e}; numpy vs Brax {worst_np:.2e} (256 observations)")
    if worst_onnx > 1e-5:
        sys.exit("ONNX export does not match Brax inference; nothing written")

    out = a.out or a.run / "export"
    out.mkdir(parents=True, exist_ok=True)
    data = model.SerializeToString()
    (out / "policy.onnx").write_bytes(data)
    contract = make_contract(a.run, meta, robot, task, hashlib.sha256(data).hexdigest(), a.params, history)
    contract["export_check"] = {"observations": 256, "max_abs_diff_vs_brax": worst_onnx}
    from linkage_gains import linkage_actuators  # knossos: worst-case crank gains for minos >= 0.4.0
    actuators = linkage_actuators(robot)
    if actuators:
        contract["actuators"] = actuators
    (out / "policy_contract.json").write_text(json.dumps(contract, indent=2))
    print(f"wrote {out / 'policy.onnx'} ({len(data) / 1024:.0f} KiB) and {out / 'policy_contract.json'}: "
          f"{n} joints, observation {frame} x {history}")


if __name__ == "__main__":
    main()
