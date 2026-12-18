# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = [
#   "mujoco==4.1.0", "mujoco-mjx==4.1.0", "brax @ git+https://github.com/google/brax@e92ec419b7c03679733dd6d4f0a62ce9caa41125",
#   "jax[cuda12]==0.12.1; sys_platform == 'linux'", "jax==0.12.1; sys_platform != 'linux'",
#   "matplotlib", "imageio[ffmpeg]", "pillow", "numpy",
# ]
# ///
"""Replay a trained policy on evaluate.py's scripted command sequence and save the pose at every step.

    uv run export_rollout.py <run folder> [--robot robots/<name>.toml] [--out rollout.npz]

Runs on CPU (a few minutes including JIT). Writes an .npz with `qpos` (steps x nq of the training model),
`joints` (name per qpos slot after the 7 free-joint values, frozen joints absent), `dt`, `cmd` and `fell`, for
sim/capabilities.py to render in the showcase style and export as motion JSON for the portal.
--robot overrides run.json's robot_config, which holds the training machine's absolute path.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import jax
import numpy as np

from env import Joystick, TaskConfig
from evaluate import network_factory, rollout
from robot import build, load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", type=Path)
    ap.add_argument("--robot")
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    from brax.io import model as brax_model
    from brax.training.acme import running_statistics
    from brax.training.agents.ppo import networks as ppo_networks

    meta = json.loads((a.run / "run.json").read_text())
    cfg = load_config(a.robot or meta["robot_config"])
    task = TaskConfig.from_dict(meta["task"])
    task.randomize = False
    task.resample_s = 1e6
    robot = build(cfg)
    env = Joystick(robot, task, impl=meta.get("impl", "jax"))
    params = brax_model.load_params(str(a.run / "policy_latest.params"))
    normalize = running_statistics.normalize if meta["ppo"].get("normalize_observations", True) else (lambda x, y: x)
    nets = network_factory(meta["ppo"])(env.observation_size, env.action_size, preprocess_observations_fn=normalize)
    policy = jax.jit(ppo_networks.make_inference_fn(nets)(params, deterministic=True))
    log, fell = rollout(env, policy)

    m = robot.model
    names = [""] * (m.nq - 7)
    for j in range(m.njnt):
        if m.jnt_type[j] != 0:  # not the free joint
            names[m.jnt_qposadr[j] - 7] = m.joint(j).name
    out = a.out or a.run / "rollout.npz"
    np.savez_compressed(out, qpos=log["qpos"], joints=np.array(names), dt=env._dt, cmd=log["cmd"], fell=fell)
    print(f"{len(log['qpos'])} steps, fell={fell} -> {out}")


if __name__ == "__main__":
    main()
