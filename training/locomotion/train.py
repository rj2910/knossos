# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = [
#   "mujoco==4.1.0", "mujoco-mjx==4.1.0", "brax @ git+https://github.com/google/brax@e92ec419b7c03679733dd6d4f0a62ce9caa41125",
#   "jax[cuda12]==0.12.1; sys_platform == 'linux'", "jax==0.12.1; sys_platform != 'linux'",
#   "matplotlib", "imageio[ffmpeg]", "pillow", "numpy",
# ]
# ///
"""Train a velocity-tracking walking policy with Brax PPO on MuJoCo MJX.

    uv run train.py --preset smoke                       # CPU, ~2 min: checks the whole loop
    uv run train.py --preset gpu --out /workspace/runs   # one GPU, the real run
    uv run train.py --robot robots/daedalus_biped.toml   # Wave 2: our own biped
    uv run train.py --robot robots/humanoid_dynamic.toml --skill jump   # a [skills.*] table of the robot file

A run folder gets: run.json (every setting, robot source commit), metrics.jsonl (one line per
eval), policy_latest.params + policy_<step>.params, ckpt/ (Brax/Orbax checkpoints, resumable
with --restore), then curves.png, tracking.png, rollout.mp4, frames.png, eval.json.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax

from env import domain_randomizer
from robot import HERE, build, load_config
from skills import make_env, make_task, skill_table

PRESETS = {
    # Tiny: proves reset/step/DR/PPO/checkpoint/eval all run, on a laptop CPU.
    "smoke": dict(num_timesteps=2_560, num_envs=16, batch_size=16, num_minibatches=4, unroll_length=10,
                  num_updates_per_batch=2, num_evals=3, num_eval_envs=4, episode_length=100,
                  policy_hidden=[32, 32], value_hidden=[32, 32], curriculum_steps=1_280),
    # One modern GPU (L40S / A100 / H100 class). Settings follow MuJoCo Playground's humanoid
    # joystick recipes (8192 envs, 20-step unrolls, 256 x 32 minibatching).
    "gpu": dict(num_timesteps=200_000_000, num_envs=8192, batch_size=256, num_minibatches=32,
                unroll_length=20, num_updates_per_batch=4, num_evals=21, num_eval_envs=128,
                episode_length=1000, policy_hidden=[512, 256, 128], value_hidden=[512, 256, 128],
                curriculum_steps=50_000_000),
}
COMMON = dict(learning_rate=3e-4, entropy_cost=5e-3, discounting=0.97, clipping_epsilon=0.2,
              reward_scaling=1.0, max_grad_norm=1.0, normalize_observations=True, gae_lambda=0.95)


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=HERE, capture_output=True, text=True).stdout.strip()
    except Exception:
        return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", default="robots/rp1.toml")
    ap.add_argument("--skill", help="a [skills.<name>] table of the robot file (default: its [task], walking)")
    ap.add_argument("--preset", choices=PRESETS, default="smoke")
    ap.add_argument("--num-timesteps", type=int)
    ap.add_argument("--num-envs", type=int)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(HERE / "runs"))
    ap.add_argument("--name")
    ap.add_argument("--impl", default="jax", choices=["jax", "warp"], help="MJX backend")
    ap.add_argument("--restore", help="a ckpt/<step> folder to resume from")
    ap.add_argument("--no-randomize", action="store_true")
    ap.add_argument("--real-motors", action="store_true",
                    help="the legs' real motor limits (motors.py) instead of the skill's relaxed ones")
    ap.add_argument("--ankle-crank-cap-nm", type=float, metavar="NM",
                    help="with --real-motors: cap each ankle crank motor at this torque in N.m (52.5 = the streamlined "
                         "humanoid's push-off cap, handoff/streamlined/HANDOFF.md open item 1)")
    ap.add_argument("--no-video", action="store_true")
    a = ap.parse_args()

    cfg = load_config(a.robot)
    ppo = {**COMMON, **PRESETS[a.preset]}
    if a.skill and a.preset == "gpu":
        ppo.update(cfg.get("skills", {}).get(a.skill, {}).get("ppo", {}))
    if a.num_timesteps:
        ppo["num_timesteps"] = a.num_timesteps
    if a.num_envs:
        ppo["num_envs"] = a.num_envs

    robot = build(cfg)
    kind, task = make_task(skill_table(cfg, a.skill))
    if a.real_motors:
        task.effort_scale = task.velocity_scale = 1.0
        task.motor_limits = True
    if a.ankle_crank_cap_nm is not None:
        if not a.real_motors:
            ap.error("--ankle-crank-cap-nm needs --real-motors (the cap is applied at the crank motors, in motors.py)")
        if a.ankle_crank_cap_nm < 5.0:                  # also catches the old fraction form, "--ankle-crank-cap 0.5"
            ap.error("--ankle-crank-cap-nm is a torque in N.m (52.5 for the streamlined push-off cap), not a fraction")
        task.ankle_crank_cap_nm = a.ankle_crank_cap_nm
    task.episode_length = ppo["episode_length"]
    # Curriculum: the first CURRICULUM_STEPS env steps (all envs together) are easy.
    task.curriculum_steps_per_env = int(ppo.get("curriculum_steps", 0) // ppo["num_envs"])
    if a.no_randomize:
        task.randomize = False
    env = make_env(kind, robot, task, a.impl)
    eval_task = dataclasses.replace(task, curriculum_steps_per_env=0)  # eval on the full task
    eval_env = make_env(kind, robot, eval_task, a.impl)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run = Path(a.out) / (a.name or f"{cfg['name']}-{a.skill + '-' if a.skill else ''}{a.preset}-{stamp}")
    run.mkdir(parents=True, exist_ok=True)
    meta = {
        "robot_config": str(Path(cfg["_path"]).resolve()), "robot": cfg["name"], "source": cfg["source"],
        "preset": a.preset, "ppo": ppo, "task": dataclasses.asdict(task), "impl": a.impl, "seed": a.seed,
        "daedalus_commit": git_commit(), "devices": [str(d) for d in jax.devices()],
        "skill": a.skill, "kind": kind,
        "started": stamp, "policy_joints": robot.policy_joint_names,
    }
    (run / "run.json").write_text(json.dumps(meta, indent=2))
    print(f"run folder {run}\ndevices {meta['devices']}\nrobot {cfg['name']}: {len(robot.policy_idx)} policy joints, "
          f"{robot.meta['mass']:.1f} kg")

    from brax.io import model as brax_model
    from brax.training.agents.ppo import train as ppo_train

    from evaluate import evaluate, network_factory

    t0 = time.time()
    metrics_f = open(run / "metrics.jsonl", "a")

    def progress(step, metrics):
        row = {"step": int(step), "wall_s": round(time.time() - t0, 1)}
        row.update({k: float(v) for k, v in metrics.items() if hasattr(v, "__float__")})
        metrics_f.write(json.dumps(row) + "\n")
        metrics_f.flush()
        L = max(row.get("eval/avg_episode_length", 1), 1)
        print(f"[{row['wall_s']:>7.0f}s] step {step:>11,}  reward {row.get('eval/episode_reward', float('nan')):8.2f}  "
              f"len {L:6.0f}  vel_err {row.get('eval/episode_vel_err', float('nan')) / L:.3f} m/s  "
              f"sps {row.get('training/sps', float('nan')):,.0f}", flush=True)

    def save_params(step, make_policy, params):
        brax_model.save_params(str(run / f"policy_{int(step):012d}.params"), params)
        brax_model.save_params(str(run / "policy_latest.params"), params)

    nf = network_factory(ppo)

    keys = ["num_timesteps", "num_envs", "batch_size", "num_minibatches", "unroll_length",
            "num_updates_per_batch", "num_evals", "num_eval_envs", "episode_length", "learning_rate",
            "entropy_cost", "discounting", "clipping_epsilon", "reward_scaling", "max_grad_norm",
            "normalize_observations", "gae_lambda"]
    make_policy, params, _ = ppo_train.train(
        environment=env, eval_env=eval_env, seed=a.seed, network_factory=nf,
        randomization_fn=domain_randomizer(env) if task.randomize else None,
        progress_fn=progress, policy_params_fn=save_params,
        save_checkpoint_path=str((run / "ckpt").resolve()), restore_checkpoint_path=a.restore,
        **{k: ppo[k] for k in keys},
    )
    metrics_f.close()
    brax_model.save_params(str(run / "policy_latest.params"), params)
    print(f"training done in {time.time() - t0:.0f} s")
    if kind == "joystick":
        evaluate(run, params=params, video=not a.no_video)
    if a.skill and task.obs_history > 1:  # demand.py / sim2sim.py build a single-frame observation
        print("demand capture skipped: obs_history > 1 (deploy_parity.py and deploy/run_mujoco.py follow the contract)")
    elif a.skill:  # what the skill asks of each motor, on plain MuJoCo
        from demand import capture
        capture(run, video=not a.no_video)
    print(f"outputs in {run}")


if __name__ == "__main__":
    main()
