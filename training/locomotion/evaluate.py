# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = [
#   "mujoco==4.1.0", "mujoco-mjx==4.1.0", "brax @ git+https://github.com/google/brax@e92ec419b7c03679733dd6d4f0a62ce9caa41125",
#   "jax[cuda12]==0.12.1; sys_platform == 'linux'", "jax==0.12.1; sys_platform != 'linux'",
#   "matplotlib", "imageio[ffmpeg]", "pillow", "numpy",
# ]
# ///
"""Evidence for a trained policy: learning curves, velocity tracking, a rollout video.

    uv run evaluate.py runs/<run>            # uses runs/<run>/policy_latest.params

Writes into the run folder:
  curves.png       episode reward and velocity-tracking error vs environment steps
  tracking.png     commanded vs measured vx, vy, wz on a scripted command sequence
  rollout.mp4      the same rollout rendered (needs a GL backend; MUJOCO_GL=egl on servers)
  frames.png       6 frames from the rollout
  eval.json        mean tracking errors and whether the robot fell
"""

from __future__ import annotations

import argparse
import functools
import json
import os
import sys
from pathlib import Path

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import jax
import jax.numpy as jp
import numpy as np

from env import Joystick, TaskConfig
from robot import build, load_config

# (seconds, vx, vy, wz): stand, walk, walk faster, turn, sidestep, back up, stand.
SCRIPT = [(2, 0, 0, 0), (4, 0.5, 0, 0), (4, 1.0, 0, 0), (3, 0.5, 0, 0.8),
          (3, 0, 0.3, 0), (3, -0.4, 0, 0), (2, 0, 0, 0)]


def network_factory(ppo_cfg: dict):
    """The PPO network factory used for training; evaluation rebuilds the same networks."""
    from brax.training.agents.ppo import networks as ppo_networks

    return functools.partial(
        ppo_networks.make_ppo_networks,
        policy_hidden_layer_sizes=tuple(ppo_cfg["policy_hidden"]),
        value_hidden_layer_sizes=tuple(ppo_cfg["value_hidden"]),
        policy_obs_key="state", value_obs_key="privileged_state",
    )


def rollout(env: Joystick, policy, seed: int = 0):
    reset, step = jax.jit(env.reset), jax.jit(env.step)
    state = reset(jax.random.PRNGKey(seed))
    rng = jax.random.PRNGKey(seed + 1)
    log = {"t": [], "cmd": [], "v": [], "w": [], "qpos": [], "z": []}
    dt = env._dt
    fell = False
    for dur, vx, vy, wz in SCRIPT:
        cmd = jp.array([vx, vy, wz], dtype=jp.float32)
        for _ in range(int(dur / dt)):
            state = state.replace(info={**state.info, "command": cmd, "step": jp.array(1)})
            rng, k = jax.random.split(rng)
            act, _ = policy(state.obs, k)
            state = step(state, act)
            d = state.pipeline_state
            log["t"].append(len(log["t"]) * dt)
            log["cmd"].append(np.asarray(cmd))
            log["v"].append(np.asarray(env._local_linvel(d)))
            log["w"].append(np.asarray(env._local_angvel(d)))
            log["qpos"].append(np.asarray(d.qpos))
            log["z"].append(float(d.qpos[2]))
            if bool(state.done):
                fell = True
                break
        if fell:
            break
    return {k: np.array(v) for k, v in log.items()}, fell


def plot_curves(run: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = [json.loads(l) for l in (run / "metrics.jsonl").read_text().splitlines() if l.strip()]
    rows = [r for r in rows if "eval/episode_reward" in r]
    if not rows:
        return
    steps = np.array([r["step"] for r in rows]) / 1e6
    fig, ax = plt.subplots(1, 3, figsize=(14, 3.6))
    rew = np.array([r["eval/episode_reward"] for r in rows])
    rstd = np.array([r.get("eval/episode_reward_std", 0) for r in rows])
    ax[0].plot(steps, rew, color="#0f766e")
    ax[0].fill_between(steps, rew - rstd, rew + rstd, color="#0f766e", alpha=0.15)
    ax[0].set(title="Episode reward (eval)", xlabel="env steps (M)")
    L = np.array([max(r.get("eval/avg_episode_length", 1), 1) for r in rows])
    ax[1].plot(steps, np.array([r.get("eval/episode_vel_err", np.nan) for r in rows]) / L, color="#b45309", label="|v_xy - cmd| (m/s)")
    ax[1].plot(steps, np.array([r.get("eval/episode_yaw_err", np.nan) for r in rows]) / L, color="#6d28d9", label="|w_z - cmd| (rad/s)")
    ax[1].set(title="Velocity tracking error (eval, per step)", xlabel="env steps (M)")
    ax[1].legend()
    ax[2].plot(steps, L, color="#334155")
    ax[2].set(title="Episode length (steps, max 1000)", xlabel="env steps (M)")
    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(run / "curves.png", dpi=120)
    plt.close(fig)


def plot_tracking(run: Path, log: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(3, 1, figsize=(11, 7), sharex=True)
    meas = [log["v"][:, 0], log["v"][:, 1], log["w"][:, 2]]
    for i, (lab, m) in enumerate(zip(["vx (m/s)", "vy (m/s)", "wz (rad/s)"], meas)):
        ax[i].plot(log["t"], log["cmd"][:, i], color="#0f172a", lw=2, label="command")
        ax[i].plot(log["t"], m, color="#0f766e", lw=1, label="measured")
        ax[i].set_ylabel(lab)
        ax[i].grid(alpha=0.3)
    ax[0].legend(loc="upper left")
    ax[-1].set_xlabel("time (s)")
    fig.suptitle("Velocity tracking on a scripted command sequence (no randomisation)")
    fig.tight_layout()
    fig.savefig(run / "tracking.png", dpi=120)
    plt.close(fig)


def render(run: Path, cfg: dict, qpos: np.ndarray, fps: int = 25, ctrl_dt: float = 0.02):
    import mujoco
    import imageio.v2 as imageio
    from PIL import Image

    rv = build(cfg, for_training=False)
    m = rv.model
    d = mujoco.MjData(m)
    every = max(1, int(round(1 / (fps * ctrl_dt))))
    frames = []
    with mujoco.Renderer(m, 480, 640) as ren:
        cam = mujoco.MjvCamera()
        cam.distance, cam.azimuth, cam.elevation = 3.0, 120, -15
        for q in qpos[::every]:
            d.qpos[:] = q
            mujoco.mj_forward(m, d)
            cam.lookat[:] = [q[0], q[1], 0.5]
            ren.update_scene(d, cam)
            frames.append(ren.render().copy())
    imageio.mimsave(run / "rollout.mp4", frames, fps=fps, macro_block_size=1)
    pick = np.linspace(0, len(frames) - 1, 6).astype(int)
    sheet = np.concatenate([np.concatenate([frames[i] for i in pick[:3]], 1),
                            np.concatenate([frames[i] for i in pick[3:]], 1)], 0)
    Image.fromarray(sheet).save(run / "frames.png")


def evaluate(run: Path, params=None, video: bool = True) -> dict:
    from brax.io import model as brax_model
    from brax.training.agents.ppo import networks as ppo_networks

    meta = json.loads((run / "run.json").read_text())
    cfg = load_config(meta["robot_config"])
    task = TaskConfig.from_dict(meta["task"])
    task.randomize = False
    task.resample_s = 1e6
    env = Joystick(build(cfg), task, impl=meta.get("impl", "jax"))
    if params is None:
        params = brax_model.load_params(str(run / "policy_latest.params"))
    from brax.training.acme import running_statistics

    normalize = running_statistics.normalize if meta["ppo"].get("normalize_observations", True) else (lambda x, y: x)
    nets = network_factory(meta["ppo"])(env.observation_size, env.action_size,
                                        preprocess_observations_fn=normalize)
    policy = jax.jit(ppo_networks.make_inference_fn(nets)(params, deterministic=True))

    log, fell = rollout(env, policy)
    plot_tracking(run, log)
    plot_curves(run)
    moving = np.linalg.norm(log["cmd"], axis=1) > 0
    out = {
        "fell": fell,
        "seconds": float(log["t"][-1]) if len(log["t"]) else 0.0,
        "script_seconds": float(sum(s[0] for s in SCRIPT)),
        "mean_abs_err_vx": float(np.mean(np.abs(log["v"][:, 0] - log["cmd"][:, 0]))),
        "mean_abs_err_vy": float(np.mean(np.abs(log["v"][:, 1] - log["cmd"][:, 1]))),
        "mean_abs_err_wz": float(np.mean(np.abs(log["w"][:, 2] - log["cmd"][:, 2]))),
        "mean_speed_when_moving": float(np.mean(np.linalg.norm(log["v"][moving, :2], axis=1))) if moving.any() else 0.0,
    }
    if video:
        try:
            render(run, cfg, log["qpos"], ctrl_dt=env._dt)
            out["video"] = "rollout.mp4"
        except Exception as e:  # no GL on this machine: plots still stand as evidence
            out["video_error"] = repr(e)
    (run / "eval.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--no-video", action="store_true")
    a = ap.parse_args()
    evaluate(Path(a.run), video=not a.no_video)
