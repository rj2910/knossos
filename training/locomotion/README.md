# Locomotion training

Trains a biped to walk at a commanded speed and turn rate (a "joystick" policy) in MuJoCo, with domain randomisation so it has a chance on real hardware. GPU training uses MuJoCo MJX (physics in JAX) and Brax PPO.

Today the robot is RoboParty's **RP1** humanoid, used as a stand-in until our own legs have an MJCF. Switching to our biped is one flag: `--robot robots/daedalus_biped.toml`.

## Quick start

Needs [uv](https://docs.astral.sh/uv/). Each script declares its own dependencies (PEP 723), so there is nothing to install first.

```bash
cd training/locomotion
uv run fetch_model.py                      # downloads RP1 into third_party/ (git-ignored)
uv run stand_test.py --png outputs/stand.png  # CPU: does it stand under PD control?
uv run train.py --preset smoke             # CPU, ~1 min: runs the whole training loop
uv run evaluate.py runs/smoke              # plots + video for any run folder
```

On a GPU machine (Linux, NVIDIA driver for CUDA 12 or newer):

```bash
uv run train.py --preset gpu --out /workspace/runs
```

## Files

| File | What it does |
|---|---|
| `robots/rp1.toml` | RP1: source repo and pinned commit, default pose, PD gains, foot geoms, which joints the policy drives |
| `robots/humanoid_expressive_parallel_ankle.toml` | The Wave 4 humanoid (40.8 kg, parallel ankles as virtual pitch/roll joints): face, eye and finger joints frozen (`freeze_joints`), one box per sole (`foot_shape = "box"`, 2x faster than its 34 mesh hulls), leg gains ~2.3x RP1's. stand_test passes (5 s stand, 60 N push, peak 28 N m) and the smoke run completes |
| `robots/daedalus_biped.toml` | Our biped: loads `sim/biped/biped.xml` (from the `sim/` workstream); stops with a clear message until it exists |
| `robot.py` | Reads a robot TOML, fetches the MJCF, builds the training model (feet-only contacts, no meshes except the feet's, motors on every hinge, standing pose on the floor) or the render model. Options in `[model]`: `freeze_joints` (regex: lock unpowered joints rigid), `foot_shape = "box"` (one box per sole instead of mesh feet) |
| `fetch_model.py` | Downloads the model and prints a summary |
| `stand_test.py` | CPU check: feet flat, pose inside limits, stands 5 s, no torque saturation, survives a push |
| `env.py` | The task: commands, observations, rewards, termination, domain randomisation (Brax `Env` on MJX) |
| `train.py` | Brax PPO; presets `smoke` (CPU) and `gpu`; checkpoints, metrics, then evaluation |
| `evaluate.py` | Learning curves, velocity tracking on a scripted command sequence, rollout video and frames |
| `runpod/run_on_pod.sh` | Runs `train.py` on a Runpod pod with a hard time cap, saves to the network volume, removes the pod |

## The task

- **Command:** forward speed `vx` in [-0.5, 1.0] m/s, sideways `vy` in [-0.4, 0.4] m/s, turn rate `wz` in [-1, 1] rad/s, resampled every 5 s; 10% of commands are "stand still".
- **Action:** offsets from the default pose for the policy's joints (the 12 leg joints), scaled by 0.25 rad. A PD law turns targets into torques at 200 Hz; the policy runs at 50 Hz. Other joints (RP1's arms and waist) are held at their default angle.
- **Actor observation (47 for RP1):** gyro, gravity direction in the body frame, command, joint angles and speeds, last action, gait clock. With noise.
- **Critic observation:** the same without noise, plus body velocity, height, foot contacts and heights, motor strengths (asymmetric actor-critic).
- **Rewards:** velocity tracking, plus penalties for vertical bounce, body roll and pitch, height change, torque, jerky actions, joint limits, splayed hips, foot slip; rewards for air time, a left/right gait rhythm and swing-foot clearance. Weights are in `RewardScales` in `env.py` and can be overridden per robot with a `[task.rewards]` table.
- **Episode:** 20 s, ends early if the root drops below `fall_height` or tilts past 60°.

## Domain randomisation

| What | Range | How |
|---|---|---|
| Floor friction | 0.4 to 1.25 | per environment |
| Link masses | x0.9 to x1.1 each | per environment |
| Payload on the root | -1 to +3 kg | per environment |
| Motor strength (kp, kd, torque limit) | x0.85 to x1.15 per joint | per episode |
| Pushes | up to 0.6 m/s velocity kick every 5 to 10 s | during the episode |
| Latency | 0 or 1 policy step (0 or 20 ms) | per episode |
| Joint friction / armature | x0.5 to x2 / x1 to x1.05 | per environment |
| Observation noise | gyro, gravity, joint angle and speed | every step |

`--no-randomize` turns it all off (useful to check that the task is learnable at all).

## Outputs

`train.py` writes a run folder (default `runs/<robot>-<preset>-<time>/`):

- `run.json`: every setting, the robot source and commit, the Daedalus commit, the devices
- `metrics.jsonl`: one line per evaluation (reward, episode length, tracking errors, steps/s)
- `policy_latest.params`, `policy_<step>.params`: policy weights (Brax format)
- `ckpt/<step>/`: Brax/Orbax checkpoints for resuming
- `curves.png`, `tracking.png`, `rollout.mp4`, `frames.png`, `eval.json`: the evidence

## Resuming

```bash
uv run train.py --preset gpu --restore runs/<run>/ckpt/<step> --name <run>-resumed
```

This restores the observation normaliser, policy and value networks (checked: the resumed run's first saved weights equal the source checkpoint's). Brax restarts its step counter at 0, so set `--num-timesteps` to the steps still wanted. The optimiser state starts fresh.

## Adding a robot

Copy a TOML in `robots/` and set: the MJCF source, the root body (the one with the free joint), foot bodies and a regex for foot geoms, the default standing pose, PD gains and torque limits, and which joints the policy drives. Then run `stand_test.py --robot ...` until it passes before training. The stand test needs gains stiff enough that PD alone holds the body up (for RP1, 39 kg: knee kp 300, ankle kp 200).

## Licences

- This code: MIT, like the rest of Daedalus.
- **RP1 model:** GPL-3.0 (RoboParty publish `rp1_description` under GPL-3.0 via `roboparty_description`). It is downloaded at run time into `third_party/`, which is git-ignored, and is only transformed in memory. **Never commit it or anything derived from it.** Policies trained on RP1 are for internal use.
- Dependencies: MuJoCo / MJX (Apache-2.0), JAX (Apache-2.0), Brax (Apache-2.0, pinned to a git commit because the PyPI release does not work with jax 0.12).

## Why MJX + Brax rather than Isaac Lab

The same MJCF is used everywhere: no URDF-to-USD conversion, so our own biped's MJCF from `sim/` drops straight in. It runs on any CUDA GPU (Isaac Sim needs RTX cards and specific drivers), installs with `uv`, and the same env code runs on a laptop CPU for tests. MuJoCo Playground 1.x no longer ships MJX locomotion envs, so the env is written directly against `mujoco.mjx` and `brax`, which keeps the dependency surface small.
