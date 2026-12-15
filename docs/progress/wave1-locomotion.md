# Wave 1 · E · Locomotion training

Branches: `wave1/locomotion` (merged into `feat/portal-ui`), now `wave2/locomotion` (E2) · Owns: `training/locomotion/`, this file.

## Goal

A reproducible pipeline that trains a velocity-tracking walking policy for a biped in MuJoCo, first on RoboParty's RP1 (stand-in model, fetched at run time, never committed), and later on our own biped (Wave 2) by changing one config file.

## Done

- [x] Licence check of RoboParty RP1 and its URDF/MJCF (see Decisions)
- [x] `training/locomotion/.gitignore` keeps `third_party/`, `runs/`, `outputs/` out of git
- [x] `robot.py` + `robots/rp1.toml`: fetch at a pinned commit, build a training model (feet-only contacts, motors on all 24 hinges, home pose on the floor)
- [x] `stand_test.py`: RP1 stands 5 s under gravity with PD only, no torque saturation, survives a 60 N x 0.1 s push (all pass, 2026-12-13)
- [x] `env.py`: MJX joystick env (vx, vy, wz commands), asymmetric actor/critic obs, DR: friction, link mass + payload, motor strength, pushes, 0-1 step latency, joint friction/armature, obs noise
- [x] `train.py` (Brax PPO, presets smoke/gpu) + `evaluate.py` (curves.png, tracking.png, rollout.mp4, frames.png, eval.json)
- [x] CPU smoke run passes end to end in ~1 min (train, checkpoints, params, eval, video); untrained policy falls, as expected

## Next

- [x] **GPU run 1 done (2026-12-14): pipeline works on GPU, policy did not learn to walk.** 134,600 steps/s on an RTX 4090; 203M steps in 31 min; $0.52; pod stopped itself at the end. Reward peaked at 10M steps (0.06, 5.8 s episodes) then fell to -4.05 (3.2 s); scripted rollout falls after 2.5 s. Cause: per-step penalties cancel the positive terms, so staying upright earns nothing. Evidence and the fix plan: `training/locomotion/results/2026-12-14-rp1-rtx4090/README.md`. Results copied off the volume with `runpodctl send/receive` via CPU pod `fhi2it7r9c8l8f` (deleted). Ran from 2026-12-14 20:35 UTC
  - Pod `8t3nwp2x0ojtdx` (deleted after it stopped itself): 1x **NVIDIA GeForce RTX 4090**, Secure, **EU-RO-1**, **$0.89/h** (below the approved $1.09), image `runpod/pytorch:1.0.2-cu1281-torch280-ubuntu2404`, no ports.
  - Network volume `3urr8yky5o` "daedalus-locomotion", 20 GB, EU-RO-1, $0.09/GB/month (~$1.80/month) at `/workspace`. **Bills until deleted.**
  - On boot the container clones `wave2/locomotion` and runs `runpod/run_on_pod.sh` (log: `/workspace/train.log`). A `/workspace/.run_started` flag stops a restarted container from training twice; delete it to run again.
  - Billing stops by itself: `timeout 3h` on training; the script stops the pod when it ends; a watchdog stops it at 3 h 20 min (by 2026-12-14 ~23:56 UTC); the boot command stops it if the script exits. Tested: the pod's own key can `runpodctl stop pod` itself. A stopped pod with only a network volume bills nothing.
  - Results land in `/workspace/runs/rp1-gpu-*/` (curves.png, tracking.png, rollout.mp4, frames.png, eval.json, policy params, ckpt/).
  - (Done) collect: used the user's go for for a CPU pod (cpu3c, 2 vCPU, EU-RO-1, $0.03/vCPU/h = $0.06/h) mounting volume `3urr8yky5o`; read `/workspace/train.log` and `/workspace/runs/`, copy results out, delete the CPU pod.
  - **To collect:** start any cheap pod (or CPU pod) in EU-RO-1 with volume `3urr8yky5o` at /workspace, copy `/workspace/runs` and `train.log` out (runpodctl send / exec), then delete the stopped training pod and, when done, the volume.
  - **To cancel:** stop/delete pod `8t3nwp2x0ojtdx`, then delete volume `3urr8yky5o` (after copying anything wanted).
  - History: an RTX 4090 pod (`aohcdc8kpbv493`, EU-RO-1, $0.89/h) ran ~3 min for the self-stop test, could not restart (host GPU taken) and was terminated. Two empty volumes (EU-RO-1 `kpilgqq39s`, US-IL-1 `pgl8lol5oe`) were created while chasing stock and deleted.
- [x] Run 2 code (2026-12-15): per-step shaped reward clipped at 0 with the fall penalty added after the clip; alive 0.25 -> 1.5; torques -2e-5 -> -2e-6; curriculum for the first 50M env steps (no pushes, vx 0-0.5, vy +-0.2, wz +-0.5), Brax eval env always on the full task. **Bug fixed:** Brax's AutoResetWrapper restores only physics and obs, so run 1 carried per-episode info (last action, latency buffer, foot positions, air time, gait clock, command, motor strength) across falls, with a fake foot-slip spike after each reset; `env.py` now resets these when `info["steps"] == 0`. Checked: CPU smoke run passes; after a fall the next step has step=1, an empty action buffer, slip -0.0001, and the curriculum counter keeps counting.
- [ ] Run 2 on GPU: one RTX 4090 Secure at $0.89/h, 3 h cap, watchdog + self-stop (needs the user's go in this session)
- [ ] When `sim/biped/biped.xml` lands: `stand_test.py --robot robots/daedalus_biped.toml` until it passes (names, pose signs, gains)

## Wave 2 (E2 · Locomotion GPU run)

Started 2026-12-14 after merging `origin/feat/portal-ui` (spec 0.2, `355784e`).

- [x] `training/locomotion/README.md`: quick start, files, task, DR table, outputs, resuming, adding a robot, licences, why MJX + Brax
- [x] `--restore` tested locally: a smoke run resumed from `runs/smoke/ckpt/000000002560`; its first saved policy weights equal the source run's final weights (and differ from a fresh init). Brax restarts the step counter at 0 and starts a fresh optimiser state; noted in the README.
- [x] `robots/daedalus_biped.toml` now loads `sim/biped/biped.xml` (from `wave2/sim-export`); until it exists every script exits non-zero with "MJCF not found ... generated by the sim/ workstream (branch wave2/sim-export)". Torque limits are the catalog peak torques (x12-320: 320, x8-120: 105, x4-36-l: 34 N m); root/foot names are the spec's part labels (`pelvis`, `foot_left`, `foot_right`).
- [x] `runpod/run_on_pod.sh`: clone, install, train under `timeout CAP_HOURS`, save to `/workspace` (network volume), remove the pod on exit (trap, also on failure or cap).
- [x] GPU plan from a live catalog read (below). **No Runpod resource created.**

### GPU plan (catalog read 2026-12-14, `list-gpu-types`, product POD, Secure Cloud)

| | Primary | Fallback |
|---|---|---|
| GPU | NVIDIA L40S (48 GB), 1x | NVIDIA A100 SXM 80GB, 1x |
| Price read | `"price":{"community":0.79,"secure":1.09}` -> **$1.09/h** Secure | `"price":{"community":1.39,"secure":2.19}` -> **$2.19/h** Secure |
| Stock read | LOW (EU-NL-1, EUR-IS-1) | HIGH (US-MD-1 HIGH; EUR-IS-1, US-KS-2 LOW) |
| Expected hours | ~1.5 h (setup ~10 min, JIT ~5 min, 200M steps, eval ~5 min) | ~1.2 h |
| Expected cost | ~$1.64 | ~$2.63 |
| Auto-stop cap | 3 h -> at most **$3.27** compute | 3 h -> at most $6.57 |

- **Hours are unmeasured.** Steps/s on a GPU cannot be measured without a billable create; the CPU smoke run (~150 steps/s at 16 envs) says nothing about GPU throughput. My estimate is 50k-150k env steps/s for this 31-dof, 14-foot-capsule model at 8192 envs, so 200M steps takes 0.4-1.1 h. `train.py` prints steps/s at every eval, so the first eval (~10M steps) tells us the real figure.
- **Storage:** one 20 GB network volume in the pod's data center, $0.09/GB/month (data-center read 2026-12-14; the general docs say $0.07) = ~$1.80/month, billed hourly; delete it after the results are downloaded. Container disk 30 GB at $0.10/GB/month while running (cents). The account has no network volumes today (`list-network-volumes`: empty).
- **Image:** a stock Runpod PyTorch/CUDA image is enough (we only need a driver; `uv` installs `jax[cuda12]`). Hosts report CUDA 13.2 drivers, which run CUDA 12 wheels.
- **Cap mechanics:** `run_on_pod.sh` wraps training in `timeout 3h` and removes the pod in an EXIT trap (pods with a network volume cannot be stopped, only removed; the volume keeps every checkpoint). I also watch the log from this session and remove the pod myself if the script misbehaves.
- **Order on go:** create volume (20 GB, EU-NL-1 or EUR-IS-1 for L40S) -> create pod (1x L40S Secure, volume at /workspace) -> start `run_on_pod.sh` detached -> read steps/s at first eval and report -> results to the volume -> pod removed -> pull plots/video -> report and log cost here.

## Decisions

### Licence (checked 2026-12-13)

- `github.com/Roboparty/RP1` (umbrella repo) is **GPL-3.0**; its README says "See each sub-repository for its applicable license".
- The model lives in `github.com/Roboparty/rp1_description` (URDF + MJCF + STL meshes). That repo has **no LICENSE file** and GitHub reports no licence.
- RoboParty also distributes the same repo as a git submodule of `github.com/Roboparty/roboparty_description`, whose `debian/copyright` says `Files: * Copyright: 2025-2026 RoboParty License: GPL-3.0`, and which they ship as the `roboparty-description` apt package. So RoboParty publishes the RP1 description under **GPL-3.0**.
- `RP1_hardware` (CAD, PCB, BOM) is CERN-OHL-W-2.0; we do not use it.
- **Finding:** GPL-3.0 is copyleft. It allows private use and modification without conditions (internal training is fine), but anything RoboParty-derived must stay out of this MIT repo. So: the MJCF and meshes are fetched at run time into `training/locomotion/third_party/` (git-ignored), and our code only transforms them in memory. Policies trained on RP1 are our own outputs and stay internal; they are not shipped.
- **Open:** the sub-repo itself carries no licence notice, so strictly it is "all rights reserved" if read on its own. Worth asking RoboParty to add a LICENSE to `rp1_description`. This does not change what we do (nothing committed, internal training only).
- Pinned commit: `rp1_description@93cf6cd84316be6446e8f04e9013b4c0f6c40e45` (2026-12-09).

### Pipeline

- PD gains: a PD-only stand of the 39 kg RP1 needs knee kp ~300 and ankle kp ~200 (with kp 40-120 it slowly sits back and topples; the knee is the softest mode). Gains live in `robots/rp1.toml`.
- Contacts in training: only the 14 foot capsules touch the floor; falls are detected from root height. Keeps MJX fast.

- Stack: MJX (jax impl) + Brax PPO, written directly against `mujoco.mjx` and `brax` (Playground 1.x dropped its MJX locomotion envs). Same MJCF in sim and training, no USD conversion, any CUDA GPU, so Wave 2 swap is `--robot robots/daedalus_biped.toml`.
- Pins: mujoco/mujoco-mjx 4.1.0, jax 0.12.1 (cuda12 on Linux), brax at git `e92ec419b7c0` (0.14.2 on PyPI calls `jax.device_put_replicated`, removed in jax 0.12).

## Open questions

- See licence note above (no LICENSE in `rp1_description`).

## How to verify

```bash
cd training/locomotion
uv run stand_test.py --png outputs/stand.png   # ALL PASS
uv run train.py --preset smoke --name smoke     # ~1 min on CPU, writes runs/smoke/
uv run train.py --preset smoke --name smoke-resume --restore "$PWD/runs/smoke/ckpt/000000002560"
uv run stand_test.py --robot robots/daedalus_biped.toml  # exits 1 with 'MJCF not found' until sim/ lands
```

## Cost log

| Date | Resource | GPU | $/h | Hours | Cost |
|---|---|---|---|---|---|
| 2026-12-14 | pod aohcdc8kpbv493 (self-stop test) | RTX 4090 | 0.89 | ~0.05 | ~$0.05 |
| 2026-12-14 | volume 3urr8yky5o, 20 GB EU-RO-1 | - | $1.80/month | until deleted | |
| 2026-12-14 | pod 8t3nwp2x0ojtdx (training, stopped itself) | RTX 4090 | 0.89 | 0.58 | $0.52 |
| 2026-12-15 | pod fhi2it7r9c8l8f (CPU, read results) | cpu3c x2 | 0.06 | ~0.05 | <$0.01 |
