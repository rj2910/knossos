# Wave 1 · E · Locomotion training

Branch: `wave1/locomotion` · Owns: `training/locomotion/`, this file.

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

- [ ] README for `training/locomotion/`
- [ ] Test `--restore` resume from `ckpt/<step>`
- [ ] Runpod GPU plan from a live catalog read (price, hours, cap)
- [ ] GPU run (only after the user says go)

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
```

## Cost log

| Date | Resource | GPU | $/h | Hours | Cost |
|---|---|---|---|---|---|
| (none yet) | | | | | |
