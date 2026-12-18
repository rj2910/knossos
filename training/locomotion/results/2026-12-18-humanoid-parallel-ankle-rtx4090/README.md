# GPU run 2: parallel-ankle humanoid, RTX 4090, 2026-12-18

**Result: the robot walks.** The first run on our own robot (`robots/humanoid_expressive_parallel_ankle.toml`),
and the first with run 1's reward fix (non-negative shaped reward, `alive` 1.5, `torques` -2e-6, curriculum).

| | |
|---|---|
| Hardware | 1x RTX 4090, Runpod Secure Cloud EU-RO-1, $0.89/h |
| Throughput | **180,400 env steps/s** (8192 envs, MJX jax impl; feet as box soles, face/eyes/fingers frozen) |
| Training | 203M steps in 1,335 s (22 min); pod 13:09-13:35 UTC incl. install, JIT, evaluation and video |
| Cost | ~$0.40 for this pod (26 min at $0.89/h). A first attempt the same morning billed $2.38 idle: the session that was to start training was interrupted after the pod was created; the pod's `stopAt` ended it. Retry started training from the pod's own start command |
| Auto-stop | worked: `run_on_pod.sh` stopped the pod when training ended |
| Final eval (203M) | reward 86.7, episode 996 / 1000 steps, velocity error 0.117 m/s (with pushes and randomisation) |
| Best eval | step 193M: reward 86.9, episode 997 steps |
| Scripted rollout (`eval.json`) | 21 s course (stand, 0.5 and 1.0 m/s, turn, sidestep, back up, stand): **did not fall**; mean error vx 0.070 m/s, vy 0.039 m/s, wz 0.077 rad/s; mean speed when moving 0.54 m/s |

![curves](curves.png)
![tracking](tracking.png)

## Notes

- Episode length passed 600 / 1000 by 10M steps (run 1 never passed 289), dipped to ~360 at 40-50M when the
  curriculum ends (pushes and the full command range switch on), and was at 978+ from 61M onwards.
- The walk is on the design page (`portal/public/capabilities/humanoid_expressive_parallel_ankle/walk.*`):
  `export_rollout.py` replays the policy on CPU and saves the poses; `sim/capabilities.py --walk <npz>` renders it
  in the showcase style and writes the motion JSON for "Replay in 3D". The CPU replay matched the GPU one (21 s,
  no fall, 9.3 m walked).
- Trained weights (`policy_latest.params`, 1.6 MB) and the rollout video are in `~/Documents/Daedalus-training-results/`
  on the owner's Mac, not in git. The Runpod volume with the intermediate snapshots and `ckpt/` was deleted on
  2026-12-18, so this run can't be resumed; fine-tune from `policy_latest.params` instead.

## Sim-to-sim check (2026-12-18): falls in the full model, because its legs cross

`sim2sim.py` runs the policy in plain MuJoCo with the same observations, actions and PD law (`sim2sim.json`):

| Model | Result |
|---|---|
| training model on CPU (sanity) | walks 21 s, 9.3 m; errors 0.065 / 0.036 / 0.072, matching the MJX evaluation |
| **full model** (`sim/<id>/scene.xml`: all hulls, self-collision, mesh feet, face/hands, 500 Hz) | **falls at 3.9 s** |
| full, default soft contacts / 85 % motors / friction 0.5 / shove / 20 ms delay | all fall at 3.5-3.9 s |
| full, **no robot-robot collisions** (everything else real) | **walks 21 s, 9.35 m**, same tracking |
| full, feet-only contacts with the real mesh feet | walks 21 s |

Cause: the training model has feet-only contacts, so the legs can pass through each other, and the policy
learned a gait that uses that. The feet are 0.22 m apart standing; walking, the pelvis-frame spacing between
foot centres drops to **0.034 m** (median 0.121 m; feet are 0.132 m wide), under 0.14 m in 825 of 1050 steps. In
the full model the feet and shanks collide (`foot_left / foot_right`, `link_shank_left / link_shank_right`, ...)
and it trips. Everything else (mesh feet, contact model, face and hands, weaker motors, less friction, a shove,
latency) the policy handles. Also: some joint reaches its torque limit (peak 1.0 of effort) in every run.

Fix for run 3: keep the legs apart in training, by (a) a feet-spacing penalty (lateral distance between the feet
in the pelvis frame below ~0.16 m) and (b) box-box contacts between the two feet and the two shanks in the
training model (cheap in MJX). Then retrain (~$0.40) and rerun `sim2sim.py`.

## Next

- Sim-to-sim check: run the policy in plain MuJoCo (CPU, full contacts, the real RSU ankle mapping from
  `engine/ankle/rsu.py`) before any hardware.
- Longer runs or a terrain curriculum (steps, slopes); a faster gait (it tracks 1.0 m/s commands at ~0.5-0.9 m/s).
