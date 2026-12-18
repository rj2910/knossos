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

## Next

- Sim-to-sim check: run the policy in plain MuJoCo (CPU, full contacts, the real RSU ankle mapping from
  `engine/ankle/rsu.py`) before any hardware.
- Longer runs or a terrain curriculum (steps, slopes); a faster gait (it tracks 1.0 m/s commands at ~0.5-0.9 m/s).
