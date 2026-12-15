# GPU run 1: RP1, RTX 4090, 2026-12-14

**Result: the pipeline works end to end on a GPU; the policy did not learn to walk.**

| | |
|---|---|
| Hardware | 1x RTX 4090, Runpod Secure Cloud EU-RO-1, $0.89/h |
| Throughput | **134,600 env steps/s** (8192 envs, MJX jax impl) |
| Training | 203M steps in 1,838 s (31 min); total pod time ~35 min incl. install and JIT |
| Cost | $0.52 (Runpod billing) |
| Auto-stop | worked: the pod stopped itself when training ended (`train.log`, last lines) |
| Best eval | step 10M: reward 0.06, episode 289 steps (5.8 s), velocity error 0.55 m/s |
| Final eval | step 203M: reward -4.05, episode 160 steps (3.2 s), velocity error 0.84 m/s |
| Scripted rollout | falls after 2.5 s (`eval.json`) |

![curves](curves.png)

## Diagnosis

Every eval episode ends in a fall: `termination` is -4.0 per episode, the single largest term. While upright, the per-step penalties (torques, orientation, ang_vel_xy, lin_vel_z, feet_slip, action_rate) sum to about the same as the positive terms (tracking, gait_phase, alive), so the return per extra second alive is near zero or negative. The policy therefore gains nothing by staying up, and episode length falls after 10M steps.

Reward terms per episode (eval), at the best and final points:

| term | 10M | 203M |
|---|---|---|
| tracking_lin_vel | +3.85 | +1.34 |
| gait_phase | +3.23 | +1.64 |
| alive | +1.44 | +0.80 |
| tracking_ang_vel | +1.14 | +0.52 |
| torques | -1.88 | -1.19 |
| orientation | -0.81 | -0.98 |
| ang_vel_xy | -0.81 | -0.66 |
| feet_slip | -0.60 | -0.41 |
| lin_vel_z | -0.53 | -0.46 |
| termination | -3.97 | -4.00 |

## Fix for run 2 (not yet applied)

1. Clip the per-step shaped reward at zero, keeping the termination penalty outside the clip (legged_gym's `only_positive_rewards`): staying alive is then never worse than falling.
2. Raise `alive` (0.25 -> 1.0-2.0) and cut `torques` (2e-5 -> 2e-6); torques dominate the penalties.
3. Curriculum: no pushes and a narrower command range (vx 0-0.5) for the first ~50M steps.

The trained weights and the rollout video/frames (they render RP1's GPL-3.0 meshes) stay on the Runpod volume and in the git-ignored `runs/` folder, not in git.
