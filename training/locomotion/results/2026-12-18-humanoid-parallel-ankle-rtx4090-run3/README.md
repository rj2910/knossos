# GPU run 3: parallel-ankle humanoid, legs kept apart, RTX 4090, 2026-12-18

**Result: the robot walks, and the walk holds in the full robot model.** Run 2's policy walked only in the
training model: its feet crossed (down to 3.4 cm apart), which the full model's leg-to-leg contacts don't allow, so
it tripped at 3.9 s there. Run 3 adds a feet-spacing penalty (`feet_distance` -50 below 0.16 m) and leg-to-leg
collision boxes (feet and shanks, `leg_collision_bodies`) to training; everything else as run 2.

| | |
|---|---|
| Hardware | 1x RTX 4090, Runpod Secure Cloud EU-RO-1, $0.89/h |
| Throughput | 138,300 env steps/s (run 2: 180,400; the leg boxes cost ~23 %) |
| Training | 203M steps in 1,748 s (29 min); pod 14:17-14:51 UTC (~$0.50); stopped itself |
| Final eval (203M) | reward 85.6, episode 995 / 1000, velocity error 0.128 m/s (with pushes and randomisation) |
| Scripted rollout (`eval.json`) | 21 s course: **did not fall**; errors vx 0.067, vy 0.047 m/s, wz 0.088 rad/s; 0.53 m/s when moving |
| Foot spacing while walking | min **0.162 m**, median 0.193 m (run 2: min 0.034, median 0.121; feet are 0.132 m wide) |

## Sim-to-sim (`sim2sim.json`): 9 of 9 pass

| Model | Run 2 | **Run 3** |
|---|---|---|
| training model on CPU | walks | walks 21 s, 9.41 m |
| full model (`sim/<id>/scene.xml`, all collisions, mesh feet, face/hands, 500 Hz) | falls at 3.9 s | **walks 21 s, 9.52 m**; errors 0.070 / 0.047 / 0.127 |
| full, default soft contacts | falls | walks |
| full, 85 % motor strength | falls | walks (9.23 m) |
| full, floor friction 0.5 | falls | walks |
| full, 0.5 m/s sideways shove at 8 s | falls | walks |
| full, 20 ms action delay | falls | walks (8.96 m) |
| full, no robot-robot collisions / feet-only contacts | walks | walks |

No new self-contacts in any variant. As in run 2, some joint briefly reaches its torque limit (peak 1.0 of effort).

The policy (`policy_latest.params`), video and logs are in `~/Documents/Daedalus-training-results/` on the owner's
Mac. The Runpod volume was deleted after copying, so this run can't be resumed; fine-tune from the policy instead.

## Next

- Hardware-side checks: torque limits are touched briefly (look at which joint, and whether a smoother action
  penalty or lower kp removes it); the RSU ankle mapping (`engine/ankle/rsu.py`) from virtual pitch/roll to the
  two crank motors, including their speed limits.
- A faster gait (it tracks a 1.0 m/s command at about 0.5-0.9 m/s) and uneven terrain.
