# GPU run S1: streamlined humanoid, first training, RTX 4090, 2026-12-22

**Result: the streamlined humanoid walks on its first training run, and the walk holds in the full robot model.**
It tracks a 1.0 m/s forward command, which is faster than the planned-step walker (`sim/walk_zmp.py`), which falls
at 0.8 m/s. S1 is run S1 of `docs/plans/STREAMLINED_WALKING_POLICY_PLAN.md`, run as an early check: run 3's recipe
(parallel-ankle humanoid, 18 Dec) unchanged, on `robots/humanoid_streamlined.toml` at 47.4 kg (`total_mass_kg`, PR #3).

**Not as planned:** the plan's S1 adds `--real-motors` (motor speed limits in training). That flag is on the
unpushed `claude/k1-followups` branch, so this run trains with torque limits only. The speed check below shows what
that misses.

| | |
|---|---|
| Hardware | 1x RTX 4090, Runpod Secure Cloud US-NC-1, $0.89/h |
| Code | `claude/streamlined-strength-pages-256158` @ 454d610 |
| Throughput | 115,900 env steps/s (run 3: 138,300) |
| Training | 203M steps in 2,100 s (35 min) |
| Pod | 02:07-02:55 UTC, about 48 min: **~$0.72** by the clock (compute $0.71, 50 GB of disk under $0.01). Runpod billing had not posted when this was written |
| Final eval (203M) | reward 84.0, episode **985** / 1000, velocity error 0.128 m/s (with pushes and randomisation) |
| Last 5 evals (162-203M) | episode 1000, 997, 986, 997, 985 (mean 993); velocity error 0.125-0.130 m/s |
| Scripted rollout (`eval.json`) | 21 s course: **did not fall**; errors vx 0.061, vy 0.037 m/s, wz 0.118 rad/s; 0.56 m/s when moving |
| Foot spacing while walking (`gait_stats.json`) | min **0.168 m**, median 0.226 m (run 3: 0.162 / 0.193; the pass mark is 0.16) |

The final eval misses the plan's 990-step mark by 5 steps. The eval before it scored 997, so this is noise between
evals and not a trend, but it is reported as a miss.

## Tracking (`tracking.png`)

On the scripted course it follows +0.5 and **+1.0 m/s** forward, −0.4 m/s backward, 0.3 m/s sideways and 0.8 rad/s
turning, with no fall. Run 3 reached about 0.5-0.9 m/s on the 1.0 m/s step.

## Sim-to-sim (`sim2sim.json`): 9 of 9 pass

| Model | Walks 21 s | Distance | Peak torque / limit |
|---|---|---|---|
| training model on CPU | yes | 9.72 m | 0.82 |
| full model (`sim/humanoid_streamlined/scene.xml`, all collisions, mesh feet, face/hands, 500 Hz) | **yes** | 9.69 m | 0.85 |
| full, default soft contacts | yes | 9.58 m | 0.85 |
| full, 85 % motor strength | yes | 9.38 m | 0.87 |
| full, floor friction 0.5 | yes | 9.69 m | 0.85 |
| full, 0.5 m/s sideways shove at 8 s | yes | 9.59 m | 0.85 |
| full, 20 ms action delay | yes | 9.17 m | 0.77 |
| full, no robot-robot collisions | yes | 9.69 m | 0.85 |
| full, feet-only contacts | yes | 9.69 m | 0.85 |

No new self-contacts in any variant. Unlike runs 2 and 3, **no joint reaches its torque limit** (run 3 peaked at
1.0).

## Joints on the full model (`gait_stats.json`, from `gait_stats.py`)

`gait_stats.py` drives the same full-model run as `sim2sim.py` and records foot spacing (measured as `env.py` does,
sideways in the root frame) plus each leg joint's torque and speed. Motor speeds are taken from
`actuators/catalog.json` (rated rpm); the X10-200's no-load speed (80 rpm) is from
`docs/plans/STREAMLINED_HUMANOID_PLAN.md`.

| Joint | Motor | Peak torque / limit | 99th pct | Peak speed | Motor rated (no-load) | Over rated |
|---|---|---|---|---|---|---|
| hip pitch L / R | X10-200 | 0.42 / 0.67 | 0.33 / 0.36 | 5.7 / 6.2 rad/s | 7.75 (8.38) rad/s | 0 % |
| hip roll L / R | RH-25 | 0.52 / 0.57 | 0.41 / 0.47 | 1.8 / 1.6 | 2.62 | 0 % |
| hip yaw L / R | X8-120 | 0.29 / 0.59 | 0.23 / 0.21 | 3.0 / 6.8 | 13.3 | 0 % |
| **knee L** / R | X10-200 | **0.85** / 0.67 | 0.38 / 0.29 | **10.0** / 6.6 | 7.75 (8.38) | **0.37 %** (0.15 % over no-load) / 0 % |
| ankle pitch L / R | 2x X8-120 via RSU | 0.65 / 0.72 | 0.39 / 0.40 | 9.7 / 8.4 | 13.3 per crank | 0 % (virtual joint) |
| ankle roll L / R | 2x X8-120 via RSU | 0.62 / 0.60 | 0.20 / 0.21 | 10.4 / 9.2 | 13.3 per crank | 0 % (virtual joint) |

**The one real problem: the left knee spikes to 10.0 rad/s, faster than its motor can turn** (8.4 rad/s with no
load, less under load). It happens in short spikes, about 30 ms of the 21 s course, only on the left knee. The real
motor would lose torque there, so this gait is not yet one the hardware can do as is. Training with motor speed
limits (`--real-motors`) is the fix the plan already names. The ankle figures are for the virtual pitch/roll joints;
the crank motors' speeds need the RSU mapping (`engine/ankle/rsu.py`) before they can be compared.

## Not checked in this run

- Pushes: the plan's 200 N at 0.5 m/s, against the planned walker's 19 %.
- Ankle push-off torque at the crank motors (`HANDOFF.md` open item 1).
- The final CAD: `wave6/assembly-guide` still has one unmerged commit; the MJCF here is the current one.

## Files

The policy (`policy_latest.params`), all 22 checkpoints, the video and logs are in
`~/Documents/Daedalus-training-results/2026-12-22-humanoid-streamlined-S1/` on the owner's Mac (126 MB, checked
against SHA-256 sums taken on the pod: 289 of 289 files match). The pod was removed after the copy; this run can be
fine-tuned from those checkpoints but not resumed on Runpod.

## Next

- **S2** as planned, once `--real-motors` and `--skill walk_k1` are on this branch: fine-tune from this policy with
  motor speed limits, which should remove the knee spike, and the K1 command ranges.
- Then the push test and the RSU crank check above.
