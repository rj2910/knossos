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

## Pushes (`push_test.json`, from `walk_checks.py push`, 22 Dec, CPU)

The planned walker's push test (`sim/walk_zmp.py test`, `handoff/streamlined/HANDOFF.md`) on the full model: a push
on the pelvis for 0.1 s from the front, back, left and right (in the robot's heading), at two moments half a gait
cycle apart, at six weights from 46.0 to 47.2 kg. That is 48 runs per cell (6 undisturbed). A run counts if the robot
is still up 4.6 s after the push. 750 runs, 2 min on the Mac.

| Stayed up | 0.25 m/s | 0.33 m/s | 0.50 m/s | 0.67 m/s | 1.00 m/s |
|---|---|---|---|---|---|
| Undisturbed | 100 % | 100 % | 100 % | 100 % | 100 % |
| Pushed 100 N | 100 % | 100 % | 100 % | 100 % | 100 % |
| **Pushed 200 N** | 100 % | 100 % | **100 %** | 100 % | 100 % |
| Pushed 300 N | 88 % | 98 % | 100 % | 100 % | 100 % |
| *Planned walker, 200 N* | *85 %* | *85 %* | *19 %* | *6 %* | *not tested: falls unpushed from 0.8* |
| *Planned walker, 300 N* | *69 %* | *29 %* | *12 %* | *2 %* | |

**The plan's push mark passes by a wide margin: 48 of 48 at 200 N and 0.5 m/s, against the walker's 19 %.** The
comparison favours the policy: it was trained with random kicks up to 0.6 m/s, and 200 N for 0.1 s on 47 kg is a
0.43 m/s kick, inside that range. 300 N (0.64 m/s) is just past it.

**The one weak spot:** all 7 falls are the same case: 300 N from the right, at the same gait moment, at 0.25 and
0.33 m/s, at every weight. A larger `push_vel` in training is the obvious fix to try in S2.

## Ankle crank motors (`ankle_cranks.json`, from `walk_checks.py ankle`)

The 21 s course on the full model, with each ankle's virtual pitch/roll motion and torque mapped to its two X8-120
crank motors through the RSU Jacobian (`engine/ankle/rsu.py` and the spec's `rsu_ankle` transmissions):
alpha_dot = J q_dot, tau_motor = J^-T tau_joint. Push-off cap: half of peak, 52.5 N m (`HANDOFF.md` open item 1:
both motors stalled together overload the shin, 0.9x).

| Crank motor | Torque peak | 99th pct | RMS | Over cap | Over rated (43) | Speed peak | Over rated speed |
|---|---|---|---|---|---|---|---|
| ankle_a_left | 77.0 N m | 37.6 | 14.2 | 0.04 % | 0.07 % | 12.1 rad/s | 0 % |
| ankle_b_left | 88.2 | 43.8 | 13.7 | 0.28 % | 1.13 % | **15.4** | 0.11 % |
| ankle_a_right | 55.3 | 42.7 | 18.4 | 0.03 % | 0.89 % | 8.7 | 0 % |
| ankle_b_right | 84.7 | 38.6 | 12.5 | 0.35 % | 0.70 % | 10.3 | 0 % |

Rated speed 13.3 rad/s (127 rpm), no-load 16.6 rad/s (158 rpm, from the catalog's notes), peak torque 105 N m.

- **Each crank goes over the cap in short spikes** (up to 88 N m, 0.03-0.35 % of the course), all under peak.
- **The shin case, both cranks over the cap at once, is reached but not exceeded:** on the left ankle for 0.01 % of
  the course (about 2 ms), with the weaker motor at exactly 1.00x the cap; never on the right (0.93x at most).
- `ankle_b_left` turns at up to 15.4 rad/s, past its rated speed but under no-load, for 0.11 % of the course. With
  the left knee, this is the left leg driving hard at the same moments.

So the cap is not met with margin yet. Capping crank torque in training (a per-motor limit through the RSU, or a
torque penalty above the cap) belongs with `--real-motors` in S2.

## Not checked in this run

- The final CAD: `wave6/assembly-guide` still has one unmerged commit; the MJCF here is the current one.
- Pushes while turning or walking sideways, and on low friction.

## Files

The policy (`policy_latest.params`), all 22 checkpoints, the video and logs are in
`~/Documents/Daedalus-training-results/2026-12-22-humanoid-streamlined-S1/` on the owner's Mac (126 MB, checked
against SHA-256 sums taken on the pod: 289 of 289 files match). The pod was removed after the copy; this run can be
fine-tuned from those checkpoints but not resumed on Runpod.

## Next

- **S2** as planned, once `--real-motors` and `--skill walk_k1` are on this branch: fine-tune from this policy with
  motor speed limits, which should remove the knee spike, and the K1 command ranges. Add to it: a crank torque cap
  at half of peak through the RSU, and larger training kicks for the 300 N side push.
- Rerun `walk_checks.py push` and `ankle` on S2; the S1 numbers above are the baseline.
