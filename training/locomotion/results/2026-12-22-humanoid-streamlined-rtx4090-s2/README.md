# GPU run S2: streamlined humanoid, K1 walk with real motor limits, RTX 4090, 2026-12-22

**Result: S2 fixes S1's one real problem.** With motor speed limits in training (`--real-motors`), no leg joint
goes past its motor's rated speed: the knees peak at 7.6 rad/s, where S1's left knee reached 10.0. It also stays up
through every push in the test, including 300 N, where S1 lost 7 runs. It walks in 9 of 9 sim-to-sim variants.

**Two misses against the plan's marks:** the final eval's episode length (984 against 990) and its velocity error
(0.162 against 0.15 m/s). S2 learns the much wider K1 command ranges (up to 1.5 m/s forward and 1.8 rad/s turning,
against S1's), and on the same scripted course its errors match S1's. Both misses are still reported as misses.

S2 is run S2 of `docs/plans/STREAMLINED_WALKING_POLICY_PLAN.md`:
`--skill walk_k1 --real-motors --num-timesteps 400000000` on `robots/humanoid_streamlined.toml` at 47.4 kg.

**Not as planned:** the plan's S2 fine-tunes from S1. That isn't possible: `walk_k1` observes 5 frames of
history, so the policy's input is 5 times larger than S1's and S1's weights don't fit it. S2 trained from scratch
instead. There is also no ankle crank cap in training yet; PR #18 adds one (`--ankle-crank-cap-nm`), not merged.

| | |
|---|---|
| Hardware | 1x RTX 4090, Runpod Secure Cloud EUR-IS-2, $0.89/h |
| Code | `claude/streamlined-strength-pages-256158` @ 4b04997 (PR #14 merged) |
| Throughput | 115,700 env steps/s (S1: 115,900) |
| Training | 403M steps in 3,839 s (64 min) |
| Pod | 03:55-05:06 UTC, about 71 min: **~$1.05** by the clock (plan: ~$0.89, worst case $1.63). Runpod billing had not posted when this was written |
| Final eval (403M) | reward 78.9, episode **984** / 1000, velocity error **0.162** m/s (with pushes and randomisation) |
| Last 5 evals (322-403M) | episode 986, 973, 985, 988, 984 (mean 983; S1: 993); velocity error 0.162-0.167 m/s (S1: 0.125-0.130) |
| Scripted rollout (`eval.json`) | 21 s course: **did not fall**; errors vx 0.058, vy 0.039 m/s, wz 0.135 rad/s; 0.55 m/s when moving (S1: 0.061, 0.037, 0.118; 0.56) |
| Foot spacing while walking (`gait_stats.json`) | min **0.161 m**, median 0.197 m (S1: 0.168 / 0.226; the pass mark is 0.16) |

The training curve flattened from about 120M steps: from then on the evals held at episode 973-999 and velocity
error 0.165-0.18 m/s, so more steps on this recipe are unlikely to reach the marks.

## Sim-to-sim (`sim2sim.json`): 9 of 9 pass

| Model | Walks 21 s | Distance (S1) | Peak torque / limit (S1) |
|---|---|---|---|
| training model on CPU | yes | 9.43 m (9.72) | 0.97 (0.82) |
| full model (`sim/humanoid_streamlined/scene.xml`) | **yes** | 9.50 m (9.69) | 0.77 (0.85) |
| full, default soft contacts | yes | 9.50 m (9.58) | 0.78 (0.85) |
| full, 85 % motor strength | yes | 9.17 m (9.38) | 0.89 (0.87) |
| full, floor friction 0.5 | yes | 9.50 m (9.69) | 0.77 (0.85) |
| full, 0.5 m/s sideways shove at 8 s | yes | 9.46 m (9.59) | 0.77 (0.85) |
| full, 20 ms action delay | yes | 9.60 m (9.17) | 0.69 (0.77) |
| full, no robot-robot collisions | yes | 9.50 m (9.69) | 0.77 (0.85) |
| full, feet-only contacts | yes | 9.50 m (9.69) | 0.77 (0.85) |

S2 handles the 20 ms delay better than S1 (it walks further delayed than not), which fits its 5 frames of history.
On the full model every peak is lower than S1's. On the training model one joint reaches 0.97 of its limit, briefly.

## Joints on the full model (`gait_stats.json`, from S1's `gait_stats.py`)

Same measurement as S1 (`../2026-12-22-humanoid-streamlined-rtx4090-s1/gait_stats.py`, which now also reads
`obs_history`).

| Joint | Motor | Peak torque / limit (S1) | 99th pct | Peak speed (S1) | Motor rated (no-load) | Over rated |
|---|---|---|---|---|---|---|
| hip pitch L / R | X10-200 | 0.29 / 0.27 (0.42 / 0.67) | 0.20 / 0.18 | 3.5 / 2.9 (5.7 / 6.2) rad/s | 7.75 (8.38) rad/s | 0 % |
| hip roll L / R | RH-25 | 0.51 / 0.60 (0.52 / 0.57) | 0.41 / 0.50 | 1.5 / 1.3 (1.8 / 1.6) | 2.62 | 0 % |
| hip yaw L / R | X8-120 | 0.50 / 0.48 (0.29 / 0.59) | 0.24 / 0.24 | 3.9 / 3.7 (3.0 / 6.8) | 13.3 | 0 % |
| **knee L** / R | X10-200 | 0.64 / 0.77 (0.85 / 0.67) | 0.35 / 0.43 | **7.1** / 7.6 (**10.0** / 6.6) | 7.75 (8.38) | **0 %** (S1: 0.37 %) |
| ankle pitch L / R | 2x X8-120 via RSU | 0.61 / 0.64 (0.65 / 0.72) | 0.40 / 0.42 | 6.1 / 10.0 (9.7 / 8.4) | 13.3 per crank | 0 % (virtual joint) |
| ankle roll L / R | 2x X8-120 via RSU | 0.58 / 0.59 (0.62 / 0.60) | 0.22 / 0.19 | 7.3 / 10.1 (10.4 / 9.2) | 13.3 per crank | 0 % (virtual joint) |

**The knee spike is gone.** Both knees stay under the motor's rated speed, not only its no-load speed. The gait is
also more even between the legs: S1 drove the left leg much harder than the right.

## Pushes (`push_test.json`, from `walk_checks.py push`)

Same test as S1: a 0.1 s push on the pelvis from four sides at two gait moments, six weights from 46.0 to 47.2 kg,
48 runs per cell.

| Stayed up | 0.25 m/s | 0.33 m/s | 0.50 m/s | 0.67 m/s | 1.00 m/s |
|---|---|---|---|---|---|
| Undisturbed | 100 % | 100 % | 100 % | 100 % | 100 % |
| Pushed 100 N | 100 % | 100 % | 100 % | 100 % | 100 % |
| **Pushed 200 N** | 100 % | 100 % | **100 %** | 100 % | 100 % |
| **Pushed 300 N** | **100 %** (S1: 88 %) | **100 %** (S1: 98 %) | 100 % | 100 % | 100 % |
| *Planned walker, 200 N* | *85 %* | *85 %* | *19 %* | *6 %* | *not tested* |

**All 750 runs stay up.** S1's weak spot, 300 N from the right at slow speeds, is gone. S2 was trained with kicks up
to 0.8 m/s (S1: 0.6), and 300 N for 0.1 s on 47 kg is a 0.64 m/s kick, now inside the training range. The test has
no case past what S2 trained on, so a harder push test is needed to find its limit.

## Ankle crank motors (`ankle_cranks.json`, from `walk_checks.py ankle`)

| Crank motor | Torque peak (S1) | 99th pct | RMS | Over cap 52.5 N m (S1) | Over rated 43 | Speed peak (S1) | Over rated speed |
|---|---|---|---|---|---|---|---|
| ankle_a_left | 55.2 N m (77.0) | 44.7 | 15.5 | 0.03 % (0.04) | 1.39 % | 11.7 rad/s (12.1) | 0 % |
| ankle_b_left | 84.6 (88.2) | 46.8 | 13.8 | 0.69 % (0.28) | 1.24 % | 8.6 (**15.4**) | 0 % |
| ankle_a_right | 63.0 (55.3) | 45.7 | 19.2 | 0.13 % (0.03) | 2.56 % | 13.8 (8.7) | 0.02 % |
| ankle_b_right | 65.3 (84.7) | 40.7 | 13.4 | 0.13 % (0.35) | 1.05 % | 7.1 (10.3) | 0 % |

- **Both cranks over the cap at once never happens** (S1: 0.01 % on the left, at 1.00x the cap). The weaker crank
  peaks at 0.73x the cap on the left and 0.97x on the right.
- **Each crank still goes over the cap in short spikes**, up to 85 N m and for slightly more of the time than S1
  (up to 0.69 %). S2 runs the cranks harder on average: they are over rated torque for 1.0-2.6 % of the course.
- `ankle_b_left`'s speed spike (15.4 rad/s in S1) is gone. One crank, `ankle_a_right`, now passes rated speed for
  0.02 % of the course, still under no-load.
- Peak ankle pitch moment: 97.8 N m left, 102.8 N m right. PR #18 argues that this moment, not "both cranks over the
  cap", is what loads the shin; by its measure (0.9x at 210 N m, both cranks stalled) the shin is at about 1.8x here (S1: about 1.6x on the right, at 116 N m).

The cap is still not met with margin. PR #18's `--ankle-crank-cap-nm 52.5` in training is the next thing to try.

## Deploy checks (22 Dec, after the run)

S2 put through a deploy path on the Mac, with no GPU: ONNX export, a parity check against training, and a runtime and
safety layer in MuJoCo. That code was written on Daedalus branch `claude/streamlined-deploy` (commit 343567a, PR #28,
closed without merging) and is moving to its owning repos: export, parity and gains to knossos, the runtime and safety
layer to theseus, and the contract to minos. The S2 policy itself is in the theseus release `policies-v1`. All of it
uses the robot file as it was on 22 Dec, with the MIT-limited gains of Daedalus PR #24 (kp 500 / kd 5 on hip and knee).
S2 trained on the older gains, so these are the gains the real robot will run, not the ones it learned on. Files in
`deploy/`.

| Check | Result |
|---|---|
| Export: ONNX vs Brax, 256 observations | 1.6e-6 (policy.onnx 1.1 MB, observation 47 x 5) |
| Parity, deploy runtime + ONNX vs env.py + Brax, 3 s at 0.5 / 1.0 / 1.5 m/s | 2.0e-7 / 2.9e-7 / 1.6e-6 rad, nothing latched |
| `run_mujoco`: DAMPING, READY (3 s), POLICY, 10 s at 1.0 m/s | POLICY to the end, no faults, no watchdog trips, 5.3 m |

**Top speed** (`deploy/topspeed.json`). How it was measured: for each forward command, two runs of the deploy runtime
in MuJoCo from standing, through DAMPING and READY to POLICY, one 10 s and one 14 s long. Steady speed is the extra
distance the 14 s run covers, divided by the extra 4 s, so the start-up and the first steps cancel out.

| Command vx, m/s | 0.5 | 1.0 | 1.2 | 1.5 | 1.8 | -0.5 | -0.8 |
|---|---|---|---|---|---|---|---|
| Reached, m/s | 0.48 | 0.95 | 1.09 | **1.30** | 1.30 (clipped to 1.5) | -0.38 | -0.60 |

S2 tops out at 1.30 m/s, 87 % of its trained maximum, and stays about 5 % under the command up to 1.0 m/s. Backwards
it reaches about 75 % of the command. The runtime clips commands to the trained ranges, so asking for 1.8 m/s gives the
1.5 m/s walk. For comparison, `humanoid_dynamic`'s `walk_k1` reached 1.32 m/s at 1.5 m/s in the same check.

## Not checked in this run

- The final CAD: `wave6/assembly-guide` still has an unmerged commit.
- Pushes while turning or walking sideways, on low friction, or past 300 N.

## Files

The policy (`policy_latest.params`), all 22 checkpoints, the video (`rollout.mp4`, `frames.png`) and logs are in
`~/Documents/Daedalus-training-results/2026-12-22-humanoid-streamlined-S2/` on the owner's Mac (79 MB packed,
checked against SHA-256 sums taken on the pod: 292 of 292 files match). The pod was removed after the copy.

## Next

- **S3** (the plan's retries), only on the owner's yes: S2's recipe plus `--ankle-crank-cap-nm 52.5` (PR #18), to bring
  the crank spikes under the cap, and a look at why the final eval holds at 984. Plan price ~$0.89-1.78.
- A harder push test on S2, on the Mac at no cost. (Top speed: done, see Deploy checks.)
- Export S2 for the site as a learned walk beside the planned walk (`export_rollout.py`).
