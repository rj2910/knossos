# GPU run S3a: streamlined humanoid, K1 walk with the ankle crank cap, RTX 4090, 2026-12-22

**Result: S3a does what the cap was for, in the case that matters.** With the cranks hard-capped at 52.5 N m on the
full model, as in training, S3a stays up through all 12 sideways shoves up to 400 N. It needs the cap for at most
1.3 % of the course on any crank, and both cranks of one ankle are at the cap together for at most 0.08 %. S2 falls
in 2 of the same 12 shoves, and leans on the cap up to 4.3 % of the time, with both cranks at the cap up to 0.66 %.
It walks 9 of 9 sim-to-sim variants, about 0.5 m further than S2 on the same course. Its foot spacing passes the plan
mark: 0.168 m, where S2 on the same model is at 0.154.

**Misses against the plan's marks:**
- The final eval's episode length is 980 against 990, and its velocity error 0.173 against 0.15 m/s. Both are
  slightly worse than S2's (984, 0.162).
- **The right knee now goes past its motor's no-load speed:** 9.9 rad/s against 8.38, for 0.47 % of the course.
  S2 on the same model peaks at 8.1. This is a new regression.
- Without the cap, the PD law still asks a crank for up to 77 N m. Only the cap keeps it at 52.5. The firmware
  must enforce the cap on the robot, as training did.

S3a is the plan's S3 (`docs/plans/STREAMLINED_WALKING_POLICY_PLAN.md`): S2's recipe plus
`--ankle-crank-cap-nm 52.5` (Daedalus PR #18), on `robots/humanoid_streamlined.toml` at 46.3 kg. It trained from
scratch, as S2 did, for the same reason. It is the first pod run from knossos, and the first on the rebuilt model
(Daedalus #33, icarus v0.2.0). S2 trained on the model before that rebuild, so this folder re-measures S2 on today's
model wherever the two are compared (`s2_on_same_model.json`).

| | |
|---|---|
| Hardware | 1x RTX 4090, Runpod, $0.89/h |
| Code | knossos `main` @ 622c9ad; model and spec from icarus v0.2.0 (7c26c91), motor data from Daedalus 8348137 |
| Command | `--skill walk_k1 --real-motors --ankle-crank-cap-nm 52.5 --num-timesteps 400000000` (`run.json`) |
| Throughput | 114,800 env steps/s (S2: 115,700) |
| Training | 403M steps in 3,946 s (66 min), 22:57-00:09 UTC |
| Cost | **about $2.18** in all (plan: ~$0.89-1.78). It includes the first start and the time the pod sat stopped (below) |
| Final eval (403M) | reward 78.4, episode **980** / 1000, velocity error **0.173** m/s (with pushes and randomisation) |
| Last 5 evals (322-403M) | episode 981, 982, 982, 974, 980 (mean 980; S2: 983); velocity error 0.172-0.174 m/s (S2: 0.162-0.167) |
| Scripted rollout (`eval.json`) | 21 s course: **did not fall**; errors vx 0.070, vy 0.032 m/s, wz 0.133 rad/s; 0.58 m/s when moving (S2: 0.058, 0.039, 0.135; 0.55) |
| Foot spacing while walking (`gait_stats.json`) | min **0.168 m**, median 0.215 m (S2 on the same model: 0.154 / 0.195; the pass mark is 0.16) |

The curve flattened from about 140M steps. After that the evals held at episode 964-990 and velocity error
0.172-0.185 m/s. As with S2, more steps on this recipe are unlikely to reach the marks.

**How the run went, honestly:**
- **The first start was stopped by hand.** It ran 22:33-22:38 UTC (`train.attempt1.log`): knossos's `run_on_pod.sh`
  at 622c9ad did not fetch the model, so the model files were missing. The fetch was run by hand on the pod
  (it took about 15 minutes, one mesh at a time), and the script was started again at 22:56.
- **Training itself ran cleanly,** 22:57-00:09 UTC (`train.log`).
- **The results were nearly lost.** The pod reached its stop time before anyone copied them. Then its machine's GPU
  was given to someone else, so the pod could not restart, and it sat stopped until the results were recovered from
  its disk. They were packed and checked against SHA-256 sums: 289 of 289 files match.

Both problems are fixed in knossos: PR #5 fetches the model after the clone, in seconds. PR #6 packs and checks the
results before the pod stops, writes `DONE`, and copies them to a network volume if one is mounted.

## Sim-to-sim (`sim2sim.json`): 9 of 9 pass

| Model | Walks 21 s | Distance (S2) | Peak torque / limit (S2) |
|---|---|---|---|
| training model on CPU | yes | 10.06 m (9.43) | 0.72 (0.97) |
| full model (`sim/humanoid_streamlined/scene.xml`) | **yes** | 10.05 m (9.50) | 0.74 (0.77) |
| full, default soft contacts | yes | 9.99 m (9.50) | 0.61 (0.78) |
| full, 85 % motor strength | yes | 9.69 m (9.17) | 0.75 (0.89) |
| full, floor friction 0.5 | yes | 10.05 m (9.50) | 0.74 (0.77) |
| full, 0.5 m/s sideways shove at 8 s | yes | 10.02 m (9.46) | 0.74 (0.77) |
| full, 20 ms action delay | yes | 10.09 m (9.60) | 0.62 (0.69) |
| full, no robot-robot collisions | yes | 10.05 m (9.50) | 0.74 (0.77) |
| full, feet-only contacts | yes | 10.05 m (9.50) | 0.74 (0.77) |

The S2 figures here are S2's recorded ones, on the model before Daedalus #33. S3a follows the scripted course more
closely: it moves faster when asked, so it covers more ground. Every peak torque is lower than S2's.

## Ankle crank motors, as the checks measure them (`ankle_cranks.json`, from `walk_checks.py ankle`)

`walk_checks.py` and `sim2sim.py` clip torques only to the joint efforts. They do **not** apply the motor lines or the
crank cap that training used, so the crank torques below are what the PD law **asks** for. In the table, "S2" is S2
on today's model (`s2_on_same_model.json`).

| Crank motor | Asked peak (S2) | 99th pct (S2) | Over cap 52.5 N m (S2) | Over rated 43 (S2) | Speed peak (S2) |
|---|---|---|---|---|---|
| ankle_a_left | 53.0 N m (52.1) | 41.9 (42.4) | 0.01 % (0.00) | 0.70 % (0.86) | 12.6 rad/s (12.1) |
| ankle_b_left | 73.4 (77.8) | 42.9 (46.8) | 0.16 % (0.61) | 0.99 % (1.29) | 7.1 (9.1) |
| ankle_a_right | 55.8 (77.9) | 40.6 (44.2) | 0.04 % (0.12) | 0.66 % (1.70) | 12.2 (**15.6**, over rated 0.12 %) |
| ankle_b_right | 75.3 (62.5) | 47.9 (42.2) | **0.73 %** (0.26) | 1.36 % (0.92) | 7.5 (8.2) |

- **Both cranks over the cap at once: never**, for S3a as for S2.
- **Three of four cranks ask for less than S2's at the 99th percentile.** The exception is `ankle_b_right`, which is
  also over the cap for longer: 0.73 % of the course, against 0.26 % for S2. `ankle_a_left` is close to zero for
  both (0.01 % against 0.00 %).
- No crank goes past its rated speed. On the same model, S2's `ankle_a_right` does.
- Peak ankle pitch moment asked for: 106 N m left, 111 N m right (S2 on the same model: 89, 89).

So training under the cap did **not** teach the policy to stay under it unaided. What it learned is to walk and
recover with the cap in place, which the next section tests.

## Ankle crank motors with the cap in place (`capped_course.json`, from `capped_course.py`)

`capped_course.py` (in this folder) runs the same full-model course with the limits training used, through the same
`MotorLimits` class as `env.py`. That means each leg motor's torque-speed line, and both crank motors of each
parallel ankle limited at the cap. The robot gets only what the motors give. It is the closest check to the robot,
assuming its firmware enforces the cap.

**The scripted course** (motor strength 1.0; 0.85 gave the same falls):

| | Walks 21 s | Distance | Most time a crank is at the cap | Both cranks at the cap | Peak pitch moment given |
|---|---|---|---|---|---|
| S3a, cap 52.5 | yes | 10.04 m | 0.86 % (`ankle_b_right`) | 0 % | 87 / 94 N m |
| S2, cap 52.5 | yes | 9.27 m | 0.69 % (`ankle_b_left`) | 0 % | 78 / 85 N m |

On the course alone, the cap hardly binds for either policy.

**Sideways shoves** at 8.0 or 8.34 s (half a gait cycle apart), left and right, of 0.43 / 0.65 / 0.86 m/s, about
200 / 300 / 400 N for 0.1 s. That makes 4 runs per cell:

| Stayed up | 200 N | 300 N | 400 N | Most time a crank is at the cap | Both cranks at the cap |
|---|---|---|---|---|---|
| **S3a, cap 52.5** | 4/4 | **4/4** | **4/4** | 1.3 % | **0.08 %** |
| S2, cap 52.5 | 4/4 | 3/4 | 3/4 | 4.3 % | 0.66 % |
| S3a, no cap (motor lines only) | 4/4 | 4/4 | 4/4 | | |
| S2, no cap (motor lines only) | 4/4 | 3/4 | 3/4 | | |

S2's two falls happen with and without the cap, so the cap is not what fells it. But under the cap, S2 needs it
three times as often as S3a, and both its cranks hit the cap together about eight times as often. This is the clearest
difference between the runs. It comes from only 24 shoves per policy, so it points the way but proves nothing.

## Joints on the full model (`gait_stats.json`, from S1's `gait_stats.py`)

| Joint | Motor | Peak torque / limit (S2 same model) | Peak speed (S2 same model) | Motor rated (no-load) | Over rated |
|---|---|---|---|---|---|
| hip pitch L / R | X10-200 | 0.29 / 0.26 (0.25 / 0.26) | 3.7 / 4.0 (3.7 / 3.4) rad/s | 7.75 (8.38) | 0 % |
| hip roll L / R | RH-25 | 0.41 / 0.44 (0.39 / 0.48) | 1.4 / 1.3 (1.5 / 1.4) | 2.62 | 0 % |
| hip yaw L / R | X8-120 | 0.31 / 0.23 (0.44 / 0.42) | 3.3 / 3.5 (4.5 / 3.7) | 13.3 | 0 % |
| **knee L / R** | X10-200 | 0.59 / 0.74 (0.51 / 0.67) | 8.5 / **9.9** (8.1 / 8.1) | 7.75 (8.38) | **0.16 / 0.89 %** (0.05 / 0.09); past no-load 0.03 / **0.47 %** (0 / 0) |
| ankle pitch L / R | 2x X8-120 via RSU | 0.58 / 0.61 (0.48 / 0.48) | 7.6 / 8.2 (6.1 / 10.0) | 13.3 per crank | 0 % (virtual joint) |
| ankle roll L / R | 2x X8-120 via RSU | 0.38 / 0.34 (0.42 / 0.49) | 7.8 / 6.9 (8.1 / 11.7) | 13.3 per crank | 0 % (virtual joint) |

**The knees are S3a's weak point.** Both pass the motor's rated speed, and the right knee passes its no-load speed
for 0.47 % of the course. Training's motor lines give no pushing torque past no-load speed, but nothing stops the leg
being driven faster than that, and no reward term keeps joint speed down.
S2 on the same model passes rated speed only briefly (0.05-0.09 %), and never no-load. On the old model S2's knees
were at 0 %, so part of the change comes from the rebuilt model, part from S3a.

## Not checked in this run

- The planned walker's full push test (`walk_checks.py push`: 750 runs, front, back and sides, six weights). The
  shoves above are sideways only, at one weight.
- Pushes while turning or walking sideways, on low friction, or past 400 N.
- Top speed, and the deploy path (export, parity, `run_mujoco`) for S3a.

## Files

The policy (`policy_latest.params`), all 21 checkpoints, the video (`rollout.mp4`, `frames.png`) and the pod logs
are in `~/Documents/Daedalus-training-results/2026-12-22-humanoid-streamlined-S3a/` on the owner's Mac. They come
packed as `s3a.tar.zst`, checked against the SHA-256 sums taken on the pod: 289 of 289 files match. No weights are
in git. This folder has the small files: `run.json`, `eval.json`, `metrics.jsonl`, the plots, both pod logs, the
check outputs, and `capped_course.py` with its results.

## Next

- **S3 run 2 is worth it only to fix the knees,** on the owner's yes. Same recipe and cap, plus a term that keeps
  joint speed under the motor's rated speed: a soft penalty above rated, or a hard limit at no-load in
  `motors.py`'s lines. Same price as S3a's training, about $1.00-1.10 with the new pod script, if nothing goes wrong.
- Before that, on the Mac at no cost:
  - the full push test with the cap in place, to confirm S3a's lead over S2 with more than 24 shoves;
  - add the motor limits as an option to `walk_checks.py` / `sim2sim.py`, so the checks match training. That code is
    Daedalus's, so it is a change there or a knossos override.
