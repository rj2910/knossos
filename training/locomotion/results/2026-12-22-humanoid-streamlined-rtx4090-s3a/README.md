# GPU run S3a: streamlined humanoid, K1 walk with the ankle crank cap, RTX 4090, 2026-12-22

> **Updated after the free checks** (section "Free checks after the merge", below). The full push test, 990 runs per
> policy, replaces the 24-shove comparison. Both policies survive all 100-300 N pushes with the cap in place, and
> S3a and S2 survive about equally overall. What sets S3a apart is that it **does not depend on the cap**: it survives
> as many pushes with it as without (960 / 958 of 990), while the cap costs S2 18 runs (973 -> 955). The right knee's
> 9.9 rad/s was an artefact of checks without motor limits. With them, as on the robot, it passes no-load by 0.07
> rad/s for 2 ms at a time, while the motor gives no torque. It does not matter on the robot.
>
> **Deploy checks passed** (section "Deploy checks", below): export, parity on theseus's runtime, the 21 s course
> and a 1.0 m/s walk in theseus's MuJoCo backend, top speed 1.42 m/s (S2: 1.30), and the contract under minos v0.4.0
> with strict gains. At 40 V S3a still walks at 1.5 m/s. No speed limit is needed.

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
  S2 on the same model peaks at 8.1. *(Resolved by the free checks: with the motor limits applied it is 8.45 rad/s
  for 8 ms in all, with no motor torque; see below.)*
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

## Free checks after the merge (Mac, no pods)

### Full push test with the motor limits (`capped_push.json`, from `capped_push.py`)

`walk_checks.py push`'s protocol (walk at a held speed, push the pelvis for 0.1 s in the robot's own heading, at 4.0 s
or half a gait cycle later, up 4.6 s after it), with 400 N added. That is 6 weights (46.0-47.2 kg) x (5 undisturbed
+ 5 speeds x 4 forces x 4 sides x 2 moments) = 990 runs per policy, on today's model, with the motor limits training
used. Each policy ran twice: crank cap 52.5 N m, and the crank motors' own lines with no cap.

| Stayed up | Undisturbed | 100 N | 200 N | 300 N | 400 N | All |
|---|---|---|---|---|---|---|
| **S3a, cap 52.5** | 30/30 | 240/240 | 240/240 | 240/240 | **210/240** | **960/990** |
| S3a, no cap | 30/30 | 240/240 | 240/240 | 240/240 | 208/240 | 958/990 |
| **S2, cap 52.5** | 30/30 | 240/240 | 240/240 | 240/240 | **205/240** | **955/990** |
| S2, no cap | 30/30 | 240/240 | 240/240 | 239/240 | 223/240 | 973/990 |

- **Front and back: every push up to 400 N stays up, for both policies, with and without the cap.**
- **Weight makes no difference:** each weight loses 4-6 of 160 pushes.
- **400 N sideways** is where the falls are. Each policy has one weak case:

  | 400 N, 30 runs each | Left at 4.0 s | Left at 4.33 s | Right at 4.0 s | Right at 4.33 s |
  |---|---|---|---|---|
  | S3a, cap 52.5 (no cap) | 29 (27) | 30 (30) | 29 (30) | **2 (1)** |
  | S2, cap 52.5 (no cap) | **0 (24)** | 30 (30) | 25 (24) | 30 (26) |

  - S3a's weak case, a push to the right half a cycle in, fails with or without the cap. So it is a limit of the
    policy, not of the cap.
  - S2's weak case, a push to the left at 4.0 s, is **caused by the cap**: 24 of 30 stay up without it, none with it.
- **Time at the cap**, as a share of each run, for the crank that sits there longest:

  | | Undisturbed (max) | 100-300 N (median) | 400 N (median / max) | Both cranks of one ankle (median / max) |
  |---|---|---|---|---|
  | S3a | 4.1 % at 1.0 m/s; 0.1-0.8 % below | 0.6-0.7 % | 1.4 / 9.3 % | 0.02-0.04 / 3.2 % |
  | S2 | 1.9 % | 1.3 % | 1.7 / 9.9 % | 0.00 / 2.9 % |

  S3a usually spends less time at the cap than S2, but more at 1.0 m/s undisturbed. Runs that fell had a crank at the
  cap for a median 7.5 % of the time, against 1.0-1.5 % for 400 N runs that stayed up.

The 24-shove comparison above (12/12 against 10/12) pointed the right way only in part. Over 990 runs, survival under
the cap is about even. The real difference is that S3a learned to recover within the cap, while S2 needs more than
52.5 N m in one of its recoveries.

### Knee speed (`knee_speed.json`, from `knee_speed.py`)

The X10-200's no-load speed is 80 rpm, 8.38 rad/s (rated speed: 74 rpm, 7.75 rad/s). On the 21 s course, full model:

| | Peak | Past no-load | Past rated |
|---|---|---|---|
| S3a right knee, joint efforts only (as `gait_stats.py`) | 9.86 rad/s | 98 ms (0.47 %), 6 times | 0.89 % |
| **S3a right knee, motor limits (as training and the robot)** | **8.45 rad/s** | **8 ms (0.04 %), 4 times x 2 ms** | 0.75 % |
| S3a left knee, motor limits | 8.40 | 2 ms | 0.15 % |
| S2 knees, either way | 8.14-8.16 | 0 | 0.05-0.10 % |

- **When:** only in the 1.0 m/s stretch of the course (6-10 s), once a gait cycle, at the right leg's phase 0.47-0.50.
  That is toe-off: the knee bends fast as the foot leaves the ground (on the ground in half the cases, just off it in
  the other half).
- **Without motor limits,** the PD law keeps pushing the knee along (2-31 N m in the direction of motion, 57-100 % of
  the time past no-load), which no real motor can do. That is where the 9.9 rad/s came from.
- **With motor limits,** the PD law asks for 16-40 N m, but past no-load the motor's line gives **0 N m**, so the knee
  is carried 0.07 rad/s (0.8 %) past no-load by the leg's momentum for 2 ms, then slows.

**Judgement: it does not matter on the robot.** The motor cannot drive the knee past no-load, and the model already
says so: training used the same lines, so the policy has learned to walk with them. A 0.8 % overshoot for 2 ms means
the back-EMF is briefly about 0.4 V above a 48 V bus. That is a tiny regenerated current with no risk to the driver
or the bus. The cost is a few milliseconds of knee tracking error at toe-off, which the policy already sees in
training. One caveat: on a sagging battery the no-load speed falls with the voltage (about 7.7 rad/s at 44 V), so the
knee would run on its line more often at 1.0 m/s. That limits speed, not safety. `demand.py --bus-voltage 40` checks
a policy on a nearly empty pack; training at a lower voltage (the task's `bus_voltage`, env.py) or capping the command
at about 0.9 m/s would cover it.

## Deploy checks (22-23 Dec, Mac, no pods)

S3a put through the same deploy path as S2 (S2 README, "Deploy checks"), on the model knossos pins today (icarus
v0.2.0). The training code and robot file are unchanged from the run's commit, 622c9ad. The runtime is theseus `main`
@ a839184 (MuJoCo backend: simulated motors with their torque-speed lines, kokalos's MIT frame, the crank guard aiming
2 N m under the 52.5 N m cap). S2's figures came from the earlier runtime on Daedalus PR #28, so the comparisons below
cross runtimes. Files in `deploy/`; the tool is `deploy_checks.py`.

| Check | Result |
|---|---|
| Export (`export_sim2real.py`): ONNX vs Brax, 256 observations | **3.0e-6** (policy.onnx 1.1 MB, observation 47 x 5; S2: 1.6e-6) |
| Contract (`tools/check_export.py`, minos v0.4.0, `--strict-gains`) | **0 errors, 0 gains-rule errors.** 54 warnings, all known: rounded position limits (icarus's MJCF writer) and no speed limit on the joints the policy holds |
| Parity: theseus runtime + ONNX vs env.py + Brax, 150 steps (vx 0.5, then 0.3 / vy 0.2, then wz 0.5) | **observation 1.1e-6, action 1.1e-6, target 2.7e-7 rad**, nothing latched (`parity.json`; S2: 2.0e-7-1.6e-6 rad) |
| `theseus-sim`, DAMPING -> READY_POSE (3 s) -> WALK, 10 s at 1.0 m/s | WALK to the end, no faults, no watchdog trips, 6.5 m (S2: 5.3 m). Real crank peak 52.4 N m, never over the cap (`run_mujoco.json`) |
| `theseus-sim`, the 21 s course | WALK to the end, no faults, 10.1 m walked. Crank guard cut push-off on 33 / 116 of 12,000 ticks (left / right); real crank peak 50.7 N m (`run_mujoco_course.json`) |

**Top speed** (`deploy/topspeed.json`), measured as for S2: a 10 s and a 14 s run per command, steady speed from the
extra 4 s.

| Command vx, m/s | 0.5 | 1.0 | 1.2 | 1.5 | 1.8 | -0.5 | -0.8 |
|---|---|---|---|---|---|---|---|
| S3a reached, m/s | 0.56 | 1.04 | 1.22 | **1.42** | 1.42 (clipped to 1.5) | -0.39 | -0.61 |
| S2 reached (old runtime) | 0.48 | 0.95 | 1.09 | 1.30 | 1.30 | -0.38 | -0.60 |

S3a tracks forward commands within 5 % up to 1.2 m/s and tops out at 1.42 m/s, 95 % of its trained maximum. Backwards
it reaches about 77 % of the command, like S2. Every run stayed in WALK with nothing latched.

**The 40 V check** (`deploy/demand_40v.json`, from `demand.py` via `demand_s3a.py`). Full model, real motor lines,
2 s still, 3 s at half speed, 10 s at the top speed, 2 s still. At 40 V the X10-200 knee's no-load speed falls from
8.38 to 6.98 rad/s, and the X8-120 crank's from 16.6 to 13.8 rad/s.

| | 1.0 m/s | 1.2 m/s | 1.5 m/s |
|---|---|---|---|
| 48 V: speed reached; right knee past no-load | 1.05 m/s; 0.15 % | 1.23; 0.18 % | 1.48; 0.13 % |
| **40 V**: speed reached; right knee past no-load | **1.05 m/s; 0.56 %** | **1.23; 0.86 %** | **1.48; 1.58 %** |
| 40 V: peak crank speed / no-load | 12.3 / 13.8 rad/s | 11.9 / 13.8 | 11.5 / 13.8 |

**No speed limit is needed for a sagging pack.** At 40 V S3a still walks at every speed up to 1.5 m/s and reaches
the same speeds as at 48 V. The knee rides its (lower) line more often, up to 1.6 % of the time at 1.5 m/s, carried
past by the leg as before. The cranks keep at least 1.5 rad/s in hand. If the owner wants margin anyway, clamp the
command to 1.2 m/s below about 42 V: that keeps the knee past no-load under 1 % of the time.

**Not in git:** policy.onnx (the weights) and sim2real.yaml (the same document as the contract). They are in
`~/Documents/Daedalus-training-results/2026-12-22-humanoid-streamlined-S3a/export/` on the owner's Mac, with the
parity record `parity_s3a.npz`. The ONNX's SHA-256 is in `deploy/policy_contract.json` (1a99ea72...). The contract's
`source.daedalus_commit` holds knossos's 622c9ad: the field name predates the split.

## On icarus v0.3.0 (23 Dec)

knossos moved its model pin to icarus v0.3.0 (df1237a, from Daedalus 571175e, #42: covers, straps and screws). The
drawn model goes from 41.18 to 41.29 kg: each shank +42.1 g, the torso frame (`waist_frame`) +23.0 g, CoM 0.8 mm
lower. Training still scales the robot to 46.3 kg, so the policy sees the same total mass. S3a re-checked on the new
model (files in `icarus-v0.3.0/`):

| Check | v0.2.0 | **v0.3.0** |
|---|---|---|
| sim2sim, 9 variants | 9/9, full model 10.05 m, peak 0.74 | **9/9**, full model 10.07 m, peak 0.73 |
| Capped course (cap 52.5): most time a crank is at the cap; both at once | 0.86 %; 0 % | **0.91 %; 0 %**, 10.05 m |
| theseus-sim, 21 s course | no faults, crank peak 50.7 N m | **no faults**, crank peak 50.7 N m, never over the cap |

The other checks are not rerun. The push test already covered 46.0-47.2 kg; the export and contract don't depend on
the MJCF masses. CI's planned walker runs its six weights on the new model.

## On icarus v0.4.0 (23 Dec)

knossos moved its model pin to icarus v0.4.0 (49c8baf, from Daedalus 1ba3c66, build round 2). The drawn model goes
from 41.29 to 41.65 kg: pelvis +144.2 g, torso frame (`waist_frame`) +198.3 g, waist bracket +15.0 g, CoM 2.6 mm
higher (636.6 -> 639.2 mm). Joints, limits and actuators are unchanged; sim kd follows the inertia (at most +1 %).
Training still scales the robot to 46.3 kg. S3a re-checked on the new model (files in `icarus-v0.4.0/`):

| Check | v0.3.0 | **v0.4.0** |
|---|---|---|
| sim2sim, 9 variants | 9/9, full model 10.07 m, peak 0.73 | **9/9**, full model 9.99 m, peak 0.73; weak motors 9.63 m (was 9.69) |
| Capped course (cap 52.5): most time a crank is at the cap; both at once | 0.91 %; 0 %, 10.05 m | **0.89 %; 0 %**, 9.96 m |
| theseus-sim, 21 s course | no faults, 10.08 m, crank peak 50.7 N m, push-off cuts 32 / 113 | **no faults**, 9.99 m, crank peak 51.3 N m, never over the cap, push-off cuts 29 / 111 |

Distances drop by under 1 % and the crank peak rises 0.6 N m, still under the 52.5 cap. The other checks are not
rerun, for the same reasons as on v0.3.0.

## Not checked in this run

- Pushes while turning or walking sideways, on low friction, or past 400 N.
- The knee and cranks at a sagging bus voltage.
- Top speed, and the deploy path (export, parity, `run_mujoco`) for S3a.

## Files

The policy (`policy_latest.params`), all 21 checkpoints, the video (`rollout.mp4`, `frames.png`) and the pod logs
are in `~/Documents/Daedalus-training-results/2026-12-22-humanoid-streamlined-S3a/` on the owner's Mac. They come
packed as `s3a.tar.zst`, checked against the SHA-256 sums taken on the pod: 289 of 289 files match. No weights are
in git. This folder has the small files: `run.json`, `eval.json`, `metrics.jsonl`, the plots, both pod logs, the
check outputs, and `capped_course.py` with its results.

## Next

S3 run 2 is skipped (owner, 22 Dec). S3a goes to theseus:
- **The handoff:** publish policy.onnx as a theseus release asset, beside S1/S2's `policies-v1`, with the contract
  from `deploy/`. Then theseus runs its own tests on it (parity record: `parity_s3a.npz`).
- **When knossos moves to icarus v0.3.0** (Daedalus #42, +0.11 kg drawn, training mass stays 46.3 kg): rerun the
  short sim2sim. The push test already covers 46.0-47.2 kg.
- **On the robot:** the crank guard must stay on. At 1.0 m/s the real crank peak is 52.4 N m against the 52.5 cap,
  so the guard's 2 N m margin is used up by the crank motors' own PD.
- Optional: add the motor limits to `walk_checks.py` / `sim2sim.py`, so the checks match training. That code is
  Daedalus's, so it is a change there or a knossos override.
