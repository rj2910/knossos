# Plan: a learned walking policy for `humanoid_streamlined`

Written 2026-12-21 against `claude/streamlined-strength-pages-256158` @ 3b66c98 (what the site deploys). Prices are
Runpod's live list prices, read 2026-12-22 00:5x UTC. Every paid step below waits for the owner's yes.

**Progress (2026-12-22):** free prep done (PR #3). **S1 ran and walks**: 9 of 9 sim-to-sim checks, tracks 1.0 m/s,
~$0.72, run without `--real-motors` because that flag is not on this branch yet. Its left knee spikes past its
motor's speed, which S2 should fix. Push test (`walk_checks.py`): 48 of 48 stay up at 200 N and 0.5 m/s (the
walker: 19 %). Ankle cranks: short spikes over the half-peak cap, both at once only for about 2 ms. Results:
`training/locomotion/results/2026-12-22-humanoid-streamlined-rtx4090-s1/`.
**S2 ran** (`--skill walk_k1 --real-motors`, from scratch because the 5-frame history doesn't fit S1's weights; 64 min,
~$1.05): no leg joint past its motor's rated speed (knees 7.6 rad/s, S1 10.0), 750 of 750 push runs stay up including
300 N, 9 of 9 sim-to-sim checks, both ankle cranks never over the cap together. Misses: final eval episode 984 (mark
990) and velocity error 0.162 m/s (mark 0.15) on the wider K1 ranges; single cranks still spike to 85 N m. Results:
`training/locomotion/results/2026-12-22-humanoid-streamlined-rtx4090-s2/`.

## Why

The streamlined humanoid walks only with planned steps and balance feedback (`sim/walk_zmp.py`): 6 of 6 runs stay up
at 0.5 m/s, 4 of 6 at 0.67 m/s, and every run falls at 0.8 m/s. At 0.5 m/s it stays up through a 200 N push only
19 % of the time. `handoff/streamlined/HANDOFF.md` calls a learned policy "the likely way" to go faster and take
harder pushes.

The trainer already exists, and it works on a robot like this one. `training/locomotion/` (MJX + Brax PPO, asymmetric
critic, domain randomisation, curriculum, `sim2sim.py`) taught the parallel-ankle humanoid to walk on 18 Dec:

| Run (RTX 4090, $0.89/h) | Training | Pod cost | Result |
|---|---|---|---|
| 2026-12-18 run 2, parallel-ankle humanoid | 203M steps, 22 min | ~$0.40 | Walks in training; falls in the full model (legs crossed) |
| 2026-12-18 run 3, same robot, legs kept apart | 203M steps, 29 min | ~$0.50 | Walks 21 s, **9 of 9 sim-to-sim checks pass** |

`robots/humanoid_streamlined.toml` already carries run 3's fixes (leg collision boxes, `feet_min_spacing` 0.16 m), but
the streamlined robot has **never been trained**.

## What is out of date and must change first (free, on a laptop)

1. **The robot file describes an older design.** `humanoid_streamlined.toml` says 44.3 kg (and "this 40.8 kg robot" in
   a comment). The finished design is 46.4 kg estimated and 48.4 kg with allowances (the motor check uses 48.4).
   Rebuild-dependent: `wave6/assembly-guide` still changes the CAD (one unmerged commit, 19 Dec), so train on the MJCF
   that branch produces once it merges (`uv run sim/build_fast.py humanoid_streamlined 8`, about 1 h, CPU).
2. **The pod script clones the wrong repo.** `runpod/run_on_pod.sh` clones `mkchoithani/Daedalus`, which does not have
   the streamlined robot. It needs a `REPO_URL` setting pointing at `rj2910/Daedalus`.
3. **The K1 follow-up work is on a local branch only.** `claude/k1-followups` (not pushed) adds what a deployable walk
   needs: `--real-motors` (each leg motor's torque falls to zero near its speed limit), `obs_history = 5`, K1's command
   ranges as a `[skills.walk_k1]` table, `--skill` and `REPO_URL` in `run_on_pod.sh`, and a speed-aware ankle guard. It
   branched from `feat/portal-ui`, so bring over **only `training/locomotion/`** (`train.py`, `robot.py`, `skills.py`,
   `sim2sim.py`, `runpod/run_on_pod.sh`), with that session's owner's agreement, and leave its `humanoid_dynamic` files
   behind.
4. **Add the walk skills to `humanoid_streamlined.toml`**, copying `humanoid_dynamic.toml`'s tables:
   `[skills.walk_k1]` with `obs_history = 5`, `vx = [-0.8, 1.5]`, `vy = [-0.5, 0.5]`, `wz = [-1.8, 1.8]`, energy -2e-4.
5. **Check the gains against the motors.** The legs use kp 450–800. The K1 lesson is kp = J·ω², kd = 2ζ·J·ω from the
   motor's reflected rotor inertia (K1: 10 Hz, ζ = 2). Compute both for each leg motor from `actuators/catalog.json`
   and write the comparison down. Change the gains only if `stand_test.py` still passes.
6. **CPU checks, all free:** `uv run stand_test.py --robot robots/humanoid_streamlined.toml` (stands 5 s, takes a
   push, no torque saturation), then `uv run train.py --preset smoke --robot ...` (the whole loop in about 2 min).

Done when: the stand test passes on the rebuilt 46–48 kg model, and the smoke run completes with `--real-motors` and
`--skill walk_k1`.

## The GPU runs (each needs a yes)

All runs are on 1x **RTX 4090, Secure Cloud, $0.89/h** (stock Medium on CUDA 13.2 hosts; Out on 12.8–13.0). Every
pod gets `CAP_HOURS` plus the script's watchdog (stops the pod at cap + 20 min, whatever happens) and Runpod's own
`stopAt`, so the worst case per pod is bounded. Times are scaled from runs 2 and 3; the streamlined robot is heavier
but the policy drives the same 12 leg joints, so throughput should be similar (138–180k steps/s).

| # | Run | Steps | Expected pod time | Expected cost | Hard cap (CAP_HOURS) | Worst case |
|---|---|---|---|---|---|---|
| S1 | **Baseline walk**: run 3's recipe on the streamlined robot, `--real-motors`, today's command ranges. **Done 22 Dec without `--real-motors`: walks, 35 min, ~$0.72** | 200M | ~35 min | **~$0.52** | 1 h | $1.19 |
| S2 | **K1 walk**: `--skill walk_k1` (5-frame history, −0.8 to 1.5 m/s, ±0.5 m/s, ±1.8 rad/s), fine-tuned from S1. **Done 22 Dec from scratch (history doesn't fit S1): no speed spike, all pushes, misses 990 / 0.15 marks, 64 min, ~$1.05** | 400M | ~60 min | **~$0.89** | 1.5 h | $1.63 |
| S3 | Two retries of S1 or S2 after a reward or gain change (the usual case: run 1 and run 2 each needed one) | 2 × 200–400M | ~1–2 h | **~$0.89–1.78** | 1.5 h each | $3.26 |
| | **Total** | | | **~$2.30–3.20** | | **~$6.10** |

Ask for a yes per run, not for the total: S2 only makes sense if S1 walks.

**Not in these numbers:** storage. Runs 2 and 3 used a network volume for checkpoints and deleted it afterwards. Its
price will be read from Runpod and stated before it is created; the plan works without one (copy `runs/` off the pod
before it is removed), at the cost of not being able to resume.

**Account:** prepaid balance $83.19 (read 2026-12-22). One other pod is running now: `daedalus-k1-walk`, RTX 4090,
$0.89/h, `stopAt` 02:06 UTC. It is another session's run of `humanoid_dynamic`; this plan does not touch it, and S1
should start after it has stopped, so the two sessions don't confuse their results.

## How each run is judged (no hardware)

| Check | Pass |
|---|---|
| Final eval | episode ≥ 990 of 1000 steps, velocity error ≤ 0.15 m/s, with pushes and randomisation on |
| Scripted 21 s course (`evaluate.py`) | no fall |
| `sim2sim.py` on the full model (`sim/humanoid_streamlined/scene.xml`) | 9 of 9 variants walk: plain, soft contacts, 85 % motors, friction 0.5, sideways shove, 20 ms delay, no self-collision, feet-only |
| Foot spacing | min ≥ 0.16 m while walking |
| Torque | no joint pinned at its limit for more than a moment (runs 2–3 touched it briefly: find which joint) |
| **Speed (S2)** | tracks 1.0 m/s and beats the planned walker's 0.67 m/s with a margin; record where it actually tops out |
| **Pushes** | stays up through 200 N at 0.5 m/s at least as often as the planned walker's 19 %; aim for most |
| Ankle | push-off torque under the open cap (about half of peak, `HANDOFF.md` open item 1), checked at the crank motors with the RSU mapping |

## After the runs

- Export the walk for the site as before (`export_rollout.py`, then `sim/capabilities.py --walk <npz>`) and add it as a
  clip beside the planned walk, labelled as learned.
- Copy the weights to the owner's Mac (`~/Documents/Daedalus-training-results/`), never into git.
- Write `results/<date>-humanoid-streamlined-*/README.md` in the same shape as runs 1–3, with the real cost from
  Runpod billing.
- Then, in order of value: rough ground and steps (the trainer has flat ground only today), a get-up policy, and
  walking while the arms do a task.

## Not covered by this plan

Real hardware, the `sim2real.yaml` contract export (see the K1 lessons, section 2), and the on-robot runtime. A policy
that passes every check here is a simulation result only.
