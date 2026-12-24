# knossos

**Simulation, walking controllers and RL training for the Daedalus humanoids.**

> Knossos was the palace that held the labyrinth: a place to practise a million falls where falling costs nothing.

> [!NOTE]
> **Simulation only, nothing built.** `humanoid_streamlined` is designed and checked in simulation; no robot exists
> yet. Every speed, torque and push result here is from MuJoCo. Don't use it to make safety decisions about a real
> robot. Part of the Daedalus repo family, indexed by [ariadne](https://github.com/rj2910/ariadne) (layer 6, Sim + RL).

## What's in it

| Path | What it is |
|---|---|
| `training/locomotion/` | Learned walking: MuJoCo MJX + Brax PPO. `train.py`, `env.py`, `robot.py`, `motors.py` (real motor speed limits), `skills.py` (`walk_k1` etc.), `demand.py`, `evaluate.py`, `sim2sim.py`, `walk_checks.py` (push and ankle checks), `robots/*.toml`, `runpod/run_on_pod.sh`. Its own [README](training/locomotion/README.md) covers the task, rewards and randomisation |
| `training/locomotion/results/` | The evidence of every GPU run, small files only (README, JSON, PNG, logs): RP1 (14 Dec), parallel-ankle humanoid (18 Dec), **S1 and S2 on `humanoid_streamlined` (22 Dec)** |
| `sim/walk_zmp.py`, `sim/walk_zmp_streamlined.json` | Today's planned-step walker: ZMP preview control, whole-body IK and balance feedback, nothing learned. Stays up at 0.5 m/s, falls at 0.8 |
| `sim/fall_test.py` | Drop test: tip the standing robot four ways, report what hits and how hard |
| `sim/capabilities.py`, `sim/streamlined_clips.py`, `sim/play_capabilities.py` | The 18 clips on the portal (poses, gestures, walks, falls), with physics checks and motion data |
| `docs/plans/STREAMLINED_WALKING_POLICY_PLAN.md` | The S1-S4 training plan and its pass marks |
| `training/locomotion/gains.py` | Gains report: each joint's kp and kd in the robot file against the K1 rule from its rotor inertia (kp = I w^2, kd = 2 zeta I w, 10 Hz, zeta 2). From Daedalus PR #28 (closed unmerged), copied verbatim |
| `training/locomotion/export_sim2real.py` | Export a trained policy for the robot: `policy.onnx` (checked against Brax on 256 observations), `policy_contract.json` (what theseus loads) and **`sim2real.yaml`**, the same contract as YAML, in the format minos defines (see below) |
| `tools/fetch_inputs.py`, `inputs.lock.json` | Fetch the robot model and motor data this repo reads but doesn't own (see below) |
| `tools/sync_from_daedalus.py`, `PROVENANCE.json` | Where every file came from, and how to bring later Daedalus changes over |

The history of these files was kept from Daedalus with `git filter-repo` (50 commits, paths unchanged). The synced code
is byte-identical to Daedalus `main` at the commit in `PROVENANCE.json`, apart from the files knossos owns or
overrides (below). **No weights are in git, in any
commit**: `runs/` (policies and checkpoints) is git-ignored, and the imported history was checked for `.params`,
`.onnx`, `.npz`, `.mp4` and checkpoint files; there were none.

## Inputs from other repos

The scripts still look for these at their Daedalus paths. `tools/fetch_inputs.py` puts them there (git-ignored)
from the commits pinned in `inputs.lock.json`:

| Path | Fetched from (pinned) | Owner in the family |
|---|---|---|
| `sim/humanoid_streamlined/` (MJCF, `scene.xml`, meshes, `checks.json`) | icarus v0.4.0 | icarus |
| `spec/examples/humanoid_streamlined.robot.json` | icarus v0.4.0 | icarus / minos |
| `actuators/catalog.json` (rated speeds and torques for `--real-motors`) | Daedalus | iapyx |
| `engine/ankle/rsu.py` (parallel-ankle crank kinematics) | Daedalus | theseus / iapyx |

icarus keeps its meshes in `icarus_description/meshes/`, and its MJCF says `meshdir="../meshes"`. Here the meshes
sit beside the XML, so the fetch changes that one attribute back to `meshdir="meshes"` and fails if it does not find
it exactly once. Otherwise the files are icarus's, byte for byte. The fetch also fails if the icarus tag no longer
points at the pinned commit. The training configs (`training/locomotion/robots/*.toml`) still come from Daedalus.

```bash
python3 tools/fetch_inputs.py                                       # from GitHub, a few seconds, 22 MB
python3 tools/fetch_inputs.py --from ~/Daedalus --icarus-from ~/icarus   # or from local clones
```

RP1 (`robots/rp1.toml`, GPL-3.0) is downloaded at run time by `fetch_model.py` into `third_party/`, which is
git-ignored. Never commit it or anything derived from it.

## Quick start (CPU)

Needs [uv](https://docs.astral.sh/uv/) and Python 3.12 or 3.13. Each script declares its own dependencies.

```bash
python3 tools/fetch_inputs.py
cd training/locomotion
uv run stand_test.py --robot robots/humanoid_streamlined.toml          # PD alone holds it up?
uv run train.py --preset smoke --robot robots/humanoid_streamlined.toml --no-video --name smoke
uv run sim2sim.py runs/smoke --robot robots/humanoid_streamlined.toml --only training full
cd ../.. && uv run tools/check_zmp_walk.py                           # planned-step walker, 21 weights
```

CI (`.github/workflows/checks.yml`) runs the same on a CPU runner: fetch the inputs, two 2,560-step smoke trainings
of the streamlined humanoid with randomisation (S1's walk, and S2's `walk_k1` with `--real-motors`), then `sim2sim.py` on that tiny policy in the training model and the
full `scene.xml`; and the planned-step walker at 0.5 m/s over 21 weights (45.2-47.4 kg, every 0.11 kg, so that it covers the 45.38 kg estimate and the 47.4 kg
parts-list sum): the walk must stay up at
every weight and at least 60 % of the 84 side pushes of 100 N (left and right, at 5.6 s and 8.15 s). The tiny policy barely moves; the check is that the whole loop runs and writes its files, not
that it walks. Locally (Apple M-series CPU) the smoke training takes about 2 min, sim2sim 26 s, the walker about 85 s (`JOBS=6`).

## Exporting a policy for the robot

```bash
cd training/locomotion
uv run export_sim2real.py runs/<run>      # -> runs/<run>/export/: policy.onnx, policy_contract.json, sim2real.yaml
# check it with minos, the owner of the contract (pinned in inputs.lock.json: v0.4.0):
cd ../.. && uv run tools/check_export.py training/locomotion/runs/<run>/export --minos <minos checkout at the tag>
```

`sim2real.yaml` is the `daedalus.policy_contract` v1 from minos (`spec/sim2real.schema.json`). It is the same document
as `policy_contract.json`, which stays as it is so theseus loads it unchanged. A round-trip check makes sure the YAML
holds the same values as the JSON. Each joint's kp, kd, torque, speed and position limits and armature come from the
robot file and the model; nothing is hard-coded, so S3's MIT-range gains will come through without code changes.
Known: the position limits come from the MJCF's 6-digit joint ranges, so `sim2real.py` warns that they look rounded
(31 warnings on `humanoid_streamlined`), and `--strict` fails. The fix belongs in icarus's MJCF writer, not here.
`tools/check_export.py` runs `minos.contract.load` on the export (what the runtime will run) and minos's
`spec/sim2real.py` with the robot spec and motor catalog. That includes the MIT gains rule: kp <= 500, kd <= 5,
t_ff +-24 N m. CI runs it with `--strict-gains`, so a gains-rule error fails the build. The parallel ankles and the waist are
checked at their crank motors (minos 0.4.0). `export_policy.py` writes the contract's `actuators` section with
`linkage_gains.py`: one entry per crank motor, with its worst-case kp and kd over the joints' range, as
K_crank = J^-T K J^-1 (Daedalus `engine/ankle/rsu.py`). The kp and kd come from the robot file. At Daedalus
f5e5b5f: ankle cranks kp 389.5 / kd 4.83, waist cranks kp 228.2 / kd 4.91, all inside 500 / 5. CI exports the K1 smoke policy and runs this check on every push. The exported files go under `runs/`, which is
git-ignored: **policies never go into git.**

## A GPU run, and what it costs

**GPU time costs money: give the owner the plan and the price, and get a yes, before starting a pod.**

How a run works today (`training/locomotion/runpod/run_on_pod.sh`):

1. Create one Runpod pod: 1x RTX 4090, an image with an NVIDIA driver for CUDA 12, about 50 GB of disk (a network volume at
   `/workspace` keeps the outputs if the pod is removed). Secure Cloud was $0.89/h for both runs below.
2. Start the script detached, with a hard cap, from the pod:
   `CAP_HOURS=2 ROBOT=robots/humanoid_streamlined.toml EXTRA_ARGS="--skill walk_k1 --real-motors --num-timesteps 400000000" nohup bash run_on_pod.sh > /workspace/train.log 2>&1 &`
3. The script installs uv, clones the code, fetches the robot model and motor data (`tools/fetch_inputs.py`, a few
   seconds; it stops before training, and stops the pod, if the fetch fails), runs `train.py --preset gpu` (8,192 environments, about 116,000 env
   steps/s on a 4090) under `timeout`, writes `runs/<name>/` to `/workspace`, packs the results (below), then **stops
   its own pod**. A watchdog stops it anyway at the cap + 20 min, so billing can't outlive the cap.
4. Wait for `/workspace/DONE`, copy the pack and its two sum files to the owner's machine
   (`~/Documents/Daedalus-training-results/`), and check them there (`sha256sum -c <name>.sha256`, then unpack and
   `sha256sum -c <name>.files.sha256`) **before** deleting the pod or volume. Then run `evaluate.py`, `sim2sim.py` and `walk_checks.py push` on the
   CPU, and commit only the small files to `results/<date>-<robot>-<gpu>-<name>/`.

### Results pack, and keeping results when the pod's machine is gone

However the script ends (training done, the `CAP_HOURS` cap, an error, a SIGTERM sent to the script), it packs the results before it
stops the pod:

| File in `/workspace` | What |
|---|---|
| `<RUN_NAME>.tar.zst` | `runs/` (every checkpoint there is, on the cap path too) and `logs/`: `train.log`, `watchdog.log`, `run_info.txt` (commit, robot, args, exit status) |
| `<RUN_NAME>.sha256` | the pack's sum |
| `<RUN_NAME>.files.sha256` | every file in the pack |
| `DONE` | `key=value` lines: `exit_status`, `pack`, `pack_sha256`, `pack_ok`, `results_dir`, `results_dir_ok`. Written last, so a watcher can poll for it. A stale `DONE` is removed when the script starts. |

The script checks the pack against both sum files (it unpacks it to do so). `RUN_NAME` defaults to
`knossos-<UTC time>-<pod id>`. `tools/test_pod_script.sh` dry-runs these three paths in CI: done, cap and error.

**The pod's own disk lives on one machine.** S3 run 1 lost access to its results that way. The pod reached its
`stopAt` before anyone copied them, and then the machine's GPU went to someone else, so the pod could not restart.
A **network volume** survives that: it can be attached to a new pod, even a cheap CPU pod, on any machine in its
data center.

- Create the volume in the Runpod console (Storage, then Network Volume) or with the MCP tools. Then create the pod
  with that volume attached.
- Either mount it at `/workspace`, so everything, the pack included, is written straight to the volume, or mount it
  at `/runpod-volume` and keep `/workspace` on the pod's local disk. In the second case the script copies the pack
  and sums to `/runpod-volume/results/` and checks them there. `RESULTS_DIR=<path>` names any other mount point.
- **A network volume pins every pod that uses it to the volume's data center.** A 4090 has to be free there, so
  starting a pod can take longer or fail where a pod without a volume would start. Check capacity in that data
  center first.
- A volume bills per GB per month for as long as it exists, with or without a pod. Creating one is the owner's call:
  give the size and the price first. Nothing in knossos creates a volume or a pod.
- Set the pod's `stopAt` (if any) later than the cap + 20 min, so the pack is written before the pod stops.

| Run | What | Steps | Training | Pod time | Cost at $0.89/h |
|---|---|---|---|---|---|
| [S1](training/locomotion/results/2026-12-22-humanoid-streamlined-rtx4090-s1/README.md) | First walk on `humanoid_streamlined`, run 3's recipe, torque limits only | 203M | 35 min | ~48 min | **~$0.72** |
| [S2](training/locomotion/results/2026-12-22-humanoid-streamlined-rtx4090-s2/README.md) | `walk_k1`: K1 command ranges, 5-frame history, `--real-motors` | 403M | 64 min | ~71 min | **~$1.05** |

The pod time is about 13 minutes more than the training: setup, JIT compilation and the final evaluation.
A rough rule for a 4090 at this price: **$0.25 per 100M steps, plus about $0.20 per pod.** Costs are by the clock;
Runpod's billing had not posted when the results were written.

What they showed: S1 walks at 1.0 m/s (the planned-step walker falls at 0.8) and passes 9 of 9 sim-to-sim variants,
but its left knee reached 10.0 rad/s, past the motor's rated speed. S2 trains with the motor limits: no joint goes
over its rated speed, and it stays up in all 750 push runs, including 300 N. It misses two plan marks (episode 984
against 990, velocity error 0.162 against 0.15 m/s); both are reported as misses.

`run_on_pod.sh` clones knossos `main` by default (`REPO_URL`, `BRANCH`) and fetches the inputs after the clone.
S3 was the first pod run from knossos.

## Keeping in step with Daedalus

Until Daedalus drops these folders, changes land there first and come over with:

```bash
python3 tools/sync_from_daedalus.py ~/Daedalus fork/main     # fork/main is also the default
```

Daedalus PR #18 (`--ankle-crank-cap-nm` in `train.py` and `motors.py`, the pitch-moment measure in
`walk_checks.py`) is merged and here.

Files knossos owns under the synced folder (`KNOSSOS_OWN` in the sync script; `PROVENANCE.json` records where each
came from): `export_policy.py` (Daedalus PR #11 / #28's file, both closed unmerged, plus 4 lines for the crank
gains), `gains.py` (PR #28's, verbatim), `export_sim2real.py` and `linkage_gains.py`. The sync keeps them. It never
copies `deploy_parity.py` (`SKIP`: it needs theseus's deploy runtime). It keeps knossos's own copy of
`runpod/run_on_pod.sh` (`OVERRIDES`) and warns when Daedalus's copy changes.

Results (`training/locomotion/results/`, `KEEP_LOCAL`): knossos adds results of its own, such as S2's `deploy/` files.
The sync never removes a results file that Daedalus doesn't have; it lists the ones it kept. Results files Daedalus has
are updated, unless knossos edited its copy since the last sync (S2's README, with the deploy checks): those are kept,
with a warning if Daedalus changed them too. `PROVENANCE.json` lists both under `kept_local`. Elsewhere, a file
Daedalus deleted is still removed. `tools/test_sync.py` tests this in CI against fake repos.

The sync never copies `training/locomotion/deploy_parity.py` (PR #11, and Daedalus PR #28). It checks the deploy
runtime against training, so it imports Daedalus's `deploy/`, which is now theseus's and isn't in knossos. That
check belongs in theseus, run against a knossos export.

## Licence

MIT, like Daedalus. RP1's model is GPL-3.0 and is never committed. MuJoCo, MJX, JAX and Brax are Apache-2.0.
