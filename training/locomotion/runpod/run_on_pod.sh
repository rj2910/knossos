#!/usr/bin/env bash
# Run the GPU training on a Runpod pod, with a hard time cap, then stop the pod.
#
# Expects a network volume mounted at /workspace (checkpoints and outputs land there and
# outlive the pod). Start it detached so it survives the exec call that launched it:
#   nohup bash run_on_pod.sh > /workspace/train.log 2>&1 &
#
# Env (all optional):
#   CAP_HOURS=3          hard limit on the training command (GNU timeout)
#   BRANCH=wave2/locomotion
#   ROBOT=robots/rp1.toml
#   PRESET=gpu
#   EXTRA_ARGS=""        e.g. "--num-timesteps 100000000"
#   SKILLS=""            e.g. "walk run jump drop": one training run per [skills.*] table, in this order, within one
#                        CAP_HOURS. An empty file /workspace/HOLD stops the script before the next skill.
#   KEEP_POD=0           1 = do not remove the pod at the end (debugging only)
#   REPO_URL=https://github.com/rj2910/Daedalus.git   the repo that holds BRANCH (the streamlined robot is only here)
#
# knossos: a knossos clone has no robot model in git; tools/fetch_inputs.py fetches it (icarus) and the motor data
# (Daedalus) at the commits in inputs.lock.json. The script runs it after the clone and stops, before any training,
# if it fails. (This file is knossos's version of Daedalus's run_on_pod.sh: tools/sync_from_daedalus.py OVERRIDES.)
set -uo pipefail

CAP_HOURS="${CAP_HOURS:-3}"
BRANCH="${BRANCH:-wave2/locomotion}"
ROBOT="${ROBOT:-robots/rp1.toml}"
PRESET="${PRESET:-gpu}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
SKILLS="${SKILLS:-}"
REPO_URL="${REPO_URL:-https://github.com/rj2910/Daedalus.git}"
WS=/workspace
REPO="$WS/Daedalus"

finish() {
  echo "[run_on_pod] finished with status $1 at $(date -u +%FT%TZ)"
  if [[ "${KEEP_POD:-0}" != "1" && -n "${RUNPOD_POD_ID:-}" ]]; then
    # Stop (tested 2026-12-14: the pod's injected key may stop its own pod, though it may not
    # read it). A stopped pod with only a network volume bills nothing; the volume keeps
    # every checkpoint. Delete the pod later from the console or the MCP tools.
    echo "[run_on_pod] stopping pod $RUNPOD_POD_ID"
    runpodctl stop pod "$RUNPOD_POD_ID" || runpodctl remove pod "$RUNPOD_POD_ID"
  fi
}
trap 'finish $?' EXIT

echo "[run_on_pod] start $(date -u +%FT%TZ), cap ${CAP_HOURS} h, repo $REPO_URL, branch $BRANCH, robot $ROBOT"

# Backstop, independent of this script: stop the pod CAP_HOURS + 20 min from now no matter
# what (setup hangs, the trap never runs, nobody is watching). Billing cannot outlive it.
if [[ "${KEEP_POD:-0}" != "1" && -n "${RUNPOD_POD_ID:-}" ]]; then
  WATCHDOG_S=$(( ${CAP_HOURS%.*} * 3600 + 1200 ))
  setsid nohup sh -c "sleep $WATCHDOG_S; echo '[watchdog] stopping pod'; runpodctl stop pod $RUNPOD_POD_ID || runpodctl remove pod $RUNPOD_POD_ID" \
    > "$WS/watchdog.log" 2>&1 < /dev/null &
  echo "[run_on_pod] watchdog armed: pod stopped in $WATCHDOG_S s at the latest"
fi
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq && apt-get install -y -qq git libegl1 libgl1 libglvnd0 ffmpeg > /dev/null
command -v uv > /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR="$WS/.uv-cache"   # on the volume, so a second run starts fast

if [[ -d "$REPO/.git" ]]; then
  git -C "$REPO" remote set-url origin "$REPO_URL"
  git -C "$REPO" fetch -q origin "$BRANCH" && git -C "$REPO" checkout -q -B "$BRANCH" "origin/$BRANCH"
else
  git clone -q --branch "$BRANCH" "$REPO_URL" "$REPO"
fi
cd "$REPO/training/locomotion"
echo "[run_on_pod] commit $(git rev-parse --short HEAD)"

if [[ -f "$REPO/tools/fetch_inputs.py" ]]; then   # knossos: the robot model and motor data are not in git
  echo "[run_on_pod] fetching inputs (inputs.lock.json) at $(date -u +%FT%TZ)"
  if ! python3 "$REPO/tools/fetch_inputs.py"; then
    echo "[run_on_pod] ERROR: tools/fetch_inputs.py failed; the robot model is missing. Not training." >&2
    exit 3
  fi
  echo "[run_on_pod] inputs fetched at $(date -u +%FT%TZ)"
fi

export MUJOCO_GL=egl
if [[ -n "$SKILLS" ]]; then
  end=$(( $(date +%s) + ${CAP_HOURS%.*} * 3600 ))
  status=0
  for skill in $SKILLS; do
    left=$(( end - $(date +%s) ))
    [[ -e "$WS/HOLD" ]] && { echo "[run_on_pod] HOLD: stopping before $skill"; break; }
    [[ $left -lt 60 ]] && { echo "[run_on_pod] no time left for $skill"; status=124; break; }
    echo "[run_on_pod] skill $skill at $(date -u +%FT%TZ), $left s left"
    timeout --signal=INT --kill-after=120 "$left" \
      uv run train.py --preset "$PRESET" --robot "$ROBOT" --skill "$skill" --name "$skill" --out "$WS/runs" $EXTRA_ARGS
    s=$?
    echo "[run_on_pod] skill $skill ended with status $s"
    [[ $s -ne 0 ]] && status=$s
  done
  exit $status
fi
timeout --signal=INT --kill-after=120 "${CAP_HOURS}h" \
  uv run train.py --preset "$PRESET" --robot "$ROBOT" --out "$WS/runs" $EXTRA_ARGS
status=$?
[[ $status -eq 124 ]] && echo "[run_on_pod] hit the ${CAP_HOURS} h cap; latest checkpoint is in $WS/runs/*/ckpt"
exit $status
