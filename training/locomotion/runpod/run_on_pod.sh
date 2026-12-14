#!/usr/bin/env bash
# Run the GPU training on a Runpod pod, with a hard time cap, then remove the pod.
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
#   KEEP_POD=0           1 = do not remove the pod at the end (debugging only)
set -uo pipefail

CAP_HOURS="${CAP_HOURS:-3}"
BRANCH="${BRANCH:-wave2/locomotion}"
ROBOT="${ROBOT:-robots/rp1.toml}"
PRESET="${PRESET:-gpu}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
WS=/workspace
REPO="$WS/Daedalus"

finish() {
  echo "[run_on_pod] finished with status $1 at $(date -u +%FT%TZ)"
  if [[ "${KEEP_POD:-0}" != "1" && -n "${RUNPOD_POD_ID:-}" ]]; then
    # Pods with a network volume cannot be stopped, only removed; the volume (and every
    # checkpoint on it) is kept.
    echo "[run_on_pod] removing pod $RUNPOD_POD_ID"
    runpodctl remove pod "$RUNPOD_POD_ID" || runpodctl stop pod "$RUNPOD_POD_ID"
  fi
}
trap 'finish $?' EXIT

echo "[run_on_pod] start $(date -u +%FT%TZ), cap ${CAP_HOURS} h, branch $BRANCH, robot $ROBOT"

# Backstop, independent of this script: remove the pod CAP_HOURS + 20 min from now no matter
# what (setup hangs, the trap never runs, nobody is watching). Billing cannot outlive it.
if [[ "${KEEP_POD:-0}" != "1" && -n "${RUNPOD_POD_ID:-}" ]]; then
  WATCHDOG_S=$(( ${CAP_HOURS%.*} * 3600 + 1200 ))
  setsid nohup sh -c "sleep $WATCHDOG_S; echo '[watchdog] removing pod'; runpodctl remove pod $RUNPOD_POD_ID" \
    > "$WS/watchdog.log" 2>&1 < /dev/null &
  echo "[run_on_pod] watchdog armed: pod removed in $WATCHDOG_S s at the latest"
fi
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq && apt-get install -y -qq git libegl1 libgl1 libglvnd0 ffmpeg > /dev/null
command -v uv > /dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
export UV_CACHE_DIR="$WS/.uv-cache"   # on the volume, so a second run starts fast

if [[ -d "$REPO/.git" ]]; then
  git -C "$REPO" fetch -q origin "$BRANCH" && git -C "$REPO" checkout -q -B "$BRANCH" "origin/$BRANCH"
else
  git clone -q --branch "$BRANCH" https://github.com/mkchoithani/Daedalus.git "$REPO"
fi
cd "$REPO/training/locomotion"
echo "[run_on_pod] commit $(git rev-parse --short HEAD)"

export MUJOCO_GL=egl
timeout --signal=INT --kill-after=120 "${CAP_HOURS}h" \
  uv run train.py --preset "$PRESET" --robot "$ROBOT" --out "$WS/runs" $EXTRA_ARGS
status=$?
[[ $status -eq 124 ]] && echo "[run_on_pod] hit the ${CAP_HOURS} h cap; latest checkpoint is in $WS/runs/*/ckpt"
exit $status
