#!/usr/bin/env bash
# Run the GPU training on a Runpod pod, with a hard time cap, then stop the pod.
#
# Expects a network volume mounted at /workspace (checkpoints and outputs land there and
# outlive the pod). Start it detached so it survives the exec call that launched it:
#   nohup bash run_on_pod.sh > /workspace/train.log 2>&1 &
#
# Env (all optional):
#   CAP_HOURS=3          hard limit on the training command (GNU timeout)
#   BRANCH=main
#   ROBOT=robots/rp1.toml
#   PRESET=gpu
#   EXTRA_ARGS=""        e.g. "--num-timesteps 100000000"
#   SKILLS=""            e.g. "walk run jump drop": one training run per [skills.*] table, in this order, within one
#                        CAP_HOURS. An empty file /workspace/HOLD stops the script before the next skill.
#   KEEP_POD=0           1 = do not remove the pod at the end (debugging only)
#   REPO_URL=https://github.com/rj2910/knossos.git    the repo that holds BRANCH (cloned to /workspace/<repo name>)
#   RUN_NAME=knossos-<UTC time>-<pod id>   names the results pack
#   RESULTS_DIR=""       a second place for the pack, e.g. a network volume mounted elsewhere than /workspace;
#                        empty = /runpod-volume/results if /runpod-volume is a mount point, else nowhere
#   TRAIN_LOG=/workspace/train.log   this script's own log (the nohup redirect above), packed with the results
#   WS=/workspace        DRY_RUN=1 with DRY_RUN_TRAIN="<shell>" skips the setup and runs that instead of train.py
#                        (tests of the packing; see .github/workflows/checks.yml)
#
# Results (knossos): whenever the script ends (done, the CAP_HOURS cap, an error, SIGTERM) and before it stops the pod,
# it packs runs/ and the logs into /workspace/<RUN_NAME>.tar.zst, with <RUN_NAME>.sha256 (the pack) and
# <RUN_NAME>.files.sha256 (every file in it), checks the pack against both, copies the three files to RESULTS_DIR
# if there is one and checks them there, then writes /workspace/DONE (key=value lines) for a watcher.
#
# knossos: a knossos clone has no robot model in git; tools/fetch_inputs.py fetches it (icarus) and the motor data
# (Daedalus) at the commits in inputs.lock.json. The script runs it after the clone and stops, before any training,
# if it fails. (This file is knossos's version of Daedalus's run_on_pod.sh: tools/sync_from_daedalus.py OVERRIDES.)
set -uo pipefail

CAP_HOURS="${CAP_HOURS:-3}"
BRANCH="${BRANCH:-main}"
ROBOT="${ROBOT:-robots/rp1.toml}"
PRESET="${PRESET:-gpu}"
EXTRA_ARGS="${EXTRA_ARGS:-}"
SKILLS="${SKILLS:-}"
REPO_URL="${REPO_URL:-https://github.com/rj2910/knossos.git}"   # knossos: was Daedalus, wave2/locomotion
WS="${WS:-/workspace}"
REPO="$WS/$(basename "$REPO_URL" .git)"
RUN_NAME="${RUN_NAME:-knossos-$(date -u +%Y%m%dT%H%M%SZ)-${RUNPOD_POD_ID:-nopod}}"
RESULTS_DIR="${RESULTS_DIR:-}"
TRAIN_LOG="${TRAIN_LOG:-$WS/train.log}"
DRY_RUN="${DRY_RUN:-0}"
rm -f "$WS/DONE"   # a DONE from an earlier run on this volume would tell a watcher the wrong thing

# Pack runs/ and the logs, check the pack, copy it to RESULTS_DIR, write DONE. Never fails the script: the pod stop
# after it must still happen.
pack_results() {
  local status=$1 stage="$WS/.pack-$RUN_NAME" ext=tar.zst ok=1 dest="$RESULTS_DIR" dest_ok=""
  echo "[run_on_pod] packing results as $RUN_NAME at $(date -u +%FT%TZ)"
  rm -rf "$stage" && mkdir -p "$stage/logs" || return 1
  for f in "$TRAIN_LOG" "$WS/watchdog.log"; do [[ -f "$f" ]] && cp "$f" "$stage/logs/"; done
  {
    echo "run_name=$RUN_NAME"; echo "exit_status=$status"; echo "packed=$(date -u +%FT%TZ)"
    echo "repo=$REPO_URL"; echo "branch=$BRANCH"; echo "commit=$(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo none)"
    echo "robot=$ROBOT"; echo "preset=$PRESET"; echo "skills=$SKILLS"; echo "extra_args=$EXTRA_ARGS"
    echo "cap_hours=$CAP_HOURS"; echo "pod=${RUNPOD_POD_ID:-none}"
  } > "$stage/logs/run_info.txt"
  local parts=(-C "$stage" logs)
  [[ -d "$WS/runs" ]] && parts=(-C "$WS" runs "${parts[@]}") || echo "[run_on_pod] no $WS/runs: packing the logs only"
  command -v zstd > /dev/null || { ext=tar.gz; echo "[run_on_pod] WARNING: no zstd, packing as .tar.gz"; }
  # Written to .tmp files first and renamed only once tar and zstd both exited 0 and the check below passed, so a
  # watcher never sees a partial pack under its final name. A failed pack stays as .tmp for a look.
  local pack="$RUN_NAME.$ext" tmp="$WS/.$RUN_NAME.$ext.tmp" sums="$WS/.$RUN_NAME.sha256.tmp"
  local files="$WS/.$RUN_NAME.files.sha256.tmp" rc
  if [[ $ext == tar.zst ]]; then
    tar -cf - "${parts[@]}" | zstd -q -T0 -3 -f -o "$tmp"
    rc=("${PIPESTATUS[@]}")
    [[ ${rc[0]} == 0 && ${rc[1]} == 0 ]] || { ok=0; echo "[run_on_pod] ERROR: tar exit ${rc[0]}, zstd exit ${rc[1]}" >&2; }
  else
    tar -czf "$tmp" "${parts[@]}" || { ok=0; echo "[run_on_pod] ERROR: tar exit $?" >&2; }
  fi
  { if [[ -d "$WS/runs" ]]; then (cd "$WS" && find runs -type f -exec sha256sum {} +) || exit 1; fi
    (cd "$stage" && find logs -type f -exec sha256sum {} +) || exit 1; } | sort -k2 > "$files"
  rc=("${PIPESTATUS[@]}")
  [[ ${rc[0]} == 0 && ${rc[1]} == 0 ]] || { ok=0; echo "[run_on_pod] ERROR: per-file sums failed" >&2; }
  local h=""
  [[ $ok == 1 ]] && h=$(sha256sum < "$tmp" | cut -d' ' -f1) && echo "$h  $pack" > "$sums" || ok=0
  # The check: unpacked, every file matches files.sha256.
  mkdir -p "$stage/check"
  if [[ $ok == 1 && -n "$h" ]] && tar -xf "$tmp" -C "$stage/check" && (cd "$stage/check" && sha256sum -c --quiet "$files") \
     && mv -f "$tmp" "$WS/$pack" && mv -f "$files" "$WS/$RUN_NAME.files.sha256" && mv -f "$sums" "$WS/$RUN_NAME.sha256" \
     && (cd "$WS" && sha256sum -c --quiet "$RUN_NAME.sha256"); then
    echo "[run_on_pod] packed and checked: $WS/$pack ($(du -h "$WS/$pack" | cut -f1), $(wc -l < "$WS/$RUN_NAME.files.sha256") files)"
  else
    ok=0; echo "[run_on_pod] ERROR: the results pack failed its check; runs/ is left as it is in $WS" >&2
  fi
  rm -rf "$stage"
  if [[ -z "$dest" && -d /runpod-volume && "$WS" != /runpod-volume* ]] && command -v mountpoint > /dev/null \
     && mountpoint -q /runpod-volume; then
    dest=/runpod-volume/results
  fi
  if [[ -n "$dest" && $ok == 1 ]]; then
    if mkdir -p "$dest" && cp "$WS/$pack" "$WS/$RUN_NAME.sha256" "$WS/$RUN_NAME.files.sha256" "$dest/" \
       && (cd "$dest" && sha256sum -c --quiet "$RUN_NAME.sha256"); then
      dest_ok=1; echo "[run_on_pod] copied and checked in $dest"
    else
      dest_ok=0; echo "[run_on_pod] ERROR: copy to $dest failed or did not match" >&2
    fi
  fi
  {
    echo "run_name=$RUN_NAME"; echo "exit_status=$status"; echo "pack=$WS/$pack"
    echo "pack_sha256=$(cut -d' ' -f1 "$WS/$RUN_NAME.sha256" 2>/dev/null)"; echo "pack_ok=$ok"
    echo "results_dir=$dest"; echo "results_dir_ok=$dest_ok"; echo "finished=$(date -u +%FT%TZ)"
  } > "$WS/DONE.tmp" && mv "$WS/DONE.tmp" "$WS/DONE"
  echo "[run_on_pod] wrote $WS/DONE"
}

finish() {
  echo "[run_on_pod] finished with status $1 at $(date -u +%FT%TZ)"
  pack_results "$1" || echo "[run_on_pod] ERROR: packing stopped early" >&2
  if [[ "${KEEP_POD:-0}" != "1" && -n "${RUNPOD_POD_ID:-}" ]]; then
    # Stop (tested 2026-12-14: the pod's injected key may stop its own pod, though it may not
    # read it). A stopped pod with only a network volume bills nothing; the volume keeps
    # every checkpoint. Delete the pod later from the console or the MCP tools.
    echo "[run_on_pod] stopping pod $RUNPOD_POD_ID"
    runpodctl stop pod "$RUNPOD_POD_ID" || runpodctl remove pod "$RUNPOD_POD_ID"
  fi
}
trap 'finish $?' EXIT
trap 'exit 130' INT    # so a signal still packs the results (EXIT trap) before the script ends
trap 'exit 143' TERM

echo "[run_on_pod] start $(date -u +%FT%TZ), cap ${CAP_HOURS} h, repo $REPO_URL, branch $BRANCH, robot $ROBOT"

# Backstop, independent of this script: stop the pod CAP_HOURS + 20 min from now no matter
# what (setup hangs, the trap never runs, nobody is watching). Billing cannot outlive it.
if [[ "${KEEP_POD:-0}" != "1" && -n "${RUNPOD_POD_ID:-}" ]]; then
  WATCHDOG_S=$(( ${CAP_HOURS%.*} * 3600 + 1200 ))
  setsid nohup sh -c "sleep $WATCHDOG_S; echo '[watchdog] stopping pod'; runpodctl stop pod $RUNPOD_POD_ID || runpodctl remove pod $RUNPOD_POD_ID" \
    > "$WS/watchdog.log" 2>&1 < /dev/null &
  echo "[run_on_pod] watchdog armed: pod stopped in $WATCHDOG_S s at the latest"
fi
# capped <seconds> cmd...: SIGINT at the cap, SIGKILL 120 s later if the command is still running. Two timeouts, not
# `timeout --kill-after`: uutils coreutils' timeout (0.10, Ubuntu 26.04) sends SIGKILL at the cap with --kill-after.
capped() {
  local s=$1; shift
  timeout --signal=KILL "$(awk -v s="$s" 'BEGIN { print s + 120 }')" timeout --signal=INT "$s" "$@"
}
TRAIN=(uv run train.py)
if [[ "$DRY_RUN" == 1 ]]; then
  echo "[run_on_pod] DRY_RUN: no setup, no clone, training replaced by: $DRY_RUN_TRAIN"
  TRAIN=(bash -c "$DRY_RUN_TRAIN" dry-train)
else
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

export DEBIAN_FRONTEND=noninteractive
apt-get update -qq && apt-get install -y -qq git libegl1 libgl1 libglvnd0 ffmpeg zstd > /dev/null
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
fi   # DRY_RUN

export MUJOCO_GL=egl
if [[ -n "$SKILLS" ]]; then
  end=$(( $(date +%s) + ${CAP_HOURS%.*} * 3600 ))
  status=0
  for skill in $SKILLS; do
    left=$(( end - $(date +%s) ))
    [[ -e "$WS/HOLD" ]] && { echo "[run_on_pod] HOLD: stopping before $skill"; break; }
    [[ $left -lt 60 ]] && { echo "[run_on_pod] no time left for $skill"; status=124; break; }
    echo "[run_on_pod] skill $skill at $(date -u +%FT%TZ), $left s left"
    capped "$left" \
      "${TRAIN[@]}" --preset "$PRESET" --robot "$ROBOT" --skill "$skill" --name "$skill" --out "$WS/runs" $EXTRA_ARGS
    s=$?
    echo "[run_on_pod] skill $skill ended with status $s"
    [[ $s -ne 0 ]] && status=$s
  done
  exit $status
fi
capped "$(awk -v h="$CAP_HOURS" 'BEGIN { print h * 3600 }')" \
  "${TRAIN[@]}" --preset "$PRESET" --robot "$ROBOT" --out "$WS/runs" $EXTRA_ARGS
status=$?
[[ $status -eq 124 ]] && echo "[run_on_pod] hit the ${CAP_HOURS} h cap; packing the checkpoints there are (runs/*/ckpt)"
exit $status
