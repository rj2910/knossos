#!/usr/bin/env bash
# Dry runs of training/locomotion/runpod/run_on_pod.sh (DRY_RUN=1: no GPU, no setup, a fake train command) that check
# the results pack on three paths: training done, the CAP_HOURS cap, and a training error. Needs GNU timeout, tar,
# sha256sum and zstd (CI: ubuntu-latest).   bash tools/test_pod_script.sh
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
SCRIPT="$ROOT/training/locomotion/runpod/run_on_pod.sh"
T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
fail() { echo "FAIL  $*" >&2; exit 1; }
key() { grep "^$2=" "$1/DONE" | cut -d= -f2-; }
# has <pack> <path>: whether the pack lists the path. Not `tar -tf | grep -q`: with pipefail, grep -q's early exit
# gives tar a SIGPIPE and the pipeline fails even on a match.
has() { local list; list=$(tar -tf "$1"); grep -qx "$2" <<< "$list"; }

# A fake training: a checkpoint, a params file and a video under runs/<name>/, like train.py --out runs.
FAKE_DONE='mkdir -p "$WS/runs/walk/ckpt/000100" && head -c 300000 /dev/urandom > "$WS/runs/walk/ckpt/000100/params.bin" &&
           echo "{}" > "$WS/runs/walk/config.json" && head -c 50000 /dev/urandom > "$WS/runs/walk/eval.mp4"'

run() {  # run <case> <expected exit> <env...>: the script, from a scratch /workspace
  local name=$1 want=$2; shift 2
  local ws="$T/$name/ws"; mkdir -p "$ws"
  echo "stale" > "$ws/DONE"
  set +e
  env -u RUNPOD_POD_ID WS="$ws" RUN_NAME="$name" DRY_RUN=1 TRAIN_LOG="$ws/train.log" "$@" \
    bash "$SCRIPT" > "$ws/train.log" 2>&1
  local got=$?
  set -e
  [[ $got == "$want" ]] || { cat "$ws/train.log" >&2; fail "$name: exit $got, expected $want"; }
  [[ -f "$ws/DONE" ]] || fail "$name: no DONE"
  [[ $(key "$ws" exit_status) == "$want" ]] || fail "$name: DONE exit_status $(key "$ws" exit_status)"
  [[ $(key "$ws" pack_ok) == 1 ]] || { cat "$ws/train.log" >&2; fail "$name: pack_ok is not 1"; }
  (cd "$ws" && sha256sum -c --quiet "$name.sha256") || fail "$name: pack sum"
  local x="$T/$name/x"; mkdir -p "$x"; tar -xf "$ws/$name.tar.zst" -C "$x"
  (cd "$x" && sha256sum -c --quiet "$ws/$name.files.sha256") || fail "$name: file sums"
  grep -q "exit_status=$want" "$x/logs/run_info.txt" || fail "$name: run_info.txt"
  [[ -f "$x/logs/train.log" ]] || fail "$name: train.log not packed"
  echo "$ws"
}

ws=$(run done 0 DRY_RUN_TRAIN="$FAKE_DONE" RESULTS_DIR="$T/done/volume" | tail -1)
has "$ws/done.tar.zst" "runs/walk/ckpt/000100/params.bin" || fail "done: checkpoint not packed"
[[ $(key "$ws" results_dir_ok) == 1 ]] || fail "done: results_dir_ok"
(cd "$T/done/volume" && sha256sum -c --quiet done.sha256 && ls done.files.sha256 > /dev/null) || fail "done: volume copy"
echo "PASS  done: pack, sums, unpacked files and the RESULTS_DIR copy check out ($(wc -l < "$ws/done.files.sha256") files)"

# CAP_HOURS=0.001 is 3.6 s: the fake training writes a checkpoint, then outlives the cap.
ws=$(run cap 124 CAP_HOURS=0.001 DRY_RUN_TRAIN="$FAKE_DONE; sleep 60" | tail -1)
has "$ws/cap.tar.zst" "runs/walk/ckpt/000100/params.bin" || fail "cap: checkpoint not packed"
grep -q "hit the 0.001 h cap" "$ws/train.log" || fail "cap: no cap message"
echo "PASS  cap: timeout's 124, and the checkpoint written before the cap is packed and checked"

# At the cap the training gets SIGINT and time to finish (not SIGKILL): it writes a last file, which must be packed.
WRAP='trap "sleep 1; echo wrapped > \"\$WS/runs/walk/after_int.txt\"; exit 130" INT; '"$FAKE_DONE"'; sleep 60 & wait'
ws=$(run cap-int 124 CAP_HOURS=0.001 DRY_RUN_TRAIN="$WRAP" | tail -1)
has "$ws/cap-int.tar.zst" "runs/walk/after_int.txt" || fail "cap-int: the training got no time after SIGINT"
echo "PASS  cap-int: at the cap the training gets SIGINT and finishes its own exit; what it wrote then is packed"

ws=$(run error 7 DRY_RUN_TRAIN="echo training broke >&2; exit 7" | tail -1)
[[ -z $(key "$ws" results_dir) ]] || fail "error: results_dir should be empty"
list=$(tar -tf "$ws/error.tar.zst"); grep -q "^runs/" <<< "$list" && fail "error: runs/ should be absent"
echo "PASS  error: exit 7, no runs/, the logs are packed and checked, the stale DONE is replaced"

# A failing pack (tar cannot read a file): DONE says pack_ok=0, and no pack appears under its final name.
ws="$T/badpack/ws"; mkdir -p "$ws"
set +e
env -u RUNPOD_POD_ID WS="$ws" RUN_NAME=badpack DRY_RUN=1 TRAIN_LOG="$ws/train.log" \
  DRY_RUN_TRAIN='mkdir -p "$WS/runs/walk" && echo x > "$WS/runs/walk/secret" && chmod 000 "$WS/runs/walk/secret"' \
  bash "$SCRIPT" > "$ws/train.log" 2>&1
got=$?
set -e
chmod -R u+rw "$ws/runs"
[[ $got == 0 ]] || fail "badpack: exit $got, expected 0 (the training succeeded)"
[[ $(key "$ws" pack_ok) == 0 ]] || { cat "$ws/train.log" >&2; fail "badpack: pack_ok should be 0"; }
[[ ! -e "$ws/badpack.tar.zst" && ! -e "$ws/badpack.sha256" ]] || fail "badpack: a pack or sum under its final name"
grep -q "ERROR: tar exit" "$ws/train.log" || fail "badpack: no tar error in the log"
echo "PASS  badpack: tar fails, DONE says pack_ok=0, no pack under its final name"
