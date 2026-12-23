#!/usr/bin/env python3
"""Copy knossos's files from a Daedalus commit, at the same paths, and refresh PROVENANCE.json.

knossos keeps Daedalus's training and walking code byte-identical, so a sync is a plain copy: no rewrites.
Until Daedalus drops these folders, changes made there (for example PR #18's --ankle-crank-cap in train.py and
motors.py, and the pitch-moment measure in walk_checks.py, once merged) come over with this script:

    python3 tools/sync_from_daedalus.py /path/to/Daedalus [REV]      # REV defaults to fork/main
    git diff --stat                                                  # review, then commit

Files under the synced folders that no longer exist upstream are removed, except under KEEP_LOCAL
(training/locomotion/results/: knossos adds results of its own, e.g. the S2 deploy checks); those are kept and listed.
Files that exist upstream are updated, results included, except a results file knossos itself edited since the last
sync (it differs from Daedalus's copy at PROVENANCE's source_commit): that one is kept, with a warning if Daedalus
changed it too. Weight files are refused. Files in SKIP
(deploy_parity.py: it needs the deploy/ runtime, which is theseus's) are never copied. Files in OVERRIDES
(runpod/run_on_pod.sh) are knossos's changed copies: kept, with a warning when Daedalus's copy moves on.
"""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PROVENANCE = ROOT / "PROVENANCE.json"
DEFAULT_REV = "fork/main"  # the old deploy branch was merged into main (Daedalus PR #30)
FOLDERS = ["training/locomotion/"]
FILES = [
    "sim/walk_zmp.py", "sim/walk_zmp_streamlined.json", "sim/fall_test.py", "sim/streamlined_clips.py",
    "sim/capabilities.py", "sim/play_capabilities.py",
    "docs/plans/STREAMLINED_WALKING_POLICY_PLAN.md", "docs/progress/wave1-locomotion.md",
]
# Files under FOLDERS that knossos adds itself, kept when Daedalus doesn't have them. export_policy.py is Daedalus
# PR #11's (claude/k1-followups, not merged into the deploy branch): once it merges, the sync takes Daedalus's copy.
KNOSSOS_OWN = {"training/locomotion/export_policy.py", "training/locomotion/export_sim2real.py",
               "training/locomotion/gains.py", "training/locomotion/linkage_gains.py"}  # gains.py: from Daedalus #28 (closed unmerged); knossos owns it
# Daedalus files under FOLDERS that the sync never copies. deploy_parity.py (PR #11, PR #28) imports Daedalus's
# deploy/ runtime, which is theseus's and not in knossos, so it can't run here; the parity check belongs in theseus.
SKIP = {"training/locomotion/deploy_parity.py"}
# Daedalus files that knossos changes: the sync keeps knossos's copy and warns when Daedalus's copy is no longer the one
# knossos started from (value: that Daedalus blob), so the change can be merged by hand. run_on_pod.sh: runs
# tools/fetch_inputs.py after the clone (a knossos clone has no robot model in git), and packs, checks and copies the
# results, then writes /workspace/DONE, before it stops the pod (tools/test_pod_script.sh tests that).
OVERRIDES = {"training/locomotion/runpod/run_on_pod.sh": "f22f82365c13781d56939c9782a0d3cc6b15d392"}
# Folders whose knossos-only files (not in Daedalus) the sync keeps instead of removing: knossos adds results of its
# own there. Files Daedalus does have are still updated.
KEEP_LOCAL = ("training/locomotion/results/",)
FORBIDDEN = (".params", ".onnx", ".npz", ".mp4", ".webm", ".pt", ".pth", ".ckpt", ".safetensors")


def git(repo: str | Path, *args: str) -> bytes:
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True).stdout


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    repo = sys.argv[1]
    rev = sys.argv[2] if len(sys.argv) > 2 else DEFAULT_REV
    commit = git(repo, "rev-parse", f"{rev}^{{commit}}").decode().strip()

    listed = git(repo, "ls-tree", "-r", "--name-only", commit, "--", *FOLDERS, *FILES).decode().split()
    skipped = sorted(set(listed) & SKIP)
    upstream = [p for p in listed if p not in SKIP]
    bad = [p for p in upstream if p.lower().endswith(FORBIDDEN) or "/ckpt/" in p or "/runs/" in p]
    if bad:
        raise SystemExit("refusing to copy weight or checkpoint files:\n  " + "\n  ".join(bad))
    missing = [f for f in FILES if f not in upstream]
    if missing:
        print("warning: not in Daedalus at this commit (left as is here):", *missing, sep="\n  ")

    prov = json.loads(PROVENANCE.read_text()) if PROVENANCE.exists() else {}
    prev = prov.get("source_commit")  # the Daedalus commit of the last sync: the base for knossos's own edits
    local = git(ROOT, "ls-files", "--", *FOLDERS).decode().split()
    not_upstream = set(local) - set(upstream) - KNOSSOS_OWN - set(OVERRIDES)
    kept_local = sorted(p for p in not_upstream if p.startswith(KEEP_LOCAL))
    removed = sorted(not_upstream - set(kept_local))
    for p in removed:
        (ROOT / p).unlink()
    for p, base in OVERRIDES.items():
        now = git(repo, "rev-parse", f"{commit}:{p}").decode().strip() if p in upstream else None
        if now != base:
            print(f"warning: Daedalus changed {p} (blob {base[:7]} -> {(now or 'deleted')[:7]}); "
                  f"knossos keeps its own copy: merge the change by hand and update OVERRIDES")
    edited_local = []
    for p in upstream:
        if p in OVERRIDES:
            continue
        dst = ROOT / p
        if p.startswith(KEEP_LOCAL) and p in local and prev:
            new, mine = git(repo, "show", f"{commit}:{p}"), dst.read_bytes()
            try:
                base = git(repo, "show", f"{prev}:{p}")
            except subprocess.CalledProcessError:
                base = None
            if mine != new and mine != base:  # knossos edited it since the last sync: keep knossos's copy
                edited_local.append(p)
                if base is not None and new != base:
                    print(f"warning: {p}: edited in knossos and in Daedalus since {prev[:10]}; kept knossos's copy, "
                          f"merge Daedalus's change by hand")
                continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_bytes(git(repo, "show", f"{commit}:{p}"))

    last = git(repo, "log", "-1", "--format=%H%x09%ad%x09%s", "--date=short", commit, "--",
               *FOLDERS, *FILES).decode().strip().split("\t")
    prov.update({
        "source_repo": "https://github.com/rj2910/Daedalus",
        "source_branch": "main",
        "source_commit": commit,
        "source_commit_date": git(repo, "log", "-1", "--format=%ad", "--date=iso-strict", commit).decode().strip(),
        "last_commit_touching_knossos_paths": {"sha": last[0], "date": last[1], "subject": last[2]},
        "synced_on": date.today().isoformat(),
        "paths": FOLDERS + FILES,
        "files": len(upstream),
        "rewrites": [],
        "knossos_own": sorted(KNOSSOS_OWN - set(upstream)),
        "skipped": sorted(SKIP),
        "overrides": {p: {"daedalus_blob": b} for p, b in sorted(OVERRIDES.items())},
        "kept_local": {"folders": list(KEEP_LOCAL), "files": kept_local, "edited_in_knossos": sorted(edited_local)},
    })
    PROVENANCE.write_text(json.dumps(prov, indent=2) + "\n")
    if edited_local:
        print(f"kept {len(edited_local)} results files knossos edited since the last sync:", *edited_local, sep="\n  ")
    if kept_local:
        print(f"kept {len(kept_local)} knossos-only files under {', '.join(KEEP_LOCAL)} (not in Daedalus):",
              *kept_local, sep="\n  ")
    print(f"synced {len(upstream)} files from Daedalus {commit[:10]}; removed {len(removed)}; "
          f"skipped {len(skipped)}{': ' + ', '.join(skipped) if skipped else ''}.")
    print("Also check inputs.lock.json: bump its commit if the robot model or motor catalog changed.")


if __name__ == "__main__":
    main()
