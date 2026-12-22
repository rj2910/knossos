#!/usr/bin/env python3
"""Fetch the files knossos reads but doesn't own, pinned in inputs.lock.json.

The training and walking code is kept byte-identical to Daedalus, so it still looks for these at their
Daedalus paths, relative to the repo root. Each has an owner elsewhere in the family:

    sim/<robot>/                       robot model (MJCF, scene, meshes, checks)   -> icarus
    spec/examples/<robot>.robot.json   robot spec                                  -> minos
    actuators/catalog.json             motor limits for --real-motors              -> iapyx
    engine/ankle/                      parallel-ankle (RSU) kinematics             -> theseus / iapyx

They are written into the working tree and git-ignored, never committed.

    python3 tools/fetch_inputs.py                       # from GitHub, at the pinned commit
    python3 tools/fetch_inputs.py --from ~/Daedalus     # from a local Daedalus clone (git archive)
    python3 tools/fetch_inputs.py --rev <sha>           # another commit (does not edit the lock)
"""
from __future__ import annotations

import argparse
import io
import json
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LOCK = ROOT / "inputs.lock.json"


def git(*args: str, cwd: str | Path | None = None) -> bytes:
    return subprocess.run(["git", *args], cwd=cwd, check=True, capture_output=True).stdout


def from_local(repo: Path, rev: str, paths: list[str]) -> None:
    data = git("archive", rev, *paths, cwd=repo)
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        tar.extractall(ROOT, filter="data")


def from_github(url: str, rev: str, paths: list[str]) -> None:
    with tempfile.TemporaryDirectory() as t:
        git("init", "-q", t)
        git("remote", "add", "origin", url, cwd=t)
        git("config", "core.sparseCheckout", "true", cwd=t)
        git("sparse-checkout", "set", "--no-cone", *paths, cwd=t)
        git("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", rev, cwd=t)
        git("checkout", "-q", "FETCH_HEAD", cwd=t)
        for p in paths:
            src, dst = Path(t) / p, ROOT / p
            dst.parent.mkdir(parents=True, exist_ok=True)
            if src.is_dir():
                shutil.copytree(src, dst, dirs_exist_ok=True)
            else:
                shutil.copy2(src, dst)


def main() -> None:
    lock = json.loads(LOCK.read_text())
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="local", type=Path, help="a local Daedalus clone")
    ap.add_argument("--rev", default=lock["commit"])
    a = ap.parse_args()
    paths = [p.rstrip("/") for p in lock["paths"]]
    for p in paths:  # a clean copy: no stale meshes from another commit
        d = ROOT / p
        shutil.rmtree(d) if d.is_dir() else d.unlink(missing_ok=True)
    if a.local:
        from_local(a.local.expanduser(), a.rev, paths)
    else:
        from_github(lock["repo"], a.rev, paths)
    for p in paths:
        if not (ROOT / p).exists():
            raise SystemExit(f"{p}: not found at {a.rev}")
    print(f"fetched {len(paths)} inputs from {a.local or lock['repo']} @ {a.rev[:10]}")


if __name__ == "__main__":
    main()
