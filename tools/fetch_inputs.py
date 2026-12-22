#!/usr/bin/env python3
"""Fetch the files knossos reads but doesn't own, pinned in inputs.lock.json.

The training and walking code is kept byte-identical to Daedalus, so it still looks for these at their
Daedalus paths, relative to the repo root:

    sim/humanoid_streamlined/          robot model (MJCF, scene, meshes, checks)   from icarus (lock "icarus")
    spec/examples/<robot>.robot.json   robot spec                                  from icarus (lock "icarus")
    actuators/catalog.json             motor limits for --real-motors              from Daedalus, until iapyx
    engine/ankle/                      parallel-ankle (RSU) kinematics             from Daedalus, until theseus / iapyx

icarus keeps the meshes in icarus_description/meshes/ and its MJCF says meshdir="../meshes"; here the meshes sit
beside the XML, so the fetch undoes that one rewrite (the lock's "undo_rewrite") and fails unless it changes
exactly one place. They are written into the working tree and git-ignored, never committed.

    python3 tools/fetch_inputs.py                        # from GitHub, at the pinned commits
    python3 tools/fetch_inputs.py --from ~/Daedalus      # Daedalus inputs from a local clone (git archive)
    python3 tools/fetch_inputs.py --icarus-from ~/icarus # icarus inputs from a local clone
    python3 tools/fetch_inputs.py --rev <sha>            # another Daedalus commit (does not edit the lock)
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


def untar(data: bytes, dest: str | Path) -> None:
    with tarfile.open(fileobj=io.BytesIO(data)) as tar:
        try:
            tar.extractall(dest, filter="data")
        except TypeError:  # Python < 3.8.17 has no filter; the archive is from git archive of a pinned commit
            tar.extractall(dest)


def from_local(repo: Path, rev: str, paths: list[str]) -> None:
    untar(git("archive", rev, *paths, cwd=repo), ROOT)


def copy(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if src.is_dir():
        shutil.copytree(src, dst, dirs_exist_ok=True)
    else:
        shutil.copy2(src, dst)


def sparse_checkout(url: str, rev: str, paths: list[str], t: str, blobs: bool = False) -> None:
    """Shallow sparse checkout. blobs=False fetches blobs lazily at checkout (right for a few files from big Daedalus);
    blobs=True takes the commit's whole tree in one pack (icarus: 7 MB). Older git (e.g. 2.34 on Ubuntu 22.04 pods)
    fetches lazy blobs one request at a time, which took ~15 min for icarus's 2,143 meshes."""
    git("init", "-q", t)
    git("remote", "add", "origin", url, cwd=t)
    git("config", "core.sparseCheckout", "true", cwd=t)
    git("sparse-checkout", "set", "--no-cone", *paths, cwd=t)
    git("fetch", "-q", "--depth", "1", *([] if blobs else ["--filter=blob:none"]), "origin", rev, cwd=t)
    git("checkout", "-q", "FETCH_HEAD", cwd=t)


def from_github(url: str, rev: str, paths: list[str]) -> None:
    with tempfile.TemporaryDirectory() as t:
        sparse_checkout(url, rev, paths, t)
        for p in paths:
            copy(Path(t) / p, ROOT / p)


def fetch_icarus(ic: dict, local: Path | None) -> None:
    """Copy icarus files to their Daedalus paths at the pinned commit, then undo icarus's meshdir rewrite."""
    files = {k.rstrip("/"): v.rstrip("/") for k, v in ic["files"].items()}
    with tempfile.TemporaryDirectory() as t:
        if local:
            if git("rev-parse", f"{ic['tag']}^{{commit}}", cwd=local).decode().strip() != ic["commit"]:
                raise SystemExit(f"{local}: tag {ic['tag']} is not {ic['commit'][:10]}")
            untar(git("archive", ic["commit"], *files, cwd=local), t)
        else:
            tagged = git("ls-remote", ic["repo"], f"refs/tags/{ic['tag']}^{{}}", f"refs/tags/{ic['tag']}").decode().split()
            if ic["commit"] not in tagged:
                raise SystemExit(f"{ic['repo']}: tag {ic['tag']} is not {ic['commit'][:10]}")
            sparse_checkout(ic["repo"], ic["commit"], list(files), t, blobs=True)
        for src, dst in files.items():
            if not (Path(t) / src).exists():
                raise SystemExit(f"icarus {src}: not found at {ic['tag']}")
            copy(Path(t) / src, ROOT / dst)
    u = ic["undo_rewrite"]
    f = ROOT / u["file"]
    text = f.read_text()
    if text.count(u["from"]) != 1:
        raise SystemExit(f"{u['file']}: expected {u['from']} once, found {text.count(u['from'])}")
    f.write_text(text.replace(u["from"], u["to"]))


def main() -> None:
    lock = json.loads(LOCK.read_text())
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--from", dest="local", type=Path, help="a local Daedalus clone")
    ap.add_argument("--icarus-from", type=Path, help="a local icarus clone")
    ap.add_argument("--rev", default=lock["commit"])
    a = ap.parse_args()
    paths = [p.rstrip("/") for p in lock["paths"]]
    ic = lock["icarus"]
    model_dirs = sorted({str(Path(v.rstrip("/")).parent) for v in ic["files"].values() if v.startswith("sim/")})
    for p in paths + model_dirs + [v.rstrip("/") for v in ic["files"].values()]:  # a clean copy: no stale meshes
        d = ROOT / p
        shutil.rmtree(d) if d.is_dir() else d.unlink(missing_ok=True)
    if a.local:
        from_local(a.local.expanduser(), a.rev, paths)
    else:
        from_github(lock["repo"], a.rev, paths)
    for p in paths:
        if not (ROOT / p).exists():
            raise SystemExit(f"{p}: not found at {a.rev}")
    fetch_icarus(ic, a.icarus_from.expanduser() if a.icarus_from else None)
    print(f"fetched {len(paths)} inputs from {a.local or lock['repo']} @ {a.rev[:10]}")
    print(f"fetched {len(ic['files'])} inputs from {a.icarus_from or ic['repo']} {ic['tag']} @ {ic['commit'][:10]}")


if __name__ == "__main__":
    main()
