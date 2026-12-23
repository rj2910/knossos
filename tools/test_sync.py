#!/usr/bin/env python3
"""Test tools/sync_from_daedalus.py against a fake Daedalus repo (two commits) and a fake knossos checkout.

Checks: a file Daedalus deleted is removed outside results/; knossos-only results (the 6 S2 deploy files, by their
real paths) are kept; results files are updated when knossos did not edit them, kept when it did (with a warning when
Daedalus changed them too); code is updated; the OVERRIDES file is kept; PROVENANCE lists what was kept.

    python3 tools/test_sync.py
"""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
R = "training/locomotion/results"


def git(cwd, *a):
    return subprocess.run(["git", "-C", str(cwd), *a], check=True, capture_output=True, text=True).stdout.strip()


def write(root, files):
    for p, text in files.items():
        f = Path(root) / p
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text)


def commit(root, msg):
    git(root, "add", "-A")
    git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", msg)
    return git(root, "rev-parse", "HEAD")


def fail(msg):
    print("FAIL ", msg)
    sys.exit(1)


deploy = git(ROOT, "ls-files", f"{R}/2026-12-22-humanoid-streamlined-rtx4090-s2/deploy/").split()
if len(deploy) != 6:
    fail(f"expected the 6 S2 deploy files in this checkout, found {len(deploy)}")

with tempfile.TemporaryDirectory() as t:
    d, k = Path(t) / "daedalus", Path(t) / "knossos"
    for repo in (d, k):
        repo.mkdir()
        git(repo, "init", "-q")
    pod = "training/locomotion/runpod/run_on_pod.sh"
    base = {
        "training/locomotion/train.py": "train v1\n",
        "training/locomotion/stale.py": "gone upstream next\n",
        f"{R}/s2/README.md": "S2 results\n",
        f"{R}/shared/notes.md": "notes v1\n",
        f"{R}/both.md": "both v1\n",
        pod: "pod v1\n",
    }
    write(d, base)
    c1 = commit(d, "c1")
    (d / "training/locomotion/stale.py").unlink()
    write(d, {"training/locomotion/train.py": "train v2\n", f"{R}/shared/notes.md": "notes v2\n",
              f"{R}/both.md": "both v2 daedalus\n", pod: "pod v2\n"})
    c2 = commit(d, "c2")

    # knossos as left by a sync from c1, plus its own changes
    write(k, base)
    write(k, {f"{R}/s2/README.md": "S2 results\n\n## Deploy checks (knossos)\n", f"{R}/both.md": "both v1 knossos\n",
              pod: "pod knossos\n"})
    for p in deploy:
        (k / p).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / p, k / p)
    (k / "tools").mkdir()
    shutil.copy2(ROOT / "tools/sync_from_daedalus.py", k / "tools/sync_from_daedalus.py")  # the script as it is
    (k / "PROVENANCE.json").write_text(json.dumps({"source_commit": c1}) + "\n")
    commit(k, "knossos")

    r = subprocess.run([sys.executable, str(k / "tools/sync_from_daedalus.py"), str(d), c2],
                       capture_output=True, text=True)
    out = r.stdout + r.stderr
    if r.returncode:
        fail("sync failed:\n" + out)
    read = lambda p: (k / p).read_text() if (k / p).exists() else None  # noqa: E731

    checks = [
        (read("training/locomotion/stale.py") is None, "a file Daedalus deleted, outside results/, is removed"),
        (read("training/locomotion/train.py") == "train v2\n", "code is updated from Daedalus"),
        (all((k / p).exists() and (k / p).read_bytes() == (ROOT / p).read_bytes() for p in deploy),
         "the 6 knossos-only S2 deploy files are kept, unchanged"),
        (all(p in out for p in deploy) and "kept 6 knossos-only files" in out, "the sync lists the files it kept"),
        (read(f"{R}/s2/README.md").endswith("## Deploy checks (knossos)\n"),
         "a results file knossos edited (Daedalus did not) is kept"),
        (read(f"{R}/shared/notes.md") == "notes v2\n", "a results file knossos did not edit is updated"),
        (read(f"{R}/both.md") == "both v1 knossos\n" and f"{R}/both.md: edited in knossos and in Daedalus" in out,
         "a results file edited on both sides is kept, with a warning"),
        (read(pod) == "pod knossos\n", "the OVERRIDES file keeps knossos's copy"),
    ]
    prov = json.loads(read("PROVENANCE.json"))
    checks += [
        (prov["kept_local"]["files"] == sorted(deploy), "PROVENANCE lists the kept knossos-only files"),
        (prov["kept_local"]["edited_in_knossos"] == sorted([f"{R}/s2/README.md", f"{R}/both.md"]),
         "PROVENANCE lists the results files knossos edited"),
        (prov["source_commit"] == c2, "PROVENANCE moves to the new Daedalus commit"),
    ]
    for ok, what in checks:
        print("PASS " if ok else "FAIL ", what)
    if not all(ok for ok, _ in checks):
        print(out)
        sys.exit(1)
