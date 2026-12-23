# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = [
#   "mujoco==4.1.0", "mujoco-mjx==4.1.0", "brax @ git+https://github.com/google/brax@e92ec419b7c03679733dd6d4f0a62ce9caa41125",
#   "jax==0.12.1", "numpy", "imageio", "imageio-ffmpeg",
# ]
# ///
"""demand.py on S3a, unchanged, with three things set from outside (demand.py is synced from Daedalus, so not edited):

- the robot file: run.json's robot_config is the pod's path (/workspace/...); this uses robots/humanoid_streamlined.toml;
- the observation size: demand.py sizes the actor's input without obs_history; S3a stacks 5 frames (run.json);
- the walk's top speed: demand.py walks 2 s still, 3 s at half, 10 s at 1.0 m/s, 2 s still; --top sets the 1.0.

    uv run --script results/2026-12-22-humanoid-streamlined-rtx4090-s3a/demand_s3a.py . <run folder> \
        --bus-voltage 40 --top 1.0 --tag 40v_1.0                (from training/locomotion; writes demand_<tag>.json)
"""
import argparse
import json
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("loco", type=Path)
ap.add_argument("run", type=Path)
ap.add_argument("--bus-voltage", type=float, required=True)
ap.add_argument("--top", type=float, default=1.0)
ap.add_argument("--tag", required=True)
a = ap.parse_args()
LOCO = a.loco.resolve()
sys.path.insert(0, str(LOCO))

import demand  # noqa: E402
import robot  # noqa: E402

hist = int(json.loads((a.run / "run.json").read_text())["task"].get("obs_history", 1))
_load_config, _load_policy, _script = demand.load_config, demand.load_policy, demand.script
demand.load_config = lambda path: _load_config(str(LOCO / "robots" / Path(path).name))


def load_policy(run, obs_size, na):
    return _load_policy(run, {**obs_size, "state": (obs_size["state"][0] * hist,)}, na)


def script(skill, kind, period, *rest):
    return [(s, (a.top * c[0] / 1.0, *c[1:])) for s, c in _script(skill, kind, period, *rest)]


demand.load_policy, demand.script = load_policy, script
demand.capture(a.run, full=True, video=False, bus_voltage=a.bus_voltage, tag=a.tag)
