# /// script
# requires-python = ">=3.12"
# dependencies = ["mujoco", "numpy"]
# ///
"""CI check for the planned-step walker (sim/walk_zmp.py): it walks 0.5 m/s on the full scene.xml without falling,
and survives a 100 N side push at that speed. `walk_zmp.py test` runs ~200 cases and only prints; this runs three
of them and fails if they fail. sim/walk_zmp.py is not modified (it reads the scene from argv at import).

    uv run tools/check_zmp_walk.py        # after python3 tools/fetch_inputs.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "sim/humanoid_streamlined/scene.xml"
GAINS = ROOT / "sim/walk_zmp_streamlined.json"
sys.argv = ["walk_zmp.py", "test", str(SCENE), str(GAINS)]
sys.path.insert(0, str(ROOT / "sim"))
import walk_zmp as W  # noqa: E402

W.GAINS = json.loads(GAINS.read_text())
STEP, TS = .25, .5   # 0.50 m/s, walk_zmp.py test's "0.50" case
cases = {
    "walk 0.50 m/s": {},
    "walk 0.50 m/s, 100 N push from the left": dict(push=(0, 100), at=5.6),
    "walk 0.50 m/s, 100 N push from the right": dict(push=(0, -100), at=5.6),
}
failed = 0
for label, kw in cases.items():
    o = W.walk(W.pick(STEP / TS), W.Plan(STEP, TS), full=True, **kw)
    ok = o["fell"] is None
    failed += not ok
    print(f"{'PASS' if ok else 'FAIL'}  {label}: fell {o['fell']}, travel {o['travel']:.2f} of {o['planned']:.2f} m, "
          f"tilt {o['tilt']:.1f} deg")
sys.exit(1 if failed else 0)
