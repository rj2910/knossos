# /// script
# requires-python = ">=3.12"
# dependencies = ["mujoco", "numpy"]
# ///
"""CI check for the planned-step walker (sim/walk_zmp.py) over the robot's weight range, on the full scene.xml.

Passes when, at 0.50 m/s:
  - the plain walk stays up at every weight (21 weights, 45.2 to 47.4 kg every 0.11 kg), and
  - at least 60 % of the 100 N side pushes stay up: left and right, at 5.6 s and 8.15 s, at every weight (84 pushes).

The range covers the robot's weight estimate (45.38 kg) and the sum of its parts list (47.4 kg).
At about 70 % push robustness, one push at one weight passes or fails by luck; a share over the range does not.
walk_zmp.py reads the robot mass (MASS) at import, so each weight runs in a process of its own, in parallel
(JOBS processes at a time, default one per CPU).
sim/walk_zmp.py is not modified (it reads the scene from argv at import).

    uv run tools/check_zmp_walk.py                 # after python3 tools/fetch_inputs.py
    uv run tools/check_zmp_walk.py 46.0 47.2       # other weights
"""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCENE = ROOT / "sim/humanoid_streamlined/scene.xml"
GAINS = ROOT / "sim/walk_zmp_streamlined.json"
WEIGHTS = [round(45.2 + 0.11 * i, 2) for i in range(21)]   # 45.2 ... 47.4 kg: estimate 45.38, parts list 47.4
STEP, TS = .25, .5            # 0.50 m/s, walk_zmp.py test's "0.50" case
PUSH_N, PUSH_AT = 100, (5.6, 8.15)
MIN_PUSH_SHARE = 0.60
THREADS = {k: "1" for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")}


def one_weight() -> None:
    """Child: run the cases at the MASS in the environment, print one JSON line."""
    sys.argv = ["walk_zmp.py", "test", str(SCENE), str(GAINS)]
    sys.path.insert(0, str(ROOT / "sim"))
    import walk_zmp as W

    W.GAINS = json.loads(GAINS.read_text())

    def run(**kw):
        return W.walk(W.pick(STEP / TS), W.Plan(STEP, TS), full=True, **kw)

    w = run()
    out = {"walk": {"fell": w["fell"], "tilt": round(w["tilt"], 1)}, "pushes": {}}
    for side, y in (("left", PUSH_N), ("right", -PUSH_N)):
        for at in PUSH_AT:
            out["pushes"][f"{side} {at} s"] = run(push=(0, y), at=at)["fell"] is None
    print(json.dumps(out))


def run_weight(kg: float) -> tuple[float, dict]:
    r = subprocess.run([sys.executable, __file__, "--child"], capture_output=True, text=True,
                       env={**os.environ, **THREADS, "MASS": str(kg)})
    if r.returncode:
        return kg, {"error": r.stderr[-600:]}
    return kg, json.loads(r.stdout.strip().splitlines()[-1])


def main() -> int:
    weights = [float(a) for a in sys.argv[1:]] or WEIGHTS
    jobs = int(os.environ.get("JOBS", 0)) or os.cpu_count() or 1
    with ThreadPoolExecutor(min(len(weights), jobs)) as ex:
        results = list(ex.map(run_weight, weights))
    print(f"planned-step walker at 0.50 m/s, {PUSH_N} N side pushes at {' and '.join(f'{t} s' for t in PUSH_AT)}")
    walks_ok, pushes_ok, pushes = 0, 0, 0
    for kg, o in results:
        if "error" in o:
            print(f"{kg:6.2f} kg  ERROR\n{o['error']}")
            pushes += 2 * len(PUSH_AT)
            continue
        ok = o["walk"]["fell"] is None
        walks_ok += ok
        up = sum(o["pushes"].values())
        pushes_ok, pushes = pushes_ok + up, pushes + len(o["pushes"])
        cells = "  ".join(f"{k} {'up' if v else 'FELL'}" for k, v in o["pushes"].items())
        walk = "up" if ok else f"FELL at {o['walk']['fell']:.2f} s"
        print(f"{kg:6.2f} kg  walk {walk} (tilt {o['walk']['tilt']} deg)   pushes {up}/{len(o['pushes'])}: {cells}")
    share = pushes_ok / pushes if pushes else 0.0
    walk_pass, push_pass = walks_ok == len(weights), share >= MIN_PUSH_SHARE
    print(f"{'PASS' if walk_pass else 'FAIL'}  walk 0.50 m/s: {walks_ok}/{len(weights)} weights stay up (need all)")
    print(f"{'PASS' if push_pass else 'FAIL'}  100 N pushes at 0.50 m/s: {pushes_ok}/{pushes} stay up "
          f"({100 * share:.0f} %, need {100 * MIN_PUSH_SHARE:.0f} %)")
    return 0 if walk_pass and push_pass else 1


if __name__ == "__main__":
    if "--child" in sys.argv:
        one_weight()
    else:
        sys.exit(main())
