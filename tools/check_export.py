# /// script
# requires-python = ">=3.10"
# dependencies = [
#   "minos[onnx] @ git+https://github.com/rj2910/minos@v0.3.0",
#   "jsonschema>=4.21", "pyyaml>=6",
# ]
# ///
"""Check a policy export against minos, the owner of the policy contract (pinned in inputs.lock.json: v0.3.0).

    uv run tools/check_export.py runs/<run>/export --minos <minos checkout at the tag> [--strict-gains]

1. minos.contract.load(export): what the robot's runtime will run (contract against policy.onnx: sizes, sha256,
   graph). Any problem fails.
2. minos spec/sim2real.py on sim2real.yaml with the robot spec and the motor catalog: the schema, the spec
   cross-check, and the MIT gains rule (kp <= 500, kd <= 5, t_ff +-24 N m, p_des, v_des). Any problem fails, except:
   the gains rule's errors are reported but allowed unless --strict-gains. knossos's robot file is from Daedalus
   d4f0a6b, before PR #24 brought the training gains inside the MIT ranges (kp 800 / kd 12 here), so they fail the rule
   until the next sync and retrain (S3). Drop the allowance then: the CI step should pass --strict-gains.
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("export", type=Path)
    ap.add_argument("--minos", type=Path, required=True, help="a minos checkout at the pinned tag (for spec/sim2real.py)")
    ap.add_argument("--spec", type=Path, default=ROOT / "spec/examples/humanoid_streamlined.robot.json")
    ap.add_argument("--catalog", type=Path, default=ROOT / "actuators/catalog.json")
    ap.add_argument("--strict-gains", action="store_true", help="fail on the MIT gains rule too")
    a = ap.parse_args()

    import minos
    from minos.contract import ContractError, load

    pin = json.loads((ROOT / "inputs.lock.json").read_text())["minos"]
    print(f"minos {getattr(minos, '__version__', '?')} (pinned {pin['tag']})")
    try:
        c = load(a.export)
    except ContractError as e:
        print(f"FAIL minos.contract.load: {e}")
        return 1
    print(f"ok   minos.contract.load: {len(c.data['joints'])} joints, observation {c.data['observation']['size']}")

    mod = importlib.util.spec_from_file_location("minos_sim2real", a.minos / "spec/sim2real.py")
    s2r = importlib.util.module_from_spec(mod)
    mod.loader.exec_module(s2r)
    data = s2r.load(a.export / "sim2real.yaml")
    spec = json.loads(a.spec.read_text())
    catalog = json.loads(a.catalog.read_text())
    errs, warns = s2r.check(data, spec, a.export, True, catalog)
    gains, _ = s2r.check_motor_limits(data, spec, catalog)
    other = [e for e in errs if e not in gains]
    for e in other:
        print(f"FAIL sim2real.py: {e}")
    tag = "FAIL" if a.strict_gains else "known"
    for e in gains:
        print(f"{tag} gains rule: {e}")
    print(f"sim2real.py: {len(other)} errors, {len(gains)} gains-rule errors"
          f"{'' if a.strict_gains else ' (allowed until the S3 gains)'}, {len(warns)} warnings")
    return 1 if other or (gains and a.strict_gains) else 0


if __name__ == "__main__":
    sys.exit(main())
