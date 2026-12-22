# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = [
#   "mujoco==4.1.0", "mujoco-mjx==4.1.0", "brax @ git+https://github.com/google/brax@e92ec419b7c03679733dd6d4f0a62ce9caa41125",
#   "jax==0.12.1", "numpy", "onnx>=1.17", "onnxruntime>=1.20", "pyyaml>=6",
# ]
# ///
"""Export a trained policy with its sim-to-real contract: policy.onnx, policy_contract.json and sim2real.yaml.

    uv run export_sim2real.py runs/<run>                       # -> runs/<run>/export/
    uv run export_sim2real.py runs/<run> --params policy_000100000000.params --out some/folder

Runs export_policy.py unchanged (from Daedalus PR #11): the ONNX graph is checked against Brax's inference on 256
observations, and policy_contract.json is written exactly as theseus / deploy/contract.py load it. Then writes the
same document as sim2real.yaml, the minos `daedalus.policy_contract` v1 (minos spec/sim2real.schema.json), the way
minos tools/contract_to_yaml.py does: same keys, same order, floats at full precision, and a round trip that must
give back the JSON exactly. Check it with minos:

    uv run --with onnxruntime spec/sim2real.py runs/<run>/export/sim2real.yaml --spec <robot>.robot.json --onnx

Every per-joint number (kp, kd, effort, speed and position limits, armature) comes from the robot file and the
model as export_policy.py reads them: nothing here is hard-coded, so S3's MIT-range gains flow through unchanged.
Known: position limits come from the MJCF's jnt_range, written with 6 digits, so sim2real.py warns that they look
rounded (and --strict fails). The fix belongs in icarus's MJCF writer.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import export_policy  # noqa: E402


class _Dumper(yaml.SafeDumper):
    pass


def _list(d, v):  # short lists of numbers on one line, everything else in block style (as minos does)
    flow = all(isinstance(x, (int, float, str)) or x is None for x in v)
    return d.represent_sequence("tag:yaml.org,2002:seq", v, flow_style=flow)


_Dumper.add_representer(list, _list)


def contract_to_yaml(src: Path, dst: Path, note: str = "") -> None:
    data = json.loads(src.read_text())
    head = "# Daedalus sim-to-real policy contract (minos spec/sim2real.schema.json).\n"
    head += "".join(f"# {line}\n" for line in note.splitlines())
    body = yaml.dump(data, Dumper=_Dumper, sort_keys=False, default_flow_style=False, width=120, allow_unicode=True)
    if yaml.safe_load(body) != data:
        raise SystemExit("YAML round trip changed the contract; sim2real.yaml not written")
    dst.write_text(head + body)


def main() -> None:
    export_policy.main()  # parses the same arguments; exits without writing if the ONNX check fails
    argv = sys.argv[1:]
    run = Path(argv[0])
    out = Path(argv[argv.index("--out") + 1]) if "--out" in argv else run / "export"
    src = out / "policy_contract.json"
    c = json.loads(src.read_text())
    note = (f"Written by knossos training/locomotion/export_sim2real.py from {src.name}: "
            f"run {c['source']['run']}, {c['source']['params']}, robot {c['robot']}.")
    contract_to_yaml(src, out / "sim2real.yaml", note)
    print(f"wrote {out / 'sim2real.yaml'} (same document as {src.name})")


if __name__ == "__main__":
    main()
