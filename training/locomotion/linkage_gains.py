"""Worst-case gains at the motors behind a linkage, for the policy contract's `actuators` section (minos >= 0.4.0).

A parallel (RSU) ankle or waist has two virtual joints (roll, pitch) driven by two crank motors. The PD law is written
on the joints, but each motor's MIT-mode limits (kp <= 500, kd <= 5) apply at the crank. With alpha_dot = J q_dot
(engine/ankle/rsu.py, Daedalus), the joint stiffness K seen at the cranks is K_crank = J^-T K J^-1, and the same for
damping. Each crank motor's kp_max / kd_max is the largest diagonal entry for that motor over a grid covering the
joints' whole range (corners included), the way Daedalus's robots/humanoid_streamlined.toml was checked.

Nothing is hard-coded: kp and kd come from the robot file (robot.kp / robot.kd), the joint ranges from the model, the
linkage geometry and motor ids from the robot spec's `transmissions`. Robots without transmissions get no section.
"""
from __future__ import annotations

import json
import sys

import numpy as np

from robot import REPO_ROOT

GRID = 41  # points per joint axis, ends included


def _motor_name(transmission: str, leg: str) -> str:
    """ankle_left + a -> ankle_crank_left_a; waist + a -> waist_crank_a."""
    head, _, tail = transmission.partition("_")
    return f"{head}_crank_{tail}_{leg}" if tail else f"{head}_crank_{leg}"


def linkage_actuators(robot, grid: int = GRID) -> list[dict]:
    spec_path = robot.cfg.get("source", {}).get("spec")
    if not spec_path or not (REPO_ROOT / spec_path).exists():
        return []
    spec = json.loads((REPO_ROOT / spec_path).read_text())
    if not spec.get("transmissions"):
        return []
    sys.path.insert(0, str(REPO_ROOT / "engine" / "ankle"))
    import rsu

    catalog = {}
    if (REPO_ROOT / "actuators" / "catalog.json").exists():
        catalog = {a["id"]: a for a in json.loads((REPO_ROOT / "actuators" / "catalog.json").read_text())["actuators"]}
    m, col = robot.model, {n: i for i, n in enumerate(robot.joint_names)}
    out = []
    for tr in spec["transmissions"]:
        names = (tr["joints"]["roll"], tr["joints"]["pitch"])
        if not all(n in col for n in names):
            continue
        ank = rsu.from_transmission(tr)
        lo, hi = np.array([m.jnt_range[m.joint(n).id] for n in names]).T
        K = np.diag([float(robot.kp[col[n]]) for n in names])
        D = np.diag([float(robot.kd[col[n]]) for n in names])
        kp_max = np.zeros(len(tr["legs"]))
        kd_max = np.zeros(len(tr["legs"]))
        for r in np.linspace(lo[0], hi[0], grid):
            for p in np.linspace(lo[1], hi[1], grid):
                Ji = np.linalg.inv(np.array(ank.jacobian(r, p), dtype=float))
                kp_max = np.maximum(kp_max, np.diag(Ji.T @ K @ Ji))
                kd_max = np.maximum(kd_max, np.diag(Ji.T @ D @ Ji))
        for i, leg in enumerate(tr["legs"]):
            entry = {"name": _motor_name(tr["name"], leg["name"])}
            if leg.get("actuator"):
                entry["actuator"] = leg["actuator"]
            entry |= {
                # MIT mode for MyActuator motors (minos spec/motor_limits.json applies_to_vendor); unknown: MIT, the strict side
                "motor_interface": ("other" if catalog.get(leg.get("actuator"), {}).get("vendor", "MyActuator") != "MyActuator"
                                    else "myactuator_mit"),
                "joints": [names[1], names[0]],
                "kp_max": float(kp_max[i]),
                "kd_max": float(kd_max[i]),
                "method": (f"J^-T K J^-1, max of the diagonal over a {grid} x {grid} grid of the joints' range "
                           f"(Daedalus engine/ankle/rsu.py, transmission {tr['name']})"),
            }
            out.append(entry)
    return out
