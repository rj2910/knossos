"""Real leg-motor limits for a torque-controlled robot: each motor's own torque-speed line, with parallel ankles limited at
their two crank motors instead of at the virtual pitch and roll joints.

Opt-in: TaskConfig.motor_limits = true (train.py --real-motors). Used by env.py (JAX), demand.py and sim2sim checks (numpy).
A motor that pushes gets the line's torque at its speed; a braking one gets its peak torque (no back-EMF limit).
`crank_cap_nm` (TaskConfig.ankle_crank_cap_nm, train.py --ankle-crank-cap-nm) caps every ankle crank motor at that torque,
pushing or braking; 0 means no cap. 52.5 N.m is the streamlined humanoid's push-off cap (HANDOFF.md open item 1: both cranks
at 105 N.m together overload the shin, 0.9x; at 52.5 N.m each the shin is about 1.8x). It is in N.m and not a share of the
catalog peak, so a corrected peak (the X8-120's 105 -> 120 N.m) does not move it: 52.5 is about 44 % of 120.
"""

from __future__ import annotations

import json
import math
import sys

import numpy as np

from robot import REPO_ROOT, limit_torque

LEG = ("hip_yaw", "hip_roll", "hip_pitch", "knee")


def line_points(a: dict) -> list:
    """[[rpm, N m], ...] of a catalog actuator at its rated 48 V: its `torque_speed`, else straight lines through (0, peak),
    the rated point and (no-load speed, 0); without a published no-load speed, 1.25 x rated speed."""
    ts = a.get("torque_speed")
    return ts["points_rpm_nm"] if ts else [[0, a["peak_torque_nm"]], [a["rated_speed_rpm"], a["rated_torque_nm"]],
                                           [a.get("no_load_speed_rpm") or 1.25 * a["rated_speed_rpm"], 0]]


class Lines:
    """Torque-speed lines of several motors as arrays (they all have three points). A lower bus voltage scales the speeds;
    a margin of 0.15 leaves 15 % of the demand unused."""

    def __init__(self, actuators: list, voltage: float = 48.0, margin: float = 0.0):
        p = np.array([line_points(a) for a in actuators], float)
        self.v, self.t = p[:, :, 0] * 2 * math.pi / 60 * voltage / 48.0, p[:, :, 1] / (1.0 + margin)

    def clip(self, tau, w, strength, xp):
        v, t = xp.asarray(self.v), xp.asarray(self.t)
        s = xp.abs(w)
        avail = t[:, 0]
        for k in (0, 1):
            avail = avail + (t[:, k + 1] - t[:, k]) * xp.clip((s - v[:, k]) / (v[:, k + 1] - v[:, k]), 0.0, 1.0)
        lim = strength * xp.where(tau * w > 0, avail, t[:, 0])
        return xp.clip(tau, -lim, lim)


class MotorLimits:
    DEG = 9  # of the polynomial in (roll, pitch) that stands in for the linkage's Jacobian

    def __init__(self, robot, voltage: float = 48.0, margin: float = 0.0, crank_cap_nm: float = 0.0):
        spec = json.loads((REPO_ROOT / robot.cfg["source"]["spec"]).read_text())
        catalog = {a["id"]: a for a in json.loads((REPO_ROOT / "actuators" / "catalog.json").read_text())["actuators"]}
        # A robot file may give published no-load speeds the catalog keeps only in its notes ([motors.no_load_rpm],
        # actuator id = rpm); without it the line ends at 1.25 x rated speed, as before.
        for aid, rpm in (robot.cfg.get("motors", {}).get("no_load_rpm") or {}).items():
            catalog[aid] = {**catalog[aid], "no_load_speed_rpm": float(rpm)}
        act = {j["name"]: j.get("actuator") for j in spec["joints"]}
        col = {n: i for i, n in enumerate(robot.joint_names)}
        self.direct = np.array([col[f"{j}_{s}"] for s in ("left", "right") for j in LEG])
        self.direct_lines = Lines([catalog[act[robot.joint_names[i]]] for i in self.direct], voltage, margin)
        self.ankles, self.fit_error = [], 0.0
        sys.path.insert(0, str(REPO_ROOT / "engine" / "ankle"))
        import rsu
        for tr in spec["transmissions"]:
            ank, names = rsu.from_transmission(tr), (tr["joints"]["roll"], tr["joints"]["pitch"])
            lo, hi = np.array([robot.model.jnt_range[robot.model.joint(n).id] for n in names]).T
            g = np.array([(r, p) for r in np.linspace(lo[0], hi[0], 15) for p in np.linspace(lo[1], hi[1], 25)])
            J = np.array([np.array(ank.jacobian(r, p)).ravel() for r, p in g])
            mid, half = (lo + hi) / 2, (hi - lo) / 2
            A = self._terms(((g - mid) / half).T, np)
            coef = np.linalg.lstsq(A.T, J, rcond=None)[0]
            self.fit_error = max(self.fit_error, float(np.abs(A.T @ coef - J).max() / np.abs(J).max()))
            lines = Lines([catalog[leg["actuator"]] for leg in tr["legs"]], voltage, margin)
            if crank_cap_nm > 0:                          # every point of the line, so pushing and braking alike
                lines.t = np.minimum(lines.t, float(crank_cap_nm))
            self.ankles.append((np.array([col[n] for n in names]), mid, half, coef, lines))
        self.legs = np.concatenate([self.direct] + [a[0] for a in self.ankles])

    def _terms(self, u, xp):
        r, p = u
        return xp.stack([r ** i * p ** j for i in range(self.DEG + 1) for j in range(self.DEG + 1 - i)])

    def clip(self, tau, q, qd, strength, xp=np):
        """Joint torques (all joints, robot order) limited to what the leg motors can give; other joints unchanged."""
        def put(x, i, v):
            if xp is np:
                x = x.copy()
                x[i] = v
                return x
            return x.at[i].set(v)
        i = self.direct
        out = put(tau, i, self.direct_lines.clip(tau[i], qd[i], strength[i], xp))
        for i, mid, half, coef, lines in self.ankles:
            J = (self._terms(xp.clip((q[i] - mid) / half, -1.0, 1.0), xp) @ coef).reshape(2, 2)  # motor speed = J joint speed
            det = J[0, 0] * J[1, 1] - J[0, 1] * J[1, 0]
            tr, tp = tau[i[0]], tau[i[1]]
            motor = xp.stack([J[1, 1] * tr - J[1, 0] * tp, -J[0, 1] * tr + J[0, 0] * tp]) / det     # J^-T tau
            motor = lines.clip(motor, J @ qd[i], strength[i], xp)
            out = put(out, i, J.T @ motor)
        return out


def limited_torque(tau, q, qd, effort, vmax, motors: MotorLimits | None, strength, xp=np):
    """The torque the robot gets: joint limits everywhere, or motor limits on the legs when `motors` is given."""
    # vmax is None for a robot whose [[pd]] rules give no `velocity` (env.py); then only the effort clips here.
    joint = limit_torque(tau, qd, effort, vmax, xp) if vmax is not None else xp.clip(tau, -effort, effort)
    if motors is None:
        return joint
    legs = motors.clip(tau, q, qd, strength, xp)
    i = motors.legs
    if xp is np:
        joint[i] = legs[i]
        return joint
    return joint.at[i].set(legs[i])
