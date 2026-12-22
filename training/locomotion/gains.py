# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["mujoco==4.1.0", "numpy"]
# ///
"""Compare a robot file's hand-tuned PD gains with gains derived from each joint's reflected rotor inertia (K1 lesson 3).

    uv run gains.py --robot robots/humanoid_streamlined.toml [--hz 10 --zeta 2] [--json out.json]

The K1 (ai_sapiens) sets kp = I w^2 and kd = 2 zeta I w with I the joint's armature (rotor inertia x gear ratio^2),
w = 2 pi f, f = 10 Hz and zeta = 2. This reports, per joint: the armature in the training model, today's kp and kd, the
natural frequency and damping ratio they give against the armature alone (f = sqrt(kp / I) / 2 pi,
zeta = kd / (2 sqrt(kp I))), and the K1-rule gains. Report only: changing the gains changes the policy, so it needs a
new training run and a decision.

The armature is only the motor's share of the inertia a joint feels; the links add more, so the real closed-loop
frequency is lower than the figure here. The figure is a like-for-like comparison with the K1's rule, not a bandwidth.
"""

from __future__ import annotations

import argparse
import json
import math

from robot import build, load_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", default="robots/humanoid_streamlined.toml")
    ap.add_argument("--hz", type=float, default=10.0)
    ap.add_argument("--zeta", type=float, default=2.0)
    ap.add_argument("--all", action="store_true", help="every actuated joint, not only the policy's")
    ap.add_argument("--json")
    a = ap.parse_args()
    r = build(load_config(a.robot))
    m = r.model
    w = 2 * math.pi * a.hz
    idx = range(len(r.joint_names)) if a.all else r.policy_idx
    rows = []
    for i in idx:
        n = r.joint_names[i]
        arm = float(m.dof_armature[m.jnt_dofadr[m.joint(n).id]])
        kp, kd = float(r.kp[i]), float(r.kd[i])
        f_now = math.sqrt(kp / arm) / (2 * math.pi) if arm > 0 else float("inf")
        z_now = kd / (2 * math.sqrt(kp * arm)) if arm > 0 and kp > 0 else float("nan")
        rows.append({"joint": n, "armature": arm, "kp": kp, "kd": kd, "f_hz": f_now, "zeta": z_now,
                     "kp_k1": arm * w * w, "kd_k1": 2 * a.zeta * arm * w})
    print(f"{r.cfg['name']}: K1 rule f = {a.hz:g} Hz, zeta = {a.zeta:g}")
    print(f"{'joint':22} {'armature':>9} {'kp':>7} {'kd':>6} {'f now':>7} {'zeta now':>8} {'kp K1':>8} {'kd K1':>7}")
    seen = set()
    for x in rows:
        key = x["joint"].replace("_left", "").replace("_right", "")
        if key in seen:
            continue
        seen.add(key)
        print(f"{key:22} {x['armature']:9.4f} {x['kp']:7.0f} {x['kd']:6.1f} {x['f_hz']:6.1f}Hz {x['zeta']:8.2f} "
              f"{x['kp_k1']:8.0f} {x['kd_k1']:7.1f}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"robot": r.cfg["name"], "hz": a.hz, "zeta": a.zeta, "joints": rows}, f, indent=2)


if __name__ == "__main__":
    main()
