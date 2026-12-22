# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["mujoco==4.1.0", "numpy", "pillow"]
# ///
"""CPU check: does the robot stand under gravity, holding its default pose with PD control?

    uv run stand_test.py --robot robots/rp1.toml [--seconds 5] [--png outputs/stand.png]

Checks, on the training model (feet-only contacts, the same PD law the env uses):
  1. feet start flat (sole tilt < 5 deg) and the default pose is inside joint limits;
  2. after `seconds` of PD hold, the root has not sunk more than 10% and tilts < 10 deg;
  3. peak PD torque stays under each actuator's limit (no saturation);
  4. with a 3 s push recovery window after a short lateral shove, it is still upright.
Exit code 0 if all pass.
"""

import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np

from robot import build, load_config, pd_torque, scale_to_mass


def tilt_deg(R: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip(R[2, 2], -1, 1))))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", default="robots/rp1.toml")
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--push", type=float, default=60.0, help="lateral push force, N, for 0.1 s")
    ap.add_argument("--png", default=None, help="render the final frame to this file")
    ap.add_argument("--mass", type=float, default=None,
                    help="total mass, kg, overriding the robot file's [model] total_mass_kg")
    args = ap.parse_args()

    cfg = load_config(args.robot)
    r = build(cfg, for_training=True)
    m = r.model
    if args.mass:
        scale_to_mass(m, args.mass)
    print(f"total mass {float(m.body_mass.sum()):.1f} kg")
    d = mujoco.MjData(m)
    d.qpos[:] = r.home_qpos
    mujoco.mj_forward(m, d)
    results = []

    def check(name: str, ok: bool, detail: str):
        results.append(ok)
        print(f"[{'PASS' if ok else 'FAIL'}] {name}: {detail}")

    sole_tilts = [tilt_deg(d.xmat[b].reshape(3, 3)) for b in r.foot_bodies]
    check("feet flat at start", max(sole_tilts) < 5.0, f"sole tilt {', '.join(f'{t:.1f}' for t in sole_tilts)} deg")
    jids = [m.joint(n).id for n in r.joint_names]
    lo, hi = m.jnt_range[jids, 0], m.jnt_range[jids, 1]
    inside = np.all((r.default_q >= lo) & (r.default_q <= hi))
    check("default pose inside joint limits", bool(inside), f"{len(jids)} joints")

    h0 = d.xpos[r.root_body][2]
    peak = np.zeros(m.nu)
    steps = int(args.seconds / m.opt.timestep)
    for _ in range(steps):
        tau = pd_torque(r, r.default_q, d)
        peak = np.maximum(peak, np.abs(tau))
        d.ctrl[:] = tau
        mujoco.mj_step(m, d)
    h1 = d.xpos[r.root_body][2]
    t1 = tilt_deg(d.xmat[r.root_body].reshape(3, 3))
    check("stands under gravity", h1 > 0.9 * h0 and t1 < 10.0,
          f"root height {h0:.3f} -> {h1:.3f} m, tilt {t1:.1f} deg after {args.seconds:.0f} s")
    sat = peak / r.effort
    worst = int(np.argmax(sat))
    check("no torque saturation", sat.max() < 0.99,
          f"peak {peak[worst]:.1f} / {r.effort[worst]:.0f} N m on {r.joint_names[worst]}")

    # Push recovery: a lateral shove at the root, then 3 s to settle.
    push_steps = int(0.1 / m.opt.timestep)
    for i in range(int(3.0 / m.opt.timestep)):
        d.xfrc_applied[r.root_body, 1] = args.push if i < push_steps else 0.0
        d.ctrl[:] = pd_torque(r, r.default_q, d)
        mujoco.mj_step(m, d)
    h2 = d.xpos[r.root_body][2]
    t2 = tilt_deg(d.xmat[r.root_body].reshape(3, 3))
    check(f"survives a {args.push:.0f} N x 0.1 s push", h2 > 0.85 * h0 and t2 < 20.0,
          f"root height {h2:.3f} m, tilt {t2:.1f} deg")

    if args.png:
        rv = build(cfg, for_training=False)
        dv = mujoco.MjData(rv.model)
        dv.qpos[:] = d.qpos
        mujoco.mj_forward(rv.model, dv)
        with mujoco.Renderer(rv.model, 480, 640) as ren:
            cam = mujoco.MjvCamera()
            cam.lookat[:] = [d.qpos[0], d.qpos[1], 0.45]
            cam.distance, cam.azimuth, cam.elevation = 2.4, 135, -15
            ren.update_scene(dv, cam)
            from PIL import Image
            Path(args.png).parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(ren.render()).save(args.png)
        print(f"rendered {args.png}")

    print("ALL PASS" if all(results) else "SOME CHECKS FAILED")
    return 0 if all(results) else 1


if __name__ == "__main__":
    sys.exit(main())
