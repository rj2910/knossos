# /// script
# requires-python = ">=3.12,<3.14"
# dependencies = ["mujoco==4.1.0", "numpy"]
# ///
"""Download a robot's MJCF into third_party/ (git-ignored) and print a summary.

    uv run fetch_model.py --robot robots/rp1.toml
"""

import argparse

from robot import build, fetch, load_config

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", default="robots/rp1.toml")
    args = ap.parse_args()
    cfg = load_config(args.robot)
    path = fetch(cfg)
    r = build(cfg)
    print(f"mjcf        {path}")
    print(f"licence     {cfg['source'].get('licence')}")
    print(f"mass        {r.meta['mass']:.2f} kg")
    print(f"actuators   {len(r.joint_names)}  (policy drives {len(r.policy_idx)})")
    print(f"policy      {', '.join(r.policy_joint_names)}")
    print(f"foot geoms  {len(r.foot_geoms)}")
    print(f"home height {r.home_qpos[2]:.3f} m, {r.n_substeps} physics steps per policy step")
