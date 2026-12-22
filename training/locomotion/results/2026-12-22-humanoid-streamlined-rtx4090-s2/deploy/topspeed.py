"""Steady forward speed per command: deploy runtime in MuJoCo, extra distance between a 10 s and a 14 s run / 4 s."""
import json, sys
from pathlib import Path
from deploy.run_mujoco import run
exp, out = Path(sys.argv[1]), Path(sys.argv[2])
res = {}
SPEEDS = sys.argv[3] if len(sys.argv) > 3 else "0.5,1.0,1.2,1.5,1.8,2.0,-0.5,-0.8"   # optional: comma-separated commands
for vx in [float(v) for v in SPEEDS.split(",")]:
    a, b = run(exp, 10.0, (vx, 0.0, 0.0)), run(exp, 14.0, (vx, 0.0, 0.0))
    res[str(vx)] = {"steady_vx_m_s": round((b["distance_x"] - a["distance_x"]) / 4.0, 3), "final_mode": b["final_mode"],
                    "latched": b["latched"], "min_base_z": round(b["min_base_z"], 3), "commands_clipped": b["commands_clipped"]}
    print(vx, res[str(vx)], flush=True)
out.write_text(json.dumps(res, indent=1))
