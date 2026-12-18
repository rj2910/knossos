# /// script
# requires-python = ">=3.12"
# dependencies = ["mujoco", "numpy"]
# ///
"""Drop test: the standing robot is tipped forward, back, left and right and falls on a flat floor. Reports which parts hit,
how hard, and the force and moment passed through every joint on the way.

    uv run sim/fall_test.py sim/humanoid_streamlined/scene.xml [out.json]

Two things decide a simulated impact and neither is known before hardware: how the motors behave and how stiff the contact is.
So every fall runs with the motors holding the standing pose ("hold", limited to peak torque) and switched off ("limp"), and
with a soft contact (time constant 20 ms, like a rubber mat) and a hard one (4 ms, like bare metal or plastic on concrete).
Forces are averaged over 2 ms. Masses are scaled to MASS kg (default 44.3)."""
import json, math, os, sys
from concurrent.futures import ProcessPoolExecutor
import numpy as np, mujoco

MASS = float(os.environ.get("MASS", "44.3"))
PUSH = {"limp": 0.5, "hold": 1.5}                    # m/s at the head, the tip that starts the fall (0.5 does not topple a robot that holds its pose)
DT, AVG, T = 2.5e-4, 2e-3, 2.5
DIRS = {"forward": (1, 0), "back": (-1, 0), "left": (0, 1), "right": (0, -1)}


def run(job):
    path, fall, motors, tc = job
    m = mujoco.MjModel.from_xml_path(path)
    m.opt.timestep = DT
    f = MASS / m.body_subtreemass[0]; m.body_mass[:] *= f; m.body_inertia[:] *= f
    m.geom_solref[:] = (tc, 1.0); m.geom_solimp[:, :3] = (0.9, 0.95, 0.001)
    d = mujoco.MjData(m); mujoco.mj_setConst(m, d); mujoco.mj_resetDataKeyframe(m, d, 0)
    name = lambda t, i: mujoco.mj_id2name(m, t, i) or ""
    for s in ("left", "right"):
        j = m.joint(f"elbow_{s}"); d.qpos[j.qposadr[0]] = math.radians(-30)
    for a in range(m.nu):
        if m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT: d.ctrl[a] = d.qpos[m.jnt_qposadr[m.actuator_trnid[a, 0]]]
    if motors == "limp": m.actuator_gainprm[:] = 0; m.actuator_biasprm[:] = 0
    x, y = DIRS[fall]; w = PUSH[motors] / 1.3
    d.qvel[:3] = (w * d.qpos[2] * x, w * d.qpos[2] * y, 0); d.qvel[3:6] = (-w * y, w * x, 0)   # rigid rotation about the soles
    n, k = int(T / DT), round(AVG / DT)
    body = [name(mujoco.mjtObj.mjOBJ_BODY, b) for b in range(m.nbody)]; floor = m.geom("floor").id
    H, I = np.zeros((k, m.nbody)), np.zeros((k, m.nbody, 6)); tot = np.zeros(k)
    pk, pt, wr, wrf = np.zeros(m.nbody), np.zeros(m.nbody), np.zeros(m.nbody), np.zeros(m.nbody); top = 0.0
    c6, hit, vhit = np.zeros(6), {}, {}
    for i in range(n):
        v = d.cvel.copy(); mujoco.mj_step(m, d); mujoco.mj_rnePostConstraint(m, d)
        H[i % k] = 0
        for c in range(d.ncon):
            con = d.contact[c]; g = [con.geom1, con.geom2]
            if floor in g:
                o = g[0] if g[1] == floor else g[1]; b = m.geom_bodyid[o]
                mujoco.mj_contactForce(m, d, c, c6); H[i % k, b] += np.linalg.norm(c6[:3])
                if b not in hit and c6[0] > 5: hit[b] = round(d.time, 3)
        # force and moment from the parent on each body, moved from the tree's centre of mass to the body's own frame (at the joint)
        fr = d.cfrc_int[:, 3:]; mo = d.cfrc_int[:, :3] - np.cross(d.xpos - d.subtree_com[m.body_rootid], fr)
        I[i % k] = np.hstack([mo, fr])
        if i >= k:
            h = H.mean(0); up = h > pk; pk[up] = h[up]; pt[up] = d.time; top = max(top, h.sum())
            s = I.mean(0); wr = np.maximum(wr, np.linalg.norm(s[:, :3], axis=1)); wrf = np.maximum(wrf, np.linalg.norm(s[:, 3:], axis=1))
    o = np.argsort(-pk)
    return {"fall": fall, "motors": motors, "contact_ms": tc * 1000, "total_peak_N": round(top),
            "hits": [{"body": body[b], "peak_N": round(pk[b]), "at_s": round(pt[b], 3), "first_s": hit.get(b)} for b in o if pk[b] > 50],
            "joints": {body[b]: {"force_N": round(wrf[b]), "moment_Nm": round(wr[b], 1)} for b in range(2, m.nbody) if not body[b].startswith(("finger", "thumb"))}}


if __name__ == "__main__":
    jobs = [(sys.argv[1], f, mo, tc) for f in DIRS for mo in ("hold", "limp") for tc in (.02, .004)]
    with ProcessPoolExecutor(4) as ex: R = list(ex.map(run, jobs))
    if len(sys.argv) > 2: json.dump(R, open(sys.argv[2], "w"), indent=1)
    for r in R:
        print(f"{r['fall']:8}{r['motors']:5}{r['contact_ms']:4.0f} ms total {r['total_peak_N']:6} N |", ", ".join(f"{h['body']} {h['peak_N']}" for h in r["hits"] if not h["body"].startswith("foot"))[:170])
    hard = lambda q: max((r["joints"][b][q], r["fall"], r["motors"]) for r in R if r["contact_ms"] < 10)
    print("\nlargest load through each joint, hard contact")
    for b in R[0]["joints"]: print(f"  {b:28} {hard('force_N')[0]:7} N  {hard('moment_Nm')[0]:7} N.m  ({hard('moment_Nm')[1]}, {hard('moment_Nm')[2]})")
