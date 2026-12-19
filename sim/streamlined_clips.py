# /// script
# requires-python = ">=3.12"
# dependencies = ["mujoco>=3.2", "numpy", "pillow", "imageio", "imageio-ffmpeg"]
# ///
"""Videos and 3D motions of humanoid_streamlined for the portal, in the same format as sim/capabilities.py.

    uv run sim/streamlined_clips.py [--only walk squat] [--no-video] [--jobs 4]

Reuses that script's keyframes, solver and export. Added here: the waist and wrist joints this robot has, the walk of
sim/walk_zmp.py, two falls, the full weight (the model's own parts leave out fasteners, wiring and covers), and the covers, which are
drawn from the website's finished model and have no part in the physics. Only clips that pass the checks are written; a fall is shown as a fall, on purpose."""
import argparse, copy, json, math, os, struct, subprocess, sys, tempfile
from pathlib import Path
import numpy as np, mujoco

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import capabilities as C  # noqa: E402

ID = "humanoid_streamlined"
SPEC = json.loads((C.ROOT / "spec/examples" / f"{ID}.robot.json").read_text())
MASS = float(os.environ.setdefault("MASS", str(SPEC["estimates"]["total_mass_kg"])))      # read by walk_zmp.py and fall_test.py too
WALK, SLOW = (.25, .50), (.20, .60)                       # step m, step s
PUSH = (0, 200)                                           # N, for 0.1 s
Key, arm, hand, hold = C.Key, C.arm, C.hand, C.hold
BENT = {**C.arm("left", roll=2, elbow=-30), **C.arm("right", roll=2, elbow=-30)}      # keeps the hands clear of the thighs


def weigh(m):
    """Scale every mass to MASS kg in all, as walk_zmp.py and fall_test.py do."""
    f = MASS / m.body_subtreemass[0]; m.body_mass[:] *= f; m.body_inertia[:] *= f; mujoco.mj_setConst(m, mujoco.MjData(m)); return m


class Robot(C.Robot):
    def _styled(self, scene): return weigh(super()._styled(scene))


def dressed(rob):
    """`rob` with the covers on, for drawing only: shapes and colours from the website's finished model."""
    fin = json.loads((C.ROOT / "portal/src/data/humanoid_streamlined_finished.json").read_text())
    b = (C.ROOT / "portal/public/models" / f"{ID}_finished.glb").read_bytes(); n = struct.unpack("<I", b[12:16])[0]
    g, blob = json.loads(b[20:20 + n]), b[28 + n:]

    def acc(i):
        a = g["accessors"][i]; v = g["bufferViews"][a["bufferView"]]; t = {5126: "<f4", 5125: "<u4", 5123: "<u2", 5121: "u1"}[a["componentType"]]
        k = {"SCALAR": 1, "VEC3": 3}[a["type"]]; assert v.get("byteStride", k * np.dtype(t).itemsize) == k * np.dtype(t).itemsize
        return np.frombuffer(blob, t, a["count"] * k, v.get("byteOffset", 0) + a.get("byteOffset", 0)).reshape(-1, k)
    parts, mat = {}, {}
    for nd in g["nodes"]:
        assert "children" in nd or not {"translation", "rotation", "scale"} & set(nd), nd
        if "mesh" in nd: mat[nd["name"]] = np.array(nd.get("matrix", np.eye(4).ravel())).reshape(4, 4).T; parts[nd["name"]] = g["meshes"][nd["mesh"]]["primitives"]
    rgba = lambda pr: g["materials"][pr["material"]].get("pbrMetallicRoughness", {}).get("baseColorFactor", [.8, .8, .8, 1])
    verts = lambda nm: np.vstack([acc(pr["attributes"]["POSITION"]) for pr in parts[nm]]) @ mat[nm][:3, :3].T / 1000 + mat[nm][:3, 3] / 1000
    m = rob.m; d = mujoco.MjData(m); d.qpos[:] = m.qpos0; mujoco.mj_forward(m, d)

    def seen(nm):      # a simulated part's corner points as built, in the world
        i = m.geom(nm + "_visual").id; k = m.geom_dataid[i]; v = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]] @ d.geom_xmat[i].reshape(3, 3).T + d.geom_xpos[i]
        return np.array([v.min(0), v.max(0)])
    span = lambda v: np.array([v.min(0), v.max(0)])
    off = (seen("pelvis") - span(verts("pelvis"))).mean(0)
    parent = {j["child"]: j["parent"] for j in fin["joints"] if j["type"] == "fixed"}
    sp = mujoco.MjSpec.from_file(str(HERE / ID / "scene.xml")); sp.meshdir = str((HERE / ID / (sp.meshdir or "")).resolve()); look = {}
    with tempfile.TemporaryDirectory() as t:
        for c in fin["covers"]:
            err = np.abs(span(verts(parent[c]) + off) - seen(parent[c])).max(); assert err < .002, (c, parent[c], err)      # same robot, same place
            body = m.geom_bodyid[m.geom(parent[c] + "_visual").id]; R, x = d.xmat[body].reshape(3, 3), d.xpos[body]
            for i, pr in enumerate(parts[c]):
                M = mat[c]; v = (acc(pr["attributes"]["POSITION"]) @ M[:3, :3].T / 1000 + M[:3, 3] / 1000 + off - x) @ R; nrm = acc(pr["attributes"]["NORMAL"]) @ M[:3, :3].T @ R; f = acc(pr["indices"]).reshape(-1, 3) + 1
                nm = f"{c}_{i}"; p = Path(t) / f"{nm}.obj"
                p.write_text("".join("v %.6f %.6f %.6f\n" % tuple(q) for q in v) + "".join("vn %.4f %.4f %.4f\n" % tuple(q) for q in nrm) + "".join("f %d//%d %d//%d %d//%d\n" % (a, a, b_, b_, c_, c_) for a, b_, c_ in f))
                sp.add_mesh(name=nm, file=str(p), inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_SHELL)
                sp.body(m.body(body).name).add_geom(name=nm, type=mujoco.mjtGeom.mjGEOM_MESH, meshname=nm, contype=0, conaffinity=0, group=2, mass=0)
                look[nm] = rgba(pr)
        sp.compile(); x = Path(t) / "dressed.xml"; x.write_text(sp.to_xml()); dm = C.Robot._styled(rob, x)
    assert (dm.nq, dm.nv) == (m.nq, m.nv)
    for i in range(dm.ngeom):
        nm = dm.geom(i).name
        if nm in look: dm.geom_rgba[i] = look[nm]
        elif nm.endswith("_visual"): dm.geom_rgba[i] = [0, 0, 0, 0] if nm[:-7] in fin["hidden"] else rgba(parts[nm[:-7]][0])
    dm.geom_rgba[1:, :3] = np.maximum(dm.geom_rgba[1:, :3], [.17, .18, .20])      # black parts stay visible in the dark studio
    dm.vis.headlight.diffuse[:] = .7
    out = copy.copy(rob); out.m = dm; return out


def capabilities():
    C.RELAXED.clear(); C.RELAXED.update(BENT); C.ARMS_DOWN.clear(); C.ARMS_DOWN.update({k: v for k, v in BENT.items() if "roll" in k and "wrist" not in k})
    caps = {c.id: c for c in C.capabilities() if c.id != "expressions"}
    for c in caps.values():
        for k in c.keys: k.joints = {n: v for n, v in k.joints.items() if not n.startswith("eye")}; k.emotion = "neutral"
    caps["wave"].blurb = "Raises the right hand and waves."
    caps["nod_shake"].blurb = "Nods yes, then shakes its head no."
    caps["look_around"].blurb = "Turns at the waist and neck to look left and right."
    caps["arm_range"].blurb = "Arms out to the side, overhead and forward."
    out_ = {**arm("left", roll=45, elbow=-30), **arm("right", roll=45, elbow=-30)}
    k = [Key(0, dict(BENT))]
    for q in ({"waist_pitch": 25}, {"waist_pitch": -12}, {"waist_roll": 18}, {"waist_roll": -18}, {"waist_yaw": 70}, {"waist_yaw": -70}, {}):
        k.append(Key(k[-1].t + 1.6, {**out_, **q})); k.append(hold(k, .4))
    k.append(Key(k[-1].t + 1.2, dict(BENT)))
    caps["waist"] = C.Capability("waist", "Three-way waist", "Poses", "Leans forward, back and to both sides, then turns left and right, all at the waist with the hips still. "
                                 "Two motors in the torso share the leaning through pushrods.", k, "full", 25)
    fw = {**arm("left", pitch=-25, roll=12, elbow=-80), **arm("right", pitch=-25, roll=12, elbow=-80)}
    both = lambda j, a: {f"{j}_left": a, f"{j}_right": a if j.endswith("pitch") else -a}
    k = [Key(0, dict(BENT)), Key(1.4, dict(fw))]
    for q in (both("wrist_pitch", 60), both("wrist_pitch", -60), both("wrist_yaw", 45), both("wrist_yaw", -45), both("wrist_roll", 90), {}):
        k.append(Key(k[-1].t + 1.0, {**fw, **q})); k.append(hold(k, .25))
    k.append(Key(k[-1].t + 1.4, dict(BENT)))
    caps["wrists"] = C.Capability("wrists", "Three-axis wrists", "Gestures", "Each wrist bends up and down, side to side, and rolls.", k, "upper", 15)
    return caps


def walk_frames(gait=WALK, push=(0, 0)):
    """sim/walk_zmp.py's own walk; a stand-in renderer picks up its poses."""
    qs = []

    class Grab:
        def __init__(self, *a): pass
        def update_scene(self, d, cam=None): qs.append(d.qpos.copy())
        def render(self): return np.zeros((54, 720, 3), np.uint8)
    real, argv = mujoco.Renderer, sys.argv
    sys.argv = ["walk_zmp.py", "film", str(HERE / ID / "scene.xml"), ""]; mujoco.Renderer = Grab
    try:
        import walk_zmp as W
        W.GAINS = json.loads((HERE / "walk_zmp_streamlined.json").read_text()); gain = W.pick(gait[0] / gait[1])
        with tempfile.TemporaryDirectory() as t: o = W.walk(gain, W.Plan(*gait, 14), push=push, film=t + "/x", full=True)
    finally: mujoco.Renderer, sys.argv = real, argv
    return resample(qs, 1 / (8 * W.DT)), {"fell": o["fell"] is not None, "ok": o["fell"] is None, "distance_m": round(float(o["travel"]), 2), "max_body_tilt_deg": round(float(o["tilt"]), 1)}


def resample(qs, fps):
    qs = np.array(qs); T = (len(qs) - 1) / fps; out = []
    for k in range(int(T * C.FPS) + 1):
        f = k / C.FPS * fps; i = min(int(f), len(qs) - 1); j = min(i + 1, len(qs) - 1); b = qs[j].copy()
        if b[3:7] @ qs[i][3:7] < 0: b[3:7] *= -1
        q = qs[i] + (b - qs[i]) * (f - i); q[3:7] /= np.linalg.norm(q[3:7]); out.append(q)
    return out


def fall_frames(rob, direction):
    """Motors off, tipped at 0.5 m/s: the same set-up as sim/fall_test.py with the soft contact."""
    import fall_test as F
    m = mujoco.MjModel.from_xml_path(str(HERE / ID / "scene.xml")); weigh(m); m.opt.timestep = 5e-4
    d = mujoco.MjData(m); mujoco.mj_resetDataKeyframe(m, d, 0)
    for s in ("left", "right"): d.qpos[m.joint(f"elbow_{s}").qposadr[0]] = math.radians(-30)
    m.actuator_gainprm[:] = 0; m.actuator_biasprm[:] = 0
    qs = [d.qpos.copy()] * 20; x, y = F.DIRS[direction]; w = .5 / 1.3
    d.qvel[:3] = (w * d.qpos[2] * x, w * d.qpos[2] * y, 0); d.qvel[3:6] = (-w * y, w * x, 0)
    for i in range(5200):
        mujoco.mj_step(m, d)
        if i % 67 == 0: qs.append(d.qpos.copy())
    return qs


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--only", nargs="*"); ap.add_argument("--no-video", action="store_true"); ap.add_argument("--jobs", type=int, default=1); ap.add_argument("--part"); a = ap.parse_args()
    out = C.ROOT / "portal/public/capabilities" / ID; out.mkdir(parents=True, exist_ok=True)
    rob = Robot(ID); show = None; mp = out / "manifest.json"
    by = {c["id"]: c for c in json.loads(mp.read_text())["capabilities"]} if mp.exists() else {}
    caps = capabilities(); order = ["walk", "walk_push", "squat", "waist", "wrists", "arm_range", "wave", "point", "reach_low", "reach_forward", "bow", "look_around", "nod_shake", "one_leg", "step_in_place", "ankle_sway", "fall_forward", "fall_side"]
    todo, new = a.only or order, {}
    if a.jobs > 1:                                        # share the clips out; this process writes the one manifest
        with tempfile.TemporaryDirectory() as t:
            ps = [subprocess.Popen([sys.executable, __file__, "--only", *todo[i::a.jobs], "--part", f"{t}/{i}.json", *(["--no-video"] if a.no_video else [])]) for i in range(min(a.jobs, len(todo)))]
            assert not any([p.wait() for p in ps]), "a recording process failed"
            for i in range(len(ps)): new |= json.loads(Path(f"{t}/{i}.json").read_text())
        todo = []
    for n in todo:
        facts = None; follow = False
        if n == "walk":
            frames, h = walk_frames(); follow = True
            cap = C.Capability("walk", "Walking", "Locomotion", "Walks at 0.5 m/s. The steps are planned ahead and corrected by balance feedback; nothing here is learned yet. 0.67 m/s is borderline, and it falls at 0.8.", [Key(0), Key(len(frames) / C.FPS)], "full", 40, True)
            facts = [f"walked {h['distance_m']} m without falling", f"body tilt up to {h['max_body_tilt_deg']}°", "limited to each motor's peak torque"]
        elif n == "walk_push":
            frames, h = walk_frames(SLOW, PUSH); follow = True
            cap = C.Capability(n, "Walking, pushed sideways", "Locomotion", "Walks at 0.33 m/s and is shoved sideways at the hips, then keeps going. In tests from four directions it stayed up in about 8 of 10 shoves this hard, and in fewer than half when they were harder. Nothing here is learned yet.", [Key(0), Key(len(frames) / C.FPS)], "full", 40, True)
            facts = [f"walked {h['distance_m']} m without falling", f"pushed sideways with {PUSH[1]} N for 0.1 s", f"body tilt up to {h['max_body_tilt_deg']}°"]
        elif n.startswith("fall_"):
            frames, h = fall_frames(rob, {"forward": "forward", "side": "left"}[n[5:]]), {"fell": True, "ok": True}
            cap = C.Capability(n, {"forward": "Fall forward", "side": "Fall sideways"}[n[5:]], "Crash tests", "Motors switched off and tipped over, to find out which parts hit the floor and how hard. The design is not strong enough to survive this undamaged yet.", [Key(0), Key(len(frames) / C.FPS)], "full", 0, False)
            facts = ["falls on purpose", "motors off", "used to find the parts that need protection"]
        else:
            cap = caps[n]; r = C.run(rob, cap); frames, h = r["frames"], r["health"]
        print(f"{n:15} {'OK  ' if h['ok'] else 'FAIL'} {json.dumps(h)}", flush=True)
        if not h["ok"]: new[n] = None; continue
        (out / f"{n}.motion.json").write_text(json.dumps(C.motion_json(rob, cap, frames), separators=(",", ":")))
        if not a.no_video: show = show or dressed(rob); C.render(show, cap, frames, out)
        new[n] = {"id": n, "title": cap.title, "category": cap.category, "description": cap.blurb, "duration_s": round(cap.keys[-1].t, 1),
                 "video": {"mp4": f"{n}.mp4", "webm": f"{n}.webm", "poster": f"{n}.jpg"}, "motion": f"{n}.motion.json",
                 "simulation": {"engine": f"MuJoCo {mujoco.__version__}", "physics": True, "kinematic_joints": None if facts else "fingers", "checks": h} | ({"facts": facts} if facts else {})}
    if a.part: Path(a.part).write_text(json.dumps(new)); return
    by = {k: v for k, v in (by | new).items() if v}
    man = {"robot": ID, "generated_by": "sim/streamlined_clips.py", "specs": C.specs(rob), "capabilities": [by[n] for n in order if n in by], "planned": ["Faster walking, turning and uneven ground"]}
    mp.write_text(json.dumps(man, indent=1)); print("wrote", out)


if __name__ == "__main__": main()
