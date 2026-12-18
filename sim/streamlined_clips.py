# /// script
# requires-python = ">=3.12"
# dependencies = ["mujoco>=3.2", "numpy", "pillow", "imageio", "imageio-ffmpeg"]
# ///
"""Videos and 3D motions of humanoid_streamlined for the portal, in the same format as sim/capabilities.py.

    uv run sim/streamlined_clips.py [--only walk squat] [--no-video]

Reuses that script's keyframes, solver and export. Added here: the waist and wrist joints this robot has, the walk of
sim/walk_zmp.py, and two falls. Only clips that pass the checks are written; a fall is shown as a fall, on purpose."""
import argparse, json, math, sys, tempfile
from pathlib import Path
import numpy as np, mujoco

HERE = Path(__file__).resolve().parent; sys.path.insert(0, str(HERE))
import capabilities as C  # noqa: E402

ID = "humanoid_streamlined"
Key, arm, hand, hold = C.Key, C.arm, C.hand, C.hold
BENT = {**C.arm("left", roll=2, elbow=-30), **C.arm("right", roll=2, elbow=-30)}      # keeps the hands clear of the thighs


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


def walk_frames():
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
        gain = np.array(list(json.loads((HERE / "walk_zmp_streamlined.json").read_text()).values()))
        with tempfile.TemporaryDirectory() as t: o = W.walk(gain, W.Plan(.2, .6, 14), film=t + "/x", full=True)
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
    m = mujoco.MjModel.from_xml_path(str(HERE / ID / "scene.xml")); m.opt.timestep = 5e-4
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
    ap = argparse.ArgumentParser(); ap.add_argument("--only", nargs="*"); ap.add_argument("--no-video", action="store_true"); a = ap.parse_args()
    out = C.ROOT / "portal/public/capabilities" / ID; out.mkdir(parents=True, exist_ok=True)
    rob = C.Robot(ID); mp = out / "manifest.json"
    by = {c["id"]: c for c in json.loads(mp.read_text())["capabilities"]} if mp.exists() else {}
    caps = capabilities(); order = ["walk", "squat", "waist", "wrists", "arm_range", "wave", "point", "reach_low", "reach_forward", "bow", "look_around", "nod_shake", "one_leg", "step_in_place", "ankle_sway", "fall_forward", "fall_side"]
    for n in a.only or order:
        facts = None; follow = False
        if n == "walk":
            frames, h = walk_frames(); follow = True
            cap = C.Capability("walk", "Walking", "Locomotion", "Walks at 0.33 m/s. The steps are planned ahead and corrected by balance feedback; nothing here is learned yet. Faster than about 0.4 m/s it still falls.", [Key(0), Key(len(frames) / C.FPS)], "full", 40, True)
            facts = [f"walked {h['distance_m']} m without falling", f"body tilt up to {h['max_body_tilt_deg']}°", "limited to each motor's peak torque"]
        elif n.startswith("fall_"):
            frames, h = fall_frames(rob, {"forward": "forward", "side": "left"}[n[5:]]), {"fell": True, "ok": True}
            cap = C.Capability(n, {"forward": "Fall forward", "side": "Fall sideways"}[n[5:]], "Crash tests", "Motors switched off and tipped over, to find out which parts hit the floor and how hard. The design is not strong enough to survive this undamaged yet.", [Key(0), Key(len(frames) / C.FPS)], "full", 0, False)
            facts = ["falls on purpose", "motors off", "used to find the parts that need protection"]
        else:
            cap = caps[n]; r = C.run(rob, cap); frames, h = r["frames"], r["health"]
        print(f"{n:15} {'OK  ' if h['ok'] else 'FAIL'} {json.dumps(h)}", flush=True)
        if not h["ok"]: by.pop(n, None); continue
        (out / f"{n}.motion.json").write_text(json.dumps(C.motion_json(rob, cap, frames), separators=(",", ":")))
        if not a.no_video: C.render(rob, cap, frames, out)
        by[n] = {"id": n, "title": cap.title, "category": cap.category, "description": cap.blurb, "duration_s": round(cap.keys[-1].t, 1),
                 "video": {"mp4": f"{n}.mp4", "webm": f"{n}.webm", "poster": f"{n}.jpg"}, "motion": f"{n}.motion.json",
                 "simulation": {"engine": f"MuJoCo {mujoco.__version__}", "physics": True, "kinematic_joints": None if facts else "fingers", "checks": h} | ({"facts": facts} if facts else {})}
    man = {"robot": ID, "generated_by": "sim/streamlined_clips.py", "specs": C.specs(rob), "capabilities": [by[n] for n in order if n in by], "planned": ["Faster walking, turning and uneven ground"]}
    mp.write_text(json.dumps(man, indent=1)); print("wrote", out)


if __name__ == "__main__": main()
