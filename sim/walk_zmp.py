# /// script
# requires-python = ">=3.12"
# dependencies = ["mujoco", "numpy", "pillow"]
# ///
"""Walking check without learning: ZMP preview control (Kajita 2003), whole-body IK at every tick, balance feedback through the
ankles and hips, and recovery steps. The model's own position actuators do the work, limited to each motor's peak torque.

    uv run sim/walk_zmp.py test sim/humanoid_streamlined/scene.xml sim/walk_zmp_streamlined.json
    uv run sim/walk_zmp.py search <scene.xml> <gains.json> [seconds]          # find the gains (starts from the file if it exists)
    uv run sim/walk_zmp.py film <scene.xml> <gains.json> <out> <step m> <step s> [push N, sideways]

Masses are scaled to MASS kg (default 45.4: fasteners, wiring and covers included). Recovery steps: the divergent component of
motion (CoM + velocity / omega) is compared with what the same gait does undisturbed; a difference moves the next footstep."""
import json, math, os, sys, time
import numpy as np, mujoco

DT, g = .005, 9.81
MASS = float(os.environ.get("MASS", "45.4")); CROUCH = float(os.environ.get("CROUCH", "26"))
NAMES = ["ankle_com", "ankle_tilt", "ankle_rate", "hip_tilt", "hip_rate", "com_vel", "step", "arm_swing", "com_ff"]
LO = np.array([0, 0, 0, 0, 0, 0, .0, 0, 0.]); HI = np.array([3., 1.5, .15, 1.5, .15, .35, 1.2, .6, .03])
m = mujoco.MjModel.from_xml_path(sys.argv[2])
f = MASS / m.body_subtreemass[0]; m.body_mass[:] *= f; m.body_inertia[:] *= f; mujoco.mj_setConst(m, mujoco.MjData(m))
name = lambda t, i: mujoco.mj_id2name(m, t, i)
J = {name(mujoco.mjtObj.mjOBJ_JOINT, i): i for i in range(m.njnt)}
qa, va = (lambda n: m.jnt_qposadr[J[n]]), (lambda n: m.jnt_dofadr[J[n]])
LEG = [f"{j}_{s}" for s in ("left", "right") for j in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
F = [m.body(f"foot_{s}").id for s in ("left", "right")]
base = m.jnt_bodyid[0]
ACT = {name(mujoco.mjtObj.mjOBJ_JOINT, m.actuator_trnid[a, 0]): a for a in range(m.nu) if m.actuator_trntype[a] == mujoco.mjtTrn.mjTRN_JOINT}
F0, FR0, CT0, CA0 = m.actuator_forcerange.copy(), m.geom_friction[:, 0].copy(), m.geom_contype.copy(), m.geom_conaffinity.copy()
HAND = [i for i in range(m.ngeom) if name(mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[i]).startswith(("finger", "thumb", "palm"))]
SUB = max(1, round(DT / m.opt.timestep))
rot = lambda Rt, Rc: .5 * sum(np.cross(Rc[:, a], Rt[:, a]) for a in range(3))

k = mujoco.MjData(m)
if m.nkey: mujoco.mj_resetDataKeyframe(m, k, 0)
for s in ("left", "right"):
    k.qpos[qa(f"elbow_{s}")] = math.radians(-30)                      # hands clear of the thighs
    for j, a in (("hip_pitch", -CROUCH), ("knee", 2 * CROUCH), ("ankle_pitch", -CROUCH)): k.qpos[qa(f"{j}_{s}")] = math.radians(a)
mujoco.mj_forward(m, k)
low = 1e9
for gi in range(m.ngeom):
    if m.geom_bodyid[gi] in F and m.geom_contype[gi]:
        if m.geom_type[gi] == mujoco.mjtGeom.mjGEOM_MESH:
            me = m.geom_dataid[gi]; v = m.mesh_vert[m.mesh_vertadr[me]:m.mesh_vertadr[me] + m.mesh_vertnum[me]]
            low = min(low, ((k.geom_xmat[gi].reshape(3, 3) @ v.T).T[:, 2] + k.geom_xpos[gi][2]).min())
        else: low = min(low, k.geom_xpos[gi][2] - m.geom_size[gi][2])
k.qpos[2] -= low; mujoco.mj_forward(m, k)
Q0, R0, f0 = k.qpos.copy(), [k.xmat[b].reshape(3, 3).copy() for b in F], [k.xpos[b].copy() for b in F]
com0, Rb0 = k.subtree_com[0].copy(), k.xmat[base].reshape(3, 3).copy()
zc = com0[2]; W0 = math.sqrt(g / zc)
DOF = [0, 1, 2, 3, 4, 5] + [va(j) for j in LEG]

# Preview controller
A = np.array([[1, DT, DT * DT / 2], [0, 1, DT], [0, 0, 1]]); B = np.array([[DT**3 / 6], [DT * DT / 2], [DT]]); C = np.array([[1, 0, -zc / g]])
Ab = np.block([[np.ones((1, 1)), C @ A], [np.zeros((3, 1)), A]]); Bb = np.vstack([C @ B, B]); P = Q = np.diag([1., 0, 0, 0]); Rr = 1e-6
for _ in range(8000):
    K = np.linalg.solve(Rr + Bb.T @ P @ Bb, Bb.T @ P @ Ab); P2 = Ab.T @ P @ Ab - Ab.T @ P @ Bb @ K + Q
    done = np.abs(P2 - P).max() < 1e-9; P = P2
    if done: break
X, G_ = -(Ab - Bb @ K).T @ P @ np.array([[1.], [0], [0], [0]]), [-K[0, 0]]
for _ in range(1, 320):
    G_.append(np.linalg.solve(Rr + Bb.T @ P @ Bb, Bb.T @ X).item()); X = (Ab - Bb @ K).T @ X
G_ = np.array(G_)


class Plan:
    """Footsteps and CoM path: `ns` steps of `step` m (the first two shorter) every `ts` s."""
    def __init__(self, step, ts, ns=16, lift=.05, cx=.02):
        self.step, self.ts, self.ns = step, ts, ns
        self.st = st = int(round(ts / DT)); self.ds = ds = int(round(.3 * ts / DT)); self.t0 = t0 = int(1 / DT)
        self.n = n = t0 + ns * st + int(1.4 / DT); self.e0 = t0 + ns * st
        px, py = np.full(n + 400, (f0[0][0] + f0[1][0]) / 2 + cx), np.full(n + 400, (f0[0][1] + f0[1][1]) / 2)
        self.foot = foot = np.tile(np.array(f0), (n, 1, 1)); cur = [p.copy() for p in f0]
        for i in range(ns):
            sw, a = i % 2, t0 + i * st; su, b = 1 - sw, a + st
            t = cur[sw].copy(); t[0] = cur[su][0] + (step * min(1, (i + 1) / 3) if i < ns - 1 else 0)
            px[a:], py[a:] = cur[su][0] + cx, cur[su][1] * .92
            for q in range(a, b):
                ph = np.clip((q - a - ds * .5) / (st - ds), 0, 1); s = ph * ph * (3 - 2 * ph)
                foot[q, sw] = cur[sw] + (t - cur[sw]) * s; foot[q, sw, 2] += lift * math.sin(math.pi * ph)**2
            foot[b:, sw] = t; cur[sw] = t
        px[self.e0:], py[self.e0:] = (cur[0][0] + cur[1][0]) / 2 + cx, (cur[0][1] + cur[1][1]) / 2
        ker = np.ones(ds) / ds; sm = lambda p: np.convolve(np.pad(p, (ds // 2, ds - ds // 2 - 1), "edge"), ker, "valid")
        self.com = np.stack([self.preview(sm(px), com0[0]), self.preview(sm(py), com0[1])], 1)
        self.vel = np.vstack([np.diff(self.com, axis=0) / DT, np.zeros((1, 2))]); self.ahead = cur[0][0] - f0[0][0]
        self.zmp = np.stack([sm(px)[:n], sm(py)[:n]], 1); self.nom = {}

    def preview(self, p, x0):
        x, E, o = np.array([[x0], [0.], [0.]]), 0., []
        for i in range(self.n):
            E += (C @ x).item() - p[i]; u = -K[0, 0] * E - (K[:, 1:] @ x).item() - G_[1:] @ p[i + 1:i + 320]; x = A @ x + B * u; o.append(x[0, 0])
        return np.array(o)


def walk(gain, plan, push=(0, 0), at=6.35, dur=.1, strength=1., grip=1., steps=True, film=None, record=False, full=False):
    """One run; `push` N for `dur` s at step number `at`. Returns a dict."""
    kx, kt, kw, ht, hw, kv, ks, sw_, ff = gain
    key = tuple(np.round(gain, 9))
    if steps and not record:
        if key not in plan.nom: plan.nom[key] = walk(gain, plan, steps=False, record=True)
        nom = plan.nom[key]["dcm"]
    m.actuator_forcerange[:] = F0 * strength; m.geom_friction[:, 0] = FR0 * grip
    m.geom_contype[:], m.geom_conaffinity[:] = CT0, CA0
    if not full: m.geom_contype[HAND] = 0; m.geom_conaffinity[HAND] = 0   # quicker while searching; the test uses every contact
    d, kk = mujoco.MjData(m), mujoco.MjData(m); d.qpos[:] = kk.qpos[:] = Q0; mujoco.mj_forward(m, d)
    Jp, Jr, Jc = (np.zeros((3, m.nv)) for _ in range(3)); n, st, ds, t0, e0, foot = plan.n, plan.st, plan.ds, plan.t0, plan.e0, plan.foot
    Sf, Sc, Sn, S0 = np.zeros((2, 2)), np.zeros(2), np.zeros(2), np.zeros(2)
    tq = {j: [] for j in ACT}; tilt, dcm, frames, fell, big, err = [], np.zeros((n, 2)), [], None, 0., 0.
    if film:
        m.vis.global_.offwidth, m.vis.global_.offheight = 960, 540; ren = mujoco.Renderer(m, 540, 960)
        cam = mujoco.MjvCamera(); cam.distance, cam.azimuth, cam.elevation = 2.3, 125, -8
    for i in range(n):
        R = d.xmat[base].reshape(3, 3); roll, pitch = math.atan2(R[2, 1], R[2, 2]), -math.asin(np.clip(R[2, 0], -1, 1)); w = R @ d.qvel[3:6]
        mujoco.mj_subtreeVel(m, d); c, v, vr = d.subtree_com[0][:2].copy(), d.subtree_linvel[0][:2].copy(), plan.vel[i]
        pc = plan.com[i]; e = (c - pc - Sc) + (v - vr) / W0; dcm[i] = e
        if t0 <= i < e0:
            a = (i - t0) % st; sw = ((i - t0) // st) % 2; su = 1 - sw; ph = np.clip((a - ds * .5) / (st - ds), 0, 1)
            if a == 0: S0 = Sf[sw].copy()
            if a < ds: Sc = Sc + (Sn - Sc) * min(1, DT / .05)
            elif steps and not record and ph < .85:
                dev = e - nom[i]; dev = np.sign(dev) * np.maximum(np.abs(dev) - .012, 0)
                rel = Sc + ks * dev * math.exp(W0 * (st - a) * DT) - Sf[su]
                rel[0] = np.clip(rel[0], -.28, .28); rel[1] = np.clip(rel[1], *((-.10, .25) if sw == 0 else (-.25, .10)))
                Sn = Sn + (Sf[su] + rel - Sn) * min(1, DT / .03); big = max(big, float(np.abs(Sn - Sc).max()))
            s = ph * ph * (3 - 2 * ph)
            if ph < 1: Sf[sw] = Sf[sw] + (S0 + (Sn - S0) * s - Sf[sw])
        elif i >= e0: Sc = Sc + (Sf.mean(0) - Sc) * min(1, DT / .1)
        tc = pc + Sc + ff * np.sign(0) + np.array([0, ff]) * np.sign(plan.zmp[i][1]) * (abs(plan.zmp[i][1]) > .03)
        for _ in range(2):
            mujoco.mj_kinematics(m, kk); mujoco.mj_comPos(m, kk); mujoco.mj_jacSubtreeCom(m, kk, Jc, 0)
            er, JJ = [np.array([*tc, zc]) - kk.subtree_com[0]], [Jc[:, DOF].copy()]
            for q in (0, 1):
                mujoco.mj_jacBody(m, kk, Jp, Jr, F[q])
                er += [foot[i, q] + np.array([*Sf[q], 0]) - kk.xpos[F[q]], rot(R0[q], kk.xmat[F[q]].reshape(3, 3))]; JJ += [Jp[:, DOF].copy(), Jr[:, DOF].copy()]
            mujoco.mj_jacBody(m, kk, Jp, Jr, base); er.append(rot(Rb0, kk.xmat[base].reshape(3, 3))); JJ.append(Jr[:, DOF].copy())
            E, JJ = np.concatenate(er), np.vstack(JJ); dq = np.zeros(m.nv)
            dq[DOF] = np.clip(JJ.T @ np.linalg.solve(JJ @ JJ.T + 1e-5 * np.eye(len(E)), E), -.15, .15); mujoco.mj_integratePos(m, kk.qpos, dq, 1)
            for jn in LEG: kk.qpos[qa(jn)] = np.clip(kk.qpos[qa(jn)], *m.jnt_range[J[jn]])
        q = kk.qpos.copy(); ex, ey = np.clip(c - tc, -.06, .06) + kv * np.clip(v - vr, -.4, .4)
        gap = (foot[i, 0, 0] - foot[i, 1, 0]) / max(plan.step, .1)
        for si, s in enumerate(("left", "right")):
            q[qa(f"shoulder_pitch_{s}")] += sw_ * gap * (1 if si == 0 else -1) * .6           # arms swing against the legs
            if foot[i, si, 2] - f0[si][2] < .003:
                q[qa(f"ankle_pitch_{s}")] += np.clip(kx * ex + kt * pitch + kw * w[1], -.2, .2)
                q[qa(f"ankle_roll_{s}")] -= np.clip(kx * ey - kt * roll - kw * w[0], -.15, .15)
                q[qa(f"hip_pitch_{s}")] += np.clip(ht * pitch + hw * w[1], -.2, .2); q[qa(f"hip_roll_{s}")] += np.clip(ht * roll + hw * w[0], -.2, .2)
            else:
                q[qa(f"hip_pitch_{s}")] -= .8 * np.clip(pitch, -.3, .3); q[qa(f"hip_roll_{s}")] -= .8 * np.clip(roll, -.3, .3)
        for jn, a_ in ACT.items(): d.ctrl[a_] = q[m.jnt_qposadr[J[jn]]]
        tt = (i - t0) * DT - at * plan.ts; d.xfrc_applied[base, :2] = push if 0 <= tt < dur else (0, 0)
        for _ in range(SUB): mujoco.mj_step(m, d)
        for jn, a_ in ACT.items(): tq[jn].append(d.actuator_force[a_])
        tilt.append(max(abs(roll), abs(pitch))); err += abs(ex) + abs(ey)
        if d.qpos[2] < .72 * Q0[2] or tilt[-1] > .8 or not np.isfinite(d.qpos[2]): fell = round(i * DT, 2); break
        if film and i % 8 == 0: cam.lookat[:] = [d.qpos[0], d.qpos[1], .62]; ren.update_scene(d, cam); frames.append(ren.render().copy())
    o = dict(fell=fell, alive=len(tilt) / n, travel=float(d.qpos[0] - Q0[0]), planned=plan.ahead, drift_mm=float(d.qpos[1] - Q0[1]) * 1000,
             tilt=math.degrees(max(tilt)), moved_mm=big * 1000, err=err / len(tilt), dcm=dcm)
    o["torque"] = {j: (float(np.abs(v[200:]).max()), float(np.sqrt(np.mean(np.square(v[200:])))), float(m.actuator_forcerange[ACT[j], 1])) for j, v in tq.items() if len(v) > 201 and j.startswith(("hip", "knee", "ankle"))}
    if film:
        from PIL import Image
        ims = [Image.fromarray(x) for x in frames]; ims[0].save(film + ".gif", save_all=True, append_images=[x.resize((640, 360)) for x in ims[1:]] if 0 else ims[1:], duration=40, loop=0)
        Image.fromarray(np.hstack([x[:, 250:710] for x in frames[25::max(1, len(frames) // 7)]][:6])).save(film + ".png")
    return o


def score(o): return o["alive"] + (1 if o["fell"] is None else 0) - .01 * o["tilt"] - 3 * o["err"]


def rate(gain):
    """Walks at three speeds; every one that stays up is then pushed from four sides at different moments."""
    total = 0.
    for p, at in zip(PLANS, (6.35, 7.7, 5.2)):
        base_ = walk(gain, p, steps=False, record=True); p.nom = {tuple(np.round(gain, 9)): base_}; total += 2 * score(base_)
        if base_["fell"] is None:
            for j, (x, y) in enumerate(((160, 0), (0, 160), (-160, 0), (0, -160))): total += score(walk(gain, p, push=(x, y), at=at + .4 * j))
    return total, [float(a) for a in gain]


def pick(speed):
    """One set of gains, or {"slow", "fast", "fast_from_mps"} and optionally {"mid", "mid_from_mps"}: chosen by walking speed."""
    k_ = "fast" if speed >= GAINS.get("fast_from_mps", 9) else "mid" if speed >= GAINS.get("mid_from_mps", 9) else "slow"
    d = GAINS[k_] if "slow" in GAINS else GAINS
    return np.array([d[k_] for k_ in NAMES])


def run1(a): return a[0], walk(GP[a[1]], PL[a[1]], full=True, **a[2])


if __name__ == "__main__":
    import multiprocessing as mp
    mode, gains = sys.argv[1], sys.argv[3]; ctx = mp.get_context("fork")
    GAINS = json.load(open(gains)) if os.path.exists(gains) else None
    if mode == "search":
        assert not GAINS or "slow" not in GAINS, "search one set at a time, in a file of its own"
        G = pick(0) if GAINS else None
        PLANS = [Plan(*map(float, a.split(':')), 13) for a in os.environ.get('GAITS', '.15:.6,.25:.5,.30:.45').split(',')]; T = time.time(); rng = np.random.default_rng(int(os.environ.get("SEED", "1")))
        with ctx.Pool(int(os.environ.get("JOBS", "7"))) as pool:
            seed = G if G is not None else np.array([1.47, .77, .071, 1.2, .015, .136, .5, .2, 0.])
            pop = [seed] + [np.clip(seed + rng.normal(size=9) * .18 * (HI - LO), LO, HI) for _ in range(41)]; best = []; gen = 0
            while time.time() - T < float(sys.argv[4] if len(sys.argv) > 4 else 60):
                best = sorted(best + pool.map(rate, pop, chunksize=1), key=lambda x: -x[0])[:10]; gen += 1; mu = np.array([b[1] for b in best[:8]])
                json.dump(dict(zip(NAMES, best[0][1])), open(gains, "w"), indent=1); print(gen, round(time.time() - T), "s", round(best[0][0], 2), [round(x, 3) for x in best[0][1]], flush=True)
                pop = [np.clip(mu[rng.integers(len(mu))] + .5 * (mu[rng.integers(len(mu))] - mu[rng.integers(len(mu))]) + rng.normal(size=9) * .05 * (HI - LO), LO, HI) for _ in range(35)]
    elif mode == "test":
        SP = {"0.25 m/s": (.15, .6), "0.33": (.2, .6), "0.50": (.25, .5), "0.67": (.30, .45), "0.80": (.36, .45), "0.90": (.36, .40)}; PL = {n_: Plan(*a) for n_, a in SP.items()}
        GP = {n_: pick(a[0] / a[1]) for n_, a in SP.items()}
        for n_, p in PL.items(): p.nom[tuple(np.round(GP[n_], 9))] = walk(GP[n_], p, steps=False, record=True)
        jobs = [(("walk", s_, 0, ""), s_, {}) for s_ in SP]
        jobs += [(("push", s_, N, w_), s_, dict(push=(x * N, y * N), at=at)) for s_ in list(SP)[:4] for N in (100, 200, 300) for w_, x, y in (("fwd", 1, 0), ("back", -1, 0), ("left", 0, 1), ("right", 0, -1)) for at in (5.6, 8.15)]
        jobs += [(("grip 0.35", s_, 0, ""), s_, dict(grip=.35)) for s_ in list(SP)[:4]] + [(("motors 60 %", s_, 0, ""), s_, dict(strength=.6)) for s_ in list(SP)[:4]]
        jobs += [(("push, no recovery step", s_, N, ""), s_, dict(push=(0, y * N), at=at, steps=False)) for s_ in list(SP)[:4] for N in (200, 300) for y in (1, -1) for at in (5.6, 8.15)]
        with ctx.Pool(int(os.environ.get("JOBS", "7"))) as pool: res = pool.map(run1, jobs, chunksize=1)
        tab = {}
        for (kind, s_, N, w_), o in res:
            if kind in ("walk",) or kind.startswith(("grip", "motors")): print(f"{kind:12} {s_:9} fell {o['fell']} travel {o['travel']:.2f} of {o['planned']:.2f} m drift {o['drift_mm']:.0f} mm tilt {o['tilt']:.1f}")
            else: t = tab.setdefault((kind, s_, N), [0, 0, 0.]); t[0] += o["fell"] is None; t[1] += 1; t[2] = max(t[2], o["moved_mm"])
        for q, t in tab.items(): print(*q, f"N: stayed up {t[0]} of {t[1]}, largest step change {t[2]:.0f} mm")
        for (kind, s_, N, w_), o in res:
            if kind == "walk" and s_ in ("0.50", "0.67"): print(s_, {j: tuple(round(x) for x in v) for j, v in o["torque"].items() if "left" in j})
    else:
        o = walk(pick(float(sys.argv[5]) / float(sys.argv[6])), Plan(float(sys.argv[5]), float(sys.argv[6])), push=(0, float(sys.argv[7]) if len(sys.argv) > 7 else 0), film=sys.argv[4], full=True); print({a: b for a, b in o.items() if a not in ("dcm", "torque")})
