# /// script
# requires-python = ">=3.10"
# dependencies = ["mujoco>=3.2", "numpy"]
# ///
"""Watch the capabilities live in the MuJoCo window, one after another, in real physics.

    python3 sim/play_capabilities.py                      # all of them, looping
    python3 sim/play_capabilities.py --only wave squat    # just these
    python3 sim/play_capabilities.py --list               # names, then exit

The same plans as sim/capabilities.py (whole-body stance solver, position actuators, free-floating base) run in
the viewer's own physics loop, so Space pauses, the speed controls slow it down, and you can push the robot
(double-click a part, then Ctrl + right-drag) while it moves. Backspace starts again from the first capability.
The terminal says which capability is playing.

Uses the standard managed viewer, so plain `python3` works on macOS (no mjpython).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import capabilities as C  # noqa: E402

PAUSE_S = 1.0  # hold the last pose before the next capability


class Player:
    """A timeline of capabilities, driven from MuJoCo's control callback (it runs inside every mj_step)."""

    def __init__(self, rob: C.Robot, caps: list[C.Capability], loop: bool):
        self.rob, self.loop = rob, loop
        self.segments = []  # (start time, capability, plan, length of the motion)
        t = 0.0
        for i, cap in enumerate(caps):
            print(f"  planning {i + 1}/{len(caps)}: {cap.title} ...", end="", flush=True)
            plan, worst = C.make_plan(rob, cap)
            ok = worst < 1e-3
            print(" ok" if ok else f" solver can't reach the targets (residual {worst:.2f}); it will probably fall")
            self.segments.append((t, cap, plan, cap.keys[-1].t))
            t += C.SETTLE_S + cap.keys[-1].t + PAUSE_S
        self.total = t
        self.current = -1
        self.last_t = -1.0
        self.balance = C.Balance(rob)

    def segment_at(self, t: float) -> int:
        if self.loop:
            t = t % self.total
        i = 0
        for k, (start, *_rest) in enumerate(self.segments):
            if t >= start:
                i = k
        return i

    def begin(self, d: mujoco.MjData, i: int):
        """Put the robot in segment i's first pose (time keeps running, so no mj_resetData)."""
        _, cap, plan, _ = self.segments[i]
        d.qpos[:] = plan[0][0]
        d.qpos[2] += 0.002
        d.qvel[:] = 0
        d.qacc_warmstart[:] = 0
        d.ctrl[:] = 0
        self.balance.reset()
        print(f"\n▶ {cap.title}  ({cap.category}, {cap.keys[-1].t:.0f} s): {cap.blurb}", flush=True)
        self.current = i

    def control(self, m: mujoco.MjModel, d: mujoco.MjData):
        t = d.time
        if not self.loop and t >= self.total:
            t = self.total - 1e-6
        i = self.segment_at(t)
        if i != self.current or t < self.last_t - 1e-9:  # next capability, or the viewer was reset
            self.begin(d, i)
        self.last_t = t
        start, cap, plan, length = self.segments[i]
        local = (t % self.total if self.loop else t) - start - C.SETTLE_S
        qt, ut = C.plan_targets(plan, min(max(local, 0.0), length))
        C.apply_targets(self.rob, d, qt, ut)
        self.balance(d, qt, d.time)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("robot", nargs="?", default="humanoid_expressive_parallel_ankle")
    ap.add_argument("--only", nargs="*", help="capability ids to play (see --list)")
    ap.add_argument("--no-loop", action="store_true", help="stop on the last pose instead of starting over")
    ap.add_argument("--list", action="store_true", help="list the capabilities and exit")
    a = ap.parse_args()

    all_caps = C.capabilities()
    if a.list:
        for c in all_caps:
            print(f"{c.id:16s} {c.category:12s} {c.title}")
        return
    caps = [c for c in all_caps if not a.only or c.id in a.only]
    unknown = set(a.only or []) - {c.id for c in all_caps}
    if unknown or not caps:
        sys.exit(f"unknown capability: {', '.join(sorted(unknown)) or '(none selected)'}; see --list")

    rob = C.Robot(a.robot)
    print(f"Planning {len(caps)} capabilities for {a.robot} (a few seconds each):")
    player = Player(rob, caps, loop=not a.no_loop)
    print(f"\nOpening the viewer. Space pauses, Backspace restarts, Esc or close the window to quit. "
          f"One pass takes {player.total:.0f} s.")

    m, d = rob.m, rob.d
    mujoco.mj_resetData(m, d)
    player.begin(d, 0)
    mujoco.mj_forward(m, d)
    mujoco.set_mjcb_control(player.control)
    try:
        mujoco.viewer.launch(m, d)
    finally:
        mujoco.set_mjcb_control(None)


if __name__ == "__main__":
    main()
