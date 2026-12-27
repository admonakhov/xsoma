"""Falls when the legs can touch each other, which Holosoma's task doesn't simulate (MuJoCo on the CPU, without JAX).

    python tools/eval_legs.py POLICY.npz [...] [--episodes 200] [--processes 12]

In every episode of 10 seconds, the robot walks with a random command on the terrain at half height, with the pushes of the task. An episode ends
with a fall if the pelvis comes closer than 0.42 m to the lower foot, sinks 1 m below its start, or tilts by more than 60 degrees.
"""

import argparse
import math
import multiprocessing as mp
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
os.environ.setdefault("JAX_PLATFORMS", "cpu")

STEPS, SCENE = 500, {}


def setup():
    """The scene of a process."""
    from xsoma import scene, task, terrain

    ter = terrain.generate(terrain.TerrainCfg.scaled(0.5, 42))
    m = scene.build(ter, self_collision=True)
    body = [m.body(int(b)).name for b in m.geom_bodyid]
    leg = lambda side: np.array([side in b and any(p in b for p in ("hip", "knee", "ankle")) for b in body])  # noqa: E731
    SCENE.update(m=m, d=mujoco.MjData(m), starts=ter.origins.reshape(-1, 3), left=leg("left_"), right=leg("right_"), feet=[m.body(f"robot_{s}_ankle_roll_link").id for s in ("left", "right")],
                 task={k: np.asarray(getattr(task, k), np.float32) for k in ("DEFAULT_Q", "KP", "KD", "EFFORT")})  # fmt: skip


def rotation(q):
    R = np.empty(9)
    mujoco.mju_quat2Mat(R, q)
    return R.reshape(3, 3)


def action(layers, o):
    """nets.pi_apply for one observation."""
    for i, layer in enumerate(layers):
        o = o @ layer["w"] + layer["b"]
        if i < len(layers) - 1:
            if "rms_g" in layer:
                o = o / np.sqrt((o * o).mean() + 1e-6) * layer["rms_g"]
            o = np.where(o > 0, o, np.expm1(np.minimum(o, 0)))
    return o.astype(np.float32)


def episode(layers, seed):
    """(fall, share of the steps in which the legs touch each other)."""
    m, d, rng = SCENE["m"], SCENE["d"], np.random.default_rng(10_000 + seed)
    q0, kp, kd, limit = (SCENE["task"][k] for k in ("DEFAULT_Q", "KP", "KD", "EFFORT"))
    mujoco.mj_resetData(m, d)
    start = SCENE["starts"][rng.integers(len(SCENE["starts"]))]
    d.qpos[:3], d.qpos[3:7], d.qpos[7:] = start + [0, 0, 0.8], [1, 0, 0, 0], q0
    cmd, freq, left = rng.uniform(-1, 1, 3).astype(np.float32), rng.uniform(0.8, 1.2), rng.uniform(-math.pi, math.pi)
    offset = np.array([left, math.fmod(left + 2 * math.pi, 2 * math.pi) - math.pi])
    a, push, touch = np.zeros(29, np.float32), rng.uniform(250, 500), 0
    for t in range(STEPS):
        if t >= push:
            d.qvel[:2], push = rng.uniform(-1, 1, 2), t + rng.uniform(250, 500)
        phase = np.fmod(t * 2 * math.pi * 0.02 * freq + offset + math.pi, 2 * math.pi) - math.pi
        obs = np.concatenate((a, 0.25 * d.qvel[3:6], cmd[2:], cmd[:2], np.cos(phase), d.qpos[7:] - q0, 0.05 * d.qvel[6:], -rotation(d.qpos[3:7])[2], np.sin(phase)))
        a = action(layers, np.clip(obs.astype(np.float32), -100, 100))
        for _ in range(4):
            d.ctrl[:] = np.clip(kp * (0.25 * np.clip(a, -100, 100) + q0 - d.qpos[7:]) - kd * d.qvel[6:], -limit, limit)
            mujoco.mj_step(m, d)
        g = d.contact.geom
        touch += bool(((SCENE["left"][g[:, 0]] & SCENE["right"][g[:, 1]]) | (SCENE["right"][g[:, 0]] & SCENE["left"][g[:, 1]])).any())
        if d.qpos[2] < start[2] - 1 or rotation(d.qpos[3:7])[2, 2] < 0.5 or d.xpos[SCENE["feet"], 2].min() + 0.42 > d.qpos[2]:
            return 1, touch / (t + 1)
    return 0, touch / STEPS


def some(job):
    path, seeds = job
    z = np.load(path)
    layers = [{k.split("/")[2]: z[k] for k in z.files if k.startswith(f"avg/{i}/")} for i in range(1 + max(int(k.split("/")[1]) for k in z.files if k.startswith("avg/")))]
    return path, [episode(layers, s) for s in seeds]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Falls when the legs can touch each other.")
    p.add_argument("policies", nargs="+")
    p.add_argument("--episodes", type=int, default=200)
    p.add_argument("--processes", type=int, default=12)
    args = p.parse_args()
    got = {path: [] for path in args.policies}
    with mp.get_context("spawn").Pool(args.processes, setup) as pool:
        for path, rows in pool.imap_unordered(some, [(path, range(k, min(k + 10, args.episodes))) for path in got for k in range(0, args.episodes, 10)]):
            got[path] += rows
    for path, rows in got.items():
        falls, touch = np.mean(rows, 0)
        print(f"{path}: {100 * falls:.1f} % of {len(rows)} episodes end with a fall, the legs touch in {100 * touch:.2f} % of the steps")
