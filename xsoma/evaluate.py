"""Deterministic evaluation of policies in the simulator. Every env runs one full episode (up to 1001 steps, 20 s) with the
policy's mean action, on training's terrain and with training's randomization (masses, friction, PD gains, delay, pushes). All
envs start at step 0.

Per policy it reports Holosoma's logged metrics (Episode/rew_<term> = the episode's sum of w dt r / 20 s, averaged over episodes;
penalties at full weight, penalty scale 1), the mean episode length, the share of episodes that reach the time-out without a
fall (`success`), and the mean velocity-tracking errors while the robot is alive. The policies are XSoma checkpoints
(train.save_ckpt) and Holosoma's PPO and FastSAC actors (converted by tools/holosoma_ckpt.py), all evaluated alike.

    python -m xsoma.evaluate <run dir or checkpoint> [...] [--n 2048] [--scale 0.5] [--sole_friction 0] [--preset fast_sac]

A run directory is evaluated checkpoint by checkpoint (XSoma: ckpt/*.npz; Holosoma: hs/**/model_*.npz), each with its wall-clock
time since the run's launch, and the records go to <run>/eval.jsonl, or to <run>/eval_scale1.jsonl with --scale 1. An existing file is
replaced. The defaults are the setting that Holosoma's
MuJoCo Warp baselines train in: terrain scale 0.5, sole friction fixed at 0.8. train.py calls this module after training.
"""

import argparse
import glob
import json
import os
from pathlib import Path

if __name__ == "__main__":  # standalone: JAX allocates on demand, so MuJoCo Warp's own buffers (more contacts when robots fall) fit
    os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from . import nets, task  # noqa: E402
from .sim import Sim, SimCfg  # noqa: E402


def evaluate(sim: Sim, act, key, steps: int = task.MAX_EPISODE + 2):
    """Run every env for one episode with the deterministic policy `act(obs) -> action`. The default number of steps lets every
    env reach the time-out. Returns, per env, for its first episode only: the sums of the weighted reward terms, the length,
    whether it ended in a fall, whether it ended at all, and the mean velocity and yaw-rate tracking errors while alive."""
    N = sim.N
    s = sim.init(key)
    s = s._replace(scale=jnp.ones_like(s.scale))  # penalties at full weight

    def body(carry, _):
        s, sums, ended, length, fell, err_v, err_w, alive_steps = carry
        s1, tr = sim.step(s, act(s.obs))
        live = ~ended  # the env's first episode is still running; what happens after its reset does not count
        sums = sums + jnp.where(live[:, None], tr.parts, 0.0)
        R = sim.view(tr.qpos1, tr.qvel1, s.world.heights).robot  # the robot after the physics, before any reset
        v_b = jnp.einsum("nji,nj->ni", R.R, R.v)
        err_v = err_v + jnp.where(live, jnp.linalg.norm(s.cmd[:, :2] - v_b[:, :2], axis=-1), 0.0)
        err_w = err_w + jnp.where(live, jnp.abs(s.cmd[:, 2] - R.w[:, 2]), 0.0)
        alive_steps = alive_steps + live
        end = (tr.terminated | tr.truncated) & live
        length = jnp.where(end, s.t + 1, length)
        fell = fell | (tr.terminated & live)
        # a step updates the penalty curriculum, so the scale is set back to 1
        return (s1._replace(scale=jnp.ones_like(s1.scale)), sums, ended | end, length, fell, err_v, err_w, alive_steps), None

    z = jnp.zeros((N,))
    init = (s, jnp.zeros((N, len(sim.reward_names))), jnp.zeros((N,), bool), z, jnp.zeros((N,), bool), z, z, z)
    out, _ = jax.lax.scan(body, init, None, length=steps)
    _, sums, ended, length, fell, err_v, err_w, alive_steps = out
    return sums, length, fell, ended, err_v / jnp.maximum(alive_steps, 1), err_w / jnp.maximum(alive_steps, 1)


def load(path, which="avg"):
    """(kind, normalize, parameters) of an XSoma checkpoint or a converted Holosoma PPO / FastSAC actor."""
    z = np.load(path)
    if "kind" not in z.files:
        return "xsoma", False, load_policy(path, which)
    params = {k: jnp.asarray(z[k]) for k in z.files if k not in ("kind", "iteration", "normalize", "wall_s")}
    return str(z["kind"]), bool(z["normalize"]) if "normalize" in z.files else False, params


def act_fn(kind, normalize=False):
    """(parameters, obs) -> deterministic action of a policy type (`kind` is "xsoma", "ppo" or "fast_sac"). The parameters are an
    argument, so one compilation serves a policy type."""
    if kind == "xsoma":
        return nets.pi_apply

    def dot(p, h, i):
        return jnp.dot(h, p[f"w{i}"], precision=jax.lax.Precision.HIGHEST) + p[f"b{i}"]

    if kind == "ppo":  # Holosoma PPO's actor mean

        def act(p, o):
            h = o
            for i in range(3):
                h = jax.nn.elu(dot(p, h, i))
            return dot(p, h, 3)

        return act

    def act(p, o):  # Holosoma FastSAC: observation normalizer, LayerNorm-SiLU MLP, tanh scaled per joint
        h = (o - p["mean"]) / (p["std"] + 0.01) if normalize else o
        for i in range(3):
            h = dot(p, h, i)
            mu, var = h.mean(-1, keepdims=True), h.var(-1, keepdims=True)
            h = jax.nn.silu((h - mu) * jax.lax.rsqrt(var + 1e-5) * p[f"g{i}"] + p[f"h{i}"])
        return jnp.tanh(dot(p, h, 3)) * p["scale"] + p["bias"]

    return act


def checkpoints(run):
    """(path, wall-clock seconds since launch, env steps or iteration) of a run directory's checkpoints."""
    out = []
    clock = os.path.join(run, "clock.jsonl")  # tools/time_xsoma.py
    measured = {r["file"]: r["elapsed_s"] for r in map(json.loads, open(clock)) if r["event"] == "checkpoint"} if os.path.exists(clock) else {}
    for p in sorted(glob.glob(os.path.join(run, "ckpt", "*.npz"))):  # XSoma
        meta = json.load(open(p[: -len(".npz")] + ".json"))
        out.append((p, measured.get(os.path.basename(p), meta["wall_s"]), meta["env_steps"]))
    for p in sorted(glob.glob(os.path.join(run, "hs", "**", "model_*.npz"), recursive=True)):
        z = np.load(p)
        if "wall_s" in z.files:
            wall = float(z["wall_s"])
        else:  # no stored time: the .pt file's modification time minus the launch time that <run>/t_start holds
            wall = os.path.getmtime(p[: -len(".npz")] + ".pt") - float(open(os.path.join(run, "t_start")).read().split()[0])
        out.append((p, wall, int(z["iteration"])))
    return out


def load_policy(path, which="avg"):
    """The layers (a list of parameter dicts) of the `avg` (averaged) or the `live` policy in an XSoma checkpoint."""
    z = np.load(path)
    n = 1 + max(int(k.split("/")[1]) for k in z.files if k.startswith(which + "/"))
    return [{k.split("/")[2]: jnp.asarray(z[k]) for k in z.files if k.startswith(f"{which}/{i}/")} for i in range(n)]


def make_sim(n=2048, scale=0.5, sole_friction=False, preset="fast_sac", terrain="mix", robot="g1",
             torso_roll_cost=0.0, torso_roll_rate_cost=0.0):
    """The evaluation simulator; the defaults are the setting that Holosoma's MuJoCo Warp baselines train in (terrain scale 0.5,
    sole friction fixed at 0.8)."""
    return Sim(SimCfg(robot=robot, num_envs=n, terrain=terrain, terrain_scale=scale, preset=preset,
                      sole_friction=sole_friction, random_start=False, torso_roll_cost=torso_roll_cost,
                      torso_roll_rate_cost=torso_roll_rate_cost))


def run_all(sim: Sim, jobs, seed=1, which="avg", out=None):
    """Evaluate (path, wall_s, steps, run) jobs; one compilation per policy type. Yields the result records. The records of a run go to
    <run>/<out>.jsonl, which starts empty."""
    progs, key, started = {}, jax.random.PRNGKey(seed), set()
    for path, wall, steps, run in jobs:
        kind, normalize, params = load(path, which)
        if kind == "xsoma" and (params[0]["w"].shape[0] != sim.robot.actor_dim or params[-1]["b"].size != sim.robot.joints):
            raise ValueError(f"{path} does not match the {sim.cfg.robot} observation and action dimensions; check --robot")
        if (kind, normalize) not in progs:
            act = act_fn(kind, normalize)
            # the parameters enter as arguments, so every checkpoint of a policy type reuses one compilation
            progs[(kind, normalize)] = jax.jit(lambda p, k, act=act: evaluate(sim, jax.tree_util.Partial(act, p), k))
        sums, length, fell, ended, ev, ew = jax.device_get(progs[(kind, normalize)](params, key))
        rew = sums.mean(0) / (task.MAX_EPISODE * task.DT)  # the episode sums per second, as Holosoma logs them
        rec = {"ckpt": path, "kind": kind, "wall_s": wall, "steps": steps, "n": sim.N, "scale": sim.cfg.terrain_scale, "sole_friction": sim.cfg.sole_friction,
               "len": float(length.mean()), "success": float(1 - fell.mean()), "ended": float(ended.mean()), "err_v": float(ev.mean()),
               "err_w": float(ew.mean()), **{f"rew_{k}": float(v) for k, v in zip(sim.reward_names, rew)}}  # fmt: skip
        if run and out:
            with open(os.path.join(run, out + ".jsonl"), "a" if run in started else "w") as f:
                f.write(json.dumps(rec) + "\n")
            started.add(run)
        yield rec


def run_config(path):
    path = Path(path)
    folder = path if path.is_dir() else path.parent
    if folder.name == "ckpt":
        folder = folder.parent
    config = folder / "config.json"
    return json.loads(config.read_text()) if config.is_file() else {}


def main(argv=None):
    p = argparse.ArgumentParser(description="Deterministic evaluation of XSoma runs, Holosoma runs or single checkpoints.")
    p.add_argument("paths", nargs="+", help="run directories or .npz checkpoints")
    p.add_argument("--n", type=int, help="envs, one episode each (default: 2048 for G1, up to 512 for R1)")
    p.add_argument("--scale", type=float, default=0.5, help="terrain scale")
    p.add_argument("--sole_friction", type=int, help="1: the soles' friction is randomized as well (R1 default)")
    p.add_argument("--preset", default="fast_sac", help="reward preset (the logged metrics; both presets weigh tracking alike)")
    p.add_argument("--terrain", choices=("mix", "plane"), help="defaults to the terrain saved with the run")
    p.add_argument("--robot", choices=task.ROBOTS, help="defaults to the robot saved with the run, or g1 for a standalone checkpoint")
    p.add_argument("--torso_roll_cost", type=float, help="R1 lateral tilt cost, defaults to the saved run value")
    p.add_argument("--torso_roll_rate_cost", type=float, help="R1 roll rate cost, defaults to the saved run value")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--which", default="avg", help="XSoma checkpoints: avg (the averaged policy) or live")
    p.add_argument("--out", default="", help="records go to <run>/<out>.jsonl (default: eval, with another terrain scale eval_scale<scale>)")
    a = p.parse_args(argv)
    configs = [run_config(path) for path in a.paths]
    profiles = {(a.robot or c.get("robot", "g1"), a.terrain or c.get("terrain", "mix")) for c in configs}
    if len(profiles) != 1:
        p.error("Evaluate runs with different robots or terrain types in separate commands")
    robot, terrain = profiles.pop()
    costs = set()
    for config in configs:
        tilt_cost = config.get("torso_roll_cost", 0.0) if a.torso_roll_cost is None else a.torso_roll_cost
        rate_cost = config.get("torso_roll_rate_cost", 0.0) if a.torso_roll_rate_cost is None else a.torso_roll_rate_cost
        costs.add((tilt_cost, rate_cost))
    if len(costs) != 1:
        p.error("Pass common torso roll costs explicitly to compare runs with different weights")
    tilt_cost, rate_cost = costs.pop()
    r1 = robot != "g1"
    default_n = min(512, *(c.get("num_envs", 512) for c in configs)) if r1 else 2048
    sole_friction = r1 if a.sole_friction is None else bool(a.sole_friction)
    sim = make_sim(a.n if a.n is not None else default_n, a.scale, sole_friction, a.preset, terrain, robot, tilt_cost, rate_cost)
    jobs = []
    for path in a.paths:
        if os.path.isdir(path):
            jobs += [(c, t, steps, path) for c, t, steps in checkpoints(path)]
        else:
            jobs.append((path, None, None, None))
    for rec in run_all(sim, jobs, a.seed, a.which, a.out or ("eval" if a.scale == 0.5 else f"eval_scale{a.scale:g}")):
        t = f"{rec['wall_s']:.1f} s" if rec["wall_s"] is not None else ""
        print(f"[eval] {rec['ckpt']} {t}: length {rec['len']:.0f} no fall {rec['success']:.3f} velocity error {rec['err_v']:.3f} m/s "
              f"yaw-rate error {rec['err_w']:.3f} rad/s | Holosoma's tracking terms lin {rec['rew_tracking_lin_vel']:.3f} "
              f"ang {rec['rew_tracking_ang_vel']:.3f}", flush=True)  # fmt: skip


if __name__ == "__main__":
    main()
