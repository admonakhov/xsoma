"""The layouts for several GPUs (xsoma/multi_gpu.py) against the policy update of one GPU, on the CPU with 4 emulated devices. A small made-up
problem stands for the simulator, the world model and the imagined return (python tests/test_multi_gpu.py, or pytest).

  message      the learners receive exactly the start states that the actor drew
  one learner  makes the same updates as train.XSoma.policy_update
  learners     2 and 3 learners make the same updates as a simple reference: one gradient per learner from the same policy, applied one after
               the other. All learners have the same policy, bit for bit
  one update   with --one_update 1, 2 and 3 learners make the same update as one GPU with all of their start states
  options      a layout stops if an option is set that it would ignore
  gate         without an active message, the learners' state stays
  loop         a training of a few seconds with the layout AL: threads, log, saved policies
"""

import dataclasses
import glob
import json
import os
import subprocess
import sys
import tempfile
import time
from typing import NamedTuple

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ["XLA_FLAGS"] = os.environ.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=4"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402

from xsoma import buffer as rb  # noqa: E402
from xsoma import multi_gpu as mg  # noqa: E402
from xsoma import nets, optim, task, train  # noqa: E402

N, T = 64, 40  # envs and replay-buffer length of the toy


class World(NamedTuple):
    heights: jax.Array


class Env(NamedTuple):
    scale: jax.Array
    world: World
    x: jax.Array


def mlp32(layers, h, act):
    """nets.mlp_apply in float32 at the highest precision."""
    for i, layer in enumerate(layers):
        h = jnp.dot(h, layer["w"], precision=jax.lax.Precision.HIGHEST) + layer["b"]
        if i == len(layers) - 1:
            return h
        if "rms_g" in layer:
            h = h * jax.lax.rsqrt((h**2).mean(-1, keepdims=True) + 1e-5) * layer["rms_g"]
        h = act(h)


class Toy(train.XSoma):
    """train.XSoma with a toy simulator and world model: the real policy, optimizer, replay buffer, start sampling and policy
    update, and an imagined return that reads every start field, the world model, the penalty scale and the terrain."""

    def __init__(self, cfg):
        self.cfg = self.cfg0 = cfg
        self.stat_spec = {}

    def init(self, key):
        ks = jax.random.split(key, 3)
        pi = nets.pi_init(ks[0], task.ACTOR_DIM, task.J)
        wm = {"net": nets.mlp_init(ks[1], [7, 16, 5])}
        self.pi_mask = jax.tree.map(lambda _: False, pi)
        rec = {"s_qpos": jnp.zeros((N, 36)), "s_qvel": jnp.zeros((N, 35)), "xi": jnp.zeros((N, 72)), "a_last": jnp.zeros((N, task.J)),
               "cmd": jnp.zeros((N, 3)), "phase": jnp.zeros((N, 2)), "t": jnp.zeros((N,), jnp.int32), "freq": jnp.zeros((N,)),
               "offset": jnp.zeros((N, 2)), "delay": jnp.zeros((N,), jnp.int32), "done": jnp.zeros((N,)), "ok": jnp.ones((N,))}  # fmt: skip
        return {"env": Env(jnp.float32(0.5), World(jnp.ones((3, 3), jnp.float32)), jnp.zeros((N, 4))), "buf": rb.init(T, rec), "pi": pi,
                "avg": jax.tree.map(jnp.copy, pi), "wm": wm, "wm_b": {k: nets.rn_init(n) for k, n in (("in_norm", 7), ("out_norm", 5), ("inc_norm", 5))},
                "opt_pi": optim.init(pi, self.pi_mask), "opt_wm": optim.init(wm, {"net": jax.tree.map(lambda _: False, wm["net"])}),
                "key": ks[2], "it": jnp.zeros((), jnp.int32), "env_steps": jnp.zeros((), jnp.float32), "nonfinite": jnp.zeros((), jnp.int32),
                "wm_ema": jnp.zeros((), jnp.float32), "gn_ema": jnp.zeros((), jnp.float32), "wm_ok": jnp.ones((), bool),
                "ring": jnp.zeros((self.cfg.log_every, len(train.RING_SLOT), train.RING_W))}  # fmt: skip

    def collect_iter(self, carry):
        key, k = jax.random.split(carry["key"])
        a = nets.pi_apply(carry["pi"], jax.random.normal(k, (N, task.ACTOR_DIM)))
        rec = {"s_qpos": jnp.concatenate([a, a[:, :7]], -1), "s_qvel": jnp.concatenate([a, a[:, :6]], -1), "xi": jnp.tile(a[:, :24], (1, 3)),
               "a_last": a, "cmd": a[:, :3], "phase": a[:, 3:5], "t": (jnp.abs(a[:, 0]) * 1000).astype(jnp.int32) % 1000, "freq": a[:, 5],
               "offset": a[:, 6:8], "delay": (a[:, 8] > 0).astype(jnp.int32), "done": jnp.zeros((N,)), "ok": jnp.ones((N,))}  # fmt: skip
        stats = {"done": jnp.float32(3), "len_sum": jnp.float32(30), "terminated": jnp.float32(1), "rew_sums": jnp.ones(len(task.TERMS)),
                 "reward": a.mean(), "scale": carry["env"].scale, "avg_len": jnp.float32(10), "term_geom": jnp.float32(0), "nacon": jnp.float32(5),
                 "nonfinite_env": jnp.float32(0), "diverged": jnp.float32(0)}  # fmt: skip
        return self.ring_out("collect", {**carry, "key": key, "buf": rb.add(carry["buf"], rec), "env_steps": carry["env_steps"] + N}, stats, carry["it"])

    def wm_iter(self, carry):
        key, k = jax.random.split(carry["key"])
        wm = jax.tree.map(lambda w: w + 1e-3 * jax.random.normal(k, w.shape), carry["wm"])
        return self.ring_out("wm", {**carry, "key": key, "wm": wm, "wm_ok": jnp.ones((), bool)}, {"wm": jnp.float32(0.1), "wm8": jnp.float32(0.2)}, carry["it"])

    def imagine_grad(self, pi, wm, wm_b, start, keys, scale, heights, it, critic=None, critic_b=None):
        return jax.value_and_grad(self.loss, has_aux=True)(pi, wm, wm_b, start, scale, heights)

    def loss(self, pi, wm, wm_b, start, scale, heights):
        assert start["s_qpos"].shape == (self.cfg.pi_batch, 36)
        f = lambda x: x.reshape(x.shape[0], -1).astype(jnp.float32)  # noqa: E731
        x = jnp.concatenate([f(start[k]) for k in mg.START_KEYS], -1)[:, : task.ACTOR_DIM] / 10
        a = mlp32(pi, x, jax.nn.elu)
        y = mlp32(wm["net"], nets.rn_apply(wm_b["in_norm"], a[:, :7]), jax.nn.silu)
        G = -jnp.mean((a - 0.1) ** 2, -1) + scale * jnp.tanh(y).mean(-1) + heights.mean()
        return -G.mean(), {"G": G.mean(), "r": G.mean() / 2, "surv": jnp.float32(1)}


PLAIN = dict(num_envs=N, pi_batch=12, horizon=4, pi_lr=0.004, pi_lr_warm=0, pi_lr_end=1.0, critic=0, pi_white=0.0, late="", start_push=0.0, pi_sym_until=0, pi_wd=0.0)


def setup(L, rounds, first=True, active=True, **more):
    """The state after T collected steps, the actor's message for `rounds` rounds of L learners, and the result of the learners' program."""
    cfg = dataclasses.replace(train.Config(), **{**PLAIN, "pi_updates": rounds * L, "wm_only_iters": 0 if first else -1, **more})
    xs = Toy(cfg)
    carry = xs.init(jax.random.PRNGKey(0))
    for _ in range(T):
        carry = xs.collect_iter(carry)
    key, it, heights = carry["key"], carry["it"], carry["env"].world.heights
    carry, starts, rep = jax.jit(mg.actor_message(xs, L, rounds))(carry)
    draw = lambda k: xs.sample_starts(carry["buf"], k, heights, it)  # noqa: E731
    drawn = jax.vmap(draw)(jax.random.split(jax.random.split(key)[1], rounds * L))
    st = jax.eval_shape(draw, key)
    unpack_starts = mg.make_unpack({k: jax.ShapeDtypeStruct(st[k].shape[1:], st[k].dtype) for k in mg.START_KEYS})
    unpack_rep = mg.make_unpack(jax.eval_shape(lambda c: mg.message_state(cfg, c, c["wm_ok"], c["wm_ok"]), carry))
    if not active:
        rep = mg.pack({**unpack_rep(rep), "active": jnp.zeros((), bool)})
    lea = mg.Learners(cfg, jax.devices()[1 : L + 1], rounds)
    lea.shapes(starts, rep)
    cL = {**lea.state(carry), "key": jax.device_put(jax.random.PRNGKey(5), lea.copies)}
    learn = jax.jit(mg.learner_program(xs, lea, unpack_starts, unpack_rep))
    return xs, carry, starts, drawn, unpack_starts, unpack_rep(rep), learn(cL, *lea.send(starts, rep), jax.device_put(heights, lea.copies))


def largest(a, b):
    return max(float(jnp.abs(jax.device_put(x, jax.devices()[0]) - jax.device_put(y, jax.devices()[0])).max()) for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)))


def copies(tree):
    """The largest difference between the learners' copies of every leaf."""
    return max(float(np.abs(np.asarray(s.data) - np.asarray(x.addressable_shards[0].data)).max()) for x in jax.tree.leaves(tree) for s in x.addressable_shards)


def check_message(L=3, rounds=2):
    xs, carry, starts, drawn, unpack_starts, m, out = setup(L, rounds)
    back = unpack_starts(jnp.stack(starts, 1).reshape(rounds * L, xs.cfg.pi_batch, -1))  # (round, learner) order, as drawn
    err = max(float(jnp.abs(back[k].astype(jnp.float32) - drawn[k].astype(jnp.float32)).max()) for k in mg.START_KEYS)
    assert err == 0 and all(back[k].dtype == drawn[k].dtype for k in mg.START_KEYS), err
    print(f"message: {rounds} rounds x {L} learners x {xs.cfg.pi_batch} starts unpack exactly to the drawn starts")


def check_one_learner(rounds=2):
    for first in (True, False):
        xs, carry, starts, drawn, unpack_starts, m, (cL, pi_flat) = setup(1, rounds, first=first)
        ref = {**carry, "it": jnp.zeros((), jnp.int32) if first else jnp.ones((), jnp.int32)}  # it == wm_only_iters: the average copies
        for r in range(rounds):
            sub, _ = xs.policy_update(ref, unpack_starts(starts[0][r]), jax.random.PRNGKey(r))
            ref = {**ref, **sub}
        moved = largest(ref["pi"], carry["pi"])
        err = max(largest(cL[k], ref[k]) for k in ("pi", "avg", "opt_pi", "gn_ema"))
        assert moved > 1e-4 and err < 5e-6, (moved, err)
        assert largest(mg.make_unpack(carry["pi"])(jax.device_put(pi_flat, jax.devices()[0])), ref["pi"]) < 5e-6
        print(f"one learner == train.XSoma.policy_update x {rounds} ({'first update' if first else 'later update'}): largest difference "
              f"{err:.1e} (the policy moved {moved:.1e})")  # fmt: skip


def check_learners(rounds=2):
    for L in (2, 3):
        xs, carry, starts, drawn, unpack_starts, m, (cL, _) = setup(L, rounds)
        c = xs.cfg
        pi, opt, avg, gn_ema = carry["pi"], carry["opt_pi"], carry["avg"], carry["gn_ema"]
        loss = lambda p, st: xs.loss(p, m["wm"], m["wm_b"], unpack_starts(st), m["scale"], carry["env"].world.heights)[0]  # noqa: E731
        for r in range(rounds):
            grads = [jax.grad(loss)(pi, starts[l][r]) for l in range(L)]  # all from the round's policy
            for g in grads:
                g, gn = optim.clip_by_global_norm(g, c.pi_clip)
                f0 = gn_ema <= 0
                ok = jnp.isfinite(gn) & (f0 | (gn < c.pi_gn_gate * gn_ema))
                gn_ema = jnp.where(ok, jnp.where(f0, gn, 0.98 * gn_ema + 0.02 * gn), 1.01 * gn_ema)
                pi, opt = optim.step(pi, jax.tree.map(lambda x: jnp.where(ok, x, 0.0), g), opt, xs.pi_mask, xs.pi_lr_step(opt["t"]), betas=(c.pi_b1, c.pi_b2), ok=ok)
                avg = optim.ema(avg, pi, xs.ema_decay(opt["t"]), m["first"])
        moved = largest(pi, carry["pi"])
        err = max(largest(cL["pi"], pi), largest(cL["avg"], avg))
        same = copies({k: cL[k] for k in ("pi", "avg", "opt_pi")})
        assert moved > 1e-4 and err < 5e-6 and same == 0, (moved, err, same)
        print(f"{L} learners == reference ({rounds} rounds, {rounds * L} steps): largest difference {err:.1e} (the policy moved {moved:.1e}); "
              f"copies identical")  # fmt: skip


def check_one_update():
    for L in (2, 3):
        xs, carry, starts, _, unpack_starts, m, (cL, _) = setup(L, 1, one_update=1, pi_mean=1)
        whole = Toy(dataclasses.replace(xs.cfg, pi_batch=L * xs.cfg.pi_batch))
        whole.pi_mask = xs.pi_mask
        ref, _ = whole.policy_update({**carry, "it": m["it"]}, unpack_starts(jnp.concatenate([s[0] for s in starts])), jax.random.PRNGKey(0))
        moved, err = largest(ref["pi"], carry["pi"]), max(largest(cL[k], ref[k]) for k in ("pi", "avg", "opt_pi", "gn_ema"))
        same = copies({k: cL[k] for k in ("pi", "avg", "opt_pi")})
        assert moved > 1e-4 and err < 5e-6 and same == 0, (moved, err, same)
        print(f"--one_update 1, {L} learners == one GPU with all starts: largest difference {err:.1e} (the policy moved {moved:.1e}); copies identical")


def check_options():
    shared = "--layout AWL --learners 2 --pi_mean 1 --one_update 1".split()
    assert train.parse(shared).late
    for args, name in ((["--layout", "AWL"], "--late"), (["--layout", "AL"], "--pi_white"), (shared + ["--awl_rounds", "2"], "--awl_rounds")):
        try:
            train.parse(args)
        except ValueError as err:
            assert name in str(err), err
        else:
            raise AssertionError(f"{args} was accepted")
    print("options: a layout stops on options that it would ignore")


def check_gate():
    xs, carry, starts, drawn, unpack_starts, m, (cL, _) = setup(3, 1, active=False)
    err = max(largest(cL[k], carry[k]) for k in ("pi", "avg", "opt_pi", "gn_ema"))
    assert err == 0 and not np.asarray(cL["ring"]).any(), err
    print("gate: a round with a failed world model leaves the learners' state unchanged")


def check_loop():
    log_dir = tempfile.mkdtemp()
    os.makedirs(os.path.join(log_dir, "ckpt"))
    cfg = dataclasses.replace(train.Config(), **PLAIN, layout="AL", buffer_steps=T, wm_only_iters=5, log_every=5, minutes=0.05, ckpt_minutes=0.02, eval_n=0, log_dir=log_dir)
    real, mg.XSoma = mg.XSoma, Toy
    try:
        mg.run(cfg, time.time())
    finally:
        mg.XSoma = real
    logs = [json.loads(line) for line in open(os.path.join(log_dir, "log.jsonl"))]
    ckpts = sorted(glob.glob(os.path.join(log_dir, "ckpt", "*.npz")))
    assert logs and ckpts and logs[-1]["it"] > cfg.wm_only_iters and logs[-1]["G"] != 0, (len(logs), len(ckpts))
    print(f"loop: {logs[-1]['it']} iterations on 1 actor + {len(jax.devices()) - 1} learners, {len(logs)} log lines, {len(ckpts)} checkpoints")


def test_multi_gpu():
    """pytest: run this file in a fresh process (JAX must start with 4 CPU devices)."""
    subprocess.run([sys.executable, os.path.abspath(__file__)], check=True)


if __name__ == "__main__":
    assert len(jax.devices()) >= 4, f"needs 4 devices, found {jax.devices()}"
    check_message()
    check_one_learner()
    check_learners()
    check_one_update()
    check_options()
    check_gate()
    check_loop()
    print("all multi-GPU checks pass")
