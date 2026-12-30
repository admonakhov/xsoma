"""XSoma on two to four GPUs. The parts of an iteration are those of train.XSoma, spread over the GPUs.

--layout AL: the actor (GPU 0) simulates and trains the world model. The learners (all other GPUs) train the policy.
  In each iteration, the actor collects a step with the newest policy, updates the world model, and sends a message to the learners: the
  start states of their next imagined rollouts and the world model. At the same time, the learners work on the message of the iteration
  before. The policy that they send back acts in the next collection.

--layout AWL: GPU 0 simulates, GPU 1 trains the world model, and the learners (GPUs 2 and 3) train the policy.
  GPU 0 sends the record of every step to GPU 1. GPU 1 keeps the replay buffer, updates the world model with every record, and sends the
  message to the learners. GPU 0 always acts with the newest finished policy.
  --one_update 1: every message gets exactly one policy update, as on one GPU, with the rollouts divided among the learners.
  --one_update 0 or 2: the learners take the newest message. No GPU waits for another one.

How the learners share the work (learner_program): with --pi_mean 1 they average their gradients and make one update. Without it, each of
their gradients is an update of its own. All learners make all updates, in the same order, so their copies of the policy stay equal.

Each GPU has its own Python thread, because the call of a compiled program can return only after the GPU has received all of its kernels.
The log, the saved policies and the evaluation are the same as on one GPU.
"""

from __future__ import annotations

import collections
import gc
import json
import math
import os
import queue
import threading
import time

import jax
import jax.numpy as jnp
import numpy as np
from jax.sharding import Mesh, NamedSharding, SingleDeviceSharding
from jax.sharding import PartitionSpec as P

from . import aot_cache, early, nets, optim, quick
from . import buffer as rb
from .train import LiveCfg, XSoma, ckpt_due, collect_stats, final_eval, log_line, no_world, ring_rows, save_ckpt, set_jax

START_KEYS = ("s_qpos", "s_qvel", "xi", "a_last", "cmd", "phase", "t", "freq", "offset", "delay")  # what an imagined rollout needs of a start
LEARNER_KEYS = ("pi", "opt_pi", "avg", "gn_ema", "nonfinite")  # the learners' part of the training state
W_KEYS = ("buf", "wm", "wm_b", "opt_wm", "key", "it", "env_steps", "wm_ema", "wm_ok", "ring")  # the part of GPU 1 in the layout AWL
PI_STATS = ("G", "r", "surv", "gn", "gn_gated")  # the statistics of the policy updates
STOP = object()  # ends a thread

EnvView = collections.namedtuple("EnvView", "world scale")  # what the programs of the other GPUs read of the simulator's state
WorldView = collections.namedtuple("WorldView", "heights")


def learner_keys(c):
    """The learners' part of the training state with these options."""
    return LEARNER_KEYS + (("critic", "critic_b", "opt_v") if c.critic else ()) + (("critic_t",) if c.critic and c.critic_tau > 0 else ()) + (("white_pi",) if c.pi_white else ())


def message_state(c, carry, active, first):
    """What a message holds besides the start states. active: False: make no update. first: True in the first iteration with an update."""
    return {"wm": carry["wm"], "wm_b": carry["wm_b"], "scale": carry["env"].scale, "active": active, "first": first, **({"it": carry["it"]} if c.one_update else {})}


# ---------------------------------------------------------------------------------------------------------------- copies between the GPUs
def _start_keys(start):
    return START_KEYS + (("a_prev2",) if "a_prev2" in start else ())


def pack(tree):
    """All arrays of a tree as one float32 vector, so that one copy moves them."""
    return jnp.concatenate([x.astype(jnp.float32).ravel() for x in jax.tree.leaves(tree)])


def make_unpack(template):
    """The inverse of pack for trees like `template`. The values lie along the last axis, the other axes stay."""
    leaves, tdef = jax.tree.flatten(template)
    spec = [(x.shape, x.dtype, int(np.prod(x.shape))) for x in leaves]

    def unpack(v):
        out, i = [], 0
        for shape, dtype, n in spec:
            out.append(v[..., i : i + n].reshape(v.shape[:-1] + shape).astype(dtype))
            i += n
        return jax.tree.unflatten(tdef, out)

    return unpack


class Learners:
    """The learners' GPUs, how arrays lie on them, and the shapes of the message. Along the axis "l", each learner has its own part of the
    start states. Everything else is a copy on each of them."""

    def __init__(self, cfg, devs, rounds):
        self.cfg, self.devs, self.rounds, self.n = cfg, devs, rounds, len(devs)
        self.mesh = Mesh(np.array(devs), ("l",))
        self.copies, self.parts = NamedSharding(self.mesh, P()), NamedSharding(self.mesh, P(None, "l"))

    def state(self, c0):
        """The learners' state from the training state c0."""
        ring = {"ring": jnp.zeros((self.cfg.log_every, len(PI_STATS)), jnp.float32), "n": jnp.zeros((), jnp.int32)}
        return jax.device_put({**{k: c0[k] for k in learner_keys(self.cfg)}, "key": jax.random.fold_in(c0["key"], 7), **ring}, self.copies)

    def shapes(self, starts, rep):
        """Note the shapes of the message."""
        self.starts = jax.ShapeDtypeStruct((self.rounds, self.n * self.cfg.pi_batch, starts[0].shape[-1]), jnp.float32, sharding=self.parts)
        self.rep = jax.ShapeDtypeStruct(rep.shape, rep.dtype, sharding=self.copies)

    def send(self, starts, rep):
        """Copy a message to the learners."""
        return (jax.make_array_from_single_device_arrays(self.starts.shape, self.parts, [jax.device_put(s, d) for s, d in zip(starts, self.devs)]),
                jax.make_array_from_single_device_arrays(self.rep.shape, self.copies, [jax.device_put(rep, d) for d in self.devs]))  # fmt: skip

    def zeros(self, aval):
        return jax.device_put(np.zeros(aval.shape, np.float32), aval.sharding)

    def first_call(self, learn, cL, heights, *more):
        """Run the learners' program once before the training, on a copy of the state and a message of zeros. Its `active` is 0."""
        copy = jax.device_put(jax.tree.map(np.asarray, cL), self.copies)
        jax.block_until_ready(learn(copy, self.zeros(self.starts), self.zeros(self.rep), heights, *map(self.zeros, more)))

    def check(self, cL):
        """Print a warning if the learners' copies of the policy are not the same."""
        diff = max(float(np.abs(np.asarray(s.data) - np.asarray(x.addressable_shards[0].data)).max())
                   for x in jax.tree.leaves({k: cL[k] for k in ("pi", "avg", "opt_pi")}) for s in x.addressable_shards)  # fmt: skip
        if diff:
            print(f"[xsoma] warning: the learners' copies of the policy differ by up to {diff:.3g}", flush=True)


# ---------------------------------------------------------------------------------------------------------------- programs
def actor_message(xs: XSoma, L: int, rounds: int):
    """The program that makes the message to the learners at the end of an iteration: the start states, one array (rounds, pi_batch, values)
    per learner, and the rest as one vector. It also increases the iteration counter, as pi_iter does on one GPU."""
    c = xs.cfg

    def draw(carry, k_s):
        heights = carry["env"].world.heights
        if not c.one_update:
            return jax.vmap(lambda kk: xs.sample_starts(carry["buf"], kk, heights=heights, it=carry["it"]))(jax.random.split(k_s, rounds * L))
        xs.cfg = LiveCfg(c, {"pi_batch": L * c.pi_batch})  # one draw for all learners, as on one GPU
        try:
            st = xs.sample_starts(carry["buf"], k_s, heights=heights, it=carry["it"])
        finally:
            xs.cfg = c
        return jax.tree.map(lambda x: x.reshape((L, c.pi_batch) + x.shape[1:]), st)

    def message(carry):
        key, k_s = jax.random.split(carry["key"])
        st = draw(carry, k_s)
        leaves = jax.tree.leaves({k: st[k] for k in _start_keys(st)})  # in the order in which make_unpack reads them
        rows = jnp.concatenate([x.reshape(x.shape[:2] + (-1,)).astype(jnp.float32) for x in leaves], -1).reshape(rounds, L, c.pi_batch, -1)
        it = carry["it"]
        active = it >= c.wm_only_iters
        rep = pack(message_state(c, carry, active & carry["wm_ok"], active & (it < c.wm_only_iters + 1)))
        out = xs.ring_out("pi", {**carry, "key": key, "it": it + 1}, {"wm_gated": (active & ~carry["wm_ok"]).astype(jnp.float32)}, it)
        return out, tuple(rows[:, l] for l in range(L)), rep

    return message


def learner_program(xs: XSoma, lea: Learners, unpack_starts, unpack_rep, full: bool = False):
    """The learners' program: `rounds` rounds of policy updates on a message. Returns the new state and the policy as one vector (full: with the
    averaged policy, the statistics and the number of gradients that were not finite). If the message is not active, the state stays."""
    c, L = xs.cfg, lea.n

    def mean(x):
        return jax.lax.pmean(x, "l")

    def apply(sub, g, first):
        """The second half of train.XSoma.policy_update: from the gradient to the new policy."""
        grads, gn = optim.clip_by_global_norm(g, c.pi_clip)
        finite = jnp.isfinite(gn)
        f0 = sub["gn_ema"] <= 0
        ok = finite & (f0 | (c.pi_gn_gate <= 0) | (gn < c.pi_gn_gate * sub["gn_ema"]))
        gn_ema = jnp.where(ok, jnp.where(f0, gn, 0.98 * sub["gn_ema"] + 0.02 * gn), 1.01 * sub["gn_ema"])
        grads = jax.tree.map(lambda x: jnp.where(ok, x, 0.0), grads)
        pi, opt_pi = optim.step(sub["pi"], grads, sub["opt_pi"], xs.pi_mask, xs.pi_lr_step(sub["opt_pi"]["t"]), betas=(c.pi_b1, c.pi_b2), momentum=c.pi_mom, ok=ok, sym_block=True, wd=c.pi_wd)
        avg = optim.ema(sub["avg"], pi, xs.ema_decay(opt_pi["t"]), first)
        out = {**sub, "pi": pi, "opt_pi": opt_pi, "avg": avg, "gn_ema": gn_ema, "nonfinite": sub["nonfinite"] + (~finite).astype(jnp.int32)}
        return out, {"gn": gn, "gn_gated": (finite & ~ok).astype(jnp.float32)}

    def next_step(sub):
        """The change that the optimizer will make next if the next gradient is the average of the past ones (Adam's first moment, Muon's
        momentum). Zero before the first update."""
        t = jnp.maximum(sub["opt_pi"]["t"], 1).astype(jnp.float32)
        lr = xs.pi_lr_step(sub["opt_pi"]["t"])
        bc1, bc2 = 1 - c.pi_b1**t, 1 - c.pi_b2**t
        flat_p, tdef = jax.tree.flatten(sub["pi"])
        flat_s, flat_m = tdef.flatten_up_to(sub["opt_pi"]["leaves"]), tdef.flatten_up_to(xs.pi_mask)

        def leaf(p, st, m):
            if m:
                return lr * 0.2 * max(p.shape[0], p.shape[1]) ** 0.5 * optim.normuon(optim.newton_schulz(st["buf"]).astype(jnp.float32))
            return (lr / bc1) * st["m"] / (jnp.sqrt(st["v"]) / jnp.sqrt(bc2) + 1e-8)

        return tdef.unflatten([leaf(p, st, m) for p, st, m in zip(flat_p, flat_s, flat_m)])

    def ahead(sub, j):
        """--pi_ahead: the policy that j more updates would probably give."""
        if c.pi_ahead <= 0:
            return sub["pi"]
        w = c.pi_ahead * jnp.asarray(j, jnp.float32)
        return jax.tree.map(lambda p, d: (p - w * d).astype(p.dtype), sub["pi"], next_step(sub))

    def local(cL, starts, rep, heights):
        """The program of one learner. `starts` is its own part."""
        m = unpack_rep(rep)
        key, k_p = jax.random.split(cL["key"])
        k_p = jax.random.fold_in(k_p, jax.lax.axis_index("l"))  # each learner has its own observation noise and commands
        sub0 = {k: cL[k] for k in learner_keys(c)}

        def shared(sub, st, k):
            """--one_update: the update of one GPU, with the means over all learners."""
            fixed = {"wm": m["wm"], "wm_b": m["wm_b"], "it": m["it"], "env": EnvView(WorldView(heights), m["scale"])}
            new, stats = xs.shared_update({**fixed, **sub}, unpack_starts(st), k, mean, L)
            return {**sub, **new}, stats

        def separate(sub, st, k):
            """One gradient per learner: one update with their mean (--pi_mean 1), or one update with each of them."""
            pi = sub["pi"] if c.pi_mean else ahead(sub, jax.lax.axis_index("l"))  # learner l makes the gradient of update l
            (_, aux), g = xs.imagine_grad(pi, m["wm"], m["wm_b"], unpack_starts(st), jax.random.split(k, c.horizon), m["scale"], heights, None)
            if c.pi_mean:
                sub, s2 = apply(sub, mean(g), m["first"])
                return sub, {**mean(aux), **s2}
            gs, s2s = jax.lax.all_gather(g, "l"), []
            for l in range(L):
                sub, s2 = apply(sub, jax.tree.map(lambda x: x[l], gs), m["first"])
                s2s.append(s2)
            return sub, {**mean(aux), **{k: jnp.mean(jnp.stack([s[k] for s in s2s])) for k in s2s[0]}}

        ks, sub, sts = jax.random.split(k_p, lea.rounds), sub0, []
        for r in range(lea.rounds):
            sub, st = (shared if c.one_update else separate)(sub, starts[r], ks[r])
            sts.append(st)
        st = {k: jnp.stack([s[k] for s in sts]) for k in sts[0]}
        ok = m["active"]
        sub = jax.tree.map(lambda new, old: jnp.where(ok, new, old), sub, sub0)
        st = {k: jnp.where(ok, v.mean(), 0.0) for k, v in st.items()}
        row = jnp.stack([st[k] for k in PI_STATS]).astype(jnp.float32)
        out = {**sub, "key": key, "ring": cL["ring"].at[cL["n"] % c.log_every].set(row), "n": cL["n"] + 1}
        return out, pack((sub["pi"], sub["avg"], row, sub["nonfinite"]) if full else sub["pi"])

    return jax.shard_map(local, mesh=lea.mesh, in_specs=(P(), P(None, "l"), P(), P()), out_specs=(P(), P()), check_vma=False)


def actor_collect(xs: XSoma):
    """AWL, GPU 0: one step of all environments, without the replay buffer. The record of the step and the penalty scale become the vector
    "rec" of the state."""
    c = xs.cfg

    def step(carry, key):
        s = carry["env"]
        noisy = (jnp.arange(c.num_envs) * c.det_share) % 1.0 >= c.det_share
        a = nets.pi_apply(carry["pi"], s.obs) + jnp.where(noisy, jnp.float32(c.action_noise), 0.0)[:, None] * jax.random.normal(key, (c.num_envs, xs.J))
        s1, tr = xs.sim.step(s, a)
        rec, stats = xs.record(s, s1, tr)
        flat = rb.sanitize(rb.flatten(rec))
        flat["ok"] = flat["ok"] * (1 - tr.diverged.astype(jnp.float32))
        stats = {**stats, "nonfinite_env": 1 - flat["ok"].mean()}
        return {**carry, "env": s1}, (flat, stats)

    def collect(carry):
        key, k_c = jax.random.split(carry["key"])
        carry, (flat, st) = jax.lax.scan(step, {**carry, "key": key}, jax.random.split(k_c, 1))
        summed = ("done", "terminated", "len_sum", "rew_sums", "pushes", "diverged")
        it = carry["it"]
        rows = jnp.concatenate([x.reshape(x.shape[:2] + (-1,)).astype(jnp.float32) for x in jax.tree.leaves(flat)], -1)
        rec = jnp.concatenate([rows.ravel(), jnp.ravel(carry["env"].scale).astype(jnp.float32)])
        assert rec.shape == carry["rec"].shape, f"record {rec.shape}, the state holds {carry['rec'].shape}"
        return xs.ring_out("collect", {**carry, "it": it + 1, "rec": rec}, {k: (v.sum(0) if k in summed else v.mean(0)) for k, v in st.items()}, it), {}

    return collect


def w_programs(xs: XSoma, message, unpack_rec, unpack_scale, n_rows: int):
    """AWL, the three programs of GPU 1. Each takes the state, the vector of GPU 0 and the terrain, and returns the new state.
    wing: a warm-up step, only into the replay buffer and the normalizers. wmi: an iteration without a message. wmi_msg: one with a message."""
    c = xs.cfg

    def ingest(sub, vec, heights):
        carry = {**sub, "env": EnvView(WorldView(heights), unpack_scale(vec[n_rows:]))}
        return xs.ingest(carry, unpack_rec(vec[:n_rows].reshape(c.num_envs, -1)))

    def strip(carry):
        return {k: v for k, v in carry.items() if k != "env"}

    def wing(sub, vec, heights):
        return strip(ingest(sub, vec, heights))

    def wmi(sub, vec, heights):
        carry = xs.wm_iter(ingest(sub, vec, heights))
        key, _ = jax.random.split(carry["key"])
        it = carry["it"]
        gated = ((it >= c.wm_only_iters) & ~carry["wm_ok"]).astype(jnp.float32)
        return strip(xs.ring_out("pi", {**carry, "key": key, "it": it + 1}, {"wm_gated": gated}, it))

    def wmi_msg(sub, vec, heights):
        carry, starts, rep = message(xs.wm_iter(ingest(sub, vec, heights)))
        return strip(carry), starts, rep

    return {"wing": wing, "wmi": wmi, "wmi_msg": wmi_msg}


# ---------------------------------------------------------------------------------------------------------------- layout AWL
def fence(devs, sizes, n=6):
    """Free gaps for the small arrays of an update in the memory of the learners' GPUs: n per size (bytes), each between two arrays that stay
    (the result). XLA places an array in the smallest gap that fits. Without these gaps, a small array sometimes takes the place that the
    learners' program had for its temporary memory. The program then gets another place, and XLA has to record all of its kernels again."""
    live = []
    for d in devs:
        for nbytes in sizes:
            bufs = [jax.device_put(np.zeros((max(nbytes, 4) // 4,), np.float32), d) for _ in range(2 * n + 1)]
            jax.block_until_ready(bufs)
            live += bufs[0::2]  # every second one is freed
    return live


class AWL:
    """A training with the layout AWL. `programs` loads or compiles the programs, `train` runs the threads and writes the log."""

    def __init__(self, cfg, t_launch):
        devs = jax.devices()
        L = cfg.learners or len(devs) - 2
        assert 1 <= L <= len(devs) - 2, f"--layout AWL with {L} learners needs {L + 2} GPUs, found {len(devs)}"
        assert cfg.first_calls != "parc" or (not cfg.prime and not cfg.warm_learn and cfg.physics == "nabla"), "--first_calls parc needs --prime 0 --warm_learn 0 --physics nabla"
        self.cfg, self.t_launch, self.parallel = cfg, t_launch, cfg.first_calls == "parc"
        self.devA, self.devW, self.lea = devs[0], devs[1], Learners(cfg, devs[2 : L + 2], max(cfg.awl_rounds, 1))
        self.updates = self.lea.rounds * (1 if cfg.pi_mean else L)  # per message
        self.warm = cfg.warmup_steps
        self.programs()

    def states(self, c0):
        """The training state c0, divided among the GPUs: (GPU 0, GPU 1, learners)."""
        cA = {"env": c0["env"]._replace(world=None), "pi": c0["pi"], "key": jax.random.fold_in(c0["key"], 11), "it": c0["it"],
              "ring": c0["ring"], "rec": jnp.zeros((self.vec_len,), jnp.float32)}  # fmt: skip
        out = cA, jax.device_put({k: c0[k] for k in W_KEYS}, self.devW), self.lea.state(c0)
        jax.block_until_ready(out)  # all copies are finished before a program consumes the state that they come from
        return out

    def programs(self):
        cfg, lea, devA, devW = self.cfg, self.lea, self.devA, self.devW
        t_build = time.time()
        set_jax(cfg.jax_cache)
        start = quick.QuickStart(cfg) if quick.possible(cfg) else None
        ready = start and start.start()
        self.ready = bool(ready)
        if ready:
            xs, progs, c0 = ready
        else:
            xs = XSoma(cfg)
            c0 = xs.init(jax.random.PRNGKey(cfg.seed))
        self.xs, self.world, scale = xs, c0["env"].world, c0["env"].scale
        self.heights, self.heightsW = jax.device_put(self.world.heights, lea.copies), jax.device_put(self.world.heights, devW)
        # the record of a step. The replay buffer stores some arrays in half precision, but they travel in full precision
        rec_t = {k: jax.ShapeDtypeStruct(v.shape[2:], jnp.float32 if v.dtype == jnp.float16 else v.dtype) for k, v in c0["buf"].items() if k not in ("ptr", "size")}
        n_rows = cfg.num_envs * sum(int(np.prod(v.shape)) for v in rec_t.values())
        self.vec_len = n_rows + int(np.prod(scale.shape))
        self.cA, self.cW, self.cL = cA, cW, cL = self.states(c0)
        jax.block_until_ready((self.heights, self.heightsW))
        if self.ready:
            shapes = xs.shapes
        else:
            message = actor_message(xs, lea.n, lea.rounds)
            view = {**cW, "env": EnvView(WorldView(self.heightsW), jax.device_put(scale, devW))}
            shapes = jax.eval_shape(message, view)[1:]
            st = jax.eval_shape(lambda b, k, it: xs.sample_starts(b, k, self.heightsW, it), cW["buf"], cW["key"], cW["it"])
            unpack_starts = make_unpack({k: jax.ShapeDtypeStruct(st[k].shape[1:], st[k].dtype) for k in _start_keys(st)})
            unpack_rep = make_unpack(jax.eval_shape(lambda cr: message_state(cfg, cr, cr["wm_ok"], cr["wm_ok"]), view))
            unpack_pi = make_unpack(jax.eval_shape(lambda p: p, c0["pi"]))
        lea.shapes(*shapes)
        print(f"[xsoma] {cfg.preset}, terrain x{cfg.terrain_scale}, {cfg.num_envs} environments | layout AWL: simulator {devA}, world model {devW}, "
              f"policy {', '.join(map(str, lea.devs))}, {self.updates} policy update(s) per message", flush=True)  # fmt: skip
        self.pi_def, self.pi_spec = jax.tree.structure(cA["pi"]), [(x.shape, x.size) for x in jax.tree.leaves(cA["pi"])]
        self.n_pi = n_pi = sum(n for _, n in self.pi_spec)
        self.vec_W = jax.ShapeDtypeStruct((self.vec_len,), jnp.float32, sharding=SingleDeviceSharding(devW))
        self.pi_L = pi_L = jax.ShapeDtypeStruct((2 * n_pi + len(PI_STATS) + 1,), jnp.float32, sharding=lea.copies)
        t_c = time.time()
        if not self.ready:
            pi_flat = jax.ShapeDtypeStruct((n_pi,), jnp.float32, sharding=SingleDeviceSharding(devA))
            learner = learner_program(xs, lea, unpack_starts, unpack_rep, full=True)
            learn = jax.jit(lambda cL, starts, rep, h, old: learner(cL, starts, rep, h), donate_argnums=(0, 4), keep_unused=True)
            keep = lambda sharding: jax.jit(lambda old, new: jnp.copy(new), donate_argnums=(0,), keep_unused=True, out_shardings=sharding)  # noqa: E731
            devL, Spec = list(lea.devs), aot_cache.AOTSpec
            specs = [Spec("collect", jax.jit(no_world(actor_collect(xs)), donate_argnums=(0,)), (cA, self.world), target_devices=[devA]),
                     Spec("unpack", jax.jit(unpack_pi), (pi_flat,), target_devices=[devA]),
                     *[Spec(k, jax.jit(f, donate_argnums=(0,)), (cW, self.vec_W, self.heightsW), target_devices=[devW])
                       for k, f in w_programs(xs, message, make_unpack(rec_t), make_unpack(jax.ShapeDtypeStruct(scale.shape, scale.dtype)), n_rows).items()],
                     Spec("learn", learn, (cL, lea.starts, lea.rep, self.heights, pi_L), target_devices=devL),
                     # copies into arrays that stay at the same place in the memory
                     Spec("holdS", keep(lea.parts), (lea.starts, lea.starts), target_devices=devL),
                     Spec("holdR", keep(lea.copies), (lea.rep, lea.rep), target_devices=devL),
                     Spec("snap", keep(lea.copies), (pi_L, pi_L), target_devices=devL)]  # fmt: skip
            cache = aot_cache.AOTCache.from_env(xs=xs, cfg=cfg)
            if cache is not None:
                progs = dict(zip((sp.name for sp in specs), cache.compile_specs(specs)))
            else:
                lowered = {sp.name: sp.fn.lower(*sp.args) for sp in specs}
                order = aot_cache.lpt_sort_lowered(lowered)
                progs = dict(zip(order, aot_cache.compile_all([lowered[k].compile for k in order], names=order)))
            # the learners always have two updates under way, so they need the program twice, each with its own temporary memory
            progs["learn2"] = aot_cache.clone_compiled_executable(progs["learn"], target_devices=devL, xs=xs)
            if start:
                xs.aot, xs.specs = cache, specs
                start.store(xs, c0, shapes)
        self.progs = progs
        print(f"[xsoma] build {t_c - t_build:.1f} s, compile {time.time() - t_c:.1f} s, {time.time() - self.t_launch:.1f} s since the start of the program", flush=True)

    # ------------------------------------------------------------------ parts of an iteration
    def collect(self, cA):
        """A step on GPU 0 and the copy of its record to GPU 1."""
        cA, _ = self.progs["collect"](cA, self.world)
        vec = jax.device_put(cA["rec"], self.devW)
        vec.block_until_ready()  # the next step consumes the state with the original
        return cA, vec

    def to_actor(self, pi):
        """The policy (a vector in the main memory) on GPU 0."""
        return self.progs["unpack"](jax.device_put(pi, self.devA))

    def host_tree(self, v):
        """The layers of a policy from its vector."""
        ends = np.cumsum([n for _, n in self.pi_spec])
        return jax.tree.unflatten(self.pi_def, [v[i - n : i].reshape(s) for (s, n), i in zip(self.pi_spec, ends)])

    def holders(self):
        """The arrays with a fixed place on the learners' GPUs: the message, the policy of the current update, and the policies of the last two."""
        lea = self.lea
        self.hS, self.hR, self.pi_h, self.pi_s = lea.zeros(lea.starts), lea.zeros(lea.rep), lea.zeros(self.pi_L), [lea.zeros(self.pi_L) for _ in range(2)]

    def first_holds(self):
        """The first call of the programs that write these arrays, and the gaps for all other small arrays."""
        lea, progs = self.lea, self.progs
        self.hS, self.hR = progs["holdS"](self.hS, lea.zeros(lea.starts)), progs["holdR"](self.hR, lea.zeros(lea.rep))
        self.pi_s = [progs["snap"](p, self.pi_h) for p in self.pi_s]
        jax.block_until_ready((self.hS, self.hR, self.pi_s))

    def gaps(self):
        lea = self.lea
        self.guards = fence(lea.devs, (256, 512, 1024, 4 * int(np.prod(lea.starts.shape)) // lea.n, 4 * int(np.prod(lea.rep.shape))))

    def learn(self, starts, rep, j):
        """An update on a message with the program j (0 or 1)."""
        self.hS, self.hR = self.progs["holdS"](self.hS, starts), self.progs["holdR"](self.hR, rep)
        self.cL, self.pi_h = self.progs["learn2" if j else "learn"](self.cL, self.hS, self.hR, self.heights, self.pi_h)

    def before_training(self):
        """--warm_learn and --prime: the first calls of the programs before the training starts."""
        cfg, lea, progs = self.cfg, self.lea, self.progs
        t = time.time()
        self.holders()
        if cfg.warm_learn:
            lea.first_call(progs["learn"], self.cL, self.heights, self.pi_L)
            lea.first_call(progs["learn2"], self.cL, self.heights, self.pi_L)
            self.first_holds()
        if cfg.prime > 0:
            cA, cW = self.cA, self.cW
            for _ in range(self.warm):
                cA, vec = self.collect(cA)
                cW = progs["wing"](cW, vec, self.heightsW)
            for i in range(cfg.prime):
                cA, vec = self.collect(cA)
                if i < cfg.prime // 2:
                    cW = progs["wmi"](cW, vec, self.heightsW)
                    continue
                cW, starts, rep = progs["wmi_msg"](cW, vec, self.heightsW)
                self.learn(*jax.block_until_ready(lea.send(starts, rep)), i % 2)
                cA = {**cA, "pi": self.to_actor(np.asarray(self.pi_h.addressable_shards[0].data)[: self.n_pi])}
            jax.device_get((cW["ring"], cW["it"], cW["env_steps"], cA["ring"]))
            np.asarray(self.cL["ring"].addressable_shards[0].data)
            del cA, cW, vec, self.cA, self.cW, self.cL
            self.cA, self.cW, self.cL = self.states(self.xs.init(jax.random.PRNGKey(cfg.seed)))  # the training starts from the seed again
        self.gaps()
        if cfg.warm_learn or cfg.prime:
            print(f"[xsoma] first calls of the programs: {time.time() - t:.2f} s before the training", flush=True)

    # ------------------------------------------------------------------ threads
    def put(self, q, x):
        """Wait until the queue has a free place. False: the run ends."""
        while not self.stop.is_set():
            try:
                q.put(x, timeout=0.1)
                return True
            except queue.Full:
                pass
        return False

    def get(self, q):
        while not self.stop.is_set():
            try:
                return q.get(timeout=0.1)
            except queue.Empty:
                pass
        return STOP

    def thread(self, fn, *args):
        """A thread whose error ends the run (see receive)."""

        def run():
            try:
                fn(*args)
            except Exception as e:  # noqa: BLE001
                self.errors.append(e)
                self.stop.set()

        t = threading.Thread(target=run, daemon=True)
        self.threads.append(t)
        t.start()

    def actor(self, cA):
        """GPU 0: collect with the newest finished policy."""
        for _ in range(self.warm):
            cA, vec = self.collect(cA)
            if not self.put(self.q_rec, ("warm", vec)):
                return
        i = 0
        while not self.stop.is_set():
            pi = None
            while True:
                try:
                    pi = self.q_pi.get_nowait()
                except queue.Empty:
                    break
            if pi is not None:
                cA = {**cA, "pi": self.to_actor(pi)}
            cA, vec = self.collect(cA)
            if not self.put(self.q_rec, ("it", vec)):
                return
            if (i + 1) % self.cfg.log_every == 0:
                self.q_alog.put(jax.device_get(cA["ring"]))
            i += 1

    def world_model(self, cW):
        """GPU 1: take every record in order, update the world model, and make the message once the policy trains."""
        cfg, progs, heights = self.cfg, self.progs, self.heightsW
        if self.parallel:  # the first calls, on a copy of the state and a record of zeros
            with jax.default_device(self.devW):
                cw = jax.tree.map(lambda x: jax.device_put(x, x.sharding, may_alias=False), cW)
                z = jax.device_put(np.zeros(self.vec_W.shape, np.float32), self.devW)
                jax.block_until_ready((cw, z))
                for name in ("wing", "wmi"):
                    cw = progs[name](cw, z, heights)
                    jax.block_until_ready(cw)
                stays = progs["wmi_msg"](cw, z, heights)  # noqa: F841  (never freed, so that no array of the training takes its place)
                jax.block_until_ready(stays)
                del cw, z
        i = 0
        while (item := self.get(self.q_rec)) is not STOP:
            if item[0] == "warm":
                cW = progs["wing"](cW, item[1], heights)
                continue
            if i >= cfg.wm_only_iters:
                cW, starts, rep = progs["wmi_msg"](cW, item[1], heights)
                if not self.put(self.q_copy, (i, starts, rep)):
                    return
                del starts, rep
            else:
                cW = progs["wmi"](cW, item[1], heights)
            if (i + 1) % cfg.log_every == 0:
                if not self.put(self.q_log, jax.device_get((cW["ring"], cW["it"], cW["env_steps"]))):
                    return
                with self.cv:
                    self.cv.notify_all()
            i += 1

    def copier(self):
        """Copy the messages to the learners. self.slot holds the next one. With --one_update 1 every message is used, otherwise a newer one
        replaces those that still wait, except the first message, which starts the averaged policy."""
        cfg, in_order = self.cfg, self.cfg.one_update == 1
        while (item := self.get(self.q_copy)) is not STOP:
            while item[0] != cfg.wm_only_iters and not in_order:
                try:
                    item = self.q_copy.get_nowait()
                except queue.Empty:
                    break
            i, starts, rep = item
            while self.parallel and not self.first_ready.wait(0.05):  # the first message waits for the first calls of the learners' programs
                if self.stop.is_set():
                    return
            msg = self.lea.send(starts, rep)  # no waiting here: the copy ends only after the learners' current update
            del item, starts, rep
            with self.cv:
                while in_order and self.slot is not None and not self.stop.is_set():
                    self.cv.wait(0.02)
                self.slot = msg
                self.cv.notify_all()
            while i == cfg.wm_only_iters and self.slot is not None and not self.stop.is_set():
                time.sleep(0.0005)

    def receive(self, q):
        while True:
            self.check()
            try:
                return q.get(timeout=0.2)
            except queue.Empty:
                pass

    def next_item(self):
        """("log", statistics of GPU 1) if there are some, otherwise ("msg", the next message)."""
        while True:
            self.check()
            try:
                return "log", self.q_log.get_nowait()
            except queue.Empty:
                pass
            with self.cv:
                if self.slot is None:
                    self.cv.wait(0.02)
                msg, self.slot = self.slot, None
                if msg is not None:
                    self.cv.notify_all()
                    return "msg", msg

    def check(self):
        if self.errors:
            raise RuntimeError("a thread of the training failed") from self.errors[0]

    def first_calls(self):
        """--first_calls parc: the learners' first calls, while the other GPUs collect the warm-up steps. The two copies of the learners'
        program run one after the other, on a copy of the state and zeros."""
        lea = self.lea
        self.holders()
        self.stays = []  # never freed, so that no array of the training takes their place
        for name in ("learn", "learn2"):
            with jax.default_device(lea.devs[0]):
                cw = jax.tree.map(lambda x: jax.device_put(x, x.sharding, may_alias=False), self.cL)
                s, r, p = lea.zeros(lea.starts), lea.zeros(lea.rep), lea.zeros(self.pi_L)
                jax.block_until_ready((cw, s, r, p))
                self.stays.append(self.progs[name](cw, s, r, self.heights, p))
                del cw, s, r, p
                jax.block_until_ready(self.stays[-1])
        self.first_holds()
        self.gaps()
        self.first_ready.set()

    def train(self):
        cfg = self.cfg
        if not self.parallel:
            self.before_training()
        ahead = 1 if cfg.one_update == 1 else 2  # how many iterations a GPU can be ahead of the next one
        self.q_rec, self.q_copy, self.q_log, self.q_pi, self.q_alog = queue.Queue(ahead), queue.Queue(ahead), queue.Queue(2), queue.Queue(), queue.Queue()
        self.stop, self.first_ready, self.cv, self.slot, self.errors, self.threads = threading.Event(), threading.Event(), threading.Condition(), None, [], []
        if self.ready:
            early.record()
        else:
            gc.collect()
        gc.freeze()  # otherwise Python's garbage collection stops the threads now and then
        gc.enable()  # train.py has switched it off for the start
        log = open(os.path.join(cfg.log_dir, "log.jsonl"), "a", buffering=1)
        cA, cW = self.cA, self.cW
        del self.cA, self.cW  # their threads consume them
        t0 = time.time()  # the training starts
        self.thread(self.actor, cA)
        self.thread(self.world_model, cW)
        self.thread(self.copier)
        del cA, cW
        n_learn = 0  # updates so far
        vec, rows = None, []  # the newest finished policies in the main memory, and the statistics since the last line of the log
        last_ckpt, n_ckpt, prev_s, prev_env = 0.0, 0, 0.0, 0.0
        try:
            if self.parallel:
                self.first_calls()
            while True:
                kind, item = self.next_item()
                if kind == "msg":
                    j = n_learn % 2
                    self.learn(*item, j)
                    self.pi_s[j] = self.progs["snap"](self.pi_s[j], self.pi_h)
                    n_learn += 1
                    if n_learn > 1:  # wait for the update before this one, which is still under way
                        vec = np.asarray(self.pi_s[1 - j].addressable_shards[0].data)
                        self.q_pi.put(vec[: self.n_pi])
                        rows.append(vec[2 * self.n_pi : -1])
                    continue
                ring_w, it, env_steps = item
                ring_a = self.receive(self.q_alog)
                it, env_steps = int(it), float(env_steps)
                if vec is None and n_learn:
                    rows = [np.asarray(self.cL["ring"].addressable_shards[0].data)[0]]
                nonfinite = int(self.cL["nonfinite"]) if vec is None else int(vec[-1])
                pst = np.mean(rows, 0) if rows else np.zeros(len(PI_STATS))
                rows = []
                ws = [{**r["wm"], **r["pi"]} for r in ring_rows(self.xs, ring_w, ("wm", "pi"))]
                stats = {**collect_stats([r["collect"] for r in ring_rows(self.xs, ring_a, ("collect",))], self.xs.sim.reward_names),
                         **{k: float(np.mean([x[k] for x in ws])) for k in ws[0]}, **{k: float(v) for k, v in zip(PI_STATS, pst)}}  # fmt: skip
                train_s = time.time() - t0
                rec = {"it": it, "train_s": train_s, "wall_s": time.time() - self.t_launch, "env_steps": env_steps, "nonfinite": nonfinite, "pi_updates_done": n_learn * self.updates, **stats}
                log.write(json.dumps(rec) + "\n")
                dt = max(train_s - prev_s, 1e-9)
                print(log_line(rec, cfg.log_every / dt, (env_steps - prev_env) / dt), flush=True)
                prev_s, prev_env = train_s, env_steps
                if ckpt_due(cfg, train_s, last_ckpt):
                    path = os.path.join(cfg.log_dir, "ckpt", f"{n_ckpt:04d}")
                    meta = {"it": it, "train_s": train_s, "wall_s": time.time() - self.t_launch, "env_steps": env_steps}
                    if vec is None:
                        save_ckpt(path, self.cL["avg"], self.cL["pi"], meta)
                    else:
                        self.thread(lambda v=vec, path=path, meta=meta: save_ckpt(path, self.host_tree(v[self.n_pi : 2 * self.n_pi]), self.host_tree(v[: self.n_pi]), meta))
                    last_ckpt, n_ckpt = train_s, n_ckpt + 1
                if train_s >= 60 * cfg.minutes:
                    break
        finally:
            self.stop.set()
            for th in self.threads:
                th.join()
        self.check()
        print(f"done: {it} iterations, {env_steps / 1e6:.1f}M steps, {train_s / 60:.2f} min, {n_learn * self.updates} policy updates", flush=True)
        self.lea.check(self.cL)


# ---------------------------------------------------------------------------------------------------------------- layout AL
def train_al(cfg, t_launch):
    """A training with the layout AL."""
    gc.enable()  # train.py has switched it off for the start
    devs = jax.devices()
    L = cfg.learners or len(devs) - 1
    assert cfg.layout == "AL", f"unknown layout {cfg.layout!r} (1GPU | AL | AWL)"
    assert 1 <= L <= len(devs) - 1, f"--layout AL with {L} learners needs {L + 1} GPUs, found {len(devs)}"
    devA, lea = devs[0], Learners(cfg, devs[1 : L + 1], math.ceil(cfg.pi_updates / (1 if cfg.pi_mean else L)))
    t_build = time.time()
    xs = XSoma(cfg)
    cA = xs.init(jax.random.PRNGKey(cfg.seed))  # the actor's state is the whole training state. Its policy is the one that acts
    cL, heights = lea.state(cA), jax.device_put(cA["env"].world.heights, lea.copies)
    jax.block_until_ready((cL, heights))  # before the actor's first program consumes the state that they come from
    print(f"[xsoma] {cfg.preset}, terrain x{cfg.terrain_scale}, {cfg.num_envs} environments | layout AL: actor {devA}, learners {', '.join(map(str, lea.devs))}", flush=True)

    message = actor_message(xs, L, lea.rounds)
    lea.shapes(*jax.eval_shape(message, cA)[1:])
    st = jax.eval_shape(lambda b, k, it: xs.sample_starts(b, k, heights, it), cA["buf"], cA["key"], cA["it"])
    unpack_starts = make_unpack({k: jax.ShapeDtypeStruct(st[k].shape[1:], st[k].dtype) for k in _start_keys(st)})
    unpack_rep = make_unpack(jax.eval_shape(lambda cr: message_state(cfg, cr, cr["wm_ok"], cr["wm_ok"]), cA))
    unpack_pi = make_unpack(jax.eval_shape(lambda p: p, cA["pi"]))
    pi_flat = jax.ShapeDtypeStruct((sum(x.size for x in jax.tree.leaves(cA["pi"])),), jnp.float32, sharding=SingleDeviceSharding(devA))
    t_c = time.time()
    lowered = {"collect": jax.jit(xs.collect_iter, donate_argnums=(0,)).lower(cA), "wm": jax.jit(xs.wm_iter, donate_argnums=(0,)).lower(cA),
               "message": jax.jit(message, donate_argnums=(0,)).lower(cA), "unpack": jax.jit(unpack_pi).lower(pi_flat),
               "learn": jax.jit(learner_program(xs, lea, unpack_starts, unpack_rep), donate_argnums=(0, 1, 2)).lower(cL, lea.starts, lea.rep, heights)}  # fmt: skip
    order = aot_cache.lpt_sort_lowered(lowered)
    progs = dict(zip(order, aot_cache.compile_all([lowered[k].compile for k in order], names=order)))
    print(f"[xsoma] build {t_c - t_build:.1f} s, compile {time.time() - t_c:.1f} s, {time.time() - t_launch:.1f} s since the start of the program", flush=True)
    if cfg.warm_learn:
        lea.first_call(progs["learn"], cL, heights)
    q_pi, q_msg = queue.Queue(), queue.Queue()  # policies to the actor, and the actor's messages and statistics

    def actor(cA):
        """The actor's thread. Iteration i acts with the policy of the learners' update i - 1."""
        try:
            for _ in range(cfg.warmup_steps):
                cA = progs["collect"](cA)
            i = 0
            while True:
                if i >= 2:
                    pi = q_pi.get()
                    if pi is STOP:
                        return
                    if pi is not None:
                        cA = {**cA, "pi": progs["unpack"](jax.device_put(pi.addressable_shards[0].data, devA))}
                cA = progs["wm"](progs["collect"](cA))
                cA, starts, rep = progs["message"](cA)
                msg = lea.send(starts, rep)
                q_msg.put((msg, jax.device_get((cA["ring"], cA["it"], cA["env_steps"])) if (i + 1) % cfg.log_every == 0 else None))
                i += 1
        except Exception as e:  # noqa: BLE001
            q_msg.put(e)

    def receive():
        got = q_msg.get()
        if isinstance(got, Exception):
            raise RuntimeError("the actor's thread failed") from got
        return got

    gc.collect()
    gc.freeze()  # otherwise Python's garbage collection stops the threads now and then
    log = open(os.path.join(cfg.log_dir, "log.jsonl"), "a", buffering=1)
    t0 = time.time()  # the training starts
    thread = threading.Thread(target=actor, args=(cA,), daemon=True)
    thread.start()
    del cA  # the thread consumes it
    msg, _ = receive()
    done, i, n_learn = [None], 1, 0  # per iteration since the last line of the log: the row of the learners' statistics, or None
    last_ckpt, n_ckpt, prev_s, prev_env = 0.0, 0, 0.0, 0.0
    while True:
        if i - 1 >= cfg.wm_only_iters:
            cL, pi = progs["learn"](cL, *msg, heights)
            done.append(n_learn % cfg.log_every)
            n_learn += 1
            q_pi.put(pi)
        else:
            done.append(None)
            q_pi.put(None)
        msg, got = receive()
        i += 1
        if got is None:
            continue
        ring, it, env_steps = got
        rows, ring_l = ring_rows(xs, ring), np.asarray(cL["ring"].addressable_shards[0].data)
        ls = [{**r["wm"], **r["pi"], **dict(zip(PI_STATS, np.zeros(len(PI_STATS)) if p is None else ring_l[p]))} for r, p in zip(rows, done)]
        done = []
        train_s, it, env_steps = time.time() - t0, int(it), float(env_steps)
        rec = {"it": it, "train_s": train_s, "wall_s": time.time() - t_launch, "env_steps": env_steps, "nonfinite": int(cL["nonfinite"]),
               **collect_stats([r["collect"] for r in rows], xs.sim.reward_names), **{k: float(np.mean([x[k] for x in ls])) for k in ls[0]}}  # fmt: skip
        log.write(json.dumps(rec) + "\n")
        dt = max(train_s - prev_s, 1e-9)
        print(log_line(rec, cfg.log_every / dt, (env_steps - prev_env) / dt), flush=True)
        prev_s, prev_env = train_s, env_steps
        if ckpt_due(cfg, train_s, last_ckpt):
            save_ckpt(os.path.join(cfg.log_dir, "ckpt", f"{n_ckpt:04d}"), cL["avg"], cL["pi"], {"it": it, "train_s": train_s, "wall_s": time.time() - t_launch, "env_steps": env_steps})
            last_ckpt, n_ckpt = train_s, n_ckpt + 1
        if train_s >= 60 * cfg.minutes:
            break
    q_pi.put(STOP)
    thread.join()  # GPU 0 is free after the actor's last iteration
    print(f"done: {it} iterations, {env_steps / 1e6:.1f}M steps, {train_s / 60:.2f} min", flush=True)
    lea.check(cL)


def run(cfg, t_launch):
    """Train with the layout AL or AWL, then evaluate the saved policies."""
    if cfg.layout == "AWL":
        AWL(cfg, t_launch).train()
    else:
        train_al(cfg, t_launch)
    if cfg.eval_n > 0:
        gc.collect()  # the evaluation needs the memory
        final_eval(cfg)
