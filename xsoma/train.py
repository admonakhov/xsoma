"""XSoma's training: a world model of the robot, and a policy trained by backpropagation through imagined rollouts in it, on Holosoma's
G1 velocity-tracking task.

One iteration:
  1. Collect one step of all environments into the replay buffer (sim.Sim). The policy acts with Gaussian noise, except in a share
     `det_share` of the environments.
  2. Fit the world model `wm_batches` times on windows of `wm_window` real transitions. It predicts a window open loop, from the window's
     first state and the PD targets that the robot received.
  3. Update the policy `pi_updates` times. Imagined rollouts start in replayed states and take `horizon` steps in the world model. The
     loss is the negative discounted sum of Holosoma's rewards along them plus a critic's value of the last state. The observations,
     rewards and terminations are the task's own functions of the imagined states, so the gradient flows through the world model, the
     policy and the reward. The critic is trained on the same imagined rollouts.

On one GPU, two compiled programs do all of this: `warm_chunk` runs the first iterations, which train only the world model, and
`iter_chunk` runs `log_every` full iterations. Each takes the whole training state and returns the new one with the statistics and the
policy, so the GPU never waits for Python. multi_gpu.py runs the same parts on two to four GPUs.

The file holds `Config` (every option is also a command-line flag), `XSoma` (the simulator, the networks and the programs) and `main`.
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import jax
import jax.numpy as jnp
import numpy as np

from . import buffer as rb
from . import fast, nets, optim, rollout, sym, task
from .rot import mat_to_quat, mm3, mv3, skew, yaw_mat
from .sim import Sim, SimCfg, unflatten
from .tailgen import LATE


@dataclasses.dataclass
class Config:
    """Every training option. Each one is also a command-line flag of the same name. The defaults are the preset v5."""

    # the task and the simulator (sim.SimCfg)
    robot: str = "g1"
    num_envs: int = 2048
    terrain: str = "mix"
    terrain_scale: float = 0.5  # Holosoma's terrain scale factor. Its own runs in MuJoCo Warp also use 0.5
    preset: str = "fast_sac"  # Holosoma's rewards and penalty curriculum: fast_sac (g1_29dof_fast_sac) | ppo (g1_29dof)
    torso_roll_cost: float = 0.0  # R1: weight on squared lateral tilt of the torso
    torso_roll_rate_cost: float = 0.0  # R1: weight on squared angular rate about the torso roll axis
    sole_friction: int = 1  # 1: the friction of the soles is randomized too (Holosoma's MuJoCo backends keep it at 0.8)
    random_start: int = 1  # 1: the first episodes start at a random step, so they don't all end at the same time
    stagger: int = 1  # 1: the episode after a fall has a random length, so later episodes don't all end at the same time either
    push_stagger: int = 1  # 1: the first push of an episode can come right after its start
    physics: str = "nabla"  # the simulator of the training: nabla (NablaEngine) | mjwarp (MuJoCo Warp). The evaluation always uses MuJoCo Warp
    nabla_cap_points: int = 2  # NablaEngine: contact points per capsule on the terrain
    njmax: int = 576  # MuJoCo Warp: constraint rows per environment
    nconmax: int = 96  # MuJoCo Warp: contacts per environment
    action_noise: float = 0.2702  # standard deviation of the noise on the collected actions
    det_share: float = 0.5  # share of the environments that act without noise
    buffer_steps: int = 50  # length of the replay buffer in steps of all environments
    # the start
    warmup_steps: int = 8  # steps that are collected before the first iteration
    wm_only_iters: int = 8  # first iterations, which train only the world model
    lib_start: int = 0  # 1: load the GPU libraries at the start of the program, before everything else (see lib_start)
    prime: int = 0  # above 0: run each program once on a copy of the training state before the training starts
    warm_learn: int = 0  # several GPUs: 1: run the learners' program once on zeros before the training starts
    first_calls: str = "off"  # several GPUs, layout AWL: parc: make the first call of each program during the warm-up steps, on zeros
    # the world model
    wm_hidden: str = "512,512"  # widths of the hidden layers
    wm_window: int = 6  # steps per window
    wm_batches: int = 2  # updates per iteration
    wm_batch: int = 1024  # windows per update
    wm_lr: float = 0.009
    wm_lr_end: float = 0.15  # the learning rate falls linearly to wm_lr x wm_lr_end,
    wm_decay_at: int = 50  # from this iteration on
    wm_decay_len: int = 60  # over this many iterations
    wm_mom: float = 0.85  # momentum of Muon on the hidden weight matrices
    wm_b2: float = 0.99  # Adam's beta2 on all other parameters
    wm_huber: float = 2.5  # above 0: pseudo-Huber loss with this delta, 0: squared error
    wm_step_gamma: float = 0.94  # discount of the loss over the steps of a window
    wm_gate: float = 2.0  # no policy update in an iteration in which the world model's loss exceeds wm_gate x its running average
    # the policy
    pi_hidden: str = "512,256,128"  # widths of the hidden layers
    horizon: int = 32  # steps per imagined rollout (20 ms each)
    imag_unroll: int = 32  # steps of the rollout per pass of the compiled loop. A full unroll is the fastest and compiles the longest
    pi_batch: int = 912  # imagined rollouts per update (with several learners: per learner)
    pi_updates: int = 1  # updates per iteration
    pi_lr: float = 0.0161
    pi_lr_warm: int = 4  # the learning rate rises over this many first updates,
    pi_lr_end: float = 0.01  # and falls to pi_lr x pi_lr_end along a cosine,
    pi_decay_at: int = 400  # from this iteration on
    pi_decay_len: int = 1200  # over this many iterations
    pi_mom: float = 0.8  # momentum of Muon on the hidden weight matrices
    pi_b1: float = 0.9  # Adam's betas on all other parameters
    pi_b2: float = 0.9
    pi_wd: float = 0.0005  # weight decay on the weight matrices
    pi_muon_in: int = 1  # 1: Muon on the first weight matrix too
    pi_white: float = 0.2  # above 0: Muon works in coordinates in which the past inputs of a layer are uncorrelated. The value is the damping
    pi_white_every: int = 10  # updates between two computations of these coordinates
    pi_white_mem: float = 0.98  # decay of the average over past inputs, per update
    pi_clip: float = 1.7  # largest norm of the gradient
    pi_gn_gate: float = 10.0  # skip an update if the norm of its gradient exceeds pi_gn_gate x the running average
    pi_sym_until: int = 400  # the policy is exactly left-right symmetric (sym.py) until this iteration. 0: always
    pi_ema: float = 0.9  # the policy that gets saved and evaluated is a moving average of the trained one with this decay
    pi_ema_warm: float = 5.0  # K above 0: the decay is at most (1 + t) / (K + t) after t updates
    pi_ema_end: float = 0.997  # above 0: the decay rises to this value
    pi_ema_ramp: int = 1500  # over this many updates
    # the return of the imagined rollouts
    gamma: float = 0.9912  # discount
    pi_gam: float = 1.025  # above 0 and without bellman_gamma: discount at the start, which moves to gamma with the penalty curriculum
    cmd_fresh: float = 0.4011  # share of the rollouts that start with a new command
    term_tau: float = 0.02  # width (m) of the sigmoid whose slope is the gradient of a termination. Its value stays exact
    pi_term_credit: float = 1.0  # a fall has the gradient of losing this much return
    track_dense: float = 1.0  # weight of the extra reward 1 - sqrt(1 + 4 error^2) for tracking the command, which fades with the penalty curriculum
    close_feet_st: float = 0.025  # weight of a smooth gradient for the reward term close_feet_xy, which has none
    close_feet_bw: float = 0.008  # width (m) of the sigmoid whose slope is this gradient
    close_feet_st_start: float = -1.0  # above 0: the weight starts here and moves to close_feet_st with the penalty curriculum
    late: str = "track_dense:0.5,close_feet_st:1.0"  # settings of the reward (tailgen.LATE) that move linearly to new values,
    sched_at: float = 250.0  # from this iteration on
    sched_len: float = 1.0  # over this many iterations. They are read once per block of log_every iterations
    rw_tracking_lin_vel: float = 1.0  # factors on the reward terms in the imagined rollouts (only with --late)
    rw_tracking_ang_vel: float = 1.0
    rw_ang_vel_xy: float = 1.0
    rw_orientation: float = 1.0
    rw_action_rate: float = 1.0
    rw_feet_phase: float = 1.0
    rw_pose: float = 1.0
    rw_close_feet_xy: float = 1.0
    rw_feet_ori: float = 1.0
    rw_alive: float = 1.0
    start_push: float = 0.25  # share of the rollouts that start with changed velocities of the pelvis and the joints, as after a push
    start_push_size: float = 1.0  # size of the change, in units of task.WRONG_SPEEDS
    start_push_at: int = 400  # from this iteration on
    # the critic
    critic: int = 1  # 1: add the critic's value of the last state to the return of a rollout
    critic_hidden: str = "256,128"  # widths of the hidden layers
    critic_w: float = 0.25  # weight of the critic's value
    critic_lr: float = 0.003
    critic_steps: int = 2  # updates per policy update
    critic_lam: float = 0.95  # lambda of the critic's targets
    critic_tau: float = 0.05  # above 0: the targets use a slowly moving copy of the critic with this update rate
    critic_v_min: float = -15.0  # range of the values
    critic_v_max: float = 90.0
    bellman_gamma: int = 1  # 1: the policy's return has the critic's discount gamma, 0: the discount of pi_gam
    # for a real robot (the presets sim2real1 and sim2real4)
    sim2real: int = 0  # 1: full terrain height, delays of 0 to 30 ms, motor limits, errors of the IMU and more randomization
    delay_max_substeps: int = 0  # above 0: actions arrive 0 to N physics steps of 5 ms late, 0: 0 or 1 policy step late, as in Holosoma
    speed_limit: int = 0  # 1: the largest torque of a motor falls with its speed
    w_action_jerk: float = 0.0  # below 0: weight of the squared second difference of the actions in the imagined rollouts
    cot_clip: float = 0.0  # above 0: the gradient of a rollout with respect to an action is at most this many times the typical one
    term_pen: float = 0.0  # above 0: penalty in the imagined rollouts for a body closer to the ground than term_pen_margin
    term_pen_margin: float = 0.08  # m
    s0_pert_imu: int = 0  # 1: the start states of the rollouts have the errors of an IMU and of leg odometry
    s0_imu_scale: float = 1.0  # size of these errors
    s0_odo_tol: float = 0.002  # soles within this distance (m) of the lowest one count as standing on the ground
    # several GPUs (multi_gpu.py)
    layout: str = "1GPU"  # 1GPU | AL (GPU 0 simulates and trains the world model) | AWL (GPU 0 simulates, GPU 1 trains the world model)
    learners: int = 0  # number of further GPUs, which train the policy. 0: all visible ones
    one_update: int = 0  # AWL with pi_mean: 1: the learners make the policy update of one GPU together, exactly once per iteration.
    #                      2: the same, but no GPU waits for another one
    pi_mean: int = 0  # 1: one update with the average gradient of the learners, 0: one update per learner, one after the other
    pi_ahead: float = 0.0  # above 0: a learner takes its gradient at the policy that the updates before its own will probably give (1: the full step)
    awl_rounds: int = 1  # AWL without one_update: rounds of updates per iteration
    # the run
    minutes: float = 0.93  # length of the training. The start of the program doesn't count here
    log_every: int = 10  # iterations per line of the log. A policy can only be saved at these iterations
    ckpt_minutes: float = 1.0  # time between two saved policies
    ckpt_later: float = 0.0  # above 0: time between two saved policies after the first minute
    eval_n: int = 2048  # above 0: evaluate all saved policies with this many episodes after the training (evaluate.py)
    eval_scale: float = 0.5  # terrain scale of the evaluation
    eval_sole_friction: int = 0  # 1: the evaluation randomizes the friction of the soles too
    seed: int = 0  # the terrain has the seed 42 + seed
    log_dir: str = "runs/xsoma"
    jax_cache: str = "~/.cache/xsoma/jax"  # folder of the compiled programs ("" for none)
    xla_flags: str = "auto"  # more XLA flags, separated by commas. auto: the fastest known ones for this GPU


# The loss of the world model measures the error of each state dimension in units of its typical change per step, but at least in units of
# these floors: position, rotation, linear and angular velocity (3 values each). XSoma.__init__ adds the floors of q and qd.
ERR_FLOOR = ((3, 3e-3), (3, 5e-3), (3, 2e-2), (3, 5e-2))


def widths(s: str):
    """The widths of the hidden layers: "512,512" gives (512, 512)."""
    return tuple(int(x) for x in s.split(","))


def share_programs():
    """Leave the PCIe layout of the machine out of the names of stored programs, so that machines with the same GPU can share them.
    XSOMA_CROSS_NODE_CACHE=0 turns this off. A run with several JAX processes keeps JAX's own names."""
    several = any(int(n) > 1 for k in ("JAX_PROCESS_COUNT", "SLURM_NTASKS", "OMPI_COMM_WORLD_SIZE", "PMI_SIZE") if (n := os.environ.get(k, "")).isdigit())
    if os.environ.get("XSOMA_CROSS_NODE_CACHE", "1") == "0" or several:
        return
    from jax._src import cache_key

    cache_key._hash_accelerator_config = lambda hash_obj, accelerators, *more: cache_key._hash_devices(hash_obj, accelerators)


def set_jax(folder: str = ""):
    """JAX's settings: matrix products in bf16, and the folder of the compiled programs, one per type of GPU."""
    jax.config.update("jax_default_matmul_precision", "bfloat16")
    share_programs()
    if not folder:
        return
    if folder == Config.jax_cache:
        folder = os.environ.get("JAX_COMPILATION_CACHE_DIR") or "_".join(filter(None, [folder, os.environ.get("XSOMA_GPU_ARCH_TAG")]))
    folder = "_".join(filter(None, [folder, os.environ.get("XSOMA_XLA_DESC_TAG")]))
    jax.config.update("jax_compilation_cache_dir", os.path.expanduser(folder))
    jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
    jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
    # XLA stores the results of testing its own kernels, but not the kernels: another type of GPU could load them
    jax.config.update("jax_persistent_cache_enable_xla_caches", "xla_gpu_per_fusion_autotune_cache_dir")


def no_world(fn):
    """The program `fn` with the constant World as an argument of its own, so that it isn't copied. `with_world` is the host's side."""

    def run(carry, world):
        out, st = fn({**carry, "env": carry["env"]._replace(world=world)})
        return {**out, "env": out["env"]._replace(world=None)}, st

    return run


def with_world(prog):
    """Call a compiled `no_world` program with the whole training state."""

    def call(carry):
        e = carry["env"]
        out, st = prog({**carry, "env": e._replace(world=None)}, e.world)
        out["env"] = out["env"]._replace(world=e.world)
        return out, st

    return call


RING_W = 64  # float32 values per program and iteration in the ring of statistics
RING_SLOT = {"collect": 0, "wm": 1, "pi": 2}  # the row of each part of an iteration


def ring_rows(xs, ring, names=("collect", "wm", "pi")):
    """The statistics in a ring (log_every, parts, RING_W): one dict per iteration with the statistics of each part under its name."""
    out = []
    for i in range(ring.shape[0]):
        row = {}
        for name in names:
            tdef, spec = xs.stat_spec[name]
            vals, j = [], 0
            for shape in spec:
                n = int(np.prod(shape))
                vals.append(ring[i, RING_SLOT[name], j : j + n].reshape(shape))
                j += n
            row[name] = jax.tree.unflatten(tdef, vals)
        out.append(row)
    return out


def late_ends(c):
    """{setting: its last value} of --late."""
    ends = {k: float(v) for k, v in (x.split(":") for x in c.late.split(",") if x)}
    assert set(ends) <= set(LATE), f"--late takes {LATE}"
    return ends


class LiveCfg:
    """The options, some of them numbers of the running program."""

    def __init__(self, cfg, live):
        self.__dict__.update(_cfg=cfg, _live=live)

    def __getattr__(self, k):
        return self._live[k] if k in self._live else getattr(self._cfg, k)


def with_late(fn):
    """A program in which the settings of --late have their value at the program's first iteration."""

    def run(self, carry, *args):
        ends, live = late_ends(self.cfg0), {}
        if not ends:
            return fn(self, carry, *args)
        for k, v in ends.items():
            u = jnp.clip((carry["it"] - self.cfg0.sched_at) / max(self.cfg0.sched_len, 1.0), 0.0, 1.0)
            live[k] = getattr(self.cfg0, k) + (v - getattr(self.cfg0, k)) * u
        self.cfg = LiveCfg(self.cfg0, live)
        try:
            return fn(self, carry, *args)
        finally:
            self.cfg = self.cfg0

    return run


class XSoma:
    """The simulator, the networks and the programs. The whole training state is one pytree, the `carry` (see `init`): the simulator's
    state, the replay buffer, the networks with the state of their optimizers, and a few counters and averages. Every program takes the
    carry and returns the new one."""

    def __init__(self, cfg: Config):
        self.cfg = self.cfg0 = c = cfg  # while a program with --late is traced, some options in cfg are numbers of the program. Those in cfg0 are always constants
        set_jax(c.jax_cache)
        more = dict(gain_scale=(0.85, 1.15), friction_range=(0.4, 1.25), mass_scale=(0.88, 1.15)) if c.sim2real else {}
        self.sim = Sim(SimCfg(robot=c.robot, num_envs=c.num_envs, terrain=c.terrain, terrain_scale=c.terrain_scale, preset=c.preset, sole_friction=bool(c.sole_friction),
                              torso_roll_cost=c.torso_roll_cost, torso_roll_rate_cost=c.torso_roll_rate_cost,
                              random_start=bool(c.random_start), stagger=bool(c.stagger), push_stagger=c.push_stagger, seed=42 + c.seed,
                              njmax=c.njmax, nconmax=c.nconmax, physics=c.physics, nabla_cap_points=c.nabla_cap_points,
                              delay_max_substeps=c.delay_max_substeps, speed_limit=c.speed_limit,
                              track_prev2=(c.delay_max_substeps > task.DECIMATION) or (c.w_action_jerk != 0.0), **more))  # fmt: skip
        self.J = J = self.sim.robot.joints
        self.sym = None  # the mirror maps (sym.py)
        self.stat_spec = {}  # the tree and the shapes of the statistics of each part of an iteration, noted while it is traced
        self.n_soles = len(self.sim.sole_radius)  # number of points on the soles
        self.err_floor = np.concatenate([np.full((n,), v, np.float32) for n, v in ERR_FLOOR] + [np.full((J,), 3e-3, np.float32), np.full((J,), 5e-2, np.float32)])

    # ------------------------------------------------------------------ state
    def init(self, key):
        c, J = self.cfg, self.J
        ks = jax.random.split(key, 4)  # keys of the simulator, the policy, the world model and the training
        env = self.sim.init(ks[0])
        # the shapes of the record of a step, without running one
        rec_t = jax.eval_shape(lambda s: self.record(s, *self.sim.step(s, jnp.zeros((c.num_envs, J))))[0], env)
        rec_t = rb.flatten({**rec_t, "ok": jax.ShapeDtypeStruct((c.num_envs,), jnp.float32)})
        self.xi_dim = rec_t["xi"].shape[-1]
        self.wm_in = (13 + 2 * J) + self.n_soles + J + self.xi_dim  # state without position and heading, heights of the soles, PD errors, dynamics context
        pi = nets.pi_init(ks[1], self.sim.robot.actor_dim, J, hidden=widths(c.pi_hidden))
        if self.sym is None:
            self.sym = sym.build(self)
            sym.check(self, self.sym)
        pi = sym.tie_init(pi, self.sym["pi"])
        # wm: the network, wm_b: its normalizers. It has 12 + 2 J outputs: the changes of position, rotation, v, w (3 each), q and qd
        wm, wm_b = nets.wm_init(ks[2], self.wm_in, 12 + 2 * J, widths(c.wm_hidden))
        wm = {"net": sym.tie_init(wm["net"], self.sym["wm"])}
        # True: Muon trains this array, False: Adam
        self.pi_mask, self.wm_mask = nets.muon_mask(pi, c.pi_muon_in), {"net": nets.muon_mask(wm["net"])}
        # avg: the averaged policy, which gets saved. wm_ema, gn_ema: the averages of wm_gate and pi_gn_gate. wm_ok: whether the world model's
        # loss allows policy updates in this iteration. nonfinite: number of policy gradients that were not finite
        carry = {"env": env, "buf": rb.init(c.buffer_steps, {k: jnp.zeros(v.shape, v.dtype) for k, v in rec_t.items()}),
                 "pi": pi, "avg": jax.tree.map(jnp.copy, pi), "wm": wm, "wm_b": wm_b,
                 "opt_pi": optim.init(pi, self.pi_mask), "opt_wm": optim.init(wm, self.wm_mask),
                 "key": ks[3], "it": jnp.zeros((), jnp.int32), "env_steps": jnp.zeros((), jnp.float32), "nonfinite": jnp.zeros((), jnp.int32),
                 "wm_ema": jnp.zeros((), jnp.float32), "gn_ema": jnp.zeros((), jnp.float32), "wm_ok": jnp.ones((), bool)}  # fmt: skip
        if c.pi_white:
            carry["white_pi"] = optim.white_init(pi, self.pi_mask)
        if c.critic:
            self.critic_in = 13 + 3 * J + 7  # rollout.critic_features
            critic, critic_b = nets.critic_init(jax.random.fold_in(ks[2], 19), self.critic_in, hidden=widths(c.critic_hidden), v_min=c.critic_v_min, v_max=c.critic_v_max)
            critic = {"net": sym.tie_init(critic["net"], self.sym["critic"])}
            self.critic_mask = jax.tree.map(lambda _: False, critic)
            carry.update(critic=critic, critic_b=critic_b, opt_v=optim.init(critic, self.critic_mask))
            if c.critic_tau > 0.0:
                carry["critic_t"] = jax.tree.map(jnp.copy, critic)
        carry["ring"] = jnp.zeros((c.log_every, len(RING_SLOT), RING_W), jnp.float32)
        # weakly typed numbers would change their type in the first program and make JAX compile it again
        strong = lambda x: jnp.asarray(x, dtype=x.dtype) if isinstance(x, jax.Array) and x.weak_type else x  # noqa: E731
        return jax.tree.map(strong, carry)

    def ring_out(self, name, carry, stats, it):
        """Write the statistics of a part of iteration `it` into the carry's ring, which Python reads once per line of the log (ring_rows)."""
        leaves, tdef = jax.tree.flatten(stats)
        self.stat_spec[name] = (tdef, [x.shape for x in leaves])
        v = jnp.concatenate([jnp.ravel(x).astype(jnp.float32) for x in leaves])
        assert v.size <= RING_W, f"{name}: {v.size} statistics values, the ring holds {RING_W}"
        return {**carry, "ring": carry["ring"].at[it % self.cfg.log_every, RING_SLOT[name], : v.size].set(v)}

    # ------------------------------------------------------------------ collection
    def record(self, s, s1, tr):
        """The record of a step in the replay buffer. The state before the step and the task's variables make a start of an imagined rollout.
        The states before and after the step, the PD target and the dynamics context xi make a transition for the world model."""
        rec = {"s_qpos": tr.qpos, "s_qvel": tr.qvel, "s1_qpos": tr.qpos1, "s1_qvel": tr.qvel1, "target": tr.target, "xi": self.sim.context(s),
               "a_last": s.a_last, "cmd": s.cmd, "phase": s.phase, "t": s.t, "freq": s.freq, "offset": s.offset, "delay": s.delay,
               "done": (tr.terminated | tr.truncated).astype(jnp.float32), "term": tr.terminated.astype(jnp.float32), "r": tr.reward}  # fmt: skip
        if s.a_prev2 is not None:
            rec["a_prev2"] = s.a_prev2
        return rec, tr.stats

    def ingest(self, carry, flat):
        """Add a step of all environments to the replay buffer and to the normalizers of the world model."""
        rec, heights = rb.nest(flat), carry["env"].world.heights
        S0, S1 = unflatten(rec["s_qpos"], rec["s_qvel"]), unflatten(rec["s1_qpos"], rec["s1_qvel"])
        v0 = self.sim.view_state(S0, heights)
        wb, ok = carry["wm_b"], rec["ok"] > 0
        upd = lambda st, x: nets.rn_update(st, x, weights=ok)  # noqa: E731
        wm_b = {"in_norm": upd(wb["in_norm"], nets.wm_inputs(S0, v0.height, v0.soles, self.sim.robot.target_q(rec["target"]), rec["xi"])),
                "out_norm": upd(wb["out_norm"], nets.wm_targets(S0, S1, task.DT)), "inc_norm": upd(wb["inc_norm"], nets.increments(S0, S1))}  # fmt: skip
        wm_b = {"in_norm": sym.rn(wm_b["in_norm"], self.sym["wm_in"]), "out_norm": sym.rn(wm_b["out_norm"], self.sym["wm_out"]),
                "inc_norm": sym.rn(wm_b["inc_norm"], self.sym["wm_out"])}  # fmt: skip
        return {**carry, "buf": rb.add(carry["buf"], flat), "wm_b": wm_b, "env_steps": carry["env_steps"] + self.cfg.num_envs}

    def collect_step(self, carry, key):
        """One step of all environments with the current policy."""
        c = self.cfg
        s = carry["env"]
        noisy = (jnp.arange(c.num_envs) * c.det_share) % 1.0 >= c.det_share  # the environments without noise are spread over the terrain
        a = nets.pi_apply(carry["pi"], s.obs) + jnp.where(noisy, jnp.float32(c.action_noise), 0.0)[:, None] * jax.random.normal(key, (c.num_envs, self.J))
        s1, tr = self.sim.step(s, a)
        rec, stats = self.record(s, s1, tr)
        flat = rb.sanitize(rb.flatten(rec))
        flat["ok"] = flat["ok"] * (1 - tr.diverged.astype(jnp.float32))  # after a failure of the simulator, the transition is wrong
        stats = {**stats, "nonfinite_env": 1 - flat["ok"].mean()}
        return self.ingest({**carry, "env": s1}, flat), stats

    # ------------------------------------------------------------------ world model
    def wm_loss(self, wm, taps, wm_b, w, heights):
        """The loss of the world model on the windows w. The error of each state dimension counts in units of its typical change per step (at
        least its floor), and the loss is the mean over dimensions and windows and the sum over the valid steps of a window. Also returns the
        error at the last step of each window and the inputs of the layers (fast.dense)."""
        c = self.cfg
        S_hat, ins = rollout.wm_rollout(self, wm, wm_b, unflatten(w["s_qpos"][:, 0], w["s_qvel"][:, 0]), w["target"], w["xi"], heights, taps)
        S_true = unflatten(w["s1_qpos"], w["s1_qvel"])
        std = jnp.maximum(nets.rn_std(wm_b["inc_norm"], 1e-4), self.err_floor)
        en = nets.state_error(S_hat, S_true) / std
        if c.wm_huber > 0.0:
            hd = float(c.wm_huber)
            e = (hd * hd * (jnp.sqrt(1.0 + (en / hd) ** 2) - 1.0)).mean(-1)
        else:
            e = (en**2).mean(-1)
        wm_w = w["mask"]
        if c.wm_step_gamma != 1.0:
            K = wm_w.shape[1]
            sw = jnp.asarray(c.wm_step_gamma, jnp.float32) ** jnp.arange(K, dtype=jnp.float32)
            sw = sw * (jnp.float32(K) / jnp.maximum(sw.sum(), 1e-6))  # the weights have the mean 1
            wm_w = wm_w * sw[None, :]
        return (e * wm_w).sum() / wm_w.shape[0], (e[:, -1], ins)

    def wm_grad(self, wm, wm_b, w, heights):
        """((loss, error at the last step), gradient) of wm_loss. The gradients of the weights and biases are one matrix product per layer
        over all steps of the windows (fast.deferred_grads)."""
        B, K = w["target"].shape[:2]
        taps = [jnp.zeros((K, B, layer["b"].shape[0]), fast.BF16) for layer in wm["net"]]
        (loss, (e_last, ins)), (g, dt) = jax.value_and_grad(self.wm_loss, argnums=(0, 1), has_aux=True)(wm, taps, wm_b, w, heights)
        return (loss, e_last), {**g, "net": [{**gl, **d} for gl, d in zip(g["net"], fast.deferred_grads(ins, dt))]}

    def wm_lr_now(self, it):
        """The world model's learning rate at iteration `it`."""
        c = self.cfg
        x = jnp.clip((it - c.wm_decay_at).astype(jnp.float32) / max(c.wm_decay_len, 1), 0.0, 1.0)
        return c.wm_lr * (1.0 + (c.wm_lr_end - 1.0) * x)

    def wm_update(self, carry, key):
        """One update of the world model. The statistics are the loss per step and the error at the last step of the windows."""
        c = self.cfg
        w = rb.sample_windows(carry["buf"], key, c.wm_batch, c.wm_window)
        (loss, e_last), grads = self.wm_grad(carry["wm"], carry["wm_b"], w, carry["env"].world.heights)
        grads = {"net": sym.proj(grads["net"], self.sym["wm"])}
        grads, _ = optim.clip_by_global_norm(grads, 1.0)
        wm, opt = optim.step(carry["wm"], grads, carry["opt_wm"], self.wm_mask, self.wm_lr_now(carry["it"]), betas=(0.9, c.wm_b2), momentum=c.wm_mom, sym_block=True)
        m = w["mask"][:, -1]
        return {**carry, "wm": wm, "opt_wm": opt}, {"wm": loss / c.wm_window, "wm8": (e_last * m).sum() / jnp.maximum(m.sum(), 1)}

    # ------------------------------------------------------------------ policy
    def pi_lr_now(self, it):
        """The policy's learning rate at iteration `it`."""
        c = self.cfg
        lr = c.pi_lr
        if c.pi_lr_warm > 0:
            lr = lr * jnp.clip((it - c.wm_only_iters + 1).astype(jnp.float32) / c.pi_lr_warm, 0.0, 1.0)
        prog = jnp.clip((it - c.pi_decay_at).astype(jnp.float32) / max(c.pi_decay_len, 1), 0.0, 1.0)
        return lr * (c.pi_lr_end + 0.5 * (1.0 - c.pi_lr_end) * (1.0 + jnp.cos(jnp.float32(np.pi) * prog)))

    def pi_lr_step(self, t):
        """The policy's learning rate after t updates, for learners on other GPUs, which don't know the iteration."""
        return self.pi_lr_now(self.cfg.wm_only_iters + t // max(self.cfg.pi_updates, 1))

    def apply_s0_pert_imu(self, start, heights, key):
        """Start states with the errors that a robot's own estimate of its state has: an offset and noise of the measured gravity and angular
        velocity, noise of the joint positions and velocities, and the pelvis velocity and height that follow from the standing feet. The
        horizontal position and the heading stay the same."""
        c = self.cfg
        p, R, v, w_world, q, qd = unflatten(start["s_qpos"], start["s_qvel"])
        w_b = start["s_qvel"][..., 3:6]
        n = q.shape[0]
        kb1, kb2, kn1, kn2, kq, kqd = jax.random.split(key, 7)[:6]
        sc = jnp.float32(c.s0_imu_scale)
        gb = jax.random.uniform(kb1, (n, 3), minval=-0.03 * sc, maxval=0.03 * sc)
        wb = jax.random.uniform(kb2, (n, 3), minval=-0.03 * sc, maxval=0.03 * sc)
        gn = 0.02 * sc * jax.random.normal(kn1, (n, 3))
        wn = 0.05 * sc * jax.random.normal(kn2, (n, 3))
        dq_n = jax.random.uniform(kq, q.shape, minval=-0.01 * sc, maxval=0.01 * sc)
        dqd_n = jax.random.uniform(kqd, qd.shape, minval=-0.1 * sc, maxval=0.1 * sc)
        g_pert = task.projected_gravity(R) + gb + gn
        g_pert = g_pert / jnp.maximum(jnp.linalg.norm(g_pert, axis=-1, keepdims=True), 1e-8)
        pitch = jnp.arcsin(jnp.clip(g_pert[:, 0], -1.0, 1.0))
        roll = jnp.arctan2(-g_pert[:, 1], -g_pert[:, 2])
        cp, sp, cr, sr = jnp.cos(pitch), jnp.sin(pitch), jnp.cos(roll), jnp.sin(roll)
        o, z = jnp.ones_like(cp), jnp.zeros_like(cp)
        Ry = jnp.stack([jnp.stack([cp, z, sp], -1), jnp.stack([z, o, z], -1), jnp.stack([-sp, z, cp], -1)], -2)
        Rx = jnp.stack([jnp.stack([o, z, z], -1), jnp.stack([z, cr, -sr], -1), jnp.stack([z, sr, cr], -1)], -2)
        R_pert = mm3(yaw_mat(R), mm3(Ry, Rx))
        w_pert_b = w_b + wb + wn
        q_pert = q + dq_n
        qd_pert = qd + dqd_n
        w_pert_world = mv3(R_pert, w_pert_b)

        def _sole_clr_dpts(p_, R_, ww_, q_, qd_):
            def pts(pa, Ra, qa):
                P, Rs = self.sim.kin.forward(pa, Ra, qa)
                return P[..., self.sim.sole_frame, :] + mv3(Rs[..., self.sim.sole_frame, :, :], self.sim.sole_local)

            pts_p, dpts = jax.jvp(pts, (p_, R_, q_), (jnp.zeros_like(p_), mm3(skew(ww_), R_), qd_))
            clr = pts_p[..., 2] - self.sim.sole_radius - self.sim.height(heights, pts_p[..., 0], pts_p[..., 1])
            return clr, dpts

        clr0, dpts0 = _sole_clr_dpts(p, R, w_world, q, qd)
        clr1, dpts1 = _sole_clr_dpts(p, R_pert, w_pert_world, q_pert, qd_pert)
        cmin0, cmin1 = clr0.min(-1), clr1.min(-1)
        mask = (clr1 <= cmin1[:, None] + jnp.float32(c.s0_odo_tol)).astype(jnp.float32)
        den = jnp.maximum(mask.sum(-1, keepdims=True), 1.0)
        dv = -((dpts1 - dpts0) * mask[..., None]).sum(-2) / den
        p_new = p.at[:, 2].add(cmin0 - cmin1)
        v_new = v + dv
        qp_new = jnp.concatenate((p_new, mat_to_quat(R_pert), q_pert), -1)
        qv_new = jnp.concatenate((v_new, w_pert_b, qd_pert), -1)
        return {**start, "s_qpos": qp_new, "s_qvel": qv_new}

    def sample_starts(self, buf, key, heights, it):
        """The start states of the imagined rollouts: replayed states with the task's variables. A share of them gets a new command and gait
        frequency, because in the task a new command can come in any state."""
        c, B = self.cfg, self.cfg.pi_batch
        k_s, k_u, k_c = jax.random.split(key, 3)
        start = rb.nest(rb.sample_starts(buf, k_s, B))
        if c.s0_pert_imu:
            start = self.apply_s0_pert_imu(start, heights, jax.random.fold_in(k_s, 313))
        if c.start_push > 0.0:
            k_w, k_v = jax.random.split(jax.random.fold_in(k_s, 51))
            on = jax.random.uniform(k_w, (B, 1)) < (jnp.where(it >= c.start_push_at, c.start_push, 0.0) if c.start_push_at else c.start_push)
            start["s_qvel"] = start["s_qvel"] + on * c.start_push_size * task.wrong_speeds(k_v, B, self.J)
        cmd, freq = task.sample_commands(k_c, B, self.sim.robot)
        fresh = jax.random.uniform(k_u, (B,)) < c.cmd_fresh
        start["cmd"] = jnp.where(fresh[:, None], cmd, start["cmd"])
        start["freq"] = jnp.where(fresh, freq, start["freq"])
        start["phase"] = jnp.where(fresh[:, None], task.gait_phase(start["t"], start["freq"], start["offset"], start["cmd"]), start["phase"])
        return start

    def imagine_grad(self, pi, wm, wm_b, start, keys, scale, heights, it, critic=None, critic_b=None):
        """((loss, statistics[, the critic's data]), gradient) of the policy update. Until iteration pi_sym_until, the gradient is projected
        onto the policies that are left-right symmetric."""
        out, g = fast.imagine_grad(self, pi, wm, wm_b, start, keys, scale, heights, critic=critic, critic_b=critic_b)
        gp, n = sym.proj(g, self.sym["pi"]), self.cfg.pi_sym_until
        return out, gp if n <= 0 else jax.tree.map(lambda x, y: jnp.where(it < n, x, y), gp, g)

    def critic_update(self, critic, critic_b, opt_v, crit_data, ok, pmean_fn=None, n_devices: int = 1, critic_t=None):
        """Update the critic on the imagined rollouts (X_all, r, d): its inputs at all steps, the rewards and the terminations. The targets are
        TD(lambda) returns, the loss is the cross entropy between distributions over bins (nets.hl_gauss_targets). pmean_fn: the average over
        the n_devices learners that share the rollouts."""
        c = self.cfg
        X_all, r, d = crit_data
        xf = X_all.reshape(-1, X_all.shape[-1]).astype(jnp.float32)
        if pmean_fn is None:
            norm = nets.rn_update(critic_b["norm"], xf)
        else:
            st = critic_b["norm"]
            n_tot = jnp.float32(xf.shape[0] * n_devices)
            m = pmean_fn(xf.mean(0))
            v = pmean_fn(((xf - m) ** 2).mean(0))
            cnt = st["count"]
            tot = cnt + n_tot
            delta = m - st["mean"]
            mean = st["mean"] + delta * n_tot / tot
            var = (st["var"] * cnt + v * n_tot + delta**2 * cnt * n_tot / tot) / tot
            live = (cnt < 2e8) & jnp.all(jnp.isfinite(mean)) & jnp.all(jnp.isfinite(var))
            norm = {"mean": jnp.where(live, mean, st["mean"]), "var": jnp.where(live, var, st["var"]), "count": jnp.where(live, tot, cnt)}
        norm = sym.rn(norm, self.sym["critic_in"])
        cb_new = {"norm": jax.tree.map(lambda a, b: jnp.where(ok, a, b), norm, critic_b["norm"])}
        v_net_t = critic_t if critic_t is not None else critic
        V_all = jax.lax.stop_gradient(nets.critic_value(v_net_t, cb_new, X_all, c.critic_v_min, c.critic_v_max))
        cont = 1.0 - d
        delta = r + jnp.float32(c.gamma) * cont * V_all[1:] - V_all[:-1]

        # the usual backward recurrence over the steps, as one matrix product
        n = r.shape[0]
        k = jnp.arange(n)
        pw = jnp.where(k[None] >= k[:, None], jnp.float32(c.gamma * c.critic_lam) ** (k[None] - k[:, None]).astype(jnp.float32), 0.0)
        before = jnp.concatenate([jnp.ones_like(cont[:1]), jnp.cumprod(cont, axis=0)[:-1]], axis=0)
        adv = pw @ (before * delta)
        targets = jnp.clip(jax.lax.stop_gradient(adv + V_all[:-1]), c.critic_v_min, c.critic_v_max)
        Xf, Yf = X_all[:-1].reshape(-1, X_all.shape[-1]), targets.reshape(-1)
        alive_m = jnp.cumprod(1.0 - d, axis=0)
        ab_m = jnp.concatenate([jnp.ones_like(alive_m[:1]), alive_m[:-1]], axis=0).reshape(-1)

        def c_step(cr, ov):
            g = jax.grad(lambda p: nets.critic_hlg_loss(p, cb_new, Xf, Yf, c.critic_v_min, c.critic_v_max, weights=ab_m))(cr)
            if pmean_fn is not None:
                g = pmean_fn(g)
            g = {"net": sym.proj(g["net"], self.sym["critic"])}
            g, _ = optim.clip_by_global_norm(g, 1.0)
            return optim.step(cr, g, ov, self.critic_mask, c.critic_lr, betas=(0.9, 0.99), ok=ok)

        critic_new, opt_v_new = critic, opt_v
        for _ in range(max(c.critic_steps, 1)):
            critic_new, opt_v_new = c_step(critic_new, opt_v_new)
        if critic_t is not None:
            tau = jnp.float32(c.critic_tau)
            critic_t_new = jax.tree.map(lambda t_, p_: jnp.where(ok, (1.0 - tau) * t_ + tau * p_, t_), critic_t, critic_new)
            return critic_new, cb_new, opt_v_new, critic_t_new
        return critic_new, cb_new, opt_v_new

    def imag_gam(self, scale):
        """The discount of the imagined rewards: pi_gam at the start, gamma once the penalty curriculum has reached its end."""
        c = self.cfg
        if c.pi_gam <= 0.0:
            return c.gamma
        cur = self.sim.curriculum_cfg
        return c.gamma + jnp.clip((cur.max - scale) / max(cur.max - cur.initial, 1e-6), 0.0, 1.0) * (c.pi_gam - c.gamma)

    def ema_decay(self, t):
        """The decay of the averaged policy after t updates."""
        c = self.cfg
        base = c.pi_ema
        if c.pi_ema_end > 0.0 and c.pi_ema_ramp > 0:
            u = jnp.clip(t.astype(jnp.float32) / max(c.pi_ema_ramp, 1), 0.0, 1.0)
            base = c.pi_ema + (c.pi_ema_end - c.pi_ema) * u
        if c.pi_ema_warm <= 0:
            return base
        tf = t.astype(jnp.float32)
        return jnp.minimum(base, (1.0 + tf) / (c.pi_ema_warm + tf))

    def policy_update(self, carry, start, key, mean=None, learners=1):
        """One update of the policy, and of the critic on the same rollouts. Nothing changes if the norm of the gradient isn't finite or exceeds
        pi_gn_gate times its running average. mean: the average over the learners that share the rollouts of the update."""
        c = self.cfg
        env = carry["env"]
        out, grads = self.imagine_grad(carry["pi"], carry["wm"], carry["wm_b"], start, jax.random.split(key, c.horizon), env.scale, env.world.heights, carry["it"],
                                       critic=carry.get("critic"), critic_b=carry.get("critic_b"))
        aux, white, new = out[1], None, {}
        if c.pi_white:
            aux = dict(aux)
            new["white_pi"] = optim.white_step(carry["white_pi"], aux.pop("ins"), self.pi_mask, carry["opt_pi"]["t"], c.pi_white, c.pi_white_every, c.pi_white_mem, mean=mean or (lambda x: x),
                                               maps=self.sym["pi"], tied=None if c.pi_sym_until <= 0 else carry["it"] < c.pi_sym_until)
            white = [{k: W if k == "w" and m["w"] else None for k in m} for m, W in zip(self.pi_mask, new["white_pi"]["winv"])]
        if mean is not None:
            grads, aux = mean((grads, aux))
        grads, gn = optim.clip_by_global_norm(grads, c.pi_clip)  # gn: the norm before
        finite = jnp.isfinite(gn)
        first = carry["gn_ema"] <= 0
        ok = finite & (first | (c.pi_gn_gate <= 0) | (gn < c.pi_gn_gate * carry["gn_ema"]))
        # after a skipped update, the average grows by 1 %, so a lasting rise is accepted in the end
        gn_ema = jnp.where(ok, jnp.where(first, gn, 0.98 * carry["gn_ema"] + 0.02 * gn), 1.01 * carry["gn_ema"])
        grads = jax.tree.map(lambda g: jnp.where(ok, g, 0.0), grads)
        pi, opt_pi = optim.step(carry["pi"], grads, carry["opt_pi"], self.pi_mask, self.pi_lr_now(carry["it"]), betas=(c.pi_b1, c.pi_b2), momentum=c.pi_mom,
                                ok=ok, sym_block=c.pi_sym_until == 0, white=white, wd=c.pi_wd)
        # the average starts as a copy of the policy after its first update
        avg = optim.ema(carry["avg"], pi, self.ema_decay(opt_pi["t"]), carry["it"] == c.wm_only_iters)
        stats = {**aux, "gn": gn, "gn_gated": (finite & ~ok).astype(jnp.float32)}
        res = {"pi": pi, "opt_pi": opt_pi, "avg": avg, "gn_ema": gn_ema, "nonfinite": carry["nonfinite"] + (~finite).astype(jnp.int32), **new}
        if c.critic:
            if c.critic_tau > 0.0:
                cr, cb, ov, ct = self.critic_update(carry["critic"], carry["critic_b"], carry["opt_v"], out[2], ok, pmean_fn=mean, n_devices=learners, critic_t=carry["critic_t"])
                res.update(critic=cr, critic_b=cb, opt_v=ov, critic_t=ct)
            else:
                cr, cb, ov = self.critic_update(carry["critic"], carry["critic_b"], carry["opt_v"], out[2], ok, pmean_fn=mean, n_devices=learners)
                res.update(critic=cr, critic_b=cb, opt_v=ov)
        return res, stats

    shared_update = with_late(policy_update)  # for multi_gpu.py: a program of its own, so --late counts from its iteration

    # ------------------------------------------------------------------ the parts of an iteration and the programs
    def collect_iter(self, carry):
        """Collect one step of all environments."""
        key, k_c = jax.random.split(carry["key"])
        carry, st = jax.lax.scan(self.collect_step, {**carry, "key": key}, jax.random.split(k_c, 1), unroll=True)
        summed = ("done", "terminated", "len_sum", "rew_sums", "pushes", "diverged")
        return self.ring_out("collect", carry, {k: (v.sum(0) if k in summed else v.mean(0)) for k, v in st.items()}, carry["it"])

    def wm_iter(self, carry):
        """Update the world model wm_batches times. If its loss has jumped, wm_ok stops the policy updates of this iteration."""
        c = self.cfg
        key, k_w = jax.random.split(carry["key"])
        ks, ws = jax.random.split(k_w, c.wm_batches), []
        carry = {**carry, "key": key}
        for i in range(c.wm_batches):
            carry, w1 = self.wm_update(carry, ks[i])
            ws.append(w1)
        wstats = {k: jnp.stack([w[k] for w in ws]) for k in ws[0]}
        wm_now = wstats["wm"].mean()
        first = carry["wm_ema"] <= 0
        healthy = first | (c.wm_gate <= 0) | (wm_now < c.wm_gate * carry["wm_ema"])
        # after a jump, the average grows by 0.5 % per iteration, so a lasting rise is accepted in the end
        wm_ema = jnp.where(healthy, jnp.where(first, wm_now, 0.98 * carry["wm_ema"] + 0.02 * wm_now), 1.005 * carry["wm_ema"])
        return self.ring_out("wm", {**carry, "wm_ema": wm_ema, "wm_ok": healthy}, {"wm": wm_now, "wm8": wstats["wm8"][-1]}, carry["it"])

    def pi_iter(self, carry):
        """Update the policy pi_updates times. The updates are always computed and dropped if the world model's loss has jumped."""
        c = self.cfg
        key, k_p = jax.random.split(carry["key"])
        names = ("pi", "opt_pi", "avg", "gn_ema", "nonfinite") + (("critic", "critic_b", "opt_v") if c.critic else ()) + (("critic_t",) if c.critic and c.critic_tau > 0.0 else ()) + (("white_pi",) if c.pi_white else ())

        def one(sub, k):
            k_s, k_u = jax.random.split(k)
            return self.policy_update({**carry, **sub}, self.sample_starts(carry["buf"], k_s, carry["env"].world.heights, carry["it"]), k_u)

        active = carry["it"] >= c.wm_only_iters
        sub0 = {k: carry[k] for k in names}
        on = active & carry["wm_ok"]
        new, ks, sts = sub0, jax.random.split(k_p, c.pi_updates), []
        for i in range(c.pi_updates):
            new, st = one(new, ks[i])
            sts.append(st)
        st = {k: jnp.mean(jnp.stack([s[k] for s in sts])) for k in sts[0]}
        sub = jax.tree.map(lambda a, b: jnp.where(on, a, b), new, sub0)
        pstats = {k: jnp.where(on, v, 0.0).astype(jnp.float32) for k, v in st.items()}
        out = {**carry, **sub, "key": key, "it": carry["it"] + 1}
        return self.ring_out("pi", out, {**pstats, "wm_gated": (active & ~carry["wm_ok"]).astype(jnp.float32)}, carry["it"])

    def pi_idle(self, carry):
        """pi_iter without policy updates, for the first wm_only_iters iterations."""
        key, _ = jax.random.split(carry["key"])
        zeros = {k: jnp.zeros((), jnp.float32) for k in ("G", "r", "surv", "gn", "gn_gated", "wm_gated")}
        return self.ring_out("pi", {**carry, "key": key, "it": carry["it"] + 1}, zeros, carry["it"])

    @with_late
    def warm_chunk(self, carry):
        """The start of the training: warmup_steps steps of collection, then wm_only_iters iterations without policy updates."""
        carry = jax.lax.fori_loop(0, self.cfg.warmup_steps, lambda _, cr: self.collect_iter(cr), carry)
        if self.cfg.wm_only_iters > 0:
            carry = jax.lax.fori_loop(0, self.cfg.wm_only_iters, lambda _, cr: self.pi_idle(self.wm_iter(self.collect_iter(cr))), carry)
        return carry, {}

    @with_late
    def iter_chunk(self, carry):
        """log_every iterations. Also returns copies of what Python needs: the statistics, the counters, and both policies as one vector."""
        carry, _ = jax.lax.scan(lambda cr, _: (self.pi_iter(self.wm_iter(self.collect_iter(cr))), None), carry, None, length=self.cfg.log_every)
        policies = jnp.concatenate([x.astype(jnp.float32).ravel() for x in jax.tree.leaves((carry["avg"], carry["pi"]))])
        return carry, (jnp.copy(carry["ring"]), carry["it"], carry["env_steps"], carry["nonfinite"], policies)

    def compile_programs(self, carry):
        """Compile the two programs in parallel, or load them if an earlier run has stored them (aot_cache.py)."""
        from . import aot_cache

        env = carry["env"]
        args = ({**carry, "env": env._replace(world=None)}, env.world)
        fns = {k: jax.jit(no_world(fn), donate_argnums=(0,)) for k, fn in (("warm", self.warm_chunk), ("chunk", self.iter_chunk))}
        cache = self.aot = aot_cache.AOTCache.from_env(xs=self, cfg=self.cfg)
        if cache is not None:
            self.specs = [aot_cache.AOTSpec(name=k, fn=fn, args=args) for k, fn in fns.items()]
            progs = dict(zip(fns, cache.compile_specs(self.specs)))
        else:
            lowered = {k: fn.lower(*args) for k, fn in fns.items()}
            order = aot_cache.lpt_sort_lowered(lowered)
            progs = dict(zip(order, aot_cache.compile_all([lowered[k].compile for k in order], names=order)))
        return {k: with_world(v) for k, v in progs.items()}


def _write_ckpt(path, avg, live, meta):
    flat = {f"{name}/{i}/{k}": np.asarray(v) for name, layers in (("avg", avg), ("live", live)) for i, layer in enumerate(layers) for k, v in layer.items()}
    np.savez(path + ".tmp.npz", **flat)  # under another name first, so that a reader never sees half a file
    os.replace(path + ".tmp.npz", path + ".npz")
    with open(path + ".json", "w") as f:
        json.dump(meta, f)


def save_ckpt(path, avg, live, meta, executor=None):
    """Write the averaged and the trained policy to <path>.npz and the iteration, the times and the number of steps to <path>.json. With
    an executor, one of its threads does it."""
    return executor.submit(_write_ckpt, path, avg, live, meta) if executor else _write_ckpt(path, avg, live, meta)


def check_layout(cfg):
    """Stop if an option was set that the layout would ignore."""
    if cfg.layout == "1GPU":
        return
    if cfg.one_update:
        if not (cfg.layout == "AWL" and cfg.pi_mean and cfg.pi_updates == cfg.awl_rounds == 1 and cfg.pi_ahead == 0):
            raise ValueError("--one_update needs --layout AWL --pi_mean 1 --pi_ahead 0 --pi_updates 1 --awl_rounds 1")
        return
    off = {"pi_white": 0.0, "late": "", "critic": 0, "pi_sym_until": 0}
    if ignored := [f"--{k} {getattr(cfg, k)}" for k, v in off.items() if getattr(cfg, k) != v]:
        raise ValueError(f"--layout {cfg.layout} doesn't support {', '.join(ignored)}. --layout AWL --pi_mean 1 --one_update 1 does")


def parse(argv=None) -> Config:
    """The options from the command line: `--name value` for every field of Config."""
    p = argparse.ArgumentParser(description="Train XSoma on a Unitree velocity-tracking task.", allow_abbrev=False)
    choices = {"robot": task.ROBOTS, "terrain": ("mix", "plane"), "physics": ("nabla", "mjwarp")}
    for f in dataclasses.fields(Config):
        p.add_argument(f"--{f.name}", type=type(f.default), default=f.default, choices=choices.get(f.name))
    ns = p.parse_args(argv)
    given = {a.partition("=")[0] for a in (sys.argv[1:] if argv is None else argv)}
    if ns.robot != "g1":
        if "--physics" not in given:
            ns.physics = "mjwarp"
        if "--eval_sole_friction" not in given:
            ns.eval_sole_friction = 1
        if ns.physics != "mjwarp":
            p.error(f"{ns.robot} requires --physics mjwarp")
    if ns.sim2real:
        for k, v in (("terrain_scale", 1.0), ("eval_scale", 1.0), ("delay_max_substeps", 6), ("speed_limit", 1), ("w_action_jerk", -0.05)):
            if f"--{k}" not in given:
                setattr(ns, k, v)
    if ns.robot != "g1" and ns.speed_limit:
        p.error(f"Motor speed limits are unavailable for {ns.robot}; use --speed_limit 0")
    cfg = Config(**vars(ns))
    assert 0.0 <= cfg.start_push <= 1.0 and cfg.start_push_size >= 0.0, "--start_push is a share"
    assert cfg.late or all(getattr(cfg, f.name) == 1.0 for f in dataclasses.fields(Config) if f.name.startswith("rw_")), "the factors --rw_* need --late"
    assert cfg.cot_clip >= 0.0 and cfg.term_pen >= 0.0 and cfg.term_pen_margin > 0.0 and cfg.critic_tau >= 0.0 and cfg.pi_term_credit >= 0.0
    check_layout(cfg)
    return cfg


def lib_start():
    """Load the GPU libraries: one small matrix product per GPU in fp32 and in bf16, and one copy to the host and to every other GPU. The
    first of each takes some time, which would otherwise fall into the first iterations."""
    t = time.time()
    f = jax.jit(lambda a: (a @ a, a.astype(jnp.bfloat16) @ a.astype(jnp.bfloat16)))
    devs = jax.devices()
    jax.block_until_ready([f(jax.device_put(np.eye(64, dtype=np.float32), d)) for d in devs])
    for d in devs:
        x = jax.device_put(np.zeros(1 << 20, np.float32), d)
        np.asarray(x)
        jax.block_until_ready([jax.device_put(x, e) for e in devs if e != d])
    print(f"[xsoma] GPU libraries loaded in {time.time() - t:.2f} s", flush=True)


def log_line(rec, rate, speed):
    """The printed line of a log record. rate: iterations per second, speed: simulator steps per second."""
    return (f"it {rec['it']} | {rec['train_s'] / 60:.2f} min | {rec['env_steps'] / 1e6:.1f}M steps | len {rec['ep_len']:.0f} lin {rec['rew_tracking_lin_vel']:.3f} "
            f"ang {rec['rew_tracking_ang_vel']:.3f} r {rec['reward']:.4f} s {rec['scale']:.3f} | wm {rec['wm']:.4f} e8 {rec['wm8']:.4f} | "
            f"G {rec['G']:.3f} r_im {rec['r']:.4f} surv {rec['surv']:.3f} gn {rec['gn']:.2f} | {rate:.1f} it/s {speed / 1e3:.0f}k steps/s"
            + (f" | skipped wm {rec['wm_gated']:.2f} gn {rec['gn_gated']:.2f}" if rec["wm_gated"] or rec["gn_gated"] else "")
            + (f" | diverged {rec['diverged']:.0f}" if rec["diverged"] else ""))  # fmt: skip


def collect_stats(cs, reward_names=task.TERMS):
    """The statistics of the collection (one dict per iteration) for the log: per finished episode or as means."""
    n_done = max(sum(float(x["done"]) for x in cs), 1.0)
    rew = np.sum([x["rew_sums"] for x in cs], 0) / n_done
    return {"ep_len": sum(float(x["len_sum"]) for x in cs) / n_done, "done": n_done, "contact": sum(float(x["terminated"]) for x in cs) / n_done,
            **{f"rew_{k}": float(v) for k, v in zip(reward_names, rew)},
            **{k: float(np.mean([x[k] for x in cs])) for k in ("reward", "scale", "avg_len", "term_geom", "nacon", "nonfinite_env")},
            "diverged": sum(float(x["diverged"]) for x in cs)}  # fmt: skip


def ckpt_due(cfg, train_s, last):
    """Whether to save a policy now. last: the training time of the last saved one."""
    every = cfg.ckpt_later if cfg.ckpt_later and train_s > 60 else cfg.ckpt_minutes
    return train_s - last >= 60 * every or train_s >= 60 * cfg.minutes


def program_start():
    """The time at which this process started, so that all times include the start of Python and the imports. The restart in train.py
    (gpu_description) stays in the same process."""
    try:
        with open("/proc/self/stat") as f:
            ticks = int(f.read().rpartition(")")[2].split()[19])  # since the start of the machine
        return time.time() - time.clock_gettime(time.CLOCK_BOOTTIME) + ticks / os.sysconf("SC_CLK_TCK")
    except OSError:
        return time.time()


def main(argv=None):
    """Train for `minutes`, write the log and the policies, then evaluate the policies."""
    t_launch = program_start()
    from . import ahead, early, quick

    ahead.give_to_jax()
    cfg = parse(argv)
    early.xla_flags(cfg.xla_flags)  # train.py has done this already, a Python program that calls main() has not
    if cfg.lib_start:
        lib_start()
    os.makedirs(os.path.join(cfg.log_dir, "ckpt"), exist_ok=True)
    env = {k: v for k, v in sorted(os.environ.items()) if k.startswith(("XSOMA_", "XLA_")) or k == "CUDA_VISIBLE_DEVICES"}
    with open(os.path.join(cfg.log_dir, "config.json"), "w") as f:
        json.dump({**dataclasses.asdict(cfg), "_env": env}, f, indent=1)
    if cfg.layout != "1GPU":
        from .multi_gpu import run

        return run(cfg, t_launch)
    t_build = time.time()
    set_jax(cfg.jax_cache)
    start = quick.QuickStart(cfg) if quick.possible(cfg) else None
    ready = start and start.start()
    if ready:
        xs, progs, carry = ready
    else:
        xs = XSoma(cfg)
        carry = xs.init(jax.random.PRNGKey(cfg.seed))
    terrain = f"mixed terrain x{cfg.terrain_scale:g}" if cfg.terrain == "mix" else "flat terrain"
    print(f"[xsoma] {cfg.robot}, {cfg.preset}, {terrain}, {cfg.num_envs} environments, {jax.devices()[0]}", flush=True)
    t_c = time.time()
    if not ready:
        progs = xs.compile_programs(carry)
        if start:
            start.store(xs, carry)
    print(f"[xsoma] build {t_c - t_build:.1f} s, compile {time.time() - t_c:.1f} s, {time.time() - t_launch:.1f} s since the start of the program", flush=True)
    if ready:
        early.record()
    else:
        gc.collect()
    gc.freeze()  # otherwise Python's garbage collection stops the loop now and then
    gc.enable()  # train.py has switched it off for the start
    if cfg.prime > 0:
        t_p, c2 = time.time(), progs["warm"](carry)[0]
        c2, snap = progs["chunk"](c2)
        jax.device_get(snap)
        xs.sim.mx = c2["env"].world.model  # the programs have consumed the simulator's model
        del c2
        carry = xs.init(jax.random.PRNGKey(cfg.seed))
        jax.block_until_ready(carry["pi"])
        print(f"[xsoma] --prime: {time.time() - t_p:.2f} s before the training", flush=True)
    leaves, tree = jax.tree.flatten((carry["avg"], carry["pi"]))
    shapes, at = [x.shape for x in leaves], np.cumsum([0] + [x.size for x in leaves])
    n_ckpt, last_ckpt, prev_s, prev_env = 0, 0.0, 0.0, 0.0
    writer, writes = ThreadPoolExecutor(max_workers=1), []
    log = open(os.path.join(cfg.log_dir, "log.jsonl"), "a", buffering=1)
    t0 = time.time()  # the training starts
    carry, _ = progs["warm"](carry)
    carry, snap = progs["chunk"](carry)
    try:
        while True:
            carry, next_snap = progs["chunk"](carry)  # the GPU gets the next iterations before Python reads the results of the last ones
            ring, it, env_steps, nonfinite, policies = jax.device_get(snap)
            train_s = time.time() - t0
            it, env_steps = int(it), float(env_steps)
            rows = ring_rows(xs, ring)
            ls = [{**r["wm"], **r["pi"]} for r in rows]
            rec = {"it": it, "train_s": train_s, "wall_s": time.time() - t_launch, "env_steps": env_steps, "nonfinite": int(nonfinite),
                   **collect_stats([r["collect"] for r in rows], xs.sim.reward_names), **{k: float(np.mean([x[k] for x in ls])) for k in ls[0]}}  # fmt: skip
            log.write(json.dumps(rec) + "\n")
            dt = max(train_s - prev_s, 1e-9)
            print(log_line(rec, cfg.log_every / dt, (env_steps - prev_env) / dt), flush=True)
            prev_s, prev_env = train_s, env_steps
            if ckpt_due(cfg, train_s, last_ckpt):
                avg, live = jax.tree.unflatten(tree, [policies[a:b].reshape(shape) for a, b, shape in zip(at, at[1:], shapes)])
                meta = {"it": it, "train_s": train_s, "wall_s": time.time() - t_launch, "env_steps": env_steps}
                writes.append(save_ckpt(os.path.join(cfg.log_dir, "ckpt", f"{n_ckpt:04d}"), avg, live, meta, executor=writer))
                last_ckpt, n_ckpt = train_s, n_ckpt + 1
            snap = next_snap
            if train_s >= 60 * cfg.minutes:
                jax.block_until_ready(snap)
                break
    finally:
        for w in writes:
            w.result()
        writer.shutdown(wait=True)
    print(f"done: {it} iterations, {env_steps / 1e6:.1f}M steps, {train_s / 60:.2f} min", flush=True)
    if cfg.eval_n > 0:
        del carry, progs, xs, snap, next_snap  # the evaluation needs the memory
        gc.collect()
        final_eval(cfg)


def final_eval(cfg):
    """Evaluate all policies of the run."""
    from . import evaluate

    evaluate.main([cfg.log_dir, "--n", str(cfg.eval_n), "--scale", str(cfg.eval_scale), "--sole_friction", str(cfg.eval_sole_friction), "--preset", cfg.preset])


if __name__ == "__main__":
    main()
