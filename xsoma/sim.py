"""Holosoma's G1 velocity-tracking task (task.py) in a simulator: N environments, one compiled function per policy step.

The training simulates in NablaEngine and the evaluation in MuJoCo Warp (SimCfg.physics). The imagined rollouts don't simulate, but use the same
`view_state` (forward kinematics and heights over the terrain).

A step, in the order of Holosoma's BaseTask.step (docs/holosoma_task.md, spec 0):
  1. Clip the action to +-100. The motors receive it 0 or 1 policy steps late.
  2. Simulate 4 physics steps of 5 ms, with new PD torques before each. MuJoCo clips them to the limits of the motors (hip roll: 88 N m, as in
     Holosoma's MuJoCo backends. The limit in the task is 139).
  3. Increase the step counter. The episode ends if a contact force above 1 N acts on the pelvis, a hip or a shoulder after the last physics
     step, or after 1000 steps. The reward uses the final state, the command and the gait phase that the policy saw, and the current scale of
     the penalties.
  4. Reset the finished environments (pose, velocities, PD gains, delay, command, gait, time of the next push). Update the average episode length
     and the scale of the penalties, which is one number for all environments.
  5. Compute the gait phase with the current command. Draw new commands every 500 steps.
  6. Push: replace the horizontal velocity of the pelvis. Compute the observations of the new state (with noise for the actor).
The masses, the torso's center of mass and the friction are drawn once per environment, at the start.

Differences to Holosoma in MuJoCo Warp:
  - The terrain is one heightfield per tile, because contacts far from the center of a heightfield are inaccurate in MuJoCo Warp (scene.py).
    It isn't stretched by n / (n - 1), so the contacts and the heights in the reward see the same surface (terrain.py).
  - The explicit contact pairs of the soles are contacts with priority and the same parameters (scene.py).
  - `sole_friction` also randomizes the friction of the soles. In Holosoma it stays at 0.8 in MuJoCo, because explicit pairs ignore the friction of
    the geoms, which its randomization changes.
  - If the time of an episode ends in a step with a forbidden contact, the step counts as a fall.
"""

from __future__ import annotations

import dataclasses
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np

from . import scene, task
from . import terrain as terrain_mod
from .kin import Kinematics
from .lazy import Lazy
from .rot import mv3, quat_to_mat, tr3


@dataclasses.dataclass(frozen=True)
class SimCfg:
    num_envs: int = 4096
    terrain: str = "mix"  # mix: Holosoma's terrain_locomotion_mix | plane
    terrain_scale: float = 1.0  # Holosoma's scale factor of the terrain
    preset: str = "ppo"  # rewards and penalty curriculum: ppo (g1_29dof) | fast_sac (g1_29dof_fast_sac)
    sole_friction: bool = True  # also randomize the friction of the soles (Holosoma's MuJoCo backends: 0.8)
    random_start: bool = False  # the first episodes start at a random step (init_at_random_ep_len of Holosoma's PPO)
    stagger: bool = False  # the first episode and every episode after a fall end after a random number of steps, U{1..1000}. Otherwise the falls of
    #                        the first iterations reset all counters at about the same time, and later almost all episodes end together
    push_stagger: int = 0  # 1: the first push of an episode comes after a random part of the push interval
    seed: int = 42  # of the terrain and the start places. The other random numbers come from the key of `init`
    iterations: int = 100  # iterations of the Newton solver and its line search. The defaults of MuJoCo, which Holosoma keeps
    ls_iterations: int = 50
    physics: str = "mjwarp"  # mjwarp: MuJoCo Warp through MJX | nabla: NablaEngine (Sim._init_nabla)
    nconmax: int = 96  # MuJoCo Warp: contacts per environment, as in Holosoma
    njmax: int = 576  # MuJoCo Warp: constraint rows per environment (Holosoma: max(6 x 96, 4 nv))
    ccd_tolerance: float = 1e-6  # MuJoCo Warp: tolerance of the contacts with the heightfields
    nabla_cap_points: int = 3  # NablaEngine: contact points per capsule on the terrain
    nabla_nconmax: int = 96  # NablaEngine: contacts per environment. It crashes if they don't suffice. More don't cost time
    nabla_njmax: int = 576  # NablaEngine: constraint rows per environment
    # for a real robot
    delay_max_substeps: int = 0  # above 0: the actions arrive U{0..N} physics steps late, 0: 0 or 1 policy step
    speed_limit: int = 0  # 1: the largest torque of a motor falls with its speed (task.torques)
    track_prev2: bool = False  # keep the action before the last one
    gain_scale: tuple[float, float] = task.GAIN_SCALE  # ranges of the randomized PD gains (per episode), friction and masses (at the start)
    friction_range: tuple[float, float] = task.FRICTION
    mass_scale: tuple[float, float] = task.MASS_SCALE
    robot: str = "g1"
    torso_roll_cost: float = 0.0
    torso_roll_rate_cost: float = 0.0


mujoco = Lazy("mujoco")
wp = Lazy("warp", lambda wp: setattr(wp.config, "log_level", wp.LOG_WARNING))  # no line per loaded MuJoCo Warp kernel
mjx = Lazy("mujoco.mjx", lambda _: wp.config)

WORLD_FIELDS = ("body_mass", "body_inertia", "body_ipos", "geom_friction")  # the parts of the model that differ between the environments
DIVERGED = 1e3  # a faster speed (m/s, rad/s) is a failure of the simulator. With violent random actions, 99.99 % of the speeds stay below 200


class World(NamedTuple):
    """Constants of the run. Per env: the tile origin and the start-up randomization (the model fields that differ between
    envs). Shared by all envs: the terrain heights and the MuJoCo Warp model. A World is passed into the compiled programs as an
    argument, not baked in as constants, so every seed's terrain runs the same programs (one compilation, cached across runs)
    and the programs stay small."""

    origin: jax.Array  # (N, 3)
    body_mass: jax.Array  # (N, nbody)
    body_inertia: jax.Array  # (N, nbody, 3)
    body_ipos: jax.Array  # (N, nbody, 3)
    geom_friction: jax.Array  # (N, ngeom, 3)
    heights: jax.Array  # (nx, ny) terrain heights in meters, shared ((1, 1) zeros for the plane)
    model: mjx.Model | None  # the shared MuJoCo Warp model. Its WORLD_FIELDS come from the fields above. None with NablaEngine


class NbData(NamedTuple):
    """The state of NablaEngine: the arrays that its step takes and returns. In MuJoCo Warp, State.data is MJX's Data instead."""

    qpos: jax.Array  # (N, nq)
    qvel: jax.Array  # (N, nv)
    qacc_warmstart: jax.Array  # (N, nv) the Newton solver's warm start

    def replace(self, **kw):
        return self._replace(**kw)


class State(NamedTuple):
    """The state of all envs: the physics data, the World, and the task's own state (last action, PD gain scales, action delay,
    command, gait, push schedule, penalty curriculum). A pytree that is carried through the compiled programs."""

    data: mjx.Data
    world: World
    obs: jax.Array  # (N, 100) actor observation (with noise)
    critic: jax.Array  # (N, 103) critic observation
    a_last: jax.Array  # (N, J) last raw action, zero after a reset
    kp: jax.Array  # (N, J) PD gain scales of the episode
    kd: jax.Array  # (N, J) the same for the damping gains
    delay: jax.Array  # (N,) action delay in policy steps, 0 or 1
    cmd: jax.Array  # (N, 3) vx, vy, wz command (body frame)
    freq: jax.Array  # (N,) gait frequency
    offset: jax.Array  # (N, 2) gait phase offsets
    phase: jax.Array  # (N, 2) gait phase in the current observation
    t: jax.Array  # (N,) episode counter
    t_end: jax.Array  # (N,) the episode times out once the counter exceeds this (task.MAX_EPISODE, or drawn: SimCfg.stagger)
    push_t: jax.Array  # (N,) steps since the last push or reset
    push_at: jax.Array  # (N,) push interval in steps
    scale: jax.Array  # () penalty curriculum scale
    avg_len: jax.Array  # () average episode length of the curriculum
    ep_sums: jax.Array  # (N, len(sim.reward_names)) running episode sums of the weighted reward terms
    key: jax.Array  # random key, split anew in every step
    a_prev2: jax.Array | None = None  # optional (N, J) two-step-old action (0 pytree leaves when None)


class Transition(NamedTuple):
    """What one step records: the states before (qpos, qvel) and after (qpos1, qvel1) the physics, the PD target, the reward,
    the end-of-episode flags and statistics. The world model trains on these transitions and imagination starts from them."""

    qpos: jax.Array  # (N, nq) state the action was taken in (after the previous step's resets and pushes)
    qvel: jax.Array
    target: jax.Array  # (N, J) the PD law's action input (clipped, delayed)
    qpos1: jax.Array  # (N, nq) state after the physics substeps, before resets
    qvel1: jax.Array
    reward: jax.Array  # (N,)
    terminated: jax.Array  # (N,) contact on a termination body
    truncated: jax.Array  # (N,) time-out without contact
    diverged: jax.Array  # (N,) physics failure (non-finite or impossible velocities): terminated, not a valid transition
    parts: jax.Array  # (N, len(sim.reward_names)) the reward's weighted terms
    critic_final: jax.Array  # (N, 103) critic observation of the final state (for a value of the state after a time-out)
    clearance: jax.Array  # (N, n) terrain clearance of the termination colliders (imagination's termination geometry)
    stats: dict


class View(NamedTuple):
    """What the task reads from a state: its robot frames, and the heights over the terrain that rewards and terminations use."""

    robot: task.Robot
    foot_h: jax.Array  # (..., 2) foot contact points over the terrain (Holosoma's feet heights)
    clearance: jax.Array  # (..., n) termination colliders over the terrain (radius included); negative when penetrating
    soles: jax.Array  # (..., k) sole collider points over the terrain (radius included)
    height: jax.Array  # (...,) pelvis over the terrain


def unflatten(qpos, qvel):
    """MuJoCo's (qpos, qvel) of the free-root robot -> the state tuple S = (p, R, v, w, q, qd) that the world model and the views
    use: pelvis position and rotation, linear velocity of the pelvis origin and angular velocity (both in the world frame), joint
    positions and velocities."""
    R = quat_to_mat(qpos[..., 3:7])
    return qpos[..., :3], R, qvel[..., :3], mv3(R, qvel[..., 3:6]), qpos[..., 7:], qvel[..., 6:]


def _points(m: mujoco.MjModel, geoms, frames):
    """Reduce geoms to points with a radius, so that a point's height over the terrain minus its radius tells how far the geom
    is above the terrain there: a sphere is its center, a capsule its two end centers, a box its four bottom corners (radius 0).
    Returns the points in their body frames, the index of each point's body in `frames`, and the radii."""
    local, frame, radius = [], [], []
    for g in geoms:
        R = np.asarray(quat_to_mat(np.asarray(m.geom_quat[g], np.float32)))
        kind, size, pos = int(m.geom_type[g]), m.geom_size[g], m.geom_pos[g]
        if kind == mujoco.mjtGeom.mjGEOM_SPHERE:
            pts, r = [pos], size[0]
        elif kind == mujoco.mjtGeom.mjGEOM_CAPSULE:
            pts, r = [pos + s * size[1] * R[:, 2] for s in (1, -1)], size[0]
        elif kind == mujoco.mjtGeom.mjGEOM_BOX:
            pts, r = [pos + R @ (np.asarray([sx, sy, -1.0]) * size) for sx in (1, -1) for sy in (1, -1)], 0.0
        else:
            raise ValueError(f"collider geom {m.geom(g).name} has unsupported type {kind}")
        local += pts
        frame += [frames.index(int(m.geom_bodyid[g]))] * len(pts)
        radius += [float(r)] * len(pts)
    return np.asarray(local, np.float32), np.asarray(frame), np.asarray(radius, np.float32)


class Sim:
    """N parallel envs of Holosoma's task: `init` resets all of them and `step` advances them by one policy step. `view` and
    `view_state` give the task's quantities (frames, terrain heights, clearances) of any state, also an imagined one."""

    def __init__(self, cfg: SimCfg = SimCfg()):
        self.cfg = c = cfg
        self.robot = robot = task.robot_cfg(c.robot)
        if c.robot != "g1" and c.physics != "mjwarp":
            raise ValueError(f"{c.robot} uses the MuJoCo Warp backend (--physics mjwarp)")
        if c.speed_limit and robot.vmax is None:
            raise ValueError(f"Motor speed limits are unavailable for {c.robot}")
        costs = (c.torso_roll_cost, c.torso_roll_rate_cost)
        if any(not np.isfinite(cost) or cost < 0 for cost in costs):
            raise ValueError("Torso roll costs must be finite and non-negative")
        if any(costs) and robot.torso_roll_joint is None:
            raise ValueError(f"Torso roll costs are unavailable for {c.robot}")
        self.waist_roll = robot.dof.index(robot.torso_roll_joint) if any(costs) else None
        self.reward_names = task.TERMS if self.waist_roll is None else task.TERMS + task.TORSO_TERMS
        self.N = N = c.num_envs
        self.given = None  # (heights, origin) while quick.py traces the start: values of the running program
        self.reward_cfg = {"ppo": task.PPO_REWARD, "fast_sac": task.FAST_SAC_REWARD}[c.preset]
        self.curriculum_cfg = {"ppo": task.PPO_CURRICULUM, "fast_sac": task.FAST_SAC_CURRICULUM}[c.preset]
        if c.terrain == "mix":
            self.terrain = terrain_mod.generate(terrain_mod.TerrainCfg.scaled(c.terrain_scale, c.seed))
            self.heights = np.asarray(self.terrain.heights_m, np.float32)
            self.x0, self.hs = self.terrain.x0, self.terrain.cfg.horizontal_scale
        elif c.terrain == "plane":
            self.terrain, self.heights = None, np.zeros((2, 2), np.float32)
            self.x0, self.hs = 0.0, 1.0
        else:
            raise ValueError(f"terrain must be 'mix' or 'plane', not {c.terrain!r}")
        self.m = m = scene.build(self.terrain, iterations=c.iterations, ls_iterations=c.ls_iterations,
                                 ccd_tolerance=c.ccd_tolerance, xml=scene.robot_xml(c.robot), self_collision=c.robot != "g1")
        joints = tuple(m.joint(j).name.removeprefix("robot_").removesuffix("_joint") for j in range(1, m.njnt))
        assert joints == robot.dof, f"joint order {joints} != {robot.dof}"
        assert [int(m.actuator_trnid[i, 0]) for i in range(m.nu)] == list(range(1, m.njnt)), "one motor per joint, in joint order"
        assert (m.geom_condim[m.geom_contype > 0] == 3).all() and m.npair == 0, "contacts are dynamic and read as pyramidal condim 3"

        # termination colliders (the geoms of the termination bodies) and sole colliders (the robot side of the explicit pairs),
        # each reduced to points with a radius (see _points)
        tb = [m.body(f"robot_{b}").id for b in robot.termination_bodies]
        tg = [g for g in range(m.ngeom) if m.geom_bodyid[g] in tb and m.geom_contype[g] > 0]
        self.collider_geoms = np.asarray(tg)
        self.term_slot = np.full(m.ngeom, -1, np.int32)
        self.term_slot[tg] = np.arange(len(tg))
        self.sole_geoms = sole_geoms = scene.sole_geoms(m, [f"robot_{b}" for b in robot.feet])
        # the bodies whose poses forward kinematics returns: the two foot contact points, the two ankle-roll links (the task's own
        # frames, in this order), then the bodies of the termination colliders
        frames = [m.body(f"robot_{b}").id for b in robot.foot_points + robot.feet]
        frames.extend(b for b in dict.fromkeys(int(m.geom_bodyid[g]) for g in tg) if b not in frames)
        self.coll_local, self.coll_frame, self.coll_radius = _points(m, tg, frames)
        self.sole_local, self.sole_frame, self.sole_radius = _points(m, sole_geoms, frames)
        self.kin = Kinematics(m, [m.body(b).name for b in frames])
        self.mass_ids = np.asarray([m.body(f"robot_{b}").id for b in robot.mass_bodies])
        self.torso = m.body("robot_torso_link").id

        if c.physics == "nabla":
            self.mx = None
            self._init_nabla()
            return
        if c.physics != "mjwarp":
            raise ValueError(f"physics must be 'mjwarp' or 'nabla', not {c.physics!r}")
        self.mx = mjx.put_model(m, impl="warp")
        self.dx = mjx.make_data(m, impl="warp", naconmax=N * c.nconmax, njmax=c.njmax, naccdmax=N * c.nconmax)
        # the axes for vmap: only WORLD_FIELDS differ between the environments
        self.axes = jax.tree.map(lambda _: None, self.mx).tree_replace({k: 0 for k in WORLD_FIELDS})

    # ------------------------------------------------------------------ NablaEngine
    def _init_nabla(self):
        """Generate NablaEngine's CUDA code for this scene and load it. JAX calls it through XLA's FFI.

        The engine gets the robot with Holosoma's explicit contact pairs on a plane (scene.spec(pairs=True)). Every geom of such a pair also
        touches the terrain, with the parameters of its pair. The terrain (the heightfields and the boxes of the border) is an input that all
        environments share. The randomized quantities are inputs per environment.

        In NablaEngine, a heightfield touches a geom at sample points of the geom, each against the triangle below it. MuJoCo Warp uses its
        general algorithm for convex shapes. So the training and the evaluation have different contacts.
        """
        import os

        os.environ.setdefault("DK_ENGINE", "forest")
        from nablaengine import jax_ffi
        from nablaengine import terrain as nb_terrain
        from nablaengine.envs import convert
        from nablaengine.g1_engine import contact_forces as nb_cf
        from nablaengine.params import PhysicsParams

        c, m0 = self.cfg, self.m
        sp = scene.spec(pairs=True, iterations=c.iterations, ls_iterations=c.ls_iterations, ccd_tolerance=c.ccd_tolerance)
        sp.compile()
        m = convert.to_engine(sp.to_xml(), assets={}).model
        for k in ("timestep", "integrator", "cone", "solver", "iterations", "tolerance", "ls_iterations", "ls_tolerance", "impratio"):
            setattr(m.opt, k, getattr(m0.opt, k))
        assert m.nq == m0.nq and m.nv == m0.nv and m.nu == m0.nu, "the engine model has the scene's coordinates and motors"
        pairs = list(range(m.npair))  # they all get the friction of their environment
        if not c.sole_friction:
            raise ValueError("NablaEngine has one friction per environment for all contacts, so it needs sole_friction")
        bodies = tuple(f"robot_{b}" for b in task.MASS_BODIES)
        params = PhysicsParams(("torso_mass", "torso_inertia", "body_inertial"), inertial_bodies=bodies)
        ter_cfg = None if self.terrain is None else nb_terrain.TerrainConfig(geoms="body", mode="analytic", cap_points=c.nabla_cap_points)
        self.nb_info = info = jax_ffi.init(model=m, foot_pairs=pairs, com_body="robot_torso_link", params=params, terrain=ter_cfg,
                                           max_contacts=c.nabla_nconmax, max_rows=c.nabla_njmax, contact_forces=True)  # fmt: skip
        if ter_cfg is not None:
            jax_ffi.set_terrain(nb_terrain.Terrain.from_model(m0))
        self.nb_ffi, self.nb_m = jax_ffi, m
        # the columns of the per-world input `com`: the torso's CoM offset, then the parameter fields
        lay = {k.split(".")[-1]: tuple(int(x) for x in v) for k, v in info["com_layout"].items()}  # com_offset, params.<field>
        known = {"torso_mass": 1, "torso_inertia": 3, "body_inertial": 7 * len(bodies)}
        rest = [k for k in lay if k not in known]
        assert len(rest) == 1 and lay[rest[0]] == (0, 3) and all(lay[k][1] == w for k, w in known.items()), f"com layout {lay}"
        self.nb_lay, self.nb_com_words = {**{k: lay[k] for k in known}, "com": lay[rest[0]]}, int(info["com_words"])
        # contact pair id -> slot of its robot geom among the termination colliders (-1: not one). The force words of a contact
        # are the force on the pair's second geom, which is the robot geom for the floor pairs and for the terrain pairs.
        pg = nb_cf.pair_geoms(m, pairs, ter_cfg)
        term_body = {m.body(f"robot_{b}").id: i for i, b in enumerate(task.TERMINATION_BODIES)}
        slot0 = {int(m0.geom_bodyid[g]): int(self.term_slot[g]) for g in self.collider_geoms}  # scene body id -> slot
        name_slot = {m0.body(b).name: s for b, s in slot0.items()}
        self.nb_pair_slot = np.asarray([name_slot.get(m.body(int(m.geom_bodyid[g2])).name, -1) if g2 >= 0 else -1 for _, g2 in pg], np.int32)
        assert set(self.nb_pair_slot[self.nb_pair_slot >= 0]) == set(range(len(self.collider_geoms))), "every termination collider has a contact pair"
        assert all(int(m.geom_bodyid[g2]) in term_body for (_, g2), s in zip(pg, self.nb_pair_slot) if s >= 0)
        print(f"NablaEngine: {m.nbody} bodies, {len(pg)} contact pairs, up to {info.get('maxcon')} contacts and {info.get('nefc')} rows per environment", flush=True)

    def _nabla_com(self, world: World):
        """(N, com_words) per-world inputs of the engine: the torso's CoM offset, mass and moments, and mass, moments and a zero
        CoM offset of each body of task.MASS_BODIES (the fields of the start-up randomization)."""
        m, t, ids = self.m, self.torso, self.mass_ids
        z = jnp.zeros((self.N, len(ids), 3), jnp.float32)
        cols = {"com": world.body_ipos[:, t] - jnp.asarray(m.body_ipos[t], jnp.float32), "torso_mass": world.body_mass[:, t, None],
                "torso_inertia": world.body_inertia[:, t],
                "body_inertial": jnp.concatenate((world.body_mass[:, ids, None], world.body_inertia[:, ids], z), -1).reshape(self.N, -1)}  # fmt: skip
        order = sorted(self.nb_lay, key=lambda k: self.nb_lay[k][0])
        assert sum(self.nb_lay[k][1] for k in order) == self.nb_com_words
        return jnp.concatenate([cols[k].astype(jnp.float32) for k in order], -1)

    def physics_nabla(self, world: World, data, target, kp, kd, a_seq=None, delay_sub=None):
        """`physics` with NablaEngine: DECIMATION engine calls of one substep each, the PD torques recomputed before each one.
        Returns the data, the (N, n, 3) net contact force on each termination collider after the last substep (as
        `collider_forces`), and the share of the contact capacity in use."""
        ffi, it = self.nb_ffi, self.cfg.iterations
        slim = bool(self.cfg.speed_limit)
        dmax = self.cfg.delay_max_substeps
        mu, com = world.geom_friction[:, 0, 0], self._nabla_com(world)
        q, v, w = data.qpos, data.qvel, data.qacc_warmstart

        def _tgt(sub):
            if dmax <= 0:
                return target
            a_c, a_1, a_2 = a_seq
            return jnp.clip(jnp.where(delay_sub[:, None] <= sub, a_c, jnp.where(delay_sub[:, None] <= sub + task.DECIMATION, a_1, a_2)),
                            -task.ACTION_CLIP, task.ACTION_CLIP)

        for sub in range(task.DECIMATION - 1):
            q, v, w = ffi.step(q, v, w, task.torques(q[:, 7:], v[:, 6:], _tgt(sub), kp, kd, speed_limit=slim), mu, com, iterations=it, substeps=1)
        q, v, w, con = ffi.step(q, v, w, task.torques(q[:, 7:], v[:, 6:], _tgt(task.DECIMATION - 1), kp, kd, speed_limit=slim), mu, com, iterations=it, substeps=1, contacts=True)
        tab = ffi.contact_table(con)
        slot = jnp.asarray(self.nb_pair_slot)[jnp.clip(tab["pair"], 0, len(self.nb_pair_slot) - 1)]
        on = jax.nn.one_hot(jnp.where(tab["valid"], slot, -1), len(self.collider_geoms), dtype=jnp.float32)  # (N, maxcon, n)
        forces = jnp.einsum("bcn,bck->bnk", on, tab["force"])
        return data.replace(qpos=q, qvel=v, qacc_warmstart=w), forces, tab["valid"].mean()

    # ------------------------------------------------------------------ geometry shared with imagination
    def height(self, heights, x, y):
        """Terrain height at world (x, y), zero on the plane."""
        if self.terrain is None:
            return jnp.zeros_like(x)
        return terrain_mod.height(heights, self.x0, self.hs, x, y)

    def view(self, qpos, qvel, heights) -> View:
        return self.view_state(unflatten(qpos, qvel), heights)

    def view_state(self, S, heights) -> View:
        """The task's view of states S = (p, R, v, w, q, qd) (world-frame v and w): forward kinematics of the frames the task
        reads and the terrain under the robot. Shared by the simulator and imagination (differentiable)."""
        p, R, v, w, q, qd = S
        P, Rs = self.kin.forward(p, R, q)
        rb = task.Robot(p, R, v, mv3(tr3(R), w), q, qd, P[..., 0:2, :], P[..., 2:4, :], Rs[..., 2:4, :, :])

        def clearance(local, frame, radius):  # height of each collider point over the terrain, minus its radius
            pts = P[..., frame, :] + mv3(Rs[..., frame, :, :], local)
            return pts[..., 2] - radius - self.height(heights, pts[..., 0], pts[..., 1])

        return View(rb, rb.foot_p[..., 2] - self.height(heights, rb.foot_p[..., 0], rb.foot_p[..., 1]),
                    clearance(self.coll_local, self.coll_frame, self.coll_radius), clearance(self.sole_local, self.sole_frame, self.sole_radius),
                    p[..., 2] - self.height(heights, p[..., 0], p[..., 1]))  # fmt: skip

    # ------------------------------------------------------------------ setup
    def world(self, key) -> World:
        """Start-up randomization (spec 9): link masses x U[0.9, 1.2] (inertia by the same ratio), torso mass + U[-1, 3] kg
        (inertia by the ratio) and CoM + U[-0.05, 0.05] m per axis, friction from 64 quantiles of U[0.5, 1.25] per env for
        every geom (robot and terrain; the soles only with sole_friction)."""
        m, N, c = self.m, self.N, self.cfg
        k_link, k_add, k_com, k_mu = jax.random.split(key, 4)
        tile = lambda x: jnp.tile(jnp.asarray(x, jnp.float32)[None], (N,) + (1,) * np.ndim(x))  # noqa: E731
        mass, inertia, ipos = tile(m.body_mass), tile(m.body_inertia), tile(m.body_ipos)
        ids, torso = self.mass_ids, self.torso
        s = jax.random.uniform(k_link, (N, len(ids)), minval=c.mass_scale[0], maxval=c.mass_scale[1])
        mass, inertia = mass.at[:, ids].multiply(s), inertia.at[:, ids].multiply(s[..., None])
        add = jax.random.uniform(k_add, (N,), minval=task.TORSO_ADDED_MASS[0], maxval=task.TORSO_ADDED_MASS[1])
        ratio = (m.body_mass[torso] + add) / m.body_mass[torso]
        mass, inertia = mass.at[:, torso].add(add), inertia.at[:, torso].multiply(ratio[:, None])
        com_range = np.asarray(self.robot.torso_com, dtype=np.float32)
        ipos = ipos.at[:, torso].add(jax.random.uniform(k_com, (N, 3), minval=-com_range, maxval=com_range))
        feet_only = self.robot.sole_friction_range is not None
        lo, hi = self.robot.sole_friction_range if feet_only and c.friction_range == task.FRICTION else c.friction_range
        mu = lo + (hi - lo) * (jax.random.randint(k_mu, (N,), 0, task.FRICTION_BUCKETS) + 0.5) / task.FRICTION_BUCKETS
        friction = tile(m.geom_friction)
        soles = np.isin(np.arange(m.ngeom), self.sole_geoms)
        randomize = (soles & c.sole_friction) if feet_only else (~soles | c.sole_friction)
        geom_friction = friction.at[:, :, 0].set(jnp.where(randomize, mu[:, None], friction[:, :, 0]))
        heights, origin = self.given or self.place()
        return World(origin, mass, inertia, ipos, geom_friction, heights, self.mx)

    def place(self):
        """The seed's terrain heights and the envs' start places on it."""
        if self.terrain is None:
            origin = np.zeros((self.N, 3), np.float32)
        else:
            origin = terrain_mod.sample_env_origins(self.terrain, self.N, np.random.RandomState(self.cfg.seed)).astype(np.float32)
        return jnp.asarray(self.heights), jnp.asarray(origin)

    def context(self, s: State):
        """(N, 72) dynamics context xi of each env: its PD gain scales, link mass scales, torso added mass and CoM offset,
        friction. These differ between envs but cannot be read off a state, so the world model gets them as an extra input."""
        m, w, t = self.m, s.world, self.torso
        geom = self.sole_geoms[0] if self.robot.sole_friction_range is not None else 0
        return jnp.concatenate((s.kp, s.kd, w.body_mass[:, self.mass_ids] / m.body_mass[self.mass_ids], (w.body_mass[:, t] - m.body_mass[t])[:, None],
                                w.body_ipos[:, t] - m.body_ipos[t], w.geom_friction[:, geom, :1]), -1)  # fmt: skip

    def init(self, key) -> State:
        """Reset every env, then take one zero-action step, as Holosoma does at start-up (the curriculum updates in both)."""
        N, J = self.N, self.robot.joints
        k_world, k_reset, k_t, key = jax.random.split(key, 4)
        world = self.world(k_world)
        if self.cfg.physics == "nabla":
            data = NbData(jnp.zeros((N, self.m.nq), jnp.float32), jnp.zeros((N, self.m.nv), jnp.float32), jnp.zeros((N, self.m.nv), jnp.float32))
        else:
            data = jax.vmap(lambda q: self.dx.replace(qpos=q))(jnp.zeros((N, self.m.nq), jnp.float32))  # placeholder, reset below
        zf, zi = jnp.zeros((N,), jnp.float32), jnp.zeros((N,), jnp.int32)
        c0 = self.curriculum_cfg
        use_prev2 = self.cfg.track_prev2 or (self.cfg.delay_max_substeps > task.DECIMATION)
        a_prev2 = jnp.zeros((N, J), jnp.float32) if use_prev2 else None
        s = State(data, world, jnp.zeros((N, self.robot.actor_dim)), jnp.zeros((N, self.robot.actor_dim + 3)), jnp.zeros((N, J)), jnp.ones((N, J)),
                  jnp.ones((N, J)), zi, jnp.zeros((N, 3)), zf, jnp.zeros((N, 2)), jnp.zeros((N, 2)), zi, jnp.full((N,), task.MAX_EPISODE, jnp.int32), zi, zi,
                  jnp.asarray(c0.initial, jnp.float32), jnp.zeros((), jnp.float32), jnp.zeros((N, len(self.reward_names))), key, a_prev2)  # fmt: skip
        s = self._reset(s, jnp.ones((N,), bool), k_reset, jnp.ones((N,), bool))
        # the penalty curriculum updates once here, as in Holosoma's reset_all, and once more in the step
        scale, avg_len = task.curriculum_step(self.curriculum_cfg, s.scale, s.avg_len, jnp.zeros((N,)), jnp.zeros((N,), bool), N)
        s, _ = self.step(s._replace(scale=scale, avg_len=avg_len), jnp.zeros((N, J)))
        if self.cfg.random_start and not self.cfg.stagger:  # episodes then end at different times
            s = s._replace(t=jax.random.randint(k_t, (N,), 0, task.MAX_EPISODE))
        if self.cfg.push_stagger:
            u_pt = jax.random.uniform(jax.random.fold_in(key, 11), (N,))
            pt0 = jnp.minimum((u_pt * s.push_at).astype(jnp.int32), jnp.maximum(s.push_at - 1, 0))
            s = s._replace(push_t=pt0)
        return s

    # ------------------------------------------------------------------ one policy step
    def physics(self, world: World, data, target, kp, kd, a_seq=None, delay_sub=None):
        """Advance every world by one policy step: DECIMATION physics substeps, with the PD torques recomputed from the current
        joint state before each one (spec 1.5)."""
        mx = world.model.tree_replace({k: getattr(world, k) for k in WORLD_FIELDS})
        slim = bool(self.cfg.speed_limit)
        dmax = self.cfg.delay_max_substeps
        if dmax <= 0:
            def one(m_, d, tg, kp_, kd_):
                def substep(_, dd):
                    return mjx.step(m_, dd.replace(ctrl=task.torques(dd.qpos[7:], dd.qvel[6:], tg, kp_, kd_, speed_limit=slim, robot=self.robot)))

                return jax.lax.fori_loop(0, task.DECIMATION, substep, d)

            return jax.vmap(one, in_axes=(self.axes, 0, 0, 0, 0))(mx, data, target, kp, kd)

        a_c, a_1, a_2 = a_seq
        def one_sub(m_, d, ac, a1, a2, ds, kp_, kd_):
            def substep(sub, dd):
                tg = jnp.clip(jnp.where(ds <= sub, ac, jnp.where(ds <= sub + task.DECIMATION, a1, a2)), -task.ACTION_CLIP, task.ACTION_CLIP)
                return mjx.step(m_, dd.replace(ctrl=task.torques(dd.qpos[7:], dd.qvel[6:], tg, kp_, kd_, speed_limit=slim, robot=self.robot)))

            return jax.lax.fori_loop(0, task.DECIMATION, substep, d)

        return jax.vmap(one_sub, in_axes=(self.axes, 0, 0, 0, 0, 0, 0, 0))(mx, data, a_c, a_1, a_2, delay_sub, kp, kd)

    def physics_term(self, world: World, data, target, kp, kd, a_seq=None, delay_sub=None):
        """`physics` in the simulator of the run. Also returns whether a contact ends the episode, and the share of the possible contacts in use."""
        if self.cfg.physics == "nabla":
            data, forces, nacon = self.physics_nabla(world, data, target, kp, kd, a_seq=a_seq, delay_sub=delay_sub)
            return data, (jnp.linalg.norm(forces, axis=-1) > task.CONTACT_FORCE).any(-1), nacon
        data = self.physics(world, data, target, kp, kd, a_seq=a_seq, delay_sub=delay_sub)
        contact = self.contact_termination(data) if self.robot.min_upright is None else jnp.zeros((self.N,), dtype=bool)
        return data, contact, data._impl.nacon[0] / data._impl.contact__dist.shape[0]

    def contact_termination(self, data):
        """Net contact force above 1 N on a termination body after the last substep."""
        return (jnp.linalg.norm(self.collider_forces(data), axis=-1) > task.CONTACT_FORCE).any(-1)

    def collider_forces(self, data):
        """(N, n, 3) world-frame net contact force on each termination collider (one per body) after the last substep, rebuilt
        from the solver's constraint forces: every contact of the (global) contact pool is decoded from its 4 pyramid rows into
        a force in its contact frame, turned into the world frame, and summed per (world, collider)."""
        im, N = data._impl, self.N
        n_slots = int(self.term_slot.max()) + 1
        valid = jnp.arange(im.contact__dist.shape[0]) < im.nacon[0]
        w, rows = im.contact__worldid, im.contact__efc_address
        p = im.efc__force[jnp.clip(w, 0, N - 1)[:, None], jnp.maximum(rows, 0)] * (rows >= 0)
        mu = im.contact__friction
        f = jnp.stack((p.sum(-1), (p[:, 0] - p[:, 1]) * mu[:, 0], (p[:, 2] - p[:, 3]) * mu[:, 1]), -1)  # contact frame
        F = (im.contact__frame * f[:, :, None]).sum(1)  # world frame: frame^T f
        slot_of = jnp.asarray(self.term_slot)
        slot = jnp.maximum(slot_of[im.contact__geom[:, 0]], slot_of[im.contact__geom[:, 1]])
        hit = valid & (slot >= 0)
        idx = jnp.clip(w, 0, N - 1) * n_slots + jnp.maximum(slot, 0)
        acc = jnp.zeros((N * n_slots, 3)).at[idx].add(jnp.where(hit[:, None], F, 0.0))
        return acc.reshape(N, n_slots, 3)

    def _fresh(self, key, origin):
        """Fresh values for every env, which `_reset` applies where an episode ended (spec 8 and 9): pose, velocities, PD gain
        scales, action delay, command and gait frequency, gait offsets and push interval."""
        N, robot = self.N, self.robot
        J = robot.joints
        k = jax.random.split(key, 9)
        q = robot.default_q * jax.random.uniform(k[0], (N, J), minval=robot.spawn_q_scale[0], maxval=robot.spawn_q_scale[1])
        xy = origin[:, :2] + jax.random.uniform(k[1], (N, 2), minval=-robot.spawn_xy, maxval=robot.spawn_xy)
        if robot.spawn_yaw:
            half_yaw = jax.random.uniform(jax.random.fold_in(k[1], 1), (N,), minval=-0.5 * robot.spawn_yaw, maxval=0.5 * robot.spawn_yaw)
            zeros = jnp.zeros_like(half_yaw)
            quat = jnp.stack((jnp.cos(half_yaw), zeros, zeros, jnp.sin(half_yaw)), axis=-1)
        else:
            quat = jnp.broadcast_to(jnp.asarray([1.0, 0.0, 0.0, 0.0]), (N, 4))
        qpos = jnp.concatenate((xy, origin[:, 2:3] + robot.spawn_height, quat, q), -1)
        qvel = jnp.concatenate((jax.random.uniform(k[2], (N, 6), minval=-robot.spawn_vel, maxval=robot.spawn_vel), jnp.zeros((N, J))), -1)
        kp = jax.random.uniform(k[3], (N, J), minval=self.cfg.gain_scale[0], maxval=self.cfg.gain_scale[1])
        kd = jax.random.uniform(k[4], (N, J), minval=self.cfg.gain_scale[0], maxval=self.cfg.gain_scale[1])
        max_d = self.cfg.delay_max_substeps if self.cfg.delay_max_substeps > 0 else task.MAX_DELAY
        delay = jax.random.randint(k[5], (N,), 0, max_d + 1)
        cmd, freq = task.sample_commands(k[6], N, robot)
        return qpos, qvel, kp, kd, delay, cmd, freq, task.sample_phase_offsets(k[7], N), self._push_interval(k[8])

    def _push_interval(self, key):
        """Steps until each env's next push, drawn from PUSH_INTERVAL (in seconds)."""
        lo, hi = self.robot.push_interval
        u = jax.random.uniform(key, (self.N,), minval=lo, maxval=hi)
        return (u / task.DT).astype(jnp.int32)

    def _reset(self, s: State, done, key, fell=None) -> State:
        """Replace the state of the envs where `done` is set by freshly drawn values. `fell`: the envs whose episode ended in a
        fall (with SimCfg.stagger their next episode gets a drawn time-out step)."""
        qpos, qvel, kp, kd, delay, cmd, freq, offset, push_at = self._fresh(key, s.world.origin)
        on, on2 = done[:, None], done  # the reset mask, shaped for fields with a trailing axis and for per-env scalars
        d = s.data
        t_end = s.t_end
        if self.cfg.stagger:
            drawn = jax.random.randint(jax.random.fold_in(key, 7), (self.N,), 1, task.MAX_EPISODE + 1)
            t_end = jnp.where(done, jnp.where(fell, drawn, task.MAX_EPISODE), s.t_end)
        if self.cfg.push_stagger:
            u_pt = jax.random.uniform(jax.random.fold_in(key, 11), (self.N,))
            pt_new = jnp.minimum((u_pt * push_at).astype(jnp.int32), jnp.maximum(push_at - 1, 0))
            push_t_new = jnp.where(on2, pt_new, s.push_t)
        else:
            push_t_new = jnp.where(on2, 0, s.push_t)
        # the solver's warm start (the previous acceleration) belongs to the old state, so it is cleared too
        d = d.replace(qpos=jnp.where(on, qpos, d.qpos), qvel=jnp.where(on, qvel, d.qvel), qacc_warmstart=jnp.where(on, 0.0, d.qacc_warmstart))
        a_prev2 = None if s.a_prev2 is None else jnp.where(on, 0.0, s.a_prev2)
        return s._replace(data=d, a_last=jnp.where(on, 0.0, s.a_last), a_prev2=a_prev2, kp=jnp.where(on, kp, s.kp), kd=jnp.where(on, kd, s.kd),
                          delay=jnp.where(on2, delay, s.delay), cmd=jnp.where(on, cmd, s.cmd), freq=jnp.where(on2, freq, s.freq),
                          offset=jnp.where(on, offset, s.offset), t=jnp.where(on2, 0, s.t), t_end=t_end, push_t=push_t_new,
                          push_at=jnp.where(on2, push_at, s.push_at), ep_sums=jnp.where(on, 0.0, s.ep_sums))  # fmt: skip

    def step(self, s: State, action) -> tuple[State, Transition]:
        """One policy step of all envs, in the order of the module docstring. Returns the next state, with the observations
        for the next action, and the step's Transition."""
        N = self.N
        key, k_reset, k_cmd, k_push, k_push_at, k_obs = jax.random.split(s.key, 6)
        a = action.astype(jnp.float32)
        if self.cfg.delay_max_substeps > 0:
            a_p2 = s.a_last if s.a_prev2 is None else s.a_prev2
            target = jnp.clip(task.delay_blend(s.delay, a, s.a_last, a_p2), -task.ACTION_CLIP, task.ACTION_CLIP)
            data, term_contact, nacon_share = self.physics_term(s.world, s.data, target, s.kp, s.kd, a_seq=(a, s.a_last, a_p2), delay_sub=s.delay)
        else:
            target = jnp.clip(jnp.where(s.delay[:, None] == 0, a, s.a_last), -task.ACTION_CLIP, task.ACTION_CLIP)
            data, term_contact, nacon_share = self.physics_term(s.world, s.data, target, s.kp, s.kd)
        s1_qpos, s1_qvel = data.qpos, data.qvel
        t = s.t + 1
        v = self.view(s1_qpos, s1_qvel, s.world.heights)
        rb, foot_h, clearance = v.robot, v.foot_h, v.clearance
        # a physics failure (MuJoCo Warp's heightfield contacts can blow up under violent motion) ends the episode unrewarded
        diverged = ~(jnp.isfinite(s1_qpos).all(-1) & jnp.isfinite(s1_qvel).all(-1)) | (jnp.abs(s1_qvel) > DIVERGED).any(-1)
        fell = term_contact if self.robot.min_upright is None else (rb.R[:, 2, 2] < self.robot.min_upright)
        terminated = fell | diverged
        timeout = t > s.t_end
        done = terminated | timeout
        parts = task.weighted(task.reward_terms(rb, foot_h, a, s.a_last, s.cmd, s.phase, self.robot), self.reward_cfg, s.scale)
        if self.waist_roll is not None:
            torso = task.torso_roll_parts(rb, self.waist_roll, self.cfg.torso_roll_cost, self.cfg.torso_roll_rate_cost)
            parts.update(zip(task.TORSO_TERMS, torso))
        parts = jnp.where(diverged[:, None], 0.0, jnp.stack([parts[k] for k in self.reward_names], -1))
        reward = parts.sum(-1)
        _, critic_final = task.observations(rb, a, s.cmd, s.phase, robot_cfg=self.robot)
        ep_sums = s.ep_sums + parts
        fin = done.astype(jnp.float32)
        # term_geom: how often imagination's geometric termination (a collider below the terrain) agrees with the contact one;
        # nacon: the share of the contact pool in use
        stats = {"reward": reward.mean(), "done": fin.sum(), "terminated": terminated.sum().astype(jnp.float32),
                 "len_sum": (fin * t).sum(), "rew_sums": (fin[:, None] * ep_sums).sum(0) / (task.MAX_EPISODE * task.DT),
                 "term_geom": (((clearance.min(-1) < 0) == terminated) | diverged).mean(), "diverged": diverged.sum().astype(jnp.float32),
                 "nacon": nacon_share}  # fmt: skip
        s1 = s._replace(data=data, a_last=a, a_prev2=(None if s.a_prev2 is None else s.a_last), t=t, ep_sums=ep_sums)

        # resets and the curriculum
        scale, avg_len = task.curriculum_step(self.curriculum_cfg, s.scale, s.avg_len, t.astype(jnp.float32), done, N)
        s1 = self._reset(s1, done, k_reset, terminated)._replace(scale=scale, avg_len=avg_len)

        # gait phase with the current command, then command resampling
        phase = task.gait_phase(s1.t, s1.freq, s1.offset, s1.cmd)
        resample = s1.t % self.robot.command_steps == 0
        cmd2, freq2 = task.sample_commands(k_cmd, N, self.robot)
        cmd, freq = jnp.where(resample[:, None], cmd2, s1.cmd), jnp.where(resample, freq2, s1.freq)

        # pushes
        push_t = s1.push_t + 1
        push = push_t == s1.push_at
        qvel = s1.data.qvel
        vxy = self.robot.push_speed * jax.random.uniform(k_push, (N, 2), minval=-1.0, maxval=1.0)
        qvel = qvel.at[:, :2].set(jnp.where(push[:, None], vxy, qvel[:, :2]))
        push_at = jnp.where(push, self._push_interval(k_push_at), s1.push_at)
        data = s1.data.replace(qvel=qvel)

        qp = data.qpos
        # the robot after resets and pushes, with only the fields that the observations read (no frames)
        view = task.Robot(qp[:, :3], quat_to_mat(qp[:, 3:7]), qvel[:, :3], qvel[:, 3:6], qp[:, 7:], qvel[:, 6:], None, None, None)
        obs, critic = task.observations(view, s1.a_last, cmd, phase, k_obs, self.robot)
        stats.update({"scale": scale, "avg_len": avg_len, "pushes": push.sum().astype(jnp.float32)})
        s2 = s1._replace(data=data, obs=obs, critic=critic, cmd=cmd, freq=freq, phase=phase, push_t=jnp.where(push, 0, push_t), push_at=push_at,
                         key=key)  # fmt: skip
        tr = Transition(s.data.qpos, s.data.qvel, target, s1_qpos, s1_qvel, reward, terminated, timeout & ~terminated, diverged, parts,
                        critic_final, clearance, stats)  # fmt: skip
        return s2, tr
