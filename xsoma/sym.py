"""Exact left-right equivariance of the networks by weight ties.

The G1, its physics, the task (commands, gait clock, rewards) and the randomization are symmetric under the sagittal mirror
M = diag(1, -1, 1): left and right joints swap, roll and yaw joints change sign. The policy commutes with the mirror,
pi(P_obs o) = P_act pi(o), and so does the world model, so every sample trains both body sides. The critic is invariant.

P_obs and P_act are signed permutations and involutions. The hidden layers use the swap of unit i with unit i + n/2, which
commutes with pointwise activations and RMSNorm. A weight matrix W (in, out) commutes when
W[j, o] = s_in[j] s_out[o] W[p_in[j], p_out[o]]. No forward or backward kernel changes:
(1) the start weights are projected onto the tied set and made orthogonal again (`tie_init`; the polar factor of a tied
    matrix is tied),
(2) every gradient is projected before the optimizer step, G <- 0.5 (G + P G P^T) (`proj`). Adam is elementwise and Muon's
    Newton-Schulz is a polynomial in the matrix, so a tied gradient gives a tied step.
--pi_sym_until N stops the projection of the policy's gradients at iteration N.

`check` compares the maps with task.observations, the forward kinematics and the rewards on the machine, and tests the
equivariance of the networks with tied weights. It raises on a failure.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from . import nets, task
from .rot import quat_to_mat

M3 = np.asarray([1.0, -1.0, 1.0], np.float32)


def _id(n, sign=None):
    return np.arange(n), (np.ones(n, np.float32) if sign is None else np.asarray(sign, np.float32))


def swap(n):
    assert n % 2 == 0, f"the mirror ties need even layer widths, got {n}"
    return (np.arange(n) + n // 2) % n, np.ones(n, np.float32)


def cat(*maps):
    """The map of a concatenated vector."""
    perm, sign, off = [], [], 0
    for p, s in maps:
        perm.append(np.asarray(p) + off)
        sign.append(np.asarray(s, np.float32))
        off += len(p)
    return np.concatenate(perm), np.concatenate(sign)


def _partner(name):
    return name.replace("left_", "@").replace("right_", "left_").replace("@", "right_")


def infer_mirror_from_model(mj_model, joint_ids, joint_names):
    """The mirror (permutation, sign) of the hinge joints, from their anchors and axes in the world frame at q = 0."""
    import mujoco

    d = mujoco.MjData(mj_model)
    d.qpos[:] = 0.0
    for j in range(mj_model.njnt):
        if mj_model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            d.qpos[mj_model.jnt_qposadr[j] + 3] = 1.0
    mujoco.mj_forward(mj_model, d)
    names = list(joint_names)
    M = np.asarray([1.0, -1.0, 1.0], dtype=np.float64)
    anchors = np.asarray([d.xanchor[jid] for jid in joint_ids], dtype=np.float64)
    axes = np.asarray([d.xaxis[jid] for jid in joint_ids], dtype=np.float64)
    J = len(names)
    perm, sign = np.empty(J, dtype=np.int64), np.empty(J, dtype=np.float32)
    for i in range(J):
        ref_p = anchors[i] * M
        ref_a = -(axes[i] * M)  # reflected axial vector: det(M) M a
        p_dist = np.linalg.norm(anchors - ref_p[None], axis=-1)
        a_dot = axes @ ref_a
        cands = [k for k in range(J) if p_dist[k] < 1e-2 and abs(a_dot[k]) > 0.99]
        if len(cands) > 1:
            partner = _partner(names[i])
            named = [k for k in cands if names[k] == partner]
            cands = named if named else [min(cands, key=lambda k: p_dist[k])]
        assert len(cands) == 1, f"could not uniquely infer mirror partner for joint {names[i]!r}"
        k = cands[0]
        perm[i] = k
        sign[i] = float(np.sign(a_dot[k]))
    assert np.array_equal(perm[perm], np.arange(J)) and np.array_equal(sign[perm], sign), "inferred mirror map is not an involution"
    return perm, sign


def _sole_mirror(sim):
    """The mirror permutation of the sole collider points, from their world coordinates in the default pose."""
    p0 = jnp.zeros((1, 3), jnp.float32)
    R0 = jnp.eye(3, dtype=jnp.float32)[None]
    q0 = jnp.asarray(sim.robot.default_q, jnp.float32)[None]
    P, Rs = sim.kin.forward(p0, R0, q0)
    pts = np.asarray(P[0, sim.sole_frame] + np.einsum("nij,nj->ni", np.asarray(Rs[0, sim.sole_frame]), sim.sole_local), np.float64)
    M = np.asarray([1.0, -1.0, 1.0], np.float64)
    n = len(pts)
    perm = np.empty(n, dtype=np.int64)
    for i in range(n):
        ref = pts[i] * M
        dists = np.linalg.norm(pts - ref[None], axis=-1)
        k = int(np.argmin(dists))
        assert dists[k] < 1e-2, f"sole point {i} has no mirror partner (min dist {dists[k]:.4f})"
        perm[i] = k
    assert np.array_equal(perm[perm], np.arange(n)), "sole mirror map is not an involution"
    return perm, np.ones(n, np.float32)


def build(xs):
    """The signed permutations of the observation, action, and world model, and the per-layer maps."""
    sim, m = xs.sim, xs.sim.m
    robot = sim.robot
    PJ = infer_mirror_from_model(m, list(range(1, m.njnt)), robot.dof)
    PJ_pos = (PJ[0], np.ones(len(PJ[0]), np.float32))  # positive per-joint scalars (kp, kd) swap without sign flip
    V, W = _id(3, M3), _id(3, -M3)  # a vector and a pseudovector (angular velocity) in a mirrored frame
    TILT = _id(6, [1.0, -1.0, -1.0, 1.0, 1.0, -1.0])  # mat_to_6d(M T M)
    LR = (np.asarray([1, 0]), np.ones(2, np.float32))  # a (left, right) pair
    term = {"actions": PJ, "base_ang_vel": W, "command_ang_vel": _id(1, [-1.0]), "command_lin_vel": _id(2, [1.0, -1.0]),
            "cos_phase": LR, "dof_pos": PJ, "dof_vel": PJ, "projected_gravity": V, "sin_phase": LR}  # fmt: skip
    obs = cat(*[term[name] for name, _ in task.actor_layout(robot.joints)])
    mass_names = list(robot.mass_bodies)
    MASS = (np.asarray([mass_names.index(_partner(n)) for n in mass_names]), np.ones(len(mass_names), np.float32))
    XI = cat(PJ_pos, PJ_pos, MASS, _id(1), V, _id(1))  # kp, kd, mass_scales, torso_add, torso_com, friction
    SOLES = _sole_mirror(sim)
    wm_in = cat(_id(1), TILT, V, W, PJ, PJ, SOLES, PJ, XI)
    wm_out = cat(V, W, V, W, PJ, PJ)
    critic_in = cat(_id(1), TILT, V, W, PJ, PJ, PJ, _id(3, [1.0, -1.0, -1.0]), LR, LR)
    for p, s in (obs, PJ, wm_in, wm_out, critic_in):
        assert np.array_equal(p[p], np.arange(len(p))) and np.array_equal(s[p], s), "a mirror map is not an involution"
    return {
        "obs": obs, "act": PJ, "wm_in": wm_in, "wm_out": wm_out, "soles": SOLES, "xi": XI, "critic_in": critic_in,
        "pi": [obs, *(swap(int(x)) for x in xs.cfg.pi_hidden.split(",")), PJ],
        "wm": [wm_in, *(swap(int(x)) for x in xs.cfg.wm_hidden.split(",")), wm_out],
        "critic": [critic_in, *(swap(int(x)) for x in xs.cfg.critic_hidden.split(",")), _id(nets.HLG_ATOMS)],
    }


def rn(st, m):
    """The running mean and variance over the data and its mirror image. Every real sample counts once."""
    p, s = jnp.asarray(m[0]), jnp.asarray(m[1])
    mu, mirrored = st["mean"], st["mean"][p] * s
    mean = 0.5 * (mu + mirrored)
    var = 0.5 * (st["var"] + st["var"][p]) + 0.25 * jnp.square(mu - mirrored)
    return {**st, "mean": mean, "var": var}


def app(x, m):
    """P x on the last axis."""
    return jnp.take(x, jnp.asarray(m[0]), axis=-1) * jnp.asarray(m[1])


def _take(x, m, axis, xp):
    p = m[0]
    if np.array_equal(p, (np.arange(len(p)) + len(p) // 2) % len(p)):
        return xp.roll(x, len(p) // 2, axis)
    return xp.take(x, xp.asarray(p), axis=axis)


def _mirror(x, mi, mo, xp=jnp):
    """P x P^T of one leaf of a layer: the weight matrix (in, out) or a vector with one value per output unit."""
    if x.ndim == 2:
        y = _take(_take(x, mi, 0, xp), mo, 1, xp)
        if not np.all(mi[1] == 1.0):
            y = y * xp.asarray(mi[1], x.dtype)[:, None]
    else:
        y = _take(x, mo, 0, xp)
    return y if np.all(mo[1] == 1.0) else y * xp.asarray(mo[1], x.dtype)


def proj(layers, maps):
    """The layers' leaves (weights or gradients) projected onto the tied set."""
    return [{k: 0.5 * (x + _mirror(x, maps[i], maps[i + 1])) for k, x in layer.items()} for i, layer in enumerate(layers)]


TIE = None  # quick.py: what takes the place of tie_init while the start is traced


def tie_init(layers, maps):
    """Start weights on the tied set. A weight matrix keeps its orthogonality and gain (the policy's orthogonal init)."""
    if TIE is not None:
        return TIE(layers, maps)
    out = []
    for i, layer in enumerate(layers):
        new = {}
        for k, x in layer.items():
            x = np.asarray(x, np.float64)
            tie = lambda y: 0.5 * (y + _mirror(y, maps[i], maps[i + 1], np))  # noqa: E731
            y = tie(x)
            if k == "w":
                u, _, vt = np.linalg.svd(y, full_matrices=False)
                y = tie(u @ vt) * np.linalg.norm(x) / np.sqrt(min(x.shape))
            new[k] = jnp.asarray(y, jnp.float32)
        out.append(new)
    return out


def _mlp32(layers, x, act, eps):
    """nets.mlp_apply in float32, without the rounding of bf16."""
    for i, layer in enumerate(layers):
        x = x @ layer["w"] + layer["b"]
        if i == len(layers) - 1:
            return x
        if "rms_g" in layer:
            x = x * jax.lax.rsqrt((x * x).mean(-1, keepdims=True) + eps) * layer["rms_g"]
        x = act(x)


def check(xs, maps):
    """Test the maps and the equivariance on this machine. Raises AssertionError on a failure."""
    c, sim = xs.cfg, xs.sim
    robot, J = sim.robot, sim.robot.joints
    rng = np.random.default_rng(0)
    N = 256
    f32 = lambda x: jnp.asarray(x, jnp.float32)  # noqa: E731
    jm = lambda x: app(x, maps["act"])  # noqa: E731
    Mm = f32(M3[:, None] * M3[None, :])
    quat = rng.normal(size=(N, 4))
    S = (f32(rng.normal(size=(N, 3)) * [1.0, 1.0, 0.05] + [0.0, 0.0, 0.8]), quat_to_mat(f32(quat / np.linalg.norm(quat, axis=-1, keepdims=True))),
         f32(rng.normal(size=(N, 3))), f32(rng.normal(size=(N, 3))), f32(robot.default_q + 0.3 * rng.normal(size=(N, J))), f32(rng.normal(size=(N, J))))  # fmt: skip
    Sm = (S[0] * M3, S[1] * Mm, S[2] * M3, -(S[3] * M3), jm(S[4]), jm(S[5]))  # the mirrored states
    flat = jnp.zeros_like(jnp.asarray(sim.heights))  # a flat ground: the mixed terrain itself has no mirror image
    v, vm = sim.view_state(S, flat), sim.view_state(Sm, flat)
    a, a0 = f32(rng.normal(size=(N, J))), f32(rng.normal(size=(N, J)))
    cmd, phase = f32(rng.uniform(-1, 1, size=(N, 3))), f32(rng.uniform(-np.pi, np.pi, size=(N, 2)))
    cmdm, phasem = cmd * f32([1.0, -1.0, -1.0]), phase[:, ::-1]
    res = []  # (name, largest error, size of the values, the bound on error / max(1, size))

    def add(name, got, want, tol=1e-3):
        got, want = np.asarray(got, np.float64), np.asarray(want, np.float64)
        res.append((name, float(np.abs(got - want).max()), float(np.sqrt((want * want).mean()) + 1e-12), tol))

    # 1. the constants of the task are mirror symmetric
    for name, x in (("kp", robot.kp), ("kd", robot.kd), ("effort", robot.effort), ("pose weights", robot.pose_weights)):
        add(name, x[maps["act"][0]], x)
    add("default pose", jm(f32(robot.default_q)), robot.default_q)
    # 2. forward kinematics: the frames and the terrain clearances of a mirrored state
    add("foot points", vm.robot.foot_p, v.robot.foot_p[:, ::-1] * M3)
    add("ankle links", vm.robot.feet_p, v.robot.feet_p[:, ::-1] * M3)
    add("ankle rotations", vm.robot.feet_R, v.robot.feet_R[:, ::-1] * Mm)
    add("body angular velocity", vm.robot.w, -(v.robot.w * M3))
    add("termination clearances (sorted)", jnp.sort(vm.clearance, -1), jnp.sort(v.clearance, -1))
    # 3. the observation and the reward
    add("observation", task.observations(vm.robot, jm(a0), cmdm, phasem, robot_cfg=robot)[0],
        app(task.observations(v.robot, a0, cmd, phase, robot_cfg=robot)[0], maps["obs"]))
    r = task.reward_terms(v.robot, v.foot_h, a, a0, cmd, phase, robot)
    rm = task.reward_terms(vm.robot, vm.foot_h, jm(a), jm(a0), cmdm, phasem, robot)
    add("reward terms", jnp.stack([rm[k] for k in task.TERMS]), jnp.stack([r[k] for k in task.TERMS]))
    # 4. the policy with tied weights
    o = f32(rng.normal(size=(N, robot.actor_dim)))
    pi0 = nets.pi_init(jax.random.PRNGKey(1), robot.actor_dim, J, hidden=tuple(int(x) for x in c.pi_hidden.split(",")))
    pi1 = tie_init(pi0, maps["pi"])
    add("policy", _mlp32(pi1, app(o, maps["obs"]), jax.nn.elu, 1e-6), jm(_mlp32(pi1, o, jax.nn.elu, 1e-6)))
    # 5. the world model. Holosoma's MJCF gives two spheres of the left sole a radius of 10 mm and their partners on the right 8 mm, so
    # the sole clearances agree to 2 mm only. The tied network itself is exact.
    add("sole clearances", vm.soles, app(v.soles, maps["soles"]), 5e-3)
    xi = f32(rng.normal(size=(N, xs.xi_dim)))
    tgt = f32(robot.default_q + 0.2 * rng.normal(size=(N, J)))
    add("world-model inputs", nets.wm_inputs(Sm, vm.height, vm.soles, jm(tgt), app(xi, maps["xi"])), app(nets.wm_inputs(S, v.height, v.soles, tgt, xi), maps["wm_in"]), 5e-3)
    wm0, _ = nets.wm_init(jax.random.PRNGKey(2), xs.wm_in, 12 + 2 * J, tuple(int(x) for x in c.wm_hidden.split(",")))
    wm0["net"][-1]["w"] = f32(rng.normal(size=wm0["net"][-1]["w"].shape) * 0.05)
    wm1 = tie_init(wm0["net"], maps["wm"])
    x_wm = f32(rng.normal(size=(N, xs.wm_in)))
    add("world model", _mlp32(wm1, app(x_wm, maps["wm_in"]), jax.nn.silu, 1e-5), app(_mlp32(wm1, x_wm, jax.nn.silu, 1e-5), maps["wm_out"]), 1e-3)
    if c.critic:
        c_hidden = tuple(int(x) for x in c.critic_hidden.split(","))
        cr0, _ = nets.critic_init(jax.random.PRNGKey(3), len(maps["critic_in"][0]), hidden=c_hidden)
        cr0["net"][-1]["w"] = f32(rng.normal(size=cr0["net"][-1]["w"].shape) * 0.05)
        cr1 = tie_init(cr0["net"], maps["critic"])
        x_cr = f32(rng.normal(size=(N, len(maps["critic_in"][0]))))
        add("critic", _mlp32(cr1, app(x_cr, maps["critic_in"]), jax.nn.elu, 1e-5), _mlp32(cr1, x_cr, jax.nn.elu, 1e-5), 1e-3)
    bad = [name for name, e, scale, tol in res if not e <= tol * max(1.0, scale)]
    print(f"[sym] mirror maps of {J} joints: " + ("the networks commute with the mirror" if not bad else "FAILED"), flush=True)
    assert not bad, "the mirror maps failed: " + ", ".join(f"{name} (error {e:.1e}, scale {scale:.1e})" for name, e, scale, _ in res if name in bad)
