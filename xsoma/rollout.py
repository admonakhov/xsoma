"""The rollouts in the world model: `imagine` for the policy update and `wm_rollout` for the fit of the world model itself.

A step has two parts. The networks run as matrix products and kernels for the normalized layers (fast.py). Everything between the world
model's output and the next observation (state integration, forward kinematics, terrain heights, reward, termination) is one CUDA kernel
per direction (tailk.py), so a rollout stores few arrays for the backward pass.

The state between two steps is one packed array S (batch, 18 + 2 J): p, R (row-major), v, w (world frame), q, qd. What the networks need
from it is one packed array F of features: pelvis height, tilt (6), body-frame velocities, sole clearances, projected gravity.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from . import fast, nets, tailk, task
from .sim import unflatten

F32 = jnp.float32
sg = jax.lax.stop_gradient
SP, SR, SV, SW, SQ = 0, 3, 12, 15, 18  # offsets of p, R, v, w, q in the packed state
FW, FS = 10, 13  # offsets in the packed features: the angular velocity in the body frame, and the soles (then gravity)
CC, CCOS, CSIN, CSW, CNQ = 0, 3, 5, 7, 9  # offsets in a step's context: command, cos / sin phase, swing height, noise


def pack_state(S):
    p, R, v, w, q, qd = S
    return jnp.concatenate((p, R.reshape(R.shape[:-2] + (9,)), v, w, q, qd), -1)


def _cols(x, at, n):
    return [x[:, at + i] for i in range(n)]


def _yaw_cs(R):
    """cos and sin of the heading."""
    n = jnp.sqrt(R[0][0] * R[0][0] + R[1][0] * R[1][0] + 1e-9)
    return R[0][0] / n, R[1][0] / n


def _rtx(M, x):  # M^T x
    return [M[0][i] * x[0] + M[1][i] * x[1] + M[2][i] * x[2] for i in range(3)]


def _dot(a, b):
    """Matrix product with a constant matrix in full float32 (the default matmul precision of the training is bf16)."""
    return jax.lax.dot_general(a, b, (((1,), (0,)), ((), ())), precision=jax.lax.Precision.HIGHEST)


@jax.custom_vjp
def act_clip(a, k):
    """The actions `a` unchanged. Backward, the gradient of each rollout is cut to `k` times the typical length of all rollouts (--cot_clip).
    The typical length is a root mean square in which a few very large gradients count little."""
    return a


def _act_clip_bwd(k, g):
    gf = g.astype(F32)
    nrm = jnp.sqrt(jnp.sum(gf * gf, axis=-1))
    live = nrm > 0.0
    act = live.astype(F32)
    cnt = jnp.maximum(act.sum(), jnp.float32(1.0))
    p05 = jnp.square((jnp.sqrt(jnp.where(live, nrm, jnp.float32(0.0))) * act).sum() / cnt)
    nw = jnp.minimum(nrm, jnp.float32(4.0) * p05)
    ref = jnp.sqrt((nw * nw * act).sum() / cnt)
    ref = jnp.where(jnp.isfinite(ref) & (ref > 0.0), ref, jnp.float32(1.0))
    sc = jnp.minimum(jnp.float32(1.0), k * ref / (nrm + jnp.float32(1e-8)))
    sc = jnp.where(jnp.all(jnp.isfinite(nrm)), jnp.where(live, sc, jnp.float32(1.0)), jnp.float32(1.0))
    return g * sc[..., None].astype(g.dtype), jnp.zeros_like(k)


act_clip.defvjp(lambda a, k: (a, k), _act_clip_bwd)


def critic_features(S, Fe, a_last, cmd, cos_ph, sin_ph, robot=task.G1):
    """The critic's input: height and tilt, velocities, joints, last action, command and gait phase."""
    sqd = SQ + robot.joints
    return jnp.concatenate((Fe[:, :FS], S[:, SQ:sqd] - robot.default_q, task.DOF_VEL_SCALE * S[:, sqd:], a_last, cmd, cos_ph, sin_ph), -1)


class View:
    """The features of a state for the first step of a rollout. For all later steps, the kernel computes them."""

    def __init__(self, xs):
        sim, kin = xs.sim, xs.sim.kin
        J = sim.robot.joints
        self.sqd = SQ + J
        self.x0, self.hs = float(sim.x0), float(sim.hs)
        self.nc, self.ns = len(sim.coll_frame), len(sim.sole_frame)
        self.nF = FS + self.ns + 3
        self.sim = None
        depth = {1: 0}
        for b in kin.order:
            assert kin.parent[b] in depth, "every needed body hangs from the pelvis"
            depth[b] = depth[kin.parent[b]] + 1
        # two segments: A = the bodies up to SEG joints below the pelvis (root: the pelvis), B = the bodies below those (root:
        # their ancestor at depth SEG). A body's transform in its root's frame is a product of at most three hinge matrices
        # (and constant ones), so it is a constant matrix times the 27 products of (1, cos, sin) of the chain's three joints.
        SEG = 3
        root, path = {}, {}
        for b in kin.order:
            pb = kin.parent[b]
            if depth[b] <= SEG:
                root[b], path[b] = 1, path.get(pb, []) + [b]
            elif depth[pb] == SEG:
                root[b], path[b] = pb, [b]
            else:
                root[b], path[b] = root[pb], path[pb] + [b]
        hinges = {b: tuple(int(kin.col[x]) for x in path[b] if kin.col[x] >= 0) for b in kin.order}
        if any(len(h) > 3 for h in hinges.values()):
            # The R1 wrist adds a fourth hinge to the second segment. Use full
            # forward kinematics for the rollout's initial state on such robots.
            self.sim = sim
            return
        every = sorted(set(hinges.values()))
        chains = [h for h in every if not any(o != h and o[: len(h)] == h for o in every)]
        bodies_a = [b for b in kin.order if depth[b] <= SEG]
        bodies_b = sorted((b for b in kin.order if depth[b] > SEG), key=lambda b: (bodies_a.index(root[b]), b))
        slot = {1: 0, **{b: i + 1 for i, b in enumerate(bodies_a + bodies_b)}}
        n_all, nch = len(slot), len(chains)
        self.n_all, self.nA, self.nch = n_all, len(bodies_a), nch
        self.rootB = [bodies_a.index(root[b]) for b in bodies_b]
        PA, A0, M = np.zeros((2 * J, nch * 9)), np.zeros(nch * 9), np.zeros((nch * 27, (n_all - 1) * 16))
        for ch, h in enumerate(chains):
            for pos in range(3):
                A0[ch * 9 + pos * 3] = 1.0
                if pos < len(h):
                    PA[h[pos], ch * 9 + pos * 3 + 1] = PA[J + h[pos], ch * 9 + pos * 3 + 2] = 1.0
        for b in bodies_a + bodies_b:
            ch = next(i for i, h in enumerate(chains) if h[: len(hinges[b])] == hinges[b])
            mono, hpos = {(0, 0, 0): np.eye(4)}, 0
            for x in path[b]:
                rot, pos = np.asarray(kin.rot[x], np.float64), np.asarray(kin.pos[x], np.float64)
                c_, s_, o_ = np.zeros((4, 4)), np.zeros((4, 4)), np.zeros((4, 4))
                o_[:3, 3], o_[3, 3] = pos, 1.0
                if kin.col[x] < 0:
                    o_[:3, :3] = rot
                    mono = {m: mat @ o_ for m, mat in mono.items()}
                else:  # Rodrigues: c I + (1 - c) a a^T + s K = a a^T + c (I - a a^T) + s K
                    ax = np.asarray(kin.axis[x], np.float64)
                    aa = np.outer(ax, ax)
                    K = np.array([[0.0, -ax[2], ax[1]], [ax[2], 0.0, -ax[0]], [-ax[1], ax[0], 0.0]])
                    o_[:3, :3], c_[:3, :3], s_[:3, :3] = rot @ aa, rot @ (np.eye(3) - aa), rot @ K
                    mono = {m[:hpos] + (ch_,) + m[hpos + 1 :]: mat @ loc for m, mat in mono.items() for ch_, loc in ((0, o_), (1, c_), (2, s_))}
                    hpos += 1
            for m, mat in mono.items():
                M[ch * 27 + m[0] * 9 + m[1] * 3 + m[2], (slot[b] - 1) * 16 : slot[b] * 16] = mat.reshape(16)
        self.PA, self.A0, self.M = np.asarray(PA, np.float32), np.asarray(A0, np.float32), np.asarray(M, np.float32)
        # outputs of the point matrix: pelvis, the two foot contact points, collider points, sole points (these get a terrain
        # lookup), then the two ankle-roll links and the columns 0 and 1 of their rotations
        out, cols_w = kin.out, []

        def point(body, local=None):
            e = [(slot[body], 3, 1.0)]
            if local is not None:
                e += [(slot[body], j, float(local[j])) for j in range(3)]
            cols_w.append(e)

        point(1), point(out[0]), point(out[1])
        for k, f in enumerate(sim.coll_frame):
            point(out[int(f)], sim.coll_local[k])
        for k, f in enumerate(sim.sole_frame):
            point(out[int(f)], sim.sole_local[k])
        self.KP = 3 + self.nc + self.ns
        point(out[2]), point(out[3])
        for j in (0, 1):
            for f in (2, 3):
                cols_w.append([(slot[out[f]], j, 1.0)])
        W = np.zeros((n_all * 4, len(cols_w)))
        for k, e in enumerate(cols_w):
            for n, j, wgt in e:
                W[n * 4 + j, k] += wgt
        self.W = np.asarray(W, np.float32)
        self.coll_radius, self.sole_radius = np.asarray(sim.coll_radius, np.float32), np.asarray(sim.sole_radius, np.float32)

    def table(self, heights):
        """The four corner heights of every terrain cell, (nx - 1, ny - 1, 4): h00, h10, h01, h11 of terrain.height."""
        h = heights
        return jnp.stack((h[:-1, :-1], h[1:, :-1], h[:-1, 1:], h[1:, 1:]), -1)

    def height(self, tab, x, y):
        """terrain.height with one lookup per point."""
        nx, ny = tab.shape[0] + 1, tab.shape[1] + 1
        fx, fy = (x - self.x0) / self.hs, (y - self.x0) / self.hs
        i = jnp.clip(jnp.floor(fx), 0, nx - 2).astype(jnp.int32)
        j = jnp.clip(jnp.floor(fy), 0, ny - 2).astype(jnp.int32)
        u, v = jnp.clip(fx - i, 0.0, 1.0), jnp.clip(fy - j, 0.0, 1.0)
        g = tab[i, j]
        h00, h10, h01, h11 = g[..., 0], g[..., 1], g[..., 2], g[..., 3]
        return jnp.where(u >= v, h00 + u * (h10 - h00) + v * (h11 - h10), h00 + v * (h01 - h00) + u * (h11 - h01))

    def chain(self, p, R, q):
        """Forward kinematics and the point matrix: (batch, 3, K) world coordinates (axis 1) of the outputs listed above."""
        trig = jnp.concatenate((jnp.cos(q), jnp.sin(q)), -1)
        A = (_dot(trig, self.PA) + self.A0).reshape(-1, self.nch, 3, 3)  # (1, cos, sin) of every chain's three joints
        phi = (A[:, :, 0, :, None, None] * A[:, :, 1, None, :, None] * A[:, :, 2, None, None, :]).reshape(-1, self.nch * 27)
        Bm = _dot(phi, self.M).reshape(-1, self.n_all - 1, 4, 4)  # every body's transform in the frame of its segment root
        T0 = jnp.stack([x for i in range(3) for x in (R[i][0], R[i][1], R[i][2], p[i])], -1).reshape(-1, 3, 1, 4)
        TA = (T0[:, :, :, :, None] * Bm[:, None, : self.nA, :, :]).sum(-2)  # (batch, 3, n, 4): T_root B
        Tp = jnp.concatenate([TA[:, :, i : i + 1, :] for i in self.rootB], 2)
        TB = (Tp[:, :, :, :, None] * Bm[:, None, self.nA :, :, :]).sum(-2)
        Tall = jnp.concatenate((T0, TA, TB), 2).reshape(-1, self.n_all * 4)
        O = _dot(Tall, self.W)
        return O.reshape(-1, 3, self.W.shape[1])

    def features(self, S, heights):
        """F of the states S = (p, R, v, w, q, qd)."""
        Sp = pack_state(S)
        R = [_cols(Sp, SR + 3 * i, 3) for i in range(3)]
        p, v, w, q, tab = _cols(Sp, SP, 3), _cols(Sp, SV, 3), _cols(Sp, SW, 3), Sp[:, SQ:self.sqd], self.table(heights)
        vb, wb = _rtx(R, v), _rtx(R, w)
        c, s = _yaw_cs(R)
        tilt = [c * R[0][0] + s * R[1][0], c * R[0][1] + s * R[1][1], -s * R[0][0] + c * R[1][0], -s * R[0][1] + c * R[1][1], R[2][0], R[2][1]]
        if self.sim is not None:
            v_sim = self.sim.view_state(S, heights)
            return jnp.concatenate((jnp.stack([v_sim.height] + tilt + vb + wb, -1), v_sim.soles,
                                    jnp.stack([-R[2][0], -R[2][1], -R[2][2]], -1)), -1)
        O = self.chain(p, R, q)
        KP, nc = self.KP, self.nc
        hh = self.height(tab, O[:, 0, :KP], O[:, 1, :KP])
        z = O[:, 2, :KP]
        height = z[:, 0] - hh[:, 0]
        soles = z[:, 3 + nc :] - self.sole_radius - hh[:, 3 + nc :]
        return jnp.concatenate((jnp.stack([height] + tilt + vb + wb, -1), soles, jnp.stack([-R[2][0], -R[2][1], -R[2][2]], -1)), -1)


def view(xs) -> View:
    if getattr(xs, "_view", None) is None:
        xs._view = View(xs)
    return xs._view


def imagine(xs, pi, taps, wm, wm_b, start, keys, scale, heights, critic=None, critic_b=None):
    """The loss of the policy: minus the mean return of c.pi_batch imagined rollouts of c.horizon steps from the states `start`, with the
    critic's value of the last state. taps: see fast.dense. Returns the loss and (statistics, the bf16 inputs of every policy layer at
    every step[, the critic's training data])."""
    c, B, H, vw = xs.cfg, xs.cfg.pi_batch, xs.cfg.horizon, view(xs)
    robot = xs.sim.robot
    J, sqd, period = robot.joints, vw.sqd, robot.command_steps
    assert H <= period, "at most one command resample per imagined rollout"
    use_critic = critic is not None and bool(c.critic)
    cot_k = jnp.float32(c.cot_clip)
    S0 = unflatten(start["s_qpos"], start["s_qvel"])
    xi, delay, offset, t0 = start["xi"], start["delay"], start["offset"], start["t"]

    def draws(k):  # the random numbers of one step
        k_o, k_c = jax.random.split(k)
        k1, k2 = jax.random.split(k_o)
        cmd2, freq2 = task.sample_commands(k_c, B, robot)
        return jax.random.uniform(k1, (B, J), minval=-0.01, maxval=0.01), jax.random.uniform(k2, (B, J), minval=-0.1, maxval=0.1), cmd2, freq2

    n_q, n_qd, cmd2s, freq2s = jax.vmap(draws)(keys)
    if c.sim2real:
        # the IMU's errors: a constant tilt (3.5 degrees) and rate offset (0.05 rad/s) per rollout, plus noise at every step
        k_b1, k_b2, k_s1, k_s2 = jax.random.split(jax.random.fold_in(keys[0], 91), 4)
        b_g = jnp.concatenate((jax.random.uniform(k_b1, (B, 2), minval=-0.06, maxval=0.06), jnp.zeros((B, 1), F32)), -1)
        b_w = jax.random.uniform(k_b2, (B, 3), minval=-0.05, maxval=0.05)
        n_w = jax.random.uniform(k_s1, (H, B, 3), minval=-0.20, maxval=0.20) + b_w[None]
        n_g = jax.random.uniform(k_s2, (H, B, 3), minval=-0.05, maxval=0.05) + b_g[None]
    else:
        n_w = n_g = None
    kstar = (period - 1 - t0) % period
    kc, env = jnp.minimum(kstar, H - 1), jnp.arange(B)
    after = jnp.arange(H)[:, None] > kstar[None, :]
    cmds = jnp.where(after[..., None], cmd2s[kc, env][None], start["cmd"][None])
    freqs = jnp.where(after, freq2s[kc, env][None], start["freq"][None])
    ph = jax.vmap(task.gait_phase, in_axes=(0, 0, None, 0))(t0[None, :] + jnp.arange(1, H)[:, None], freqs[:-1], offset, cmds[:-1])
    phases = jnp.concatenate((start["phase"][None], ph), 0)
    if use_critic:
        after_H = H > kstar
        cmd_H = jnp.where(after_H[:, None], cmd2s[kc, env], start["cmd"])
        phase_H = task.gait_phase(t0 + H, freqs[-1], offset, cmds[-1])
        cph_H, sph_H = jnp.cos(phase_H), jnp.sin(phase_H)
    ctx = jnp.concatenate((cmds, jnp.cos(phases), jnp.sin(phases), task.swing_height(phases), n_q, n_qd), -1)  # (H, B, 9 + 2 J)
    in_mean, in_std = wm_b["in_norm"]["mean"], jnp.sqrt(wm_b["in_norm"]["var"] + 1e-2**2)  # nets.rn_apply
    in_inv = 1.0 / in_std
    nxi = xi.shape[-1]
    im_body, ii_body = in_mean[:-nxi], in_inv[:-nxi]
    xi_norm = (xi - in_mean[-nxi:]) * in_inv[-nxi:]
    tail, table, ns = tailk.make(xs), vw.table(heights), vw.ns
    aux = (table, tailk.pack_consts(table, scale, nets.rn_std(wm_b["out_norm"], 1e-4), wm_b["out_norm"]["mean"], cfg=c))
    use_prev2 = (c.delay_max_substeps > task.DECIMATION) or (c.w_action_jerk != 0.0)
    a_prev2_0 = start["a_prev2"] if use_prev2 else start["a_last"]
    pi_bf = [{**l, "w": sg(l["w"]).astype(fast.BF16)} for l in pi]
    wm_bf = [{**l, "w": sg(l["w"]).astype(fast.BF16)} for l in wm["net"]]

    def step(carry, x):
        if use_prev2:
            S, Fe, a_last, a_prev2 = carry
        else:
            S, Fe, a_last = carry
            a_prev2 = a_last
        if c.sim2real:
            cx, tp, nw, ng = x
            w_obs = Fe[:, FW : FW + 3] + nw
            g_obs = Fe[:, FS + ns :] + ng
        else:
            cx, tp = x
            w_obs = Fe[:, FW : FW + 3]
            g_obs = Fe[:, FS + ns :]
        obs_raw = jnp.concatenate((a_last, task.ANG_VEL_SCALE * w_obs, cx[:, CC + 2 : CC + 3], cx[:, CC : CC + 2], cx[:, CCOS : CCOS + 2],
                                   (S[:, SQ:sqd] - robot.default_q) + cx[:, CNQ : CNQ + J], task.DOF_VEL_SCALE * (S[:, sqd:] + cx[:, CNQ + J:]),
                                   g_obs, cx[:, CSIN : CSIN + 2]), -1)  # fmt: skip
        obs_in = jnp.clip(obs_raw, -task.OBS_CLIP, task.OBS_CLIP)
        a, ins = fast.mlp_apply(pi_bf, obs_in, "elu", 1e-6, defer=True, taps=tp)
        if c.cot_clip > 0:
            a = act_clip(a, cot_k)
        if c.delay_max_substeps > 0:
            tgt = jnp.clip(task.delay_blend(delay, a, a_last, a_prev2), -task.ACTION_CLIP, task.ACTION_CLIP)
        else:
            tgt = jnp.clip(jnp.where(delay[:, None] == 0, a, a_last), -task.ACTION_CLIP, task.ACTION_CLIP)
        x_body = (jnp.concatenate((Fe[:, :FS], S[:, SQ:], Fe[:, FS : FS + ns], robot.target_q(tgt) - S[:, SQ:sqd]), -1) - im_body) * ii_body
        x_in = jnp.concatenate((x_body, xi_norm), -1)
        y, _ = fast.mlp_apply(wm_bf, x_in, "silu", 1e-5, frozen=True)
        S1, F1, r, d = tail(S, y, a, a_last, cx, aux)
        r_task = r
        if c.w_action_jerk != 0.0:
            r = r + (task.DT * c.w_action_jerk * scale) * jnp.square(a - 2.0 * a_last + a_prev2).sum(-1)
        next_c = (S1, F1, a, a_last) if use_prev2 else (S1, F1, a)
        if use_critic:
            xc = sg(critic_features(S, Fe, a_last, cx[:, CC : CC + 3], cx[:, CCOS : CCOS + 2], cx[:, CSIN : CSIN + 2], robot))
            return next_c, (r, d, ins, xc, sg(r_task))
        return next_c, (r, d, ins)

    f0 = vw.features(S0, heights)
    pS0 = pack_state(S0)
    init = (pS0, f0, start["a_last"], a_prev2_0) if use_prev2 else (pS0, f0, start["a_last"])
    scan_in = (ctx, taps, n_w, n_g) if c.sim2real else (ctx, taps)
    final_c, scan_out = jax.lax.scan(step, init, scan_in, unroll=c.imag_unroll)
    if use_critic:
        r, d, ins, X_seq, r_seq = scan_out
    else:
        r, d, ins = scan_out
    alive = jnp.cumprod(1 - d, 0)
    alive_before = jnp.concatenate((jnp.ones_like(alive[:1]), alive[:-1]), 0)
    g_eff = jnp.float32(c.gamma) if c.bellman_gamma else xs.imag_gam(scale)
    disc = g_eff ** jnp.arange(H, dtype=jnp.float32)[:, None]
    G = task.imag_return(r, alive_before, disc, c.pi_term_credit)
    if use_critic:
        S_H, F_H, a_H = final_c[0], final_c[1], final_c[2]
        X_H = critic_features(S_H, F_H, a_H, cmd_H, cph_H, sph_H, robot)
        v_boot = nets.critic_value(sg(critic), sg(critic_b), X_H, c.critic_v_min, c.critic_v_max)
        alive_boot = sg(alive[-1]) if c.pi_term_credit == 0 else alive[-1]
        # The where() is always true and changes no value. Without it, XLA fuses other operations, and the rounding differs from the runs of the paper.
        G = G + jnp.where(jnp.bool_(True), jnp.float32(c.critic_w) * (g_eff**H) * alive_boot * v_boot, jnp.float32(0.0))
        data = (sg(jnp.concatenate((X_seq, X_H[None]), 0)), sg(r_seq), sg(d))
    info = {"G": G.mean(), "r": (alive_before * r).sum(0).mean() / H, "surv": alive[-1].mean()}
    return -G.mean(), (info, ins, data) if use_critic else (info, ins)


def wm_rollout(xs, wm, wm_b, S, targets, xis, heights, taps):
    """The world model's predictions from the states S = (p, R, v, w, q, qd) for the k targets (B, k, J) and contexts xis (B, k, .): the
    k states as (B, k, ...) per state part, and the bf16 inputs of every layer at every step. taps: see fast.dense."""
    vw = view(xs)
    tab, ns, sqd = vw.table(heights), vw.ns, vw.sqd
    in_mean, in_std = wm_b["in_norm"]["mean"], jnp.sqrt(wm_b["in_norm"]["var"] + 1e-2**2)  # nets.rn_apply
    in_inv = 1.0 / in_std
    out_std, out_mean = nets.rn_std(wm_b["out_norm"], 1e-4), wm_b["out_norm"]["mean"]
    tail = tailk.make_wm(xs)  # loads the kernels, which pack_consts needs
    aux = (tab, tailk.pack_consts(tab, 1.0, out_std, out_mean))
    wm_net = [{**l, "w": sg(l["w"]).astype(fast.BF16)} for l in wm["net"]]
    q_tgt_all = xs.sim.robot.target_q(targets)

    def step(carry, x):
        Sp, Fe = carry
        q_tgt, xi, tp = x
        x_in = jnp.concatenate((Fe[:, :FS], Sp[:, SQ:], Fe[:, FS : FS + ns], q_tgt - Sp[:, SQ:sqd], xi), -1)
        x_norm = (x_in - in_mean) * in_inv
        y, ins = fast.mlp_apply(wm_net, x_norm, "silu", 1e-5, defer=True, taps=tp)
        S1, F1 = tail(Sp, y, aux)
        return (S1, F1), (S1, ins)

    seq = (jnp.swapaxes(q_tgt_all, 0, 1), jnp.swapaxes(xis, 0, 1), taps)
    _, (Ss, ins) = jax.lax.scan(step, (pack_state(S), vw.features(S, heights)), seq, unroll=True)
    Ss = jnp.swapaxes(Ss, 0, 1)
    parts = (Ss[..., SP:SR], Ss[..., SR:SV].reshape(Ss.shape[:-1] + (3, 3)), Ss[..., SV:SW], Ss[..., SW:SQ], Ss[..., SQ:sqd], Ss[..., sqd:])
    return parts, ins
