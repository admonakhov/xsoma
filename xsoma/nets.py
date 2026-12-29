"""Networks as pure functions on parameter pytrees: the world model, the policy and the critic.

A robot state is a tuple S = (p, R, v, w, q, qd): pelvis position and rotation, the pelvis's linear and angular velocity in the
world frame, and the joint positions and velocities.

- World model: a structured MLP with semi-implicit integration. From a state and the PD target of the step it predicts the state one
  policy step later. Its input does not depend on where the robot stands or which way it faces: the state in the robot's own frames,
  the PD error of the step's joint target, the terrain under the robot (pelvis height and the clearance of every sole collider point
  over the exact terrain surface) and the dynamics context xi of the env. Its output is a set of changes in the robot's own frames:
  the velocities change by the predicted amount, and the position, rotation and joint angles advance by the drift of their velocities
  (weight 0.625 on the new velocity, for 4 substeps) plus a predicted correction. The integration is part of the kernel in tailgen.py.
- Policy: an MLP 100 -> 512 -> RMSNorm -> ELU -> 256 -> ELU -> 128 -> ELU -> 29, orthogonal init (gain sqrt 2, last layer 0.01).
  Its output is Holosoma's raw action (joint target q0 + 0.25 a).
- Critic: an MLP with a categorical output (HL-Gauss) that predicts the return from the last imagined state on.
Matrix products run in bf16 and add up in fp32. Normalizers and the integration of the state stay fp32.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np

from .rot import mat_to_6d, mm3, mv3, so3_log, tr3, yaw_mat

BF16 = jnp.bfloat16


def mlp_init(key, sizes):
    """torch.nn.Linear's default init, U(+-1/sqrt(fan_in)), with an RMSNorm gain for every hidden layer. Weights are stored (in, out)."""
    layers = []
    for k, (i, o) in zip(jax.random.split(key, len(sizes) - 1), zip(sizes[:-1], sizes[1:])):
        kw, kb = jax.random.split(k)
        bound = 1.0 / np.sqrt(i)
        layers.append({"w": jax.random.uniform(kw, (i, o), minval=-bound, maxval=bound), "b": jax.random.uniform(kb, (o,), minval=-bound, maxval=bound)})
    for layer in layers[:-1]:
        layer["rms_g"] = jnp.ones(layer["b"].shape[0])
    return layers


def mlp_apply(layers, x, act, eps: float = 1e-5):
    """Apply an MLP: every layer but the last is Linear, then RMSNorm if the layer has a gain `rms_g`, then `act`. The last layer is
    Linear only."""
    h = x
    for i, layer in enumerate(layers):
        h = jnp.dot(h.astype(BF16), layer["w"].astype(BF16), preferred_element_type=jnp.float32).astype(jnp.float32) + layer["b"]
        if i == len(layers) - 1:
            return h
        if "rms_g" in layer:
            h = h * jax.lax.rsqrt((h * h).mean(-1, keepdims=True) + eps) * layer["rms_g"]
        h = act(h)


def muon_mask(layers, first: int = 0):
    """Which leaves train with Muon: the weight matrices of all layers but the last one and, unless `first`, the first one."""
    return [{k: (k == "w" and (0 < i or bool(first)) and i < len(layers) - 1) for k in layer} for i, layer in enumerate(layers)]


# ---------------------------------------------------------------- running normalizer
# mean, variance and sample count of all data seen so far, merged batch by batch (not trained by gradients)
def rn_init(dim: int):
    return {"mean": jnp.zeros(dim), "var": jnp.ones(dim), "count": jnp.zeros(())}


def rn_update(st, x, max_count: float = 2e8, weights=None):
    """Merge the batch statistics (rows with weight 0 left out) until max_count samples, then freeze."""
    x = x.reshape(-1, x.shape[-1]).astype(jnp.float32)
    wt = jnp.ones(x.shape[0]) if weights is None else weights.reshape(-1).astype(jnp.float32)
    n = jnp.maximum(wt.sum(), 1.0)
    m = (x * wt[:, None]).sum(0) / n
    v = (((x - m) ** 2) * wt[:, None]).sum(0) / n
    cnt = st["count"]
    tot = cnt + n
    delta = m - st["mean"]
    mean = st["mean"] + delta * n / tot
    var = (st["var"] * cnt + v * n + delta**2 * cnt * n / tot) / tot
    live = (cnt < max_count) & jnp.all(jnp.isfinite(mean)) & jnp.all(jnp.isfinite(var))
    return {"mean": jnp.where(live, mean, st["mean"]), "var": jnp.where(live, var, st["var"]), "count": jnp.where(live, tot, cnt)}


def rn_apply(st, x, eps: float = 1e-2):
    """Normalize x with the running mean and standard deviation; eps keeps the division stable for dimensions that hardly vary."""
    return (x - st["mean"]) / jnp.sqrt(st["var"] + eps**2)


def rn_std(st, eps: float = 1e-2):
    """The running standard deviation, with the same eps floor."""
    return jnp.sqrt(st["var"] + eps**2)


# ---------------------------------------------------------------- state features
def invariant_features(S, h):
    """The state in the robot's own frames: pelvis height over the terrain, tilt (6-d rotation relative to the heading), velocities,
    joint positions and velocities."""
    p, R, v, w, q, qd = S
    Rt = tr3(R)
    ori6 = mat_to_6d(mm3(tr3(yaw_mat(R)), R))
    return jnp.concatenate((h[..., None], ori6, mv3(Rt, v), mv3(Rt, w), q, qd), -1)


# ---------------------------------------------------------------- world model
DRIFT_W = 0.625  # weight of the new velocity in the drift: (n + 1) / (2 n) for n = 4 semi-implicit physics substeps


def wm_init(key, in_dim: int, out_dim: int, hidden):
    """World-model parameters and normalizers. The last layer starts at zero, so the untrained network predicts the mean change
    of the data (the output normalizer's mean)."""
    layers = mlp_init(key, [in_dim, *hidden, out_dim])
    layers[-1]["w"] = jnp.zeros_like(layers[-1]["w"])
    layers[-1]["b"] = jnp.zeros_like(layers[-1]["b"])
    return {"net": layers}, {"in_norm": rn_init(in_dim), "out_norm": rn_init(out_dim), "inc_norm": rn_init(out_dim)}


def wm_inputs(S, h, soles, tgt, xi):
    """The network's input: the invariant state, the sole clearances, the PD error of the target (joint target minus q) and xi."""
    return jnp.concatenate((invariant_features(S, h), soles, tgt - S[4], xi), -1)


def _drift(S, v1, w1, qd1, dt):
    """The displacement over dt that the velocities alone explain, with weight DRIFT_W on the new velocity: position in the
    heading frame, rotation vector in the pelvis frame, joint angles."""
    p, R, v, w, q, qd = S
    a, b = dt * (1 - DRIFT_W), dt * DRIFT_W
    Ht = tr3(yaw_mat(R))
    return mv3(Ht, a * v + b * v1), mv3(tr3(R), a * w + b * w1), a * qd + b * qd1


def increments(S, S1):
    """The change from S to S1 in the robot's own frames: position (heading frame), rotation (rotation vector in the
    pelvis frame), velocities (pelvis frame), q and qd."""
    p, R, v, w, q, qd = S
    p1, R1, v1, w1, q1, qd1 = S1
    Rt = tr3(R)
    Ht = tr3(yaw_mat(R))
    return jnp.concatenate((mv3(Ht, p1 - p), so3_log(mm3(Rt, R1)), mv3(Rt, v1 - v), mv3(Rt, w1 - w), q1 - q, qd1 - qd), -1)


def _split(d, J):
    """Split a change vector of size 12 + 2 J into dp, dth, dv, dw, dq, dqd."""
    return jnp.split(d, np.cumsum([3, 3, 3, 3, J])[:5], -1)


def wm_targets(S, S1, dt):
    """What the network learns to predict: the increments from S to S1, with the drift of the new velocities taken off the
    position, rotation and joint angles."""
    J = S[4].shape[-1]
    dp, dth, dv, dw, dq, dqd = _split(increments(S, S1), J)
    gp, gth, gq = _drift(S, S1[2], S1[3], S1[5], dt)
    return jnp.concatenate((dp - gp, dth - gth, dv, dw, dq - gq, dqd), -1)


def state_error(S_hat, S):
    """The error of a predicted state S_hat against the true S in the frames of `increments`: position in the true heading
    frame, rotation as a rotation vector, velocities in the true pelvis frame, q and qd."""
    p, R, v, w, q, qd = S
    ph, Rh, vh, wh, qh, qdh = S_hat
    Rt = tr3(R)
    Ht = tr3(yaw_mat(R))
    return jnp.concatenate((mv3(Ht, ph - p), so3_log(mm3(Rt, Rh)), mv3(Rt, vh - v), mv3(Rt, wh - w), qh - q, qdh - qd), -1)


# ---------------------------------------------------------------- policy
PI_RMS_EPS = 1e-6


def pi_init(key, obs_dim: int, act_dim: int, hidden=(512, 256, 128)):
    """Policy parameters: orthogonal weights, zero biases, an RMSNorm after the first layer."""
    orth = jax.nn.initializers.orthogonal
    sizes = [obs_dim, *hidden, act_dim]
    gains = [np.sqrt(2)] * len(hidden) + [0.01]
    layers = [{"w": orth(g)(k, (i, o)), "b": jnp.zeros(o)} for k, (i, o), g in zip(jax.random.split(key, len(sizes) - 1), zip(sizes[:-1], sizes[1:]), gains)]
    layers[0]["rms_g"] = jnp.ones(sizes[1])
    return layers


def pi_apply(layers, o):
    """The policy's raw action for the actor observation `o`: Holosoma's action, before its 0.25 scale and the default pose."""
    return mlp_apply(layers, o, jax.nn.elu, eps=PI_RMS_EPS)


# ---------------------------------------------------------------- critic
# The value is a distribution over HLG_ATOMS bins between v_min and v_max, trained with cross-entropy on Gaussian targets (HL-Gauss).
HLG_ATOMS = 51
HLG_SIGMA_RATIO = 0.75


def hl_gauss_support(v_min: float, v_max: float, num_atoms: int = HLG_ATOMS):
    """The centers of the bins."""
    edges = jnp.linspace(jnp.float32(v_min), jnp.float32(v_max), int(num_atoms) + 1, dtype=jnp.float32)
    return jnp.float32(0.5) * (edges[:-1] + edges[1:])


def hl_gauss_targets(y, v_min: float, v_max: float, num_atoms: int = HLG_ATOMS, sigma_ratio: float = HLG_SIGMA_RATIO):
    """The share of every bin of a Gaussian around y, whose standard deviation is sigma_ratio bins."""
    v0, v1, k = jnp.float32(v_min), jnp.float32(v_max), int(num_atoms)
    sigma = jnp.float32(sigma_ratio) * (v1 - v0) / jnp.float32(k)
    edges = jnp.linspace(v0, v1, k + 1, dtype=jnp.float32)
    yc = jnp.clip(jnp.asarray(y, dtype=jnp.float32), v0, v1)
    inv_s_sqrt2 = jnp.float32(1.0) / (jnp.sqrt(jnp.float32(2.0)) * sigma)
    cdf = jax.scipy.special.erf((edges - yc[..., None]) * inv_s_sqrt2)
    z = jnp.maximum(cdf[..., -1] - cdf[..., 0], jnp.float32(1e-12))
    probs = jnp.maximum((cdf[..., 1:] - cdf[..., :-1]) / z[..., None], jnp.float32(0.0))
    return probs / jnp.maximum(probs.sum(-1, keepdims=True), jnp.float32(1e-12))


def critic_init(key, in_dim: int, hidden=(256, 128), num_atoms: int = HLG_ATOMS, v_min: float = -15.0, v_max: float = 50.0):
    """Critic parameters and normalizer. The last layer starts so that the critic predicts 0 for every state."""
    layers = mlp_init(key, [in_dim, *hidden, int(num_atoms)])
    layers[-1]["w"] = jnp.zeros_like(layers[-1]["w"])
    p0 = hl_gauss_targets(jnp.float32(0.0), v_min, v_max, num_atoms)
    layers[-1]["b"] = jnp.log(jnp.maximum(p0, jnp.float32(1e-8)))
    return {"net": layers}, {"norm": rn_init(in_dim)}


def critic_logits(params, bufs, x):
    return mlp_apply(params["net"], rn_apply(bufs["norm"], x), jax.nn.elu)


def critic_value(params, bufs, x, v_min: float = -15.0, v_max: float = 50.0, num_atoms: int = HLG_ATOMS):
    """The mean of the predicted distribution."""
    probs = jax.nn.softmax(critic_logits(params, bufs, x).astype(jnp.float32), axis=-1)
    return jnp.sum(probs * hl_gauss_support(v_min, v_max, num_atoms), axis=-1)


def critic_hlg_loss(params, bufs, x, targets, v_min: float = -15.0, v_max: float = 50.0, num_atoms: int = HLG_ATOMS, sigma_ratio: float = HLG_SIGMA_RATIO, weights=None):
    """Cross-entropy between the predicted distribution and the Gaussian targets, averaged with `weights`."""
    logits = critic_logits(params, bufs, x).astype(jnp.float32)
    probs = jax.lax.stop_gradient(hl_gauss_targets(targets, v_min, v_max, num_atoms, sigma_ratio))
    logp = jax.nn.log_softmax(logits, axis=-1)
    per = -(probs * logp).sum(-1)
    if weights is None:
        return per.mean()
    w = jnp.asarray(weights, dtype=jnp.float32)
    return jnp.sum(w * per) / jnp.maximum(jnp.sum(w), jnp.float32(1.0))
