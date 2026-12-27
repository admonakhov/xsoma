"""Building blocks of the imagined rollout, made for few and large GPU kernels.

- The weight and bias gradients of a layer that runs at every step of a rollout are ONE matrix product over all steps and rollouts after
  the backward recurrence (`dense` with taps, `deferred_grads`), instead of one product per step inside it.
- RMSNorm and its activation have a hand-written backward pass that stores one array per layer. The normalized layers run as one own
  CUDA kernel per direction (lnk.py).
`imagine_grad` is the gradient of the policy update. The rollout itself is in rollout.py.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp

from . import lnk

BF16 = jnp.bfloat16
F32 = jnp.float32
sg = jax.lax.stop_gradient


# ---------------------------------------------------------------- layers
def dense(x, layer, out, defer=False, tap=None):
    """One layer before its activation: bf16(x) @ bf16(w) + b, as nets.mlp_apply. defer: weight and bias are stop-gradient'ed
    and `tap` (zeros) is added to the pre-activation; the tap's cotangent is the pre-activation cotangent dy, from which
    `deferred_grads` forms dW and db once over all steps. Returns (y, the bf16 input)."""
    xb = x.astype(BF16)
    w, b = layer["w"], layer["b"]
    if defer:
        w, b = sg(w), sg(b)
    y = jnp.dot(xb, w.astype(BF16), preferred_element_type=out).astype(F32) + b
    if tap is not None:
        y = y + tap.astype(F32)
    return y, xb


def deferred_grads(xs, dys):
    """Weight and bias gradients of layers applied at many steps: sum over all leading axes of x^T dy, and of dy."""
    res = []
    for x, dy in zip(xs, dys):
        xr = x.reshape(-1, x.shape[-1]).astype(BF16)
        dr = dy.reshape(-1, dy.shape[-1])
        dw = jax.lax.dot_general(xr, dr.astype(BF16), (((0,), (0,)), ((), ())), preferred_element_type=F32)
        res.append({"w": dw, "b": dr.astype(F32).sum(0)})
    return res


def _act(z, kind):
    return jax.nn.silu(z) if kind == "silu" else jax.nn.elu(z)


@jax.custom_vjp
def elu_bf16(h):
    """bf16(elu(h)). The backward pass takes elu'(h) = 1 + min(a, 0) from the bf16 output a, so it stores nothing else."""
    return jax.nn.elu(h).astype(BF16)


def _elu_bf16_fwd(h):
    a = jax.nn.elu(h).astype(BF16)
    return a, a


def _elu_bf16_bwd(a, da):
    af = a.astype(F32)
    return ((da.astype(F32) * (jnp.minimum(af, 0.0) + 1.0)).astype(BF16).astype(F32),)


elu_bf16.defvjp(_elu_bf16_fwd, _elu_bf16_bwd)


def _dact(z, kind):
    if kind == "silu":
        sg_ = jax.nn.sigmoid(z)
        return sg_ * (1 + z * (1 - sg_))
    return jnp.where(z > 0, 1.0, jnp.exp(z))


def _make_rms_act(kind):
    """RMSNorm followed by the activation, as in nets.mlp_apply, with a hand-written backward pass that stores one array of the layer's
    width (the normalized pre-activation). In a rollout every stored array is a (horizon, batch, width) buffer."""

    def fwd(h, g, eps):
        r = jax.lax.rsqrt((h * h).mean(-1, keepdims=True) + eps)
        xh = h * r
        return _act(xh * g, kind), (xh, r, g)

    def bwd(eps, res, dy):
        xh, r, g = res
        dz = dy * _dact(xh * g, kind)
        dxh = dz * g
        m2 = (dxh * xh).mean(-1, keepdims=True)
        return r * (dxh - xh * m2), (dz * xh).sum(tuple(range(dy.ndim - 1)))

    f = jax.custom_vjp(lambda h, g, eps: fwd(h, g, eps)[0], nondiff_argnums=(2,))
    f.defvjp(fwd, bwd)
    return f


RMS_ACT = {k: _make_rms_act(k) for k in ("silu", "elu")}


def mlp_apply(layers, x, kind, eps, defer=False, taps=None, frozen=False):
    """nets.mlp_apply with the activation `kind` (silu | elu) and bf16 outputs of the matrix products. Returns (output, [bf16 input of
    every layer]). A normalized layer runs as one own kernel per direction where lnk.py has one for its width. defer, taps: see
    `dense`. frozen: the layers' parameters are constants here, so no parameter gradient is computed."""
    h, ins = x, []
    for i, layer in enumerate(layers):
        normalized = "rms_g" in layer
        if i < len(layers) - 1 and normalized and lnk.ok(kind, eps, layer["b"].shape[0]):
            xb = h.astype(BF16)
            w, b, g = layer["w"], layer["b"], layer["rms_g"]
            if defer or frozen:
                w, b = sg(w), sg(b)
            if frozen:
                g = sg(g)
            u = jnp.dot(xb, w.astype(BF16), preferred_element_type=BF16)
            h = lnk.rms_act(kind, eps, u, None if taps is None else taps[i], b, g, not frozen)
            ins.append(xb)
            continue
        h, xb = dense(h, layer, BF16, defer=defer, tap=None if taps is None else taps[i])
        ins.append(xb)
        if i == len(layers) - 1:
            return h, ins
        if normalized:
            h = RMS_ACT[kind](h, layer["rms_g"], eps)
        elif kind == "elu":
            h = elu_bf16(h)
        else:
            h = _act(h, kind)


# ---------------------------------------------------------------- the policy's gradient
def imagine_grad(xs, pi, wm, wm_b, start, keys, scale, heights, critic=None, critic_b=None):
    """((loss, statistics[, the critic's data]), gradient of the policy) of rollout.imagine."""
    from . import rollout

    c = xs.cfg
    taps = [jnp.zeros((c.horizon, c.pi_batch, layer["b"].shape[0]), BF16) for layer in pi]
    (loss, aux), (g, dt) = jax.value_and_grad(partial(rollout.imagine, xs), argnums=(0, 1), has_aux=True)(pi, taps, wm, wm_b, start, keys, scale, heights, critic=critic, critic_b=critic_b)
    grads = [{**gl, **d} for gl, d in zip(g, deferred_grads(aux[1], dt))]
    info = {**aux[0], "ins": aux[1]} if c.pi_white else aux[0]
    if critic is not None and c.critic:
        return (loss, info, aux[2]), grads
    return (loss, info), grads
