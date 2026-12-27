"""Checks of single parts of the training on the CPU (python tests/test_parts.py, or pytest)."""

import dataclasses
import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "cpu")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402

from xsoma import nets, rollout, tailgen, task  # noqa: E402
from xsoma.train import XSoma, parse  # noqa: E402


def test_kernels_of_the_tail():
    """The gradients in the generated kernels (tailgen.py) against finite differences, for a made-up robot."""
    assert tailgen.selftest()


def test_act_clip():
    """--cot_clip: the actions stay the same, and only the very large gradient gets smaller."""
    a, unit = jnp.full((256, 6), 0.5), jnp.ones(6) / jnp.sqrt(6.0)
    out, vjp = jax.vjp(lambda x: rollout.act_clip(x, jnp.float32(3.0)), a)
    (g,) = vjp(jnp.broadcast_to(unit, (256, 6)).at[0].set(1000.0 * unit))
    size = jnp.linalg.norm(g, axis=-1)
    assert (out == a).all() and jnp.isfinite(g).all()
    assert size[0] < 4.0 and jnp.abs(size[1:] - 1.0).max() < 1e-4, size[:3]


def test_return_after_a_fall():
    """The return stops at the first fall. Its gradient is the lost return `term_credit`."""
    r, disc = jnp.asarray([[1.0], [2.0], [4.0]]), jnp.asarray([[1.0], [0.5], [0.25]])

    def G(d):
        alive = jnp.cumprod(1.0 - d, 0)
        return task.imag_return(r, jnp.concatenate((jnp.ones_like(alive[:1]), alive[:-1])), disc, 3.0).sum()

    value, grad = jax.value_and_grad(G)(jnp.asarray([[0.0], [1.0], [0.0]]))
    assert value == 2.0 and grad[1, 0] == -0.25 * 3.0, (value, grad)


def test_critic_weights():
    """Steps after a fall have the weight 0 in the critic's loss."""
    p, b = nets.critic_init(jax.random.PRNGKey(0), 10, hidden=(16,))
    x, y = jax.random.normal(jax.random.PRNGKey(1), (6, 10)), jnp.arange(1.0, 7.0)
    w = jnp.asarray([1.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    loss = lambda y, w=None: float(nets.critic_hlg_loss(p, b, x, y, weights=w))  # noqa: E731
    assert abs(loss(y) - loss(y, jnp.ones(6))) < 1e-6 and abs(loss(y, w) - loss(y.at[3:].set(45.0), w)) < 1e-6


def test_imu_errors():
    """--s0_pert_imu: with --s0_imu_scale 0 the start states stay the same, otherwise they change."""
    xs = XSoma(parse("--num_envs 4 --buffer_steps 4 --pi_batch 4 --physics mjwarp --jax_cache= --s0_pert_imu 1 --s0_imu_scale 0".split()))
    env = xs.sim.init(jax.random.PRNGKey(0))
    start = {"s_qpos": env.data.qpos, "s_qvel": env.data.qvel}
    change = lambda: [float(jnp.abs(new[k] - start[k]).max()) for new in [xs.apply_s0_pert_imu(start, env.world.heights, jax.random.PRNGKey(7))] for k in start]  # noqa: E731
    assert max(change()) < 1e-5, change()
    xs.cfg = dataclasses.replace(xs.cfg, s0_imu_scale=1.0)
    assert 1e-3 < min(change()) and max(change()) < 1.0, change()


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print(name, "passes")
