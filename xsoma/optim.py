"""MuonAdam and Adam as pure functions.

Muon runs on the leaves where ``mask`` is True (weight matrices): it replaces a matrix's update by an approximately orthogonal one,
found with five Newton-Schulz iterations. Adam runs on all other leaves. ``ok`` (0-dim bool) gates the whole step: where it is False,
the parameters and every optimizer state are returned unchanged, so a skipped update leaves no trace.
"""

from __future__ import annotations

from functools import partial

import jax
import jax.numpy as jnp

POLAR_COEFFS = (  # one row per iteration (Polar Express), made for singular values in [0, 1]
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
)


# The norm is taken 2 % too large and all but the last iteration 1 % too small, so that rounding never moves a singular value above 1.
NS_COEFFS = tuple((a / 1.01, b / (1.01**3), c / (1.01**5)) for a, b, c in POLAR_COEFFS[:-1]) + POLAR_COEFFS[-1:]


def newton_schulz(G, eps: float = 1e-7):
    """Make G approximately orthogonal with five quintic Newton-Schulz iterations, in bf16 on the wide orientation of G."""
    X = G.astype(jnp.bfloat16)
    tall = X.shape[0] > X.shape[1]
    if tall:
        X = X.T
    denom = jnp.maximum(jnp.linalg.norm(X.astype(jnp.float32)), eps) * 1.02
    X = X / denom.astype(jnp.bfloat16)
    for a, b, c in NS_COEFFS:
        A = jnp.dot(X, X.T, preferred_element_type=jnp.float32).astype(jnp.bfloat16)
        B = (b * A.astype(jnp.float32) + c * jnp.dot(A, A, preferred_element_type=jnp.float32)).astype(jnp.bfloat16)
        X = (a * X.astype(jnp.float32) + jnp.dot(B, X, preferred_element_type=jnp.float32)).astype(jnp.bfloat16)
    return X.T if tall else X


def newton_schulz_batched(G, eps: float = 1e-7):
    """newton_schulz for a stack (n, rows, cols) of matrices of the same shape."""
    X = G.astype(jnp.bfloat16)
    tall = X.shape[-2] > X.shape[-1]
    if tall:
        X = jnp.swapaxes(X, -1, -2)
    nrm = jnp.sqrt(jnp.sum(jnp.square(X.astype(jnp.float32)), axis=(-2, -1), keepdims=True))
    denom = jnp.maximum(nrm, eps) * 1.02
    X = X / denom.astype(jnp.bfloat16)
    bmm = partial(jnp.einsum, preferred_element_type=jnp.float32)
    for a, b, c in NS_COEFFS:
        A = bmm("nij,nkj->nik", X, X).astype(jnp.bfloat16)
        B = (b * A.astype(jnp.float32) + c * bmm("nij,njk->nik", A, A)).astype(jnp.bfloat16)
        X = (a * X.astype(jnp.float32) + bmm("nij,njk->nik", B, X)).astype(jnp.bfloat16)
    return jnp.swapaxes(X, -1, -2) if tall else X


def newton_schulz_sym(G, eps: float = 1e-7):
    """newton_schulz_batched for matrices of the form [[A, B], [B, A]], which the mirror ties of sym.py give (n, M, N). In the basis of the
    sums and differences they are block diagonal, with the blocks A + B and A - B, so the products need a quarter of the operations."""
    n, M, N = G.shape
    a, b = jnp.split(G[:, : M // 2].astype(jnp.float32), 2, axis=-1)
    uv = jnp.stack((a + b, a - b), axis=1).astype(jnp.bfloat16)
    tall = uv.shape[-2] > uv.shape[-1]
    if tall:
        uv = jnp.swapaxes(uv, -1, -2)
    nrm = jnp.sqrt(jnp.sum(jnp.square(uv.astype(jnp.float32)), axis=(-3, -2, -1), keepdims=True))
    denom = jnp.maximum(nrm, eps) * 1.02
    X = (uv / denom.astype(jnp.bfloat16)).reshape(n * 2, uv.shape[-2], uv.shape[-1])
    bmm = partial(jnp.einsum, preferred_element_type=jnp.float32)
    for ca, cb, cc in NS_COEFFS:
        A = bmm("nij,nkj->nik", X, X).astype(jnp.bfloat16)
        B = (cb * A.astype(jnp.float32) + cc * bmm("nij,njk->nik", A, A)).astype(jnp.bfloat16)
        X = (ca * X.astype(jnp.float32) + bmm("nij,njk->nik", B, X)).astype(jnp.bfloat16)
    X = (jnp.swapaxes(X, -1, -2) if tall else X).reshape(n, 2, M // 2, N // 2).astype(jnp.float32)
    u, v = X[:, 0], X[:, 1]
    oa, ob = 0.5 * (u + v), 0.5 * (u - v)
    return jnp.concatenate((jnp.concatenate((oa, ob), -1), jnp.concatenate((ob, oa), -1)), -2)


def second_moments(layers_in, stride: int = 4):
    """[x^T x / rows] of every layer's inputs xs (steps, rows, width), from every ``stride``-th rollout ."""
    out = []
    for x in layers_in:
        x = x[:, ::stride]
        x = x.reshape(-1, x.shape[-1]).astype(jnp.bfloat16)
        out.append(jax.lax.dot_general(x, x, (((0,), (0,)), ((), ())), preferred_element_type=jnp.float32) / x.shape[0])
    return out


def white_inverse(A, damp):
    """W with W^T W = (A + damp x mean eigenvalue)^-1."""
    n = A.shape[0]
    C = jnp.linalg.cholesky(A + (damp * jnp.trace(A) / n + 1e-8) * jnp.eye(n, dtype=jnp.float32))
    return jax.scipy.linalg.solve_triangular(C, jnp.eye(n, dtype=jnp.float32), lower=True)


def white_init(layers, mask):
    """The state of --pi_white: the second moments of the inputs of every Muon matrix and their factors."""
    eye = [jnp.eye(l["w"].shape[0], dtype=jnp.float32) if m["w"] else jnp.zeros((), jnp.float32) for l, m in zip(layers, mask)]
    return {"cov": eye, "winv": [x + 0 for x in eye]}


def white_step(st, layers_in, mask, t, damp, every: int, mem, maps, tied=None, mean=lambda x: x):
    """--pi_white: average the second moments of the layers' inputs (over about 1 / (1 - mem) updates) and compute the factors again in each of the
    first 20 updates and then in every ``every``-th one. maps (sym.py) with tied True: the moments get the mirror symmetry of the weights.
    mean: the average over the GPUs that share the rollouts."""
    use = [m["w"] for m in mask]
    tf = t.astype(jnp.float32)

    def refresh(old):
        cov0, w0 = old
        now = mean(second_moments([x for x, u in zip(layers_in, use) if u]))
        cov, winv, k = [], [], 0
        keep = jnp.where(tf < 20, jnp.minimum(mem, tf / (tf + 1.0)), mem**every)
        for i, u in enumerate(use):
            if not u:
                cov.append(cov0[i])
                winv.append(w0[i])
                continue
            A, k = now[k], k + 1
            p, s = jnp.asarray(maps[i][0]), jnp.asarray(maps[i][1])
            M = 0.5 * (A + A[p][:, p] * (s[:, None] * s[None]))
            A = M if tied is None else jnp.where(tied, M, A)
            A = jnp.where(jnp.isfinite(A).all(), keep * cov0[i] + (1 - keep) * A, cov0[i])
            cov.append(A)
            winv.append(white_inverse(A, damp))
        return cov, winv

    old = (st["cov"], st["winv"])
    cov, winv = refresh(old) if every <= 1 else jax.lax.cond((t < 20) | (t % every == 0), refresh, lambda o: o, old)
    return {"cov": cov, "winv": winv}


def init(params, mask):
    """Optimizer state: a momentum buffer for each Muon leaf, Adam's two moments for each other leaf, and a step count."""

    def leaf(p, m):
        return {"buf": jnp.zeros_like(p)} if m else {"m": jnp.zeros_like(p), "v": jnp.zeros_like(p)}

    return {"leaves": jax.tree.map(leaf, params, mask), "t": jnp.zeros((), jnp.int32)}


def clip_by_global_norm(grads, max_norm: float):
    """torch.nn.utils.clip_grad_norm_: returns the clipped grads and the total norm before clipping."""
    norm = jnp.sqrt(sum(jnp.sum(g.astype(jnp.float32) ** 2) for g in jax.tree.leaves(grads)))
    coef = jnp.minimum(max_norm / (norm + 1e-6), 1.0)
    return jax.tree.map(lambda g: g * coef, grads), norm


def normuon(upd):
    """NorMuon: every output unit gets the same root mean square, and the matrix keeps its Frobenius norm. Mirror ties stay exact."""
    sq = upd * upd
    rms_col = jnp.sqrt(jnp.mean(sq, axis=-2, keepdims=True) + 1e-12)
    rms_all = jnp.sqrt(jnp.mean(sq, axis=(-2, -1), keepdims=True) + 1e-12)
    return upd * (rms_all / rms_col)


def step(params, grads, state, mask, lr, betas=(0.9, 0.999), eps: float = 1e-8, momentum: float = 0.95, ok=None, sym_block: bool = False, wd: float = 0.0, white=None):
    """One MuonAdam step. Muon matrices of the same shape are updated together.
    sym_block: the matrices have the mirror ties of sym.py (newton_schulz_sym). wd: decoupled weight decay of the matrices.
    white: per leaf the factor W of --pi_white, or None."""
    b1, b2 = betas
    t = state["t"] + 1
    bc1, bc2 = 1 - b1**t.astype(jnp.float32), 1 - b2**t.astype(jnp.float32)
    flat_p, tdef = jax.tree.flatten(params)
    flat_g = tdef.flatten_up_to(grads)
    flat_s = tdef.flatten_up_to(state["leaves"])
    flat_m = tdef.flatten_up_to(mask)
    flat_c = None if white is None else tdef.flatten_up_to(white)

    def ortho(i, G, fn):
        """W^T orth(W G), with the norm of orth(W G)."""
        W = None if flat_c is None else flat_c[i]
        if W is None:
            return fn(G).astype(jnp.float32)
        U = fn(W @ G).astype(jnp.float32)
        X = W.T @ U
        size = lambda x: jnp.sqrt(jnp.sum(jnp.square(x)) + 1e-30)  # noqa: E731
        return X * (size(U) / size(X))

    new_p, new_s = [None] * len(flat_p), [None] * len(flat_p)
    groups = {}
    for i, (p, g, s, m) in enumerate(zip(flat_p, flat_g, flat_s, flat_m)):
        if m:
            groups.setdefault(p.shape, []).append(i)
            continue
        mm = b1 * s["m"] + (1 - b1) * g
        vv = b2 * s["v"] + (1 - b2) * g * g
        p_dec = p * (1.0 - lr * wd) if (wd and p.ndim == 2) else p
        new_p[i] = p_dec - (lr / bc1) * mm / (jnp.sqrt(vv) / jnp.sqrt(bc2) + eps)
        new_s[i] = {"m": mm, "v": vv}
    for shape, idx in groups.items():
        bufs = [momentum * flat_s[i]["buf"] + (1 - momentum) * flat_g[i] for i in idx]
        ratio = 0.2 * max(shape[0], shape[1]) ** 0.5
        # not the first matrix: the mirror map of its input is a signed permutation, not two swapped halves
        use_sym = sym_block and shape[0] % 2 == 0 and shape[1] % 2 == 0 and max(shape) >= 512 and min(shape) >= 256
        if len(idx) == 1 and not use_sym:
            i = idx[0]
            upd = ortho(i, flat_g[i] + momentum * (bufs[0] - flat_g[i]), newton_schulz)
            upd = normuon(upd)
            p_dec = flat_p[i] * (1.0 - lr * wd) if wd else flat_p[i]
            new_p[i] = p_dec - lr * ratio * upd
            new_s[i] = {"buf": bufs[0]}
        else:
            nest = jnp.stack([flat_g[i] + momentum * (bf - flat_g[i]) for i, bf in zip(idx, bufs)])
            if flat_c is None:
                upd = (newton_schulz_sym if use_sym else newton_schulz_batched)(nest).astype(jnp.float32)
            else:  # the whitened gradient has no mirror blocks, so the full form for all of them
                upd = jnp.stack([ortho(i, G, newton_schulz) for i, G in zip(idx, nest)])
            upd = normuon(upd)
            for k, i in enumerate(idx):
                p_dec = flat_p[i] * (1.0 - lr * wd) if wd else flat_p[i]
                new_p[i] = p_dec - lr * ratio * upd[k]
                new_s[i] = {"buf": bufs[k]}
    new_p = tdef.unflatten(new_p)
    new_s = {"leaves": tdef.unflatten(new_s), "t": t}
    if ok is None:
        return new_p, new_s
    keep = lambda new, old: jax.tree.map(lambda a, b: jnp.where(ok, a, b), new, old)  # noqa: E731
    return keep(new_p, params), keep(new_s, state)


def ema(avg, live, decay: float, first):
    """Exponential moving average of the weights, avg + (1 - decay) * (live - avg), as torch's AveragedModel with
    get_ema_multi_avg_fn. On the first update (`first` is True) it copies the live weights instead."""
    return jax.tree.map(lambda a, l: jnp.where(first, l, a + (1 - decay) * (l - a)), avg, live)
