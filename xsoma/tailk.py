"""The kernels for the tail of an imagined step as JAX functions with a backward pass.

tailgen.py writes their CUDA C text from the constants of the simulator, native/xtk.cpp (built by native/build_xtk.sh) compiles it with
NVRTC and launches it on XLA's stream. XLA records the launches into its CUDA graphs. The functions don't work under jax.vmap.
"""

from __future__ import annotations

import ctypes
import dataclasses
import os

import jax
import jax.numpy as jnp
import numpy as np

from . import nets, tailgen, task

F32 = jnp.float32
_LIB = _ERR = _K = None


def register_kernel(name: str, handler_addr: int) -> None:
    """Register an FFI handler that XLA may record into a CUDA graph (the command-buffer trait). jax.ffi of JAX 0.7.2 refuses traits for
    CUDA, so this goes through the FFI extension of the PJRT plugin."""
    import jax_plugins.xla_cuda12 as plug

    so = ctypes.CDLL(os.path.join(os.path.dirname(plug.__file__), "xla_cuda_plugin.so"))  # the handle JAX already holds
    so.GetPjrtApi.restype = ctypes.c_void_p
    api = so.GetPjrtApi()

    class Base(ctypes.Structure):
        _fields_ = [("struct_size", ctypes.c_size_t), ("type", ctypes.c_int), ("next", ctypes.c_void_p)]

    class Args(ctypes.Structure):
        _fields_ = [("struct_size", ctypes.c_size_t), ("target_name", ctypes.c_char_p), ("target_name_size", ctypes.c_size_t),
                    ("handler", ctypes.c_void_p), ("platform_name", ctypes.c_char_p), ("platform_name_size", ctypes.c_size_t),
                    ("traits", ctypes.c_uint32)]  # fmt: skip

    ext, seen = ctypes.cast(api + 8, ctypes.POINTER(ctypes.c_void_p))[0], []
    while ext:
        base = Base.from_address(ext)
        seen.append((base.type, base.struct_size))
        if base.type == 5 and base.struct_size == ctypes.sizeof(Base) + 3 * ctypes.sizeof(ctypes.c_void_p):
            break
        ext = base.next
    if not ext:
        raise RuntimeError(f"no PJRT FFI extension with register_handler (extensions: {seen})")
    fn = ctypes.cast(ext + ctypes.sizeof(Base) + 2 * ctypes.sizeof(ctypes.c_void_p), ctypes.POINTER(ctypes.c_void_p))[0]
    nm, pf = name.encode(), b"CUDA"
    args = Args(ctypes.sizeof(Args), nm, len(nm), handler_addr, pf, len(pf), 1)
    err = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.POINTER(Args))(fn)(ctypes.byref(args))
    if err:
        raise RuntimeError(f"PJRT register_handler returned an error for {name}")


def consts_of(xs) -> tailgen.Consts:
    """The constants of the tail as plain Python numbers."""
    sim, kin, cfg = xs.sim, xs.sim.kin, xs.cfg0  # cfg0: the settings as plain numbers, also while --late replaces some of them in cfg
    robot = sim.robot
    f = lambda a: [float(x) for x in np.asarray(a).reshape(-1)]  # noqa: E731
    order = [int(b) for b in kin.order]
    return tailgen.Consts(
        J=robot.joints, DT=float(task.DT), DRIFT_W=float(nets.DRIFT_W), x0=float(sim.x0), hs=float(sim.hs), order=order,
        parent={b: int(kin.parent[b]) for b in order}, pos={b: f(kin.pos[b]) for b in order}, rot={b: [f(kin.rot[b][i]) for i in range(3)] for b in order},
        axis={b: (f(kin.axis[b]) if kin.col[b] >= 0 else None) for b in order}, col={b: int(kin.col[b]) for b in order}, out=[int(b) for b in kin.out],
        coll_frame=[int(x) for x in sim.coll_frame], coll_local=[f(x) for x in sim.coll_local], coll_radius=f(sim.coll_radius),
        sole_frame=[int(x) for x in sim.sole_frame], sole_local=[f(x) for x in sim.sole_local], sole_radius=f(sim.sole_radius),
        rcfg={k: float(v) for k, v in dataclasses.asdict(sim.reward_cfg).items()}, default_q=f(robot.default_q), pose_w=f(robot.pose_weights),
        min_upright=robot.min_upright,
        waist_roll=sim.waist_roll, torso_roll_cost=sim.cfg.torso_roll_cost, torso_roll_rate_cost=sim.cfg.torso_roll_rate_cost,
        cur_init=float(sim.curriculum_cfg.initial), cur_max=float(sim.curriculum_cfg.max), late=bool(cfg.late),
        **{k: float(getattr(cfg, k)) for k in ("term_tau", "track_dense", "close_feet_st", "close_feet_bw", "close_feet_st_start", "term_pen", "term_pen_margin")})  # fmt: skip


def _load(xs):
    global _LIB, _ERR, _K
    if _LIB is not None:  # the library and its FFI names belong to the process: never use one simulator's constants for another one
        if vars(consts_of(xs)) != vars(_K):
            raise ValueError("the kernels were built for another simulator in this process: use a separate process")
        return
    if _ERR is not None:
        return
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    path = os.path.join(root, "native", "bin", "libxtk.so")
    try:
        if jax.default_backend() != "gpu":  # also initializes the backends, so the CUDA plugin is loaded
            raise RuntimeError("backend " + jax.default_backend())
        assert tuple(task.PENALTIES) == ("ang_vel_xy", "orientation", "action_rate", "pose", "close_feet_xy", "feet_ori"), "tailgen's penalty terms"
        assert min(xs.sim.heights.shape) >= 2, "the kernels need at least one terrain cell"
        K = consts_of(xs)
        text, sizes = tailgen.c_text(K)
        lib = ctypes.CDLL(path)
        lib.xtk_set_tail_source.argtypes = [ctypes.c_char_p]
        lib.xtk_last_error.restype = ctypes.c_char_p
        lib.xtk_set_tail_source(text.encode())
        targets = [("xs_tail_fwd", lib.XtkTailFwd), ("xs_tail_bwd", lib.XtkTailBwd), ("xs_tail_wm_fwd", lib.XtkTailWmFwd), ("xs_tail_wm_bwd", lib.XtkTailWmBwd)]
        for name, sym in targets:
            register_kernel(name, ctypes.cast(sym, ctypes.c_void_p).value)
        _LIB, _K = lib, K
        print("[tailk] kernels for the tail of the imagined step:", sizes, flush=True)
        # Compile now and load the kernels on EVERY GPU, in a program too small for a CUDA graph. This runs WHILE A TRAINING PROGRAM IS
        # TRACED: without ensure_compile_time_eval the small program would only become a part of that trace and never run.
        tiny = jax.jit(lambda S, y, a, cx, tab, C: fwd(S, y, a, a, cx, tab, C))
        with jax.ensure_compile_time_eval():
            for dev in jax.devices():
                z = lambda *s: jax.device_put(jnp.zeros(s, F32), dev)  # noqa: E731
                C = jax.device_put(jnp.concatenate((jnp.ones((2 * K.NY,), F32), jnp.asarray([1.0, 2.0, 2.0] + [1.0] * (K.NC - 2 * K.NY - 3), F32))), dev)
                jax.block_until_ready(tiny(z(32, K.NS), z(32, K.NY), z(32, K.J), z(32, K.NCX), z(2, 2, 4), C))
    except Exception as e:  # noqa: BLE001
        _LIB, _ERR = None, repr(e) + ((" | " + _LIB.xtk_last_error().decode(errors="replace")) if _LIB is not None else "")


def available(xs) -> bool:
    _load(xs)
    return _LIB is not None


def why_not() -> str:
    return _ERR or "available"


def fwd(S, y, a, a_last, cx, tab, C):
    """(S1, Fe, r, dn, EX) of the forward kernel."""
    B, K, sds = S.shape[0], _K, jax.ShapeDtypeStruct
    out = (sds((B, K.NS), F32), sds((B, K.nF), F32), sds((B,), F32), sds((B,), F32), sds((B, K.nE), F32))
    return jax.ffi.ffi_call("xs_tail_fwd", out)(S, y, a, a_last, cx, tab, C, lanes=np.int32(K.L))


def bwd(S, y, S1, EX, a, a_last, cx, tab, C, gS1, gFe, gr, gdn):
    """(dS, dy, da, da_last): the reverse sweep of fwd for the cotangents of S1, Fe, r, dn."""
    B, K, sds = S.shape[0], _K, jax.ShapeDtypeStruct
    out = (sds((B, K.NS), F32), sds((B, K.NY), F32), sds((B, K.J), F32), sds((B, K.J), F32))
    return jax.ffi.ffi_call("xs_tail_bwd", out)(S, y, S1, EX, a, a_last, cx, tab, C, gS1, gFe, gr, gdn, lanes=np.int32(K.L))


def pack_consts(tab, scale, out_std, out_mean, cfg=None):
    """The kernel's constant row C (compute it once, outside the scan)."""
    row = (out_std.astype(F32), out_mean.astype(F32), jnp.stack((jnp.asarray(scale, F32), F32(tab.shape[0]), F32(tab.shape[1]))))
    if _K.late:  # the settings of the reward as numbers of the running program (the world-model fits don't read them)
        row += (jnp.stack([jnp.asarray(1.0 if cfg is None else getattr(cfg, k), F32) for k in tailgen.LATE]),)
    return jnp.concatenate(row)


def make(xs):
    """tail(S, y, a, a_last, cx, (tab, C)) -> (S1, Fe, r, dn) with the kernels and their backward pass."""
    if not available(xs):
        raise RuntimeError("native/bin/libxtk.so is needed on a GPU (bash native/build_xtk.sh): " + why_not())

    def core_fwd(S, y, a, a_last, cx, aux):
        tab, C = aux
        S1, Fe, r, dn, EX = fwd(S, y, a, a_last, cx, tab, C)
        return (S1, Fe, r, dn), (S, y, a, a_last, cx, aux, S1, EX)

    def core_bwd(res, ct):
        S, y, a, a_last, cx, aux, S1, EX = res
        tab, C = aux
        g = bwd(S, y, S1, EX, a, a_last, cx, tab, C, *ct)
        return (*g, jnp.zeros_like(cx), jax.tree.map(jnp.zeros_like, aux))

    core = jax.custom_vjp(lambda S, y, a, a_last, cx, aux: fwd(S, y, a, a_last, cx, *aux)[:4])
    core.defvjp(core_fwd, core_bwd)
    return lambda S, y, a, a_last, cx, aux: core(S, y.astype(F32), a.astype(F32), a_last.astype(F32), cx, aux)


def wm_fwd(S, y, tab, C):
    """(S1, Fe) of the forward kernel for the world-model fit, without reward and termination."""
    B, K, sds = S.shape[0], _K, jax.ShapeDtypeStruct
    out = (sds((B, K.NS), F32), sds((B, K.nF), F32))
    return jax.ffi.ffi_call("xs_tail_wm_fwd", out)(S, y, tab, C, lanes=np.int32(K.L_wm))


def wm_bwd(S, y, S1, tab, C, gS1, gFe):
    """(dS, dy): the reverse sweep of wm_fwd."""
    B, K, sds = S.shape[0], _K, jax.ShapeDtypeStruct
    out = (sds((B, K.NS), F32), sds((B, K.NY), F32))
    return jax.ffi.ffi_call("xs_tail_wm_bwd", out)(S, y, S1, tab, C, gS1, gFe, lanes=np.int32(K.L_wm))


def make_wm(xs):
    """tail_wm(S, y, (tab, C)) -> (S1, Fe) with the kernels of the world-model fit and their backward pass."""
    if not available(xs):
        raise RuntimeError("native/bin/libxtk.so is needed on a GPU (bash native/build_xtk.sh): " + why_not())

    def core_fwd(S, y, aux):
        tab, C = aux
        S1, Fe = wm_fwd(S, y, tab, C)
        return (S1, Fe), (S, y, aux, S1)

    def core_bwd(res, ct):
        S, y, aux, S1 = res
        tab, C = aux
        gS, gy = wm_bwd(S, y, S1, tab, C, *ct)
        return gS, gy, jax.tree.map(jnp.zeros_like, aux)

    core = jax.custom_vjp(lambda S, y, aux: wm_fwd(S, y, *aux))
    core.defvjp(core_fwd, core_bwd)
    return lambda S, y, aux: core(S, y.astype(F32), aux)
