"""A start without tracing: the finished programs of an earlier launch with the same code, settings, robot and type of GPU.

The first launch traces and compiles the training programs as always, then two more, and writes an index of all of them (<AOT cache>/start):
  raw    the random start weights before they are tied to their mirror images (that step is NumPy on the host, in between)
  state  the whole training state: the reset simulator, networks, optimizers and the empty buffer
Both take the seed as an input: its random key, its terrain and its start places. A later launch finds the index and loads the programs in
threads. MuJoCo, the engine's model conversion, the mirror self-test and all tracing are left out. The index holds compiled programs, constants
of the robot and the texts of our own kernels, nothing that depends on a seed and nothing learned. Its name is a hash of everything that the
programs depend on: any change means another name, and the launch traces and compiles as before. XSOMA_QUICK_START=0 switches it off.

Same numbers as the start without it: that one computes the state operation by operation, each one a program of its own. `one_by_one` keeps XLA
from merging them, because a merged a * b + c is rounded once instead of twice.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes
import hashlib
import importlib.metadata
import os
from pathlib import Path
import pickle
import types

import jax
import jax.numpy as jnp
import numpy as np

from . import ahead, sym
from . import terrain as terrain_mod
from .aot_cache import _REPO_ROOT, AOTCache, AOTSpec, _atomic_write_pickle, _canonical_json, _env_signature, _structural_cfg, program_bytes, runtime_source_files

VERSION = 1
GRID = ("boxes", "hf_head", "hf_int", "hf_data", "grid", "cell_start", "cell_items", "elem_cell", "material")  # nablaengine.jax_ffi.set_terrain's order


# ---------------------------------------------------------------------------------------------------------------- the programs of the state
def one_by_one(fn):
    """fn with a barrier behind each of its operations, so that XLA computes them as JAX does outside a program."""

    from jax.extend.core import Literal

    def run(*args):
        closed, shape = jax.make_jaxpr(fn, return_shape=True)(*args)
        hide = jax.lax.optimization_barrier  # constants too: outside a program every number is an input of its operation
        env = dict(zip(closed.jaxpr.constvars, hide([jnp.asarray(c) for c in closed.consts])))
        env.update(zip(closed.jaxpr.invars, jax.tree.leaves(args)))
        read = lambda v: hide(jnp.asarray(v.val, v.aval.dtype)) if isinstance(v, Literal) else env[v]  # noqa: E731
        for eqn in closed.jaxpr.eqns:
            subfuns, params = eqn.primitive.get_bind_params(eqn.params)
            out = eqn.primitive.bind(*subfuns, *map(read, eqn.invars), **params)
            out = hide(out)
            env.update(zip(eqn.outvars, out if eqn.primitive.multiple_results else [out]))
        return jax.tree.unflatten(jax.tree.structure(shape), [read(v) for v in closed.jaxpr.outvars])

    return run


def _state_fns(xs, maps):
    """(raw, state). `maps` gets the mirror maps of every tied network, in the order of the calls."""

    def init(key, place, tie):
        xs.sim.given, sym.TIE = place, tie
        try:
            return xs.init(key)
        finally:
            xs.sim.given = sym.TIE = None

    def raw(key, place):
        got = []
        maps.clear()
        init(key, place, lambda layers, m: (got.append(layers), maps.append(m), layers)[-1])
        return got

    def state(key, place, tied):
        left = list(tied)
        return init(key, place, lambda layers, m: left.pop(0))

    return one_by_one(raw), one_by_one(state)


# ---------------------------------------------------------------------------------------------------------------- the engine and its terrain
def _tiles(ter):
    """[(low, span, samples in [0, 1])] of every heightfield of the scene, as scene._hfield and MuJoCo's compiler make them."""
    cfg, h = ter.cfg, ter.heights_m
    tp, b = int(cfg.tile / cfg.horizontal_scale), int(cfg.border / cfg.horizontal_scale)
    for i in range(cfg.num_rows):
        for j in range(cfg.num_cols):
            x = h[b + i * tp - (i == 0) : b + (i + 1) * tp + 1, b + j * tp - (j == 0) : b + (j + 1) * tp + 1]
            lo, span = float(x.min()), max(float(x.max()) - float(x.min()), 1e-6)
            yield lo, span, ((x - lo) / span).T.astype(np.float32).ravel()


def pack_terrain(ter, frame):
    """nablaengine's device arrays of a terrain. `frame`: the arrays of another seed's terrain, of which only the heights differ."""
    lows, spans, data = zip(*_tiles(ter))
    head = frame["hf_head"].copy()
    head[:, 2], head[:, 14] = lows, spans
    return {**frame, "hf_head": head, "hf_data": np.concatenate(data)}


def _packed(sim):
    from nablaengine import terrain as nb_terrain

    t = nb_terrain.Terrain.from_model(sim.m)
    p = t.pack(1.0)
    p["material"] = t.material_upload(sim.nb_info.get("terrain"))
    return {k: np.asarray(p[k]) for k in GRID}


def _engine_record(sim):
    """What a later launch needs of the engine: the library, the robot's constants, the step's name in XLA, the terrain's fixed part."""
    s = sim.nb_ffi._STATE
    packed = _packed(sim)
    again = pack_terrain(sim.terrain, packed)
    assert all(np.array_equal(again[k], packed[k]) and again[k].dtype == packed[k].dtype for k in GRID), "pack_terrain differs from the engine's own"
    return {"lib": s["info"]["path"], "consts": np.ascontiguousarray(s["consts"], np.float32), "target": s["targets"]["step"],
            "units": list(s["info"]["terrain_units"]), "frame": packed}  # fmt: skip


_KEEP = []  # the terrain's arrays on the GPU: the engine holds their addresses


def attach_engine(rec):
    """Load the engine's library and give XLA its step, as nablaengine.jax_ffi.init does after building the model."""
    lib = ctypes.cdll.LoadLibrary(rec["lib"])
    if ahead.PLAN is None:  # otherwise ahead.py has set its constants
        lib.dk_set_constants.argtypes = [ctypes.c_void_p, ctypes.c_longlong]
        if lib.dk_set_constants(rec["consts"].ctypes.data, len(rec["consts"])):
            raise RuntimeError("dk_set_constants failed")
    jax.ffi.register_ffi_target(rec["target"], jax.ffi.pycapsule(lib.DkStep), platform="CUDA")
    return lib


def upload_terrain(lib, rec, ter, device):
    """nablaengine.jax_ffi.set_terrain for one GPU."""
    packed = pack_terrain(ter, rec["frame"])
    flat = [np.ascontiguousarray(packed[k]).reshape(-1) for k in GRID]
    arrays = jax.block_until_ready([jax.device_put(x if x.size else np.zeros(1, x.dtype), device) for x in flat])
    _KEEP.append(arrays)
    at = (ctypes.c_void_p * len(arrays))(*[x.unsafe_buffer_pointer() for x in arrays])
    for u in rec["units"]:
        put = getattr(lib, f"{u}_set_terrain")
        put.argtypes = [ctypes.c_int, ctypes.c_void_p]
        if rc := put(int(device.local_hardware_id), ctypes.cast(at, ctypes.c_void_p)):
            raise RuntimeError(f"the terrain upload failed ({rc})")


# ---------------------------------------------------------------------------------------------------------------- our own kernels
def _kernels_record(xs):
    """The texts of our kernels and the names under which XLA calls them."""
    from . import lnk, tailgen, tailk

    out = {}
    if not tailk.available(xs):
        raise RuntimeError("no tail kernels: " + tailk.why_not())
    out["xtk_set_tail_source"] = (tailgen.c_text(tailk._K)[0], [("xs_tail_fwd", "XtkTailFwd"), ("xs_tail_bwd", "XtkTailBwd"),
                                                                ("xs_tail_wm_fwd", "XtkTailWmFwd"), ("xs_tail_wm_bwd", "XtkTailWmBwd")])  # fmt: skip
    if not lnk.available():
        raise RuntimeError("no kernels for the normalized layers: " + lnk.why_not())
    out["xtk_set_layer_source"] = (lnk.c_text(), [("xs_ln_fwd", "XtkLnFwd"), ("xs_ln_bwd", "XtkLnBwd")])
    return out


def _kernel_lib():
    return str(_REPO_ROOT / "native" / "bin" / "libxtk.so")


def attach_kernels(rec):
    from .tailk import register_kernel

    lib = ctypes.CDLL(_kernel_lib())
    for setter, (text, names) in rec.items():
        if ahead.PLAN is None:  # otherwise ahead.py has set the texts
            getattr(lib, setter).argtypes = [ctypes.c_char_p]
            getattr(lib, setter)(text.encode())
        for name, symbol in names:
            register_kernel(name, ctypes.cast(getattr(lib, symbol), ctypes.c_void_p).value)
    return lib


# ---------------------------------------------------------------------------------------------------------------- the index
def _engine_stamp():
    """Version, file sizes and times of the installed NablaEngine (its source generates the physics library)."""
    dist = importlib.metadata.distribution("nablaengine")
    files = [f for f in dist.files if f.suffix in (".py", ".h", ".cu", ".cuh", ".inl")]
    stats = [(str(f), s.st_size, s.st_mtime_ns) for f in files for s in [os.stat(dist.locate_file(f))]]
    return dist.version, hashlib.sha256(_canonical_json(stats)).hexdigest()


def index_path(cfg, pool):
    """The index of this code with these settings on this type of GPU. The bytes of the files count: a changed comment costs one trace."""
    engine = pool.submit(_engine_stamp)
    names = [*runtime_source_files(), "assets/g1_29dof.xml"] + [f"native/bin/{n}" for n in ("libxtk.so", "libxsdev.so")]
    extra = [p for p in (os.environ.get("XSOMA_G1_XML"),) if p]
    files = [_REPO_ROOT / n for n in names] + [Path(p) for p in extra]
    digests = pool.map(lambda p: hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else "", files)
    same = {"version": VERSION, "files": list(zip([*names, *extra], digests)), "cfg": _structural_cfg(cfg), "env": _env_signature(), "engine": engine.result(),
            "DK": {k: v for k, v in sorted(os.environ.items()) if k.startswith("DK_") and k != "DK_ENGINE"},
            "packages": [(p, importlib.metadata.version(p)) for p in ("jax", "jaxlib", "jax-cuda12-plugin", "numpy", "mujoco")]}  # fmt: skip
    folder = Path(os.environ["XSOMA_AOT_CACHE_DIR"]).expanduser()
    return folder / "start" / f"{hashlib.sha256(_canonical_json(same)).hexdigest()[:24]}.pkl"


def possible(cfg):
    """One GPU, or the layout AWL with --first_calls parc. The simulator is NablaEngine, and no program runs before the training (--prime)."""
    env = os.environ.get
    stored = env("XSOMA_QUICK_START", "1") != "0" and env("XSOMA_AOT_CACHE", "0") in ("1", "readwrite", "readonly") and bool(env("XSOMA_AOT_CACHE_DIR"))
    layout = cfg.layout == "1GPU" or (cfg.layout == "AWL" and cfg.first_calls == "parc" and cfg.learners > 0)
    return stored and layout and cfg.physics == "nabla" and cfg.terrain == "mix" and cfg.prime == 0


def _different(a, b):
    """The arrays that are not the same in both trees, bit for bit, with their largest distance."""
    out, bits = [], {1: jnp.uint8, 2: jnp.uint16, 4: jnp.uint32}
    (la, ta), (lb, tb) = (jax.tree_util.tree_flatten_with_path(t) for t in (a, b))
    if ta != tb:
        return [f"structure: {ta} / {tb}"[:2000]]
    raw = lambda x: jax.lax.bitcast_convert_type(x, bits[x.dtype.itemsize]) if x.dtype != bool else x  # noqa: E731
    for (path, x), (_, y) in zip(la, lb):
        x, y = jnp.asarray(x), jnp.asarray(y)
        if x.dtype != y.dtype or x.shape != y.shape:
            out.append(f"{jax.tree_util.keystr(path)}: {x.dtype}{x.shape} / {y.dtype}{y.shape}")
        elif x.size and not bool((raw(x) == raw(y)).all()):
            out.append(f"{jax.tree_util.keystr(path)}: {float(jnp.abs(x.astype(jnp.float32) - y.astype(jnp.float32)).max()):.1e} of {float(jnp.abs(x.astype(jnp.float32)).max()):.1e}")
    return out


class QuickStart:
    """Usage: q = QuickStart(cfg), then q.start() -> (xs, programs, carry) or None. After a launch without an index: q.store(xs)."""

    def __init__(self, cfg):
        self.cfg, self.pool = cfg, ThreadPoolExecutor(16)
        self.path = index_path(cfg, self.pool)
        self.index, self.several = None, cfg.layout == "AWL"
        if self.several:  # without a plan of ahead.py: the programs load while the terrain is made, not while Python imports JAX
            if self.path.is_file():
                with self.path.open("rb") as f:
                    self.index = pickle.load(f)
                if not all((self.path.parent.parent / "exec" / p["file"]).is_file() for p in self.index["programs"].values()):
                    self.index = None  # a stored program was deleted: compile again
            return
        if ahead.PLAN is None:
            return  # the normal start
        if self.path.name != ahead.PLAN["index"]:
            ahead.restart("This launch doesn't match its plan")
        with self.path.open("rb") as f:
            self.index = ahead.or_restart(pickle.load)(f)

    def _load(self, name):
        p = self.index["programs"][name]
        got = self.cache._load_file(self.path.parent.parent / "exec" / p["file"], [jax.devices()[i] for i in p["devices"]], p["arg_abi"], p["key"])
        if got[0] is None:
            raise RuntimeError(f"{name} cannot be loaded")
        return got

    def _place(self):
        """The seed's terrain on the GPU (rewards and engine) and the start places."""
        c = self.cfg
        ter = terrain_mod.generate(terrain_mod.TerrainCfg.scaled(c.terrain_scale, 42 + c.seed))
        upload_terrain(self.lib, self.index["engine"], ter, self.device)
        origin = terrain_mod.sample_env_origins(ter, c.num_envs, np.random.RandomState(42 + c.seed)).astype(np.float32)
        place = jax.device_put((np.asarray(ter.heights_m, np.float32), origin), self.device)
        return place

    def start(self):
        if self.index is None:
            return None
        return self._start(lambda do: do) if self.several else ahead.or_restart(self._start)(ahead.or_restart)

    def _start(self, safe):
        if not self.several:
            ahead.NAMED.wait()
        self.device = jax.devices()[0]
        self.cache = AOTCache.reader(self.path.parent.parent)
        self.lib = attach_engine(self.index["engine"])
        self.kernels = attach_kernels(self.index["kernels"])
        if self.several:
            for d in jax.devices():
                self.pool.submit(self.kernels.xtk_prepare, d.local_hardware_id)  # compiled now, not at their first call
        jobs = {n: self.pool.submit(safe(self._load), n) for n in self.index["programs"]}
        if "learn" in jobs:
            jobs["learn2"] = self.pool.submit(self._load, "learn")  # an executable of its own (see multi_gpu.run_awl)
        place, key = self.pool.submit(safe(self._place)), jax.random.PRNGKey(self.cfg.seed)
        raw = jobs["raw"].result()[0](key, place.result())
        raw = jax.device_get(raw)
        tied = [sym.tie_init(layers, maps) for layers, maps in zip(raw, self.index["maps"])]
        carry = jobs["state"].result()[0](key, place.result(), tied)
        from .train import with_world

        def program(name):  # it may load until its first call
            def call(carry):
                loaded = jobs[name].result()[0]
                if name == "chunk":
                    ahead.KERNELS.result()  # it needs them, and only here the limit still counts
                    ahead.done()
                return with_world(loaded)(carry)

            return call

        xs = types.SimpleNamespace(wm_in=self.index["wm_in"], stat_spec=self.index["stat_spec"], shapes=self.index["shapes"])
        if self.several:
            return xs, {n: (lambda *a, n=n: jobs[n].result()[0](*a)) for n in jobs}, carry
        return xs, {n: program(n) for n in ("warm", "chunk")}, carry

    def store(self, xs, carry, shapes=None):
        """After xs.compile_programs: the two programs of the state, and the index for the next launch. `carry`: the state of this launch, as a check.
        shapes: of the message to the learners (layout AWL)."""
        if self.index is not None or xs.aot is None or xs.aot.mode != "readwrite":
            return
        if not ahead.unchanged():
            print("[quick] the code was changed while this launch was building: nothing written for the next one", flush=True)
            return
        try:
            key, place, maps = jax.random.PRNGKey(self.cfg.seed), xs.sim.place(), []
            raw_fn, state_fn = _state_fns(xs, maps)
            raw = AOTSpec("raw", jax.jit(raw_fn), (key, place))
            tied = [sym.tie_init(layers, m) for layers, m in zip(raw.fn(key, place), maps)]
            specs = [raw, AOTSpec("state", jax.jit(state_fn), (key, place, tied))]
            state = xs.aot.compile_specs(specs)[1]
            if differ := _different(carry, state(key, place, tied)):
                print(f"[quick] {len(differ)} arrays of the program's state differ from this launch's: {differ[:40]}", flush=True)
                raise ValueError("the stored start would not be the same")
            print("[quick] the program's state is equal to this launch's, bit for bit", flush=True)
            programs = {}
            for spec in xs.specs + specs:
                meta = xs.aot._metadata(spec, xs.aot._target_devices(spec))
                path, k = xs.aot._tier1_path(meta)
                if not path.is_file():
                    raise FileNotFoundError(path)
                programs[spec.name] = {"file": path.name, "key": k, "arg_abi": meta["arg_abi"], "devices": [jax.devices().index(d) for d in xs.aot._target_devices(spec)]}
            _atomic_write_pickle(self.path, {"programs": programs, "engine": _engine_record(xs.sim), "kernels": _kernels_record(xs), "maps": maps, "wm_in": xs.wm_in, "stat_spec": dict(xs.stat_spec), "shapes": shapes})
            print(f"[quick] index {self.path.name} written: the next launch traces nothing", flush=True)
            if ahead.PATH:
                self.plan()
        except Exception as err:  # noqa: BLE001  (the run itself doesn't need it)
            print(f"[quick] no index: {err!r}"[:600], flush=True)

    def plan(self):
        """The plan with which the next launch that matches this one starts quickly (ahead.py), and the programs as XLA wrote them."""
        with self.path.open("rb") as f:
            index = pickle.load(f)
        programs = []
        for name in ("chunk", "state", "warm"):  # the order in which they start to load. "raw" is small (.05 s) and loads as always
            with (self.path.parent.parent / "exec" / index["programs"][name]["file"]).open("rb") as f:
                record = pickle.load(f)
            program = program_bytes(record)
            content = hashlib.sha256(program).hexdigest()
            programs.append({"name": name, "checksum": record["serialized_sha256"], "file": f"{content[:24]}.xla", "content": content, "device": 0})
            ahead.write(self.path.parent / programs[-1]["file"], program)
        engine, own, cache = index["engine"], str(_kernel_lib()), self.path.parent.parent
        files = [self.path, Path(engine["lib"]), *[cache / "exec" / p["file"] for p in index["programs"].values()], *[self.path.parent / p["file"] for p in programs]]
        handlers = [(own, symbol, name, 1) for _, names in index["kernels"].values() for name, symbol in names] + [(engine["lib"], "DkStep", engine["target"], 0)]
        plan = {"index": self.path.name, "files": {os.path.relpath(f, cache): f.stat().st_size for f in files}, "programs": programs, "handlers": handlers, "engine": (engine["lib"], engine["consts"].tobytes()),
                "kernels": (own, {setter: text for setter, (text, _) in index["kernels"].items()})}  # fmt: skip
        if not ahead.unchanged():  # once more: _kernels_record may have imported modules
            raise RuntimeError("the code was changed while this launch was building")
        ahead.write(ahead.PATH, pickle.dumps(plan))
        print(f"[quick] plan {os.path.basename(ahead.PATH)} written: the next launch loads its programs while Python imports JAX", flush=True)
