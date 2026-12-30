"""The quick start: the stored programs go to XLA while Python still imports JAX.

XLA needs 1 to 2 s on one core to build a stored program again, and the first iteration waits for the largest one. That needs a client on
the GPU and our kernels' names, not JAX and not the trainer. So a thread makes the client with jaxlib alone, the way JAX does it (JAX then
takes this one), registers the names, has our kernels compiled and hands over the programs, which quick.py then takes from here.

All of this happens only if the launch matches a complete earlier one. The code, the options, the settings, the packages, NablaEngine and the
kind of GPU are in the name of a plan (<AOT cache>/start/<name>.plan), which quick.py writes after a normal start. No plan with this name, or
one of its files missing: no thread, and the launch traces and builds everything as always. If something fails later, or takes longer than
LIMIT seconds, Python says so and starts again the normal way. XSOMA_QUICK_START=0 switches it off.
Importing this module loads neither JAX nor NumPy."""

from concurrent.futures import Future, ThreadPoolExecutor
import ctypes
import faulthandler
from functools import partial
from glob import escape, glob
import hashlib
import os
import pickle
import sys
import threading

FREE = ("--seed", "--log_dir", "--minutes", "--ckpt_minutes", "--ckpt_later", "--eval_n", "--eval_scale", "--eval_sole_friction")  # options that no program depends on
SETTINGS = ("XSOMA_", "XLA_", "JAX_", "DK_", "_XSOMA_GPU")  # environment variables that count
LIMIT = 20  # seconds for the whole quick start, which takes 3
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SITE = os.path.join(sys.prefix, "lib", f"python{sys.version_info.major}.{sys.version_info.minor}", "site-packages")
PATH = None  # of the plan that belongs to this launch, whether it exists or not
PLAN = None  # the plan, if this launch matches
CODE = None  # what _code() gave at the beginning
CLIENT = Future()  # for JAX
PLUGIN = Future()  # JAX's extension module for CUDA, once its functions are known to jaxlib
NAMED = threading.Event()  # the kernels' texts are set and the names are registered
KERNELS = Future()  # done when ours are compiled
LOADED = {}  # (checksum of the stored program, GPU): its load
_env, _clock, _restarting = None, None, threading.Lock()


def _digest(path):
    try:
        with open(path, "rb", buffering=0) as f:
            return hashlib.sha256(f.readall()).hexdigest()
    except OSError:
        return "missing"


def _code():
    """Our files and NablaEngine's, each with a checksum: a node may see the old time of a file that was changed elsewhere."""
    files = [f"{ROOT}/train.py", *sorted(glob(f"{escape(ROOT)}/xsoma/**/*.py", recursive=True)), f"{ROOT}/assets/g1_29dof.xml", f"{ROOT}/native/bin/libxtk.so", f"{ROOT}/native/bin/libxsdev.so"]
    files += [_env["XSOMA_G1_XML"]] if _env.get("XSOMA_G1_XML") else []
    files += sorted(glob(f"{escape(ROOT)}/assets/r1*.xml"))
    files += sorted(f for f in glob(f"{escape(SITE)}/nablaengine/**/*", recursive=True) if f.endswith((".py", ".h", ".cu", ".cuh", ".inl")))
    with ThreadPoolExecutor(32) as pool:  # they only read, and have ended before anything else starts
        return [*files, *pool.map(_digest, files)]


def _name(argv):
    """Everything that the stored programs and this start depend on."""
    global CODE
    CODE = _code()
    options = [a for i, a in enumerate(argv) if a.split("=")[0] not in FREE and (i == 0 or argv[i - 1] not in FREE)]
    settings = [f"{k}={v}" for k, v in sorted(_env.items()) if k.startswith(SETTINGS)]
    packages = sorted(n for n in os.listdir(SITE) if n.endswith(".dist-info"))
    return hashlib.sha256("\0".join([sys.version, ROOT, *options, *settings, *packages, *CODE]).encode()).hexdigest()[:24]


def find(argv):
    """Does this launch match a complete earlier one? To ask once, with all settings of XLA in the environment and before anything is imported."""
    global PATH, PLAN, _env
    env = os.environ
    if "_XSOMA_GPU" not in env or not os.path.isfile(f"{SITE}/nablaengine/__init__.py"):  # nvidia-smi gave no answer, or the engine is somewhere else
        return False
    if env.get("XSOMA_QUICK_START", "1") == "0" or env.get("XSOMA_AOT_CACHE", "0") not in ("1", "readwrite", "readonly") or env.get("JAX_PLATFORMS", "cuda")[:3] == "cpu":
        return False
    again, _env = env.pop("_XSOMA_NORMAL_START", None), dict(env)
    cache = os.path.expanduser(env["XSOMA_AOT_CACHE_DIR"])
    PATH = os.path.join(cache, "start", f"{_name(argv)}.plan")
    if again or not os.path.isfile(PATH):
        return False
    try:
        with open(PATH, "rb") as f:
            plan = pickle.load(f)
        if wrong := [file for file, size in plan["files"].items() if os.path.getsize(os.path.join(cache, file)) != size]:
            raise ValueError(f"{wrong[0]} has another size")
        PLAN = plan
    except Exception as err:  # noqa: BLE001  (damaged or incomplete)
        print(f"[quick] no quick start, everything is built again: {err!r}"[:300], flush=True)
    return PLAN is not None


def unchanged():
    """Is the code still the one that find() read? If not, nothing may be stored: Python imported some modules before the change and imports others
    after it, so programs or kernels could get the name of a code that they don't belong to."""
    return PATH is None or _code() == CODE


def restart(why):
    """Start Python again, the normal way. The plan and its files are then written again. Any thread may call this."""
    _restarting.acquire()  # and never released: one is enough
    print(f"[quick] {why}"[:300] + ". Starting again without the quick start.", flush=True)
    os.execve(sys.executable, list(sys.orig_argv), {**_env, "_XSOMA_NORMAL_START": "1"})


def or_restart(do):
    """The function, but an error in it starts Python again."""

    def run(*args):
        try:
            return do(*args)
        except Exception as err:  # noqa: BLE001
            restart(repr(err))

    return run


def start():
    """After find() has said yes. Only the main thread imports: NumPy and jaxlib can break when two threads do it at once."""
    global _clock
    from jaxlib import xla_client  # noqa: F401

    _clock = threading.Timer(LIMIT, restart, [f"The quick start takes longer than {LIMIT} s"])
    _clock.daemon = True
    _clock.start()
    faulthandler.dump_traceback_later(2 * LIMIT, exit=True)  # if even that is not possible: stop, and say where each thread is
    LOADED.update({(p["checksum"], p["device"]): Future() for p in PLAN["programs"]})
    threading.Thread(target=or_restart(_run), daemon=True).start()
    or_restart(_jax_functions)()


def done():
    """The last program is there: no limit any more."""
    global _clock
    if _clock:
        _clock.cancel()
        faulthandler.cancel_dump_traceback_later()
        _clock = None


def _register(api, handlers):
    """register_handler of the plugin's FFI extension (see tailk.register_kernel). handlers: (library, symbol, name, traits)."""

    class Base(ctypes.Structure):
        _fields_ = [("struct_size", ctypes.c_size_t), ("type", ctypes.c_int), ("next", ctypes.c_void_p)]

    class Args(ctypes.Structure):
        _fields_ = [("struct_size", ctypes.c_size_t), ("target_name", ctypes.c_char_p), ("target_name_size", ctypes.c_size_t), ("handler", ctypes.c_void_p),
                    ("platform_name", ctypes.c_char_p), ("platform_name_size", ctypes.c_size_t), ("traits", ctypes.c_uint32)]  # fmt: skip

    ext = ctypes.cast(api + 8, ctypes.POINTER(ctypes.c_void_p))[0]
    while ext and Base.from_address(ext).type != 5:
        ext = Base.from_address(ext).next
    if not ext:
        raise RuntimeError("no FFI extension")
    call = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.POINTER(Args))(ctypes.cast(ext + ctypes.sizeof(Base) + 16, ctypes.POINTER(ctypes.c_void_p))[0])
    for library, symbol, name, traits in handlers:
        at, nm, pf = ctypes.cast(getattr(ctypes.CDLL(library), symbol), ctypes.c_void_p).value, name.encode(), b"CUDA"
        if call(ctypes.byref(Args(ctypes.sizeof(Args), nm, len(nm), at, pf, len(pf), traits))):
            raise RuntimeError(f"{name} not registered")


NVIDIA = ("cuda_runtime/lib/libcudart.so.12", "cuda_nvrtc/lib/libnvrtc.so.12", "cublas/lib/libcublas.so.12", "cublas/lib/libcublasLt.so.12", "nccl/lib/libnccl.so.2",
          "cuda_cupti/lib/libcupti.so.12", "cusparse/lib/libcusparse.so.12", "cusolver/lib/libcusolver.so.11", "cufft/lib/libcufft.so.11", "nvshmem/lib/libnvshmem_host.so.3",
          "cudnn/lib/libcudnn.so.9")  # fmt: skip


def _jax_functions():
    """What JAX tells XLA about its own functions at its first use, with the same calls, so that nothing is new to XLA then. XLA keeps the names in a
    table without a lock: a program that the thread loads while JAX adds one could miss a kernel. jaxlib keeps them until the thread has the client."""
    from jax_cuda12_plugin import cuda_plugin_extension as plugin
    from jaxlib import gpu_linalg, gpu_prng, gpu_rnn, gpu_solver, gpu_sparse, gpu_triton, xla_client  # noqa: F401  (gpu_rnn, gpu_triton: when imported)

    ours = [(name, function, 1) for name, function in plugin.ffi_registrations().items()]
    for name, function, version in ours + [f for module in (gpu_linalg, gpu_prng, gpu_solver, gpu_sparse) for f in module.registrations()["CUDA"]]:
        xla_client.register_custom_call_target(name, function, platform="CUDA", api_version=version)
    PLUGIN.set_result(plugin)


def _client():
    """(client, address of the plugin's PJRT_Api), as jax_plugins.xla_cuda12.initialize and jax._src.xla_bridge.backends make it."""
    from jaxlib import xla_client

    site = os.path.dirname(os.path.dirname(xla_client.__file__))
    path = os.path.join(site, "jax_plugins", "xla_cuda12", "xla_cuda_plugin.so")
    for name in NVIDIA:  # XLA finds them by name once they are loaded
        try:
            ctypes.CDLL(os.path.join(site, "nvidia", name))
        except OSError:
            pass
    # A name of its own for the same plugin, so that JAX can load it as "cuda" as always.
    api = xla_client.load_pjrt_plugin_dynamically("xsoma", path)
    xla_client.initialize_pjrt_plugin("xsoma")
    client = xla_client.make_c_api_client("xsoma", {**xla_client.generate_pjrt_gpu_plugin_options(), "enable_mock_nccl": False}, None)  # JAX's own options
    CLIENT.set_result(client)
    xla_client.register_custom_call_handler("CUDA", partial(PLUGIN.result().register_custom_call_target, api))  # as jax_plugins.xla_cuda12 does it
    so = ctypes.CDLL(path)
    so.GetPjrtApi.restype = ctypes.c_void_p
    return client, so.GetPjrtApi()


def give_to_jax():
    """JAX takes the thread's client as its own. To call after JAX is imported and before it is used."""
    if PLAN:
        from jax._src import xla_bridge
        from jax.extend.backend import register_backend_factory

        xla_bridge.register_plugin_callbacks(lambda c_api: register_backend_factory("cuda", CLIENT.result, priority=500, fail_quietly=False, c_api=c_api))


def _run():
    from jaxlib import xla_client

    pool, folder = ThreadPoolExecutor(8), os.path.dirname(PATH)
    data = {p["file"]: pool.submit(_read, os.path.join(folder, p["file"])) for p in PLAN["programs"]}
    client, api = _client()
    engine = ctypes.CDLL(PLAN["engine"][0])
    engine.dk_set_constants.argtypes = [ctypes.c_char_p, ctypes.c_longlong]
    if engine.dk_set_constants(PLAN["engine"][1], len(PLAN["engine"][1]) // 4):
        raise RuntimeError("dk_set_constants failed")
    own = ctypes.CDLL(PLAN["kernels"][0])
    for setter, text in PLAN["kernels"][1].items():
        getattr(own, setter).argtypes = [ctypes.c_char_p]
        getattr(own, setter)(text.encode())
    _register(api, PLAN["handlers"])
    NAMED.set()
    gpus = client.local_devices()

    def load(p):
        program = data[p["file"]].result()
        if hashlib.sha256(program).hexdigest() != p["content"]:
            raise ValueError(f"{p['file']} is damaged")
        LOADED[p["checksum"], p["device"]].set_result(client.deserialize_executable(program, executable_devices=xla_client.DeviceList((gpus[p["device"]],))))

    def prepare():  # our kernels: now, instead of at their first call
        if own.xtk_prepare(0):
            raise RuntimeError("our kernels were not compiled")
        KERNELS.set_result(None)

    for p in PLAN["programs"]:
        pool.submit(or_restart(load), p)
    pool.submit(or_restart(prepare))
    _reserve(xla_client, client)


def _reserve(xla_client, client):
    """JAX reserves the GPU's memory for its first array, .25 s. A program that returns one number does it now. (An array from the host would not
    do: jaxlib settles at the first one which types it takes, and those of JAX are not there yet.)"""
    options = xla_client.CompileOptions()
    options.num_replicas = options.num_partitions = 1
    text = b"module @reserve { func.func public @main() -> tensor<f32> { %0 = stablehlo.constant dense<0.0> : tensor<f32>  return %0 : tensor<f32> } }"
    client.compile_and_load(text, xla_client.DeviceList((client.local_devices()[0],)), options).execute_sharded([])


def _read(path):
    with open(path, "rb", buffering=0) as f:
        return f.readall()


def take(checksum, gpu):
    """The stored program with this checksum, if it is loaded ahead for this GPU, or None."""
    place = LOADED.get((checksum, gpu))
    return place and place.result()


def write(path, data):
    with open(f"{path}.{os.getpid()}", "wb") as f:
        f.write(data)
    os.replace(f.name, path)
