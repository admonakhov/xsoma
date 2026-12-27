"""What can start before JAX is imported. Importing this module loads neither JAX nor NumPy. XSOMA_PREFETCH=0 switches it off.

Modules: on a network file system, an import mostly waits for one small file after the other. Threads read the files that an earlier run
imported, while the main thread imports them, through a finder in sys.meta_path. GPUs: CUDA needs about 0.3 s to start and 0.5 s for its context
on a GPU, which JAX then finds in place.
"""

from concurrent.futures import ThreadPoolExecutor
import ctypes
import hashlib
from importlib.machinery import SourceFileLoader
from importlib.util import cache_from_source, spec_from_file_location
import os
import re
import subprocess
import sys
import threading

_LISTED, _READ = {}, {}  # module: (file, is it a package), module: its running read


def gpu():
    """((major, minor) of the compute capability, name for folders) of the first visible GPU, or ((0, 0), "unknown")."""
    if "_XSOMA_GPU" not in os.environ:  # asked once: train.py may start Python again
        first = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")[0].strip()
        cmd = ["nvidia-smi", *(["-i", first] if first else []), "--query-gpu=compute_cap,name", "--format=csv,noheader"]
        try:
            line = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=2, text=True).splitlines()[0].strip().lower()
            major, minor = line.split(",")[0].split(".")
            os.environ["_XSOMA_GPU"] = f"{int(major)}.{int(minor)}|" + re.sub(r"[^a-z0-9]+", "_", line).strip("_")
        except (OSError, subprocess.SubprocessError, ValueError, IndexError):
            return (0, 0), "unknown"
    cc, name = os.environ["_XSOMA_GPU"].split("|")
    return tuple(int(n) for n in cc.split(".")), name


def _list_path():
    """The list belongs to this Python, its search path and this copy of the code."""
    place = "\n".join([sys.version, os.path.abspath(__file__), *sys.path])
    cache = os.environ.get("XDG_CACHE_HOME") or os.path.join(os.path.expanduser("~"), ".cache")
    return os.path.join(cache, "xsoma", "start", f"imports_{hashlib.sha256(place.encode()).hexdigest()[:24]}.txt")


def _wake(gpu):
    try:
        cuda, context = ctypes.CDLL("libcuda.so.1"), ctypes.c_void_p()
    except OSError:  # no NVIDIA driver here
        return
    if cuda.cuInit(0) == 0 and cuda.cuDevicePrimaryCtxRetain(ctypes.byref(context), gpu) == 0:  # an error (fewer GPUs) does no harm
        cuda.cuCtxSetCurrent(context)


def _on():
    return os.environ.get("XSOMA_PREFETCH", "1") != "0" and os.environ.get("XSOMA_AOT_CACHE", "0") not in ("", "0", "off", "false")


def memory():
    """Let malloc take memory in larger steps and give nothing back. Otherwise the threads that build stored programs and those that read files wait
    for each other thousands of times, because every new page takes the lock of the address space."""
    if _on():
        libc = ctypes.CDLL(None)
        for setting, size in ((-1, 1 << 30), (-2, 64 << 20), (-3, 1 << 30)):  # M_TRIM_THRESHOLD, M_TOP_PAD, M_MMAP_THRESHOLD
            libc.mallopt(setting, size)


def xla_flags(choice):
    """--xla_flags: more settings of XLA, which must be in the environment before JAX makes its client. auto: matrix products by cuBLAS on Hopper,
    and by Triton on the GPUs where that is faster. A second call changes nothing."""
    cc, now = gpu()[0], os.environ.get("XLA_FLAGS", "")
    if choice == "auto":
        choice = "" if cc in ((8, 0), (8, 6), (8, 9)) or cc[0] >= 12 else "--xla_gpu_enable_triton_gemm=false"
    if flags := [f for f in choice.split(",") if f.startswith("--") and f not in now.split()]:
        os.environ["XLA_FLAGS"] = " ".join([now] + flags).strip()


def start_gpus(n):
    """Start CUDA on the first n GPUs. The settings of CUDA must be in the environment already."""
    for gpu in range(n if _on() and os.environ.get("JAX_PLATFORMS") != "cpu" else 0):
        threading.Thread(target=_wake, args=(gpu,), daemon=True).start()


class _Loader(SourceFileLoader):
    """Python's own loader for a module whose files a thread has read already. It checks and runs the module as always."""

    def path_stats(self, path):
        return _READ[self.name].result()[0]

    def get_data(self, path):
        _, name, data = _READ[self.name].result()
        return data if path == name else super().get_data(path)


class _Finder:
    """For sys.meta_path: finds the modules on the list, and leaves all others to Python."""

    @staticmethod
    def find_spec(name, path=None, target=None):
        if name not in _READ or _READ[name].cancel():  # not on the list, or not read yet
            return None
        try:
            if _READ[name].result(5) is None:  # gone
                return None
        except TimeoutError:  # the network drive doesn't answer that thread
            return None
        origin, package = _LISTED[name]
        return spec_from_file_location(name, origin, loader=_Loader(name, origin), submodule_search_locations=[os.path.dirname(origin)] if package else None)


def modules(threads=32):
    """Read the modules on the list, in threads."""
    if not _on():
        return
    try:
        with open(_list_path()) as f:
            _LISTED.update((name, (origin, package == "package")) for name, origin, package in (line.split("\t") for line in f.read().splitlines()))
    except (OSError, ValueError):
        return

    def read(origin):
        try:
            s, name = os.stat(origin), cache_from_source(origin)
            with open(name, "rb", buffering=0) as f:
                return {"mtime": s.st_mtime, "size": s.st_size}, name, f.readall()
        except OSError:
            return None

    pool = ThreadPoolExecutor(threads)
    _READ.update((name, pool.submit(read, origin)) for name, (origin, _) in _LISTED.items() if name not in sys.modules)
    pool.shutdown(wait=False)
    sys.meta_path.insert(0, _Finder)


def record():
    """Add the modules of this run to the list."""
    if not _on():
        return
    specs = [s for m in list(sys.modules.values()) if isinstance(getattr(s := getattr(m, "__spec__", None), "loader", None), SourceFileLoader)]
    new = {s.name: (s.origin, s.submodule_search_locations is not None) for s in specs if s.name not in _LISTED and os.path.isfile(s.cached or "")}
    if new:
        path = _list_path()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(f"{path}.{os.getpid()}", "w") as f:
            f.write("\n".join(f"{name}\t{origin}\t{'package' if package else 'module'}" for name, (origin, package) in {**_LISTED, **new}.items()))
        os.replace(f.name, path)
