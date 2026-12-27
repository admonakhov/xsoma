"""The quick start (ahead.py) runs only if everything matches an earlier launch, starts again if something fails, and leaves JAX nothing to add to
XLA's functions. Needs no GPU, but the environment of tools/fast_env.sh."""
from concurrent.futures import Future
import ctypes
import hashlib
import os
from pathlib import Path
import pickle
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import types
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from xsoma import ahead  # noqa: E402


class Function:  # of a library: takes everything, returns 0
    def __call__(self, *_):
        return 0


class Restarted(Exception):
    pass


class Match(unittest.TestCase):
    """A copy of the code with a plan. Then one thing changes."""

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root, self.cache = Path(folder.name, "code"), Path(folder.name, "cache")
        for part in ("xsoma", "assets"):
            shutil.copytree(ROOT / part, self.root / part, ignore=shutil.ignore_patterns("meshes", "__pycache__"))
        shutil.copy(ROOT / "train.py", self.root)
        (self.root / "native/bin").mkdir(parents=True)
        for lib in ("libxtk.so", "libxsdev.so"):
            (self.root / "native/bin" / lib).write_bytes(b"library")
        (self.cache / "start").mkdir(parents=True)
        (self.cache / "start/p.xla").write_bytes(b"program")
        env = {"XSOMA_AOT_CACHE": "1", "XSOMA_AOT_CACHE_DIR": str(self.cache), "XLA_FLAGS": "--a=1", "XSOMA_CONCURRENT": "1", "_XSOMA_GPU": "9.0|h100", "JAX_PLATFORMS": "cuda"}
        for change in (mock.patch.dict(os.environ, env), mock.patch.multiple(ahead, ROOT=str(self.root), PATH=None, PLAN=None, _env=None, CODE=None)):
            change.start()
            self.addCleanup(change.stop)
        self.assertFalse(self.find())
        self.plan = Path(ahead.PATH)
        self.plan.write_bytes(pickle.dumps({"files": {"start/p.xla": 7}}))
        self.assertTrue(self.find())

    def find(self, *more):
        ahead.PLAN = None
        return ahead.find(["--form", "v5", "--seed", "1", "--log_dir", "x", *more])

    def test_free_options(self):
        self.assertTrue(self.find("--seed", "2", "--minutes=3"))

    def test_code(self):
        for file in [*self.root.glob("xsoma/*.py"), self.root / "train.py", self.root / "assets/g1_29dof.xml", *self.root.glob("native/bin/*.so")]:
            old, times = file.read_bytes(), (file.stat().st_atime_ns, file.stat().st_mtime_ns)
            file.write_bytes(old[:-1] + b"#")  # the same size and the same time
            os.utime(file, ns=times)
            self.assertFalse(self.find(), file)
            file.write_bytes(old)
            self.assertTrue(self.find(), file)
        (self.root / "xsoma/new.py").write_text("")
        self.assertFalse(self.find())

    def test_options_and_settings(self):
        self.assertFalse(self.find("--num_envs", "4096"))
        for name, value in (("XSOMA_CONCURRENT", "0"), ("XSOMA_NEW", "1"), ("XLA_FLAGS", "--a=2"), ("DK_NEW", "1"), ("JAX_ENABLE_X64", "1"), ("_XSOMA_GPU", "8.0|a100"), ("XSOMA_G1_XML", "/other.xml")):
            with mock.patch.dict(os.environ, {name: value}):
                self.assertFalse(self.find(), name)
        self.assertTrue(self.find())

    def test_unknown_gpu(self):
        del os.environ["_XSOMA_GPU"]
        ahead.PATH = None
        self.assertFalse(self.find())
        self.assertIsNone(ahead.PATH)  # and no plan is written

    def test_engine_somewhere_else(self):
        ahead.PATH = None
        with mock.patch.object(ahead, "SITE", str(self.root)):
            self.assertFalse(self.find())
        self.assertIsNone(ahead.PATH)

    def test_packages_and_engine(self):
        listdir, digest = os.listdir, ahead._digest
        with mock.patch.object(os, "listdir", lambda path: [n.replace("jaxlib-", "jaxlib-9") for n in listdir(path)]):
            self.assertFalse(self.find())
        with mock.patch.object(ahead, "_digest", lambda path: digest(path) + ("+" if path.endswith("nablaengine/__init__.py") else "")):
            self.assertFalse(self.find())
        with mock.patch.object(sys, "version", "other"):
            self.assertFalse(self.find())

    def test_damaged_or_missing(self):
        for file in (self.plan, self.cache / "start/p.xla"):
            old = file.read_bytes()
            for damage in (lambda: file.write_bytes(old[:-3]), file.unlink):
                damage()
                self.assertFalse(self.find(), file)
                file.write_bytes(old)
                self.assertTrue(self.find(), file)

    def test_changed_during_the_run(self):
        path = ahead.PATH
        self.assertTrue(ahead.unchanged())
        (self.root / "xsoma/fast.py").write_text("new")
        self.assertFalse(ahead.unchanged())  # so it writes no plan
        self.assertFalse(self.find())
        self.assertNotEqual(ahead.PATH, path)

    def test_after_a_restart(self):
        with mock.patch.object(os, "execve") as execve:
            os.environ["XSOMA_LATER"] = "1"  # set by the trainer after find()
            with mock.patch.object(ahead, "_restarting", threading.Lock()):
                ahead.restart("test")
        env, path = execve.call_args.args[2], ahead.PATH
        with mock.patch.dict(os.environ, env, clear=True):
            self.assertFalse(self.find())  # the normal way, although there is a plan
            self.assertEqual(ahead.PATH, path)  # which this launch writes again
            self.assertNotIn("_XSOMA_NORMAL_START", os.environ)
            self.assertTrue(self.find())


class Thread(unittest.TestCase):
    def test_functions_of_jax(self):
        code = """if 1:
            from jaxlib import xla_client
            names = []
            xla_client.register_custom_call_handler("CUDA", lambda name, *_: names.append(name))  # the first one stays
            from xsoma import ahead
            ahead._jax_functions()
            before = set(names); names.clear()
            import sys; assert "jax" not in sys.modules
            import jax, jax_plugins.xla_cuda12, xsoma.train
            jax_plugins.xla_cuda12._import_extensions()
            names += jax_plugins.xla_cuda12.cuda_plugin_extension.ffi_registrations()
            assert len(before) > 25 and names, (len(before), len(names))
            assert set(names) <= before, set(names) - before"""
        done = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env={**os.environ, "JAX_PLATFORMS": "cpu"}, capture_output=True, text=True)
        self.assertEqual(done.returncode, 0, done.stderr[-1500:])

    def run_thread(self, content=b"program", **broken):
        """The thread with a client and libraries that do nothing. Returns why it started again, or None."""
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, "p.xla").write_bytes(content)
            program = {"name": "p", "checksum": "c", "file": "p.xla", "content": hashlib.sha256(b"program").hexdigest(), "device": 0}
            client = types.SimpleNamespace(local_devices=lambda: ["gpu"], deserialize_executable=lambda data, executable_devices: b"loaded " + data)
            xla, reasons, over = types.SimpleNamespace(DeviceList=tuple), [], threading.Event()

            def restart(why):
                reasons.append(why)
                over.set()

            library = lambda *_: types.SimpleNamespace(dk_set_constants=Function(), xtk_prepare=Function())  # noqa: E731
            parts = {"_client": lambda: (client, 0), "_register": lambda *_: None, "_reserve": lambda *_: None, **broken}
            place = Future()
            place.add_done_callback(lambda _: over.set())
            with mock.patch.dict(sys.modules, {"jaxlib": types.SimpleNamespace(xla_client=xla), "jaxlib.xla_client": xla}), mock.patch.object(ctypes, "CDLL", library), \
                    mock.patch.multiple(ahead, PATH=os.path.join(folder, "x.plan"), PLAN={"programs": [program], "handlers": [], "engine": ("", b""), "kernels": ("", {})},
                                        LOADED={("c", 0): place}, NAMED=threading.Event(), KERNELS=Future(), restart=restart, **parts):  # fmt: skip
                threading.Thread(target=ahead.or_restart(ahead._run), daemon=True).start()
                self.assertTrue(over.wait(10))
                time.sleep(0.1)
                return reasons[0] if reasons else self.assertEqual(ahead.take("c", 0), b"loaded program")

    def test_loads(self):
        self.assertIsNone(self.run_thread())

    def test_damaged_program(self):
        self.assertIn("damaged", self.run_thread(b"PROGRAM"))

    def test_fails(self):
        def fail(*_):
            raise OSError("test")

        for part in ("_client", "_register", "_reserve"):
            self.assertIn("test", self.run_thread(**{part: fail}), part)


if __name__ == "__main__":
    unittest.main()
