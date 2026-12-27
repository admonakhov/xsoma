"""The stored programs (xsoma/aot_cache.py) and the settings of JAX and XLA in train.py. Needs no GPU."""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest import mock

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))


from xsoma import aot_cache  # noqa: E402
from xsoma import train as trainer  # noqa: E402
import train as launcher  # noqa: E402


class TestCompileAndCache(unittest.TestCase):
    def test_share_programs(self):
        """The PCIe layout is not part of a program's name, except with several processes or XSOMA_CROSS_NODE_CACHE=0."""
        from jax._src import cache_key

        with mock.patch.object(cache_key, "_hash_devices", lambda h, gpus: ("devices", gpus)), mock.patch.object(cache_key, "_hash_accelerator_config", lambda *_: "own"):
            for env, name in (({"XSOMA_CROSS_NODE_CACHE": "0"}, "own"), ({"SLURM_NTASKS": "2"}, "own"), ({"SLURM_NTASKS": "1"}, ("devices", ["gpu"]))):
                with mock.patch.dict(os.environ, env):
                    trainer.share_programs()
                    self.assertEqual(cache_key._hash_accelerator_config("h", ["gpu"], "pcie"), name)

    def test_lpt_sort_lowered_by_hlo_size(self):
        class FakeLow:
            def __init__(self, n):
                self.n = n

            def as_text(self):
                return "x" * self.n

        lowered = {"unpack": FakeLow(100), "collect": FakeLow(5000), "learn": FakeLow(90000), "wmi_msg": FakeLow(25000)}
        self.assertEqual(aot_cache.lpt_sort_lowered(lowered), ["learn", "wmi_msg", "collect", "unpack"])

    def test_merkle_stablehlo_digest_alpha_invariant(self):
        hlo1 = """
module @m1 {
  func.func private @helper_0(%x: f32) -> f32 {
    %0 = stablehlo.add %x, %x : f32
    return %0 : f32
  }
  func.func @main(%a: f32) -> f32 {
    %1 = call @helper_0(%a) : (f32) -> f32 loc("a.py":1:1)
    return %1 : f32
  }
}
"""
        hlo2 = """
module @m2 {
  func.func private @sub_99(%x: f32) -> f32 {
    %0 = stablehlo.add %x, %x : f32
    return %0 : f32
  }
  func.func @main(%a: f32) -> f32 {
    %1 = call @sub_99(%a) : (f32) -> f32 loc("b.py":9:9)
    return %1 : f32
  }
}
"""
        hlo3 = hlo1.replace("stablehlo.add", "stablehlo.multiply")
        self.assertEqual(aot_cache.stablehlo_digest(hlo1), aot_cache.stablehlo_digest(hlo2))
        self.assertNotEqual(aot_cache.stablehlo_digest(hlo1), aot_cache.stablehlo_digest(hlo3))

    def test_aot_ffi_so_invalidation_sha_and_mtime(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            nb = root / "native" / "bin"
            nb.mkdir(parents=True)
            lib = nb / "libxtk.so"
            lib.write_bytes(b"ELF_V1")
            (root / "train.py").write_text("x = 1\n")
            c1 = aot_cache.AOTCache(root / "cache", mode="readwrite", repo_root=root)
            dev = types.SimpleNamespace(device_kind="NVIDIA H100 80GB HBM3", client=types.SimpleNamespace(platform_version="12.8"))
            spec = aot_cache.AOTSpec("learn", None, ())
            k1 = c1._tier1_path(c1._metadata(spec, [dev]))[1]
            # Touch mtime without changing bytes -> not found
            os.utime(lib, ns=(lib.stat().st_atime_ns, lib.stat().st_mtime_ns + 5_000_000))
            c2 = aot_cache.AOTCache(root / "cache", mode="readwrite", repo_root=root)
            k2 = c2._tier1_path(c2._metadata(spec, [dev]))[1]
            self.assertNotEqual(k1, k2)
            # Change bytes -> not found
            lib.write_bytes(b"ELF_V2_NEW")
            c3 = aot_cache.AOTCache(root / "cache", mode="readwrite", repo_root=root)
            k3 = c3._tier1_path(c3._metadata(spec, [dev]))[1]
            self.assertNotEqual(k2, k3)
            # Same file unchanged -> found
            c4 = aot_cache.AOTCache(root / "cache", mode="readwrite", repo_root=root)
            self.assertEqual(k3, c4._tier1_path(c4._metadata(spec, [dev]))[1])

    def test_settings(self):
        with tempfile.TemporaryDirectory() as td:
            clean = {k: v for k, v in os.environ.items() if not k.startswith(("XSOMA_", "XLA_", "JAX_"))}
            with mock.patch.dict(os.environ, {**clean, "XDG_CACHE_HOME": td, "XLA_FLAGS": "--mine=1"}, clear=True), \
                 mock.patch.object(launcher.early, "gpu", return_value=((9, 0), "9_0_nvidia_h100_80gb_hbm3")), mock.patch.object(launcher, "gpu_description", lambda: None):
                launcher.settings("v5")
                for flag in ("--mine=1", "--xla_gpu_enable_llvm_module_compilation_parallelism=false", "--xla_gpu_command_buffer_scheduling_mode=CONCURRENT", "--xla_disable_hlo_passes=triton-softmax-rewriter"):
                    self.assertIn(flag, os.environ["XLA_FLAGS"])
                self.assertIn("autotune_9_0_nvidia_h100_80gb_hbm3", os.environ["XLA_AUTOTUNE_CACHE_DIR"])
                self.assertIn("aot_9_0_nvidia_h100_80gb_hbm3", os.environ["XSOMA_AOT_CACHE_DIR"])

    def test_presets(self):
        self.assertEqual(launcher.form(["--seed", "3"]), ("v5", ["--seed", "3"]))
        for name in launcher.FORMS:
            for args in (["--form", name], [f"--form={name}"]):
                got, flags = launcher.form([*args, "--seed", "3"])
                cfg = trainer.parse(flags)
                self.assertEqual((got, cfg.seed), (name, 3))
                self.assertEqual(cfg.layout == "1GPU", name in ("v5", "best1", "fullret1", "sim2real1"))

    def test_tier1_embedded_assets(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            meshes = root / "assets" / "meshes"
            meshes.mkdir(parents=True)
            xml = root / "assets" / "g1_29dof.xml"
            mesh = meshes / "pelvis.STL"
            xml.write_text("<mujoco><worldbody/></mujoco>\n")
            mesh.write_bytes(b"MESH_V1")
            (root / "train.py").write_text("x = 1\n")
            dev = types.SimpleNamespace(device_kind="NVIDIA H100 80GB HBM3", client=types.SimpleNamespace(platform_version="12.8"))
            spec = aot_cache.AOTSpec("learn", None, ())

            c1 = aot_cache.AOTCache(root / "cache", mode="readwrite", repo_root=root)
            m1 = c1._metadata(spec, [dev])
            k1 = c1._tier1_path(m1)[1]
            self.assertEqual(set(m1["assets"].keys()), {"g1_29dof.xml", "meshes/pelvis.STL"})

            # Unchanged bytes (even with new mtime) -> found
            os.utime(mesh, ns=(mesh.stat().st_atime_ns, mesh.stat().st_mtime_ns + 5_000_000))
            c2 = aot_cache.AOTCache(root / "cache", mode="readwrite", repo_root=root)
            self.assertEqual(k1, c2._tier1_path(c2._metadata(spec, [dev]))[1])

            # Changing XML bytes -> not found
            xml.write_text("<mujoco><worldbody><body name='b'/></worldbody></mujoco>\n")
            c3 = aot_cache.AOTCache(root / "cache", mode="readwrite", repo_root=root)
            k3 = c3._tier1_path(c3._metadata(spec, [dev]))[1]
            self.assertNotEqual(k1, k3)

            # Changing mesh bytes -> not found
            mesh.write_bytes(b"MESH_V2")
            c4 = aot_cache.AOTCache(root / "cache", mode="readwrite", repo_root=root)
            k4 = c4._tier1_path(c4._metadata(spec, [dev]))[1]
            self.assertNotEqual(k3, k4)

    def test_aot_stat_spec_restore(self):
        xs = types.SimpleNamespace(stat_spec={})
        with tempfile.TemporaryDirectory() as td:
            c = aot_cache.AOTCache(Path(td) / "cache", mode="readwrite", xs=xs, repo_root=REPO)
            c._restore_stat_spec({"stat_spec": {"collect": ("tdef", [(), (3,)]), "wm": ("tdef2", [()])}})
            self.assertEqual(xs.stat_spec["collect"], ("tdef", [(), (3,)]))
            self.assertIn("wm", xs.stat_spec)
            self.assertEqual(aot_cache.SCHEMA_VERSION, 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
