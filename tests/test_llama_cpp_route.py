"""Tests for llama.cpp routes (Qwen3.8-27B TP2), GPU preflight, and CMake build relocation recovery."""
import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
ROUTE_ID = "qwen3.8-27b-sm75-2gpu-tp2-llamacpp"
MUSE_ROUTE_ID = "muse-glimmer-1.5-30b-sm75-2gpu-tp2-llamacpp"
BUILD_SCRIPT = ROOT / "engines/llama-cpp/build.sh"
TARGETS = ("llama-server", "llama-fit-params", "llama-quantize", "llama-bench")


def _make_fake_nvidia_smi(directory: Path, *, gpu_csv: str, pmon_out: str, compute_csv: str = "") -> Path:
    script = directory / "nvidia-smi"
    script.write_text(
        "#!/usr/bin/env bash\n"
        'case "$1" in\n'
        "  --query-gpu=*)\n"
        f"    cat <<'EOF'\n{gpu_csv}\nEOF\n"
        "    ;;\n"
        "  --query-compute-apps=*)\n"
        f"    cat <<'EOF'\n{compute_csv}\nEOF\n"
        "    ;;\n"
        "  pmon)\n"
        f"    cat <<'EOF'\n{pmon_out}\nEOF\n"
        "    ;;\n"
        "  *) exit 1 ;;\n"
        "esac\n",
        encoding="utf-8",
    )
    script.chmod(script.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return script


class LlamaCppRouteTests(unittest.TestCase):
    def _clean_env(self):
        return {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("STRATA_", "GGML_", "LLAMA_", "VISION_", "KV_CACHE_", "DRAFT_"))
            and k
            not in (
                "PROFILE",
                "GPU_DEVICES",
                "HOST",
                "PORT",
                "SERVED_NAME",
                "CONFIG_FILE",
                "ROUTE_DIR",
                "ROUTE_ID",
                "RUNTIME_DIR",
                "MAX_CONTEXT",
                "CONTEXT",
                "GPU_PREFLIGHT",
                "GPU_BUSY_ABORT_MIB",
                "BATCH",
                "UBATCH",
                "SPLIT_MODE",
                "TENSOR_SPLIT",
                "PERSISTENT_CACHE",
                "REASONING",
            )
        }

    def test_default_tp2_profile_and_cli_overrides(self):
        with tempfile.TemporaryDirectory() as temp:
            env = self._clean_env()
            env.update(
                CONFIG_FILE="/dev/null",
                PYTHON_BIN=sys.executable,
                RUNTIME_DIR=str(Path(temp) / "rt"),
                GPU_PREFLIGHT="off",
            )
            res = subprocess.run(
                ["bash", str(ROOT / "launcher.sh"), "--route", ROUTE_ID, "--print-config"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            cfg = json.loads(res.stdout)
            self.assertEqual(cfg["engine"], "llama-cpp")
            self.assertEqual(cfg["gpu"], [2, 3])
            self.assertEqual(cfg["port"], 3847)
            self.assertEqual(cfg["vision_mode"], "gpu")
            cmd = cfg["command"]
            self.assertTrue(cmd[0].endswith("build/llama-cpp/sm75-q8-persist/bin/llama-server"))
            self.assertEqual(cmd[cmd.index("--split-mode") + 1], "tensor")
            self.assertEqual(cmd[cmd.index("--ubatch-size") + 1], "1024")
            self.assertEqual(cmd[cmd.index("--batch-size") + 1], "2048")
            self.assertEqual(cmd[cmd.index("--spec-draft-n-ubatch") + 1], "64")
            self.assertEqual(cmd[cmd.index("--spec-draft-n-max") + 1], "3")
            self.assertEqual(cmd[cmd.index("--ctx-size") + 1], "262144")
            self.assertIn("--mmproj-offload", cmd)
            self.assertIn("--cache-dir", cmd)
            self.assertEqual(cfg["environment"]["GGML_CUDA_SM75_Q8_FUSION"], "1")
            self.assertEqual(cfg["environment"]["LLAMA_DFLASH_MODE_RESERVE"], "1")

            # Vision off & CPU modes + MAX_CONTEXT override
            r_off = subprocess.run(
                [
                    "bash",
                    str(ROOT / "launcher.sh"),
                    "--route",
                    ROUTE_ID,
                    "--vision",
                    "off",
                    "--max-context",
                    "131072",
                    "--gpu",
                    "0,1",
                    "--port",
                    "3855",
                    "--print-config",
                ],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(r_off.returncode, 0, r_off.stderr)
            c_off = json.loads(r_off.stdout)
            self.assertEqual(c_off["gpu"], [0, 1])
            self.assertEqual(c_off["port"], 3855)
            self.assertEqual(c_off["command"][c_off["command"].index("--ctx-size") + 1], "131072")
            self.assertNotIn("--mmproj", c_off["command"])

            r_cpu = subprocess.run(
                ["bash", str(ROOT / "launcher.sh"), "--route", ROUTE_ID, "--vision", "cpu", "--print-config"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(r_cpu.returncode, 0, r_cpu.stderr)
            self.assertIn("--no-mmproj-offload", json.loads(r_cpu.stdout)["command"])

            # Reject MAX_CONTEXT above Qwen3.8-27B's 262144 limit or below 4096
            for bad in ("2048", "524288", "invalid"):
                r_bad = subprocess.run(
                    ["bash", str(ROOT / "launcher.sh"), "--route", ROUTE_ID, "--max-context", bad, "--print-config"],
                    env=env,
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(r_bad.returncode, 0, f"Expected failure for MAX_CONTEXT={bad}")

    def test_layer_split_fallback_profile_and_busy_gpu_abort(self):
        with tempfile.TemporaryDirectory() as temp:
            tmp = Path(temp)
            fake_bin = tmp / "bin"
            fake_bin.mkdir()
            for name in ("llama-server", "target.gguf", "draft.gguf", "mmproj.gguf"):
                (tmp / name).write_text("")

            env = self._clean_env()
            env.update(
                PATH=f"{fake_bin}:{os.environ.get('PATH', '')}",
                ROUTE_DIR=str(ROOT / "routes" / ROUTE_ID),
                PROFILE="layer-q8kv-262144-q8draft-gpuvision",
                GPU_DEVICES="2,3",
                SERVER_BIN=str(tmp / "llama-server"),
                TARGET_MODEL=str(tmp / "target.gguf"),
                DRAFT_MODEL=str(tmp / "draft.gguf"),
                VISION_MODEL=str(tmp / "mmproj.gguf"),
            )

            _make_fake_nvidia_smi(
                fake_bin,
                gpu_csv="2, GPU-2, 1, 22528\n3, GPU-3, 1, 22528",
                pmon_out="# gpu pid type sm mem enc dec jpg ofa command\n 2 - - - - - - - - -\n 3 - - - - - - - - -",
            )
            r_ok = subprocess.run(
                [sys.executable, str(ROOT / "engines/llama-cpp/render_config.py"), "--check"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(r_ok.returncode, 0, r_ok.stderr)
            c_ok = json.loads(r_ok.stdout)
            self.assertEqual(c_ok["command"][c_ok["command"].index("--split-mode") + 1], "layer")
            self.assertEqual(c_ok["command"][c_ok["command"].index("--tensor-split") + 1], "35,31")
            self.assertEqual(c_ok["gpu_preflight"]["tier"], "dedicated")

            # Busy GPU aborts --check unless GPU_PREFLIGHT=off
            _make_fake_nvidia_smi(
                fake_bin,
                gpu_csv="2, GPU-2, 20000, 22528\n3, GPU-3, 1, 22528",
                pmon_out="# gpu pid type sm mem enc dec jpg ofa command\n 2 4321 C 90 80 - - - - strata\n 3 - - - - - - - - -",
                compute_csv="GPU-2, 4321, /usr/bin/strata, 19800",
            )
            r_busy = subprocess.run(
                [sys.executable, str(ROOT / "engines/llama-cpp/render_config.py"), "--check"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(r_busy.returncode, 0)
            self.assertIn("refusing to start", r_busy.stderr)

            r_bypass = subprocess.run(
                [sys.executable, str(ROOT / "engines/llama-cpp/render_config.py"), "--check"],
                env={**env, "GPU_PREFLIGHT": "off"},
                capture_output=True,
                text=True,
            )
            self.assertEqual(r_bypass.returncode, 0, r_bypass.stderr)

    def test_muse_glimmer_route_profiles_and_context_bounds(self):
        with tempfile.TemporaryDirectory() as temp:
            env = self._clean_env()
            env.update(
                CONFIG_FILE="/dev/null",
                PYTHON_BIN=sys.executable,
                RUNTIME_DIR=str(Path(temp) / "rt"),
                GPU_PREFLIGHT="off",
            )
            res = subprocess.run(
                ["bash", str(ROOT / "launcher.sh"), "--route", MUSE_ROUTE_ID, "--print-config"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            cfg = json.loads(res.stdout)
            self.assertEqual(cfg["engine"], "llama-cpp")
            self.assertEqual(cfg["gpu"], [2, 3])
            cmd = cfg["command"]
            self.assertTrue(cmd[0].endswith("build/llama-cpp/sm75-muse-glimmer/bin/llama-server"))
            self.assertIn("--jinja", cmd)
            self.assertNotIn("--reasoning", cmd)
            self.assertIn("--spec-draft-model", cmd)
            self.assertNotIn("--spec-draft-device", cmd)
            self.assertEqual(cmd[cmd.index("--mmproj-device") + 1], "CUDA0,CUDA1")
            self.assertEqual(cmd[cmd.index("--parallel") + 1], "1")
            self.assertNotIn("--kv-unified", cmd)
            self.assertEqual(cmd[cmd.index("--spec-type") + 1], "draft-dflash2")
            self.assertEqual(cmd[cmd.index("--spec-draft-n-max") + 1], "7")
            self.assertEqual(cmd[cmd.index("--spec-draft-n-ubatch") + 1], "64")
            self.assertIn("--cache-disk", cmd)
            self.assertNotIn("--cache-dir", cmd)
            self.assertEqual(cmd[cmd.index("--cache-ram") + 1], "8192")
            self.assertEqual(cfg["environment"]["LLAMA_DFLASH_SWA_PREFILL_SKIP"], "1")
            self.assertEqual(cfg["environment"]["GGML_CUDA_SM75_MMVQ_MAX_N"], "4")
            self.assertEqual(cfg["environment"]["GGML_CUDA_SM75_FA_D128_OPT"], "1")
            self.assertEqual(cfg["environment"]["GGML_CUDA_SM75_FA_Q8_D128"], "1")
            self.assertEqual(cfg["environment"]["GGML_CUDA_SM75_FA_Q8_D128_MAX_Q"], "64")

            # Accepts 393216 and 524288 (up to 1048576 native context) and auto-enables --kv-unified for PARALLEL=2
            r_512k = subprocess.run(
                [
                    "bash", str(ROOT / "launcher.sh"), "--route", MUSE_ROUTE_ID,
                    "--max-context", "524288", "--vision", "cpu", "--print-config",
                ],
                env={**env, "PARALLEL": "2"},
                capture_output=True,
                text=True,
            )
            self.assertEqual(r_512k.returncode, 0, r_512k.stderr)
            c_512k = json.loads(r_512k.stdout)
            self.assertEqual(c_512k["command"][c_512k["command"].index("--ctx-size") + 1], "524288")
            self.assertEqual(c_512k["command"][c_512k["command"].index("--parallel") + 1], "2")
            self.assertIn("--kv-unified", c_512k["command"])
            self.assertIn("--no-mmproj-offload", c_512k["command"])

            # Layer-split fallback keeps single-GPU CUDA1 draft and CUDA0 vision
            r_layer = subprocess.run(
                [
                    "bash", str(ROOT / "launcher.sh"), "--route", MUSE_ROUTE_ID,
                    "--profile", "layer-q8kv-262144-q8draft-gpuvision", "--print-config",
                ],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(r_layer.returncode, 0, r_layer.stderr)
            c_layer = json.loads(r_layer.stdout)
            self.assertEqual(c_layer["command"][c_layer["command"].index("--spec-draft-device") + 1], "CUDA1")
            self.assertEqual(c_layer["command"][c_layer["command"].index("--mmproj-device") + 1], "CUDA0")

            r_over = subprocess.run(
                ["bash", str(ROOT / "launcher.sh"), "--route", MUSE_ROUTE_ID, "--max-context", "2097152", "--print-config"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(r_over.returncode, 0)

            # F16 KV profile disables Q8 FA fusion cleanly
            r_f16 = subprocess.run(
                [
                    "bash", str(ROOT / "launcher.sh"), "--route", MUSE_ROUTE_ID,
                    "--profile", "tp-f16kv-262144-q8draft-sharedhead-gpuvision-u1024", "--print-config",
                ],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(r_f16.returncode, 0, r_f16.stderr)
            c_f16 = json.loads(r_f16.stdout)
            self.assertEqual(c_f16["command"][c_f16["command"].index("--cache-type-k") + 1], "f16")
            self.assertEqual(c_f16["environment"]["GGML_CUDA_SM75_FA_Q8_D128"], "0")

            # Launching serve.sh auto-creates a missing KV_CACHE_DIR before exec (required by --cache-disk)
            tmp = Path(temp)
            fake_server = tmp / "fake-llama-server"
            fake_server.write_text("#!/usr/bin/env bash\nprintf '%s\\n' \"$@\"\n", encoding="utf-8")
            fake_server.chmod(fake_server.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
            for name in ("target.gguf", "draft.gguf", "mmproj.gguf"):
                (tmp / name).write_text("", encoding="utf-8")
            missing_cache = tmp / "fresh-kv" / "nested"
            self.assertFalse(missing_cache.exists())
            launch_env = dict(env)
            launch_env.update(
                SERVER_BIN=str(fake_server),
                TARGET_MODEL=str(tmp / "target.gguf"),
                DRAFT_MODEL=str(tmp / "draft.gguf"),
                VISION_MODEL=str(tmp / "mmproj.gguf"),
                KV_CACHE_DIR=str(missing_cache),
            )
            r_exec = subprocess.run(
                ["bash", str(ROOT / "launcher.sh"), "--route", MUSE_ROUTE_ID],
                env=launch_env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(r_exec.returncode, 0, r_exec.stderr)
            self.assertTrue(missing_cache.is_dir())
            self.assertIn(str(missing_cache), r_exec.stdout)


class LlamaCppBuildRelocationTests(unittest.TestCase):
    """Test engines/llama-cpp/build.sh with real CMake/Ninja and tiny CPU-only probe targets."""

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix="airified-llamacpp-build-")
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name) / "workspace with spaces"
        self.repo = self.root / "original checkout"
        source = self.repo / "vendor/llama.cpp"
        source.mkdir(parents=True)
        (self.repo / "tools").mkdir()
        (self.repo / "engines/llama-cpp").mkdir(parents=True)
        shutil.copy2(BUILD_SCRIPT, self.repo / "engines/llama-cpp/build.sh")
        shutil.copy2(ROOT / "tools/source_config.py", self.repo / "tools/source_config.py")
        (self.repo / "engines/llama-cpp/upstream.json").write_text(
            json.dumps({"engine": "llama-cpp", "revision": "probe", "path": "vendor/llama.cpp", "patches": []})
        )
        (self.repo / "tools/apply_patches.py").write_text('print("Probe patches checked")\n')
        (source / "CMakeLists.txt").write_text(
            "cmake_minimum_required(VERSION 3.24)\n"
            "project(build_driver_probe C)\n"
            'set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")\n'
            f'foreach(name {" ".join(TARGETS)})\n'
            "  add_executable(${name} main.c)\n"
            "endforeach()\n"
        )
        (source / "main.c").write_text('#include <stdio.h>\nint main(void) { puts("build probe"); return 0; }\n')

    @property
    def default_build(self):
        return self.repo / "build/llama-cpp/sm75-q8-persist"

    def run_build(self, *args, expected=0):
        env = os.environ.copy()
        env.pop("BUILD_DIR", None)
        env.pop("NCCL_ROOT", None)
        env.pop("UPSTREAM_MANIFEST", None)
        env.pop("LLAMA_CPP_SOURCE_DIR", None)
        env["BUILD_JOBS"] = "2"
        env["PYTHON_BIN"] = sys.executable
        res = subprocess.run(
            ["bash", str(self.repo / "engines/llama-cpp/build.sh"), *args],
            cwd=self.root,
            env=env,
            text=True,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            timeout=60,
        )
        self.assertEqual(res.returncode, expected, res.stdout)
        return res.stdout

    def test_incremental_and_moved_checkout_recovery(self):
        self.run_build()
        binary = self.default_build / "bin/llama-server"
        before = binary.stat().st_mtime_ns
        out_inc = self.run_build()
        self.assertNotIn("Stale CMake paths", out_inc)
        self.assertEqual(binary.stat().st_mtime_ns, before)

        moved = self.root / "renamed checkout"
        self.repo.rename(moved)
        self.repo = moved
        out_moved = self.run_build()
        self.assertIn("Stale CMake paths", out_moved)
        self.assertEqual(
            subprocess.check_output([str(self.default_build / "bin/llama-server")], text=True),
            "build probe\n",
        )


if __name__ == "__main__":
    unittest.main()
