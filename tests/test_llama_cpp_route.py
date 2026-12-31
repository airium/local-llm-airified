"""Tests for llama.cpp routes (Qwen3.8-27B TP2), GPU preflight, and CMake build relocation recovery."""
import json
import os
from pathlib import Path
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
ROUTE_ID = "qwen3.8-27b-sm75-2gpu-tp2-llamacpp"
MUSE_ROUTE_ID = "muse-glimmer-1.5-30b-sm75-2gpu-tp2-llamacpp"
BUILD_SCRIPT = ROOT / "engines/llama-cpp/build.sh"
TARGETS = ("llama-server", "llama-fit-params", "llama-quantize", "llama-bench")


def write_synth_gguf(path: Path, arch: str, tensor_types: list[int], split_count: int = 0, split_no: int = 0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    kvs: list[tuple[str, int, bytes]] = [
        ("general.architecture", 8, struct.pack("<Q", len(arch)) + arch.encode()),
    ]
    if split_count > 0:
        kvs.append(("split.count", 2, struct.pack("<H", split_count)))
        kvs.append(("split.no", 2, struct.pack("<H", split_no)))
    buf = bytearray(b"GGUF")
    buf.extend(struct.pack("<IQQ", 3, len(tensor_types), len(kvs)))
    for k, vt, payload in kvs:
        kb = k.encode()
        buf.extend(struct.pack("<Q", len(kb)) + kb + struct.pack("<I", vt) + payload)
    for idx, tt in enumerate(tensor_types):
        tb = f"t.{idx}.weight".encode()
        buf.extend(struct.pack("<Q", len(tb)) + tb + struct.pack("<I", 1) + struct.pack("<Q", 32) + struct.pack("<IQ", tt, 0))
    path.write_bytes(bytes(buf))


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

            # Vision off & CPU modes + MAX_CONTEXT env override
            r_off = subprocess.run(
                [
                    "bash",
                    str(ROOT / "launcher.sh"),
                    "--route",
                    ROUTE_ID,
                    "--vision",
                    "off",
                    "--gpu",
                    "0,1",
                    "--port",
                    "3855",
                    "--print-config",
                ],
                env={**env, "MAX_CONTEXT": "131072"},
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
                    ["bash", str(ROOT / "launcher.sh"), "--route", ROUTE_ID, "--print-config"],
                    env={**env, "MAX_CONTEXT": bad},
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(r_bad.returncode, 0, f"Expected failure for MAX_CONTEXT={bad}")

    def test_layer_split_fallback_profile_and_busy_gpu_abort(self):
        with tempfile.TemporaryDirectory() as temp:
            tmp = Path(temp)
            fake_bin = tmp / "bin"
            fake_bin.mkdir()
            (tmp / "llama-server").touch()
            write_synth_gguf(tmp / "target.gguf", "qwen35", [8])
            write_synth_gguf(tmp / "draft.gguf", "dflash", [8])
            write_synth_gguf(tmp / "mmproj.gguf", "clip", [1])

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
            self.assertEqual(cfg["environment"]["GGML_CUDA_SM75_MMVQ_MAX_N"], "auto")
            self.assertEqual(cfg["environment"]["GGML_CUDA_SM75_FA_D128_OPT"], "1")
            self.assertEqual(cfg["environment"]["GGML_CUDA_SM75_FA_Q8_D128"], "1")
            self.assertEqual(cfg["environment"]["GGML_CUDA_SM75_FA_Q8_D128_MAX_Q"], "64")

            # Accepts 393216 and 524288 (up to 1048576 native context) and auto-enables --kv-unified for PARALLEL=2
            r_512k = subprocess.run(
                [
                    "bash", str(ROOT / "launcher.sh"), "--route", MUSE_ROUTE_ID,
                    "--vision", "cpu", "--print-config",
                ],
                env={**env, "MAX_CONTEXT": "524288", "PARALLEL": "2"},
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
                ["bash", str(ROOT / "launcher.sh"), "--route", MUSE_ROUTE_ID, "--print-config"],
                env={**env, "MAX_CONTEXT": "2097152"},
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
            write_synth_gguf(tmp / "target.gguf", "muse-glimmer", [8])
            write_synth_gguf(tmp / "draft.gguf", "dflash", [8])
            write_synth_gguf(tmp / "mmproj.gguf", "clip", [1])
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

    def test_preflight_rejects_truncated_and_malformed_fields(self):
        from tools.gguf_preflight import inspect_gguf, validate_gguf_inputs
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "input.gguf"
            header = struct.pack("<4sIQQ", b"GGUF", 3, 0, 1)
            key = struct.pack("<Q", 1) + b"x"
            strings = header + key + struct.pack("<IIQ", 9, 8, 2)
            for data in (b"", b"GGUF", header + struct.pack("<Q", 2**64 - 1),
                         header + key + struct.pack("<IIQ", 9, 4, 2**64 - 1),
                         header + key + struct.pack("<IIQ", 9, 9, 1),
                         strings + struct.pack("<Q", 0), strings + struct.pack("<QQ", 0, 3) + b"ab",
                         struct.pack("<4sIQQ", b"GGUF", 4, 0, 0)):
                path.write_bytes(data)
                with self.subTest(data=data), self.assertRaises(ValueError):
                    inspect_gguf(path)
            path.write_bytes(strings + struct.pack("<QQ", 0, 3) + b"abc")
            self.assertEqual(inspect_gguf(path)["meta"], {})
            with self.assertRaisesRegex(ValueError, "general.architecture"):
                validate_gguf_inputs(target_path=path)

    def test_split_preflight_checks_all_roles_and_reports_later_quants(self):
        from tools.gguf_preflight import validate_gguf_inputs
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            target = root / "target.gguf"
            write_synth_gguf(target, "muse-glimmer", [8])
            for role, arch in (("target", "muse-glimmer"), ("vision", "clip"), ("draft", "dflash")):
                first = root / f"{role}-00001-of-00002.gguf"
                second = root / f"{role}-00002-of-00002.gguf"
                args = {"target_path": target, "spec_type": "draft-dflash2", f"{role}_path": first}
                write_synth_gguf(first, arch, [8], 2)
                with self.assertRaisesRegex(ValueError, "Missing GGUF shard"):
                    validate_gguf_inputs(**args)
                write_synth_gguf(second, arch, [30], 2, 0)
                with self.assertRaisesRegex(ValueError, "Inconsistent"):
                    validate_gguf_inputs(**args)
                write_synth_gguf(second, arch, [30], 2, 1)
                self.assertIn("BF16", validate_gguf_inputs(**args)[0])
                with self.assertRaisesRegex(ValueError, "first GGUF shard"):
                    validate_gguf_inputs(target_path=second)

    def test_model_root_resolution_config_file_precedence_and_gguf_preflight(self):
        with tempfile.TemporaryDirectory() as temp:
            tmp = Path(temp)
            models_dir = tmp / "models"
            fake_server = tmp / "llama-server"
            fake_server.write_text("", encoding="utf-8")

            tgt_ok = models_dir / "vendorA/Muse-Q6_K.gguf"
            vis_bf16 = models_dir / "vendorA/mmproj-BF16.gguf"
            dft_nvfp4 = models_dir / "vendorA/dflash-NVFP4.gguf"
            tgt_wrong = models_dir / "vendorA/WrongArch.gguf"
            tgt_split = models_dir / "vendorA/Split-00001-of-00002.gguf"

            write_synth_gguf(tgt_ok, "muse-glimmer", [14, 8])   # Q6_K + Q8_0
            write_synth_gguf(vis_bf16, "clip", [30])            # BF16
            write_synth_gguf(dft_nvfp4, "dflash", [40])         # NVFP4
            write_synth_gguf(tgt_wrong, "qwen35", [8])          # Wrong arch for Muse route
            write_synth_gguf(tgt_split, "muse-glimmer", [8], split_count=2)

            # 1. Bare subpaths resolve under MODEL_ROOT, DRAFT_ENABLED=0 omits draft, BF16/NVFP4 emit non-fatal advisories
            env = self._clean_env()
            env.update(
                ROUTE_DIR=str(ROOT / "routes" / MUSE_ROUTE_ID),
                RUNTIME_DIR=str(tmp / "rt"),
                GPU_PREFLIGHT="off",
                SERVER_BIN=str(fake_server),
                MODEL_ROOT=str(models_dir),
                TARGET_MODEL="vendorA/Muse-Q6_K.gguf",
                VISION_MODEL="vendorA/mmproj-BF16.gguf",
                DRAFT_MODEL="vendorA/dflash-NVFP4.gguf",
            )
            r_ok = subprocess.run(
                [sys.executable, str(ROOT / "engines/llama-cpp/render_config.py"), "--check"],
                env=env, capture_output=True, text=True,
            )
            self.assertEqual(r_ok.returncode, 0, r_ok.stderr)
            cfg = json.loads(r_ok.stdout)
            self.assertEqual(cfg["command"][cfg["command"].index("--model") + 1], str(tgt_ok.resolve()))
            self.assertEqual(cfg["command"][cfg["command"].index("--mmproj") + 1], str(vis_bf16.resolve()))
            self.assertEqual(cfg["command"][cfg["command"].index("--spec-draft-model") + 1], str(dft_nvfp4.resolve()))
            self.assertIn("BF16", r_ok.stderr)
            self.assertIn("NVFP4", r_ok.stderr)

            # 2. Wrong architecture aborts --check cleanly
            r_wrong = subprocess.run(
                [sys.executable, str(ROOT / "engines/llama-cpp/render_config.py"), "--check"],
                env={**env, "TARGET_MODEL": "vendorA/WrongArch.gguf"}, capture_output=True, text=True,
            )
            self.assertNotEqual(r_wrong.returncode, 0)
            self.assertIn("architecture mismatch", r_wrong.stderr)

            # 3. Missing split shard aborts --check cleanly
            r_split = subprocess.run(
                [sys.executable, str(ROOT / "engines/llama-cpp/render_config.py"), "--check"],
                env={**env, "TARGET_MODEL": "vendorA/Split-00001-of-00002.gguf"}, capture_output=True, text=True,
            )
            self.assertNotEqual(r_split.returncode, 0)
            self.assertIn("Missing GGUF shard", r_split.stderr)

            # The numbered filenames may link to unnumbered model blobs.
            blob = models_dir / "blob1"
            tgt_split.rename(blob)
            tgt_split.symlink_to(blob)
            second = tgt_split.with_name("Split-00002-of-00002.gguf")
            write_synth_gguf(models_dir / "blob2", "muse-glimmer", [8], 2, 1)
            second.symlink_to(models_dir / "blob2")
            r_links = subprocess.run(
                [sys.executable, str(ROOT / "engines/llama-cpp/render_config.py"), "--check"],
                env={**env, "TARGET_MODEL": "vendorA/Split-00001-of-00002.gguf"}, capture_output=True, text=True,
            )
            self.assertEqual(r_links.returncode, 0, r_links.stderr)
            self.assertIn(str(tgt_split), json.loads(r_links.stdout)["command"])

            # 4. CONFIG_FILE preserves explicit caller env vars
            cfg_file = tmp / "config.alt.env"
            cfg_file.write_text(
                "PORT=3911\n"
                "MAX_CONTEXT=393216\n"
                "TARGET_MODEL=vendorA/Muse-Q6_K.gguf\n",
                encoding="utf-8",
            )
            r_cf = subprocess.run(
                ["bash", str(ROOT / "launcher.sh"), "--route", MUSE_ROUTE_ID, "--print-config"],
                env={
                    **self._clean_env(),
                    "PYTHON_BIN": sys.executable,
                    "RUNTIME_DIR": str(tmp / "rt2"),
                    "GPU_PREFLIGHT": "off",
                    "MODEL_ROOT": str(models_dir),
                    "CONFIG_FILE": str(cfg_file),
                    "MAX_CONTEXT": "524288",
                    "DRAFT_ENABLED": "0",
                },
                capture_output=True,
                text=True,
            )
            self.assertEqual(r_cf.returncode, 0, r_cf.stderr)
            c_cf = json.loads(r_cf.stdout)
            self.assertEqual(c_cf["port"], 3911)
            self.assertEqual(c_cf["context"], 524288)
            self.assertEqual(c_cf["command"][c_cf["command"].index("--model") + 1], str(tgt_ok.resolve()))
            self.assertNotIn("--spec-draft-model", c_cf["command"])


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
