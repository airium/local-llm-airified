"""Tests for MAX_CONTEXT bounds, GPU occupancy preflight, and adaptive --vram-reserve-mib."""
import json
import os
from pathlib import Path
import stat
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import gpu_preflight  # noqa: E402


def _make_fake_nvidia_smi(directory: Path, *, gpu_csv: str, pmon_out: str, compute_csv: str = "") -> Path:
    script = directory / "nvidia-smi"
    script.write_text(
        "#!/usr/bin/env bash\n"
        "case \"$1\" in\n"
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


class GpuPreflightPolicyTests(unittest.TestCase):
    def test_three_tier_policy_dedicated_shared_and_busy(self):
        # 1. Dedicated idle GPUs -> 256 MiB
        snap_idle = {
            0: {"index": 0, "used_mib": 1, "total_mib": 22528, "processes": []},
            1: {"index": 1, "used_mib": 1, "total_mib": 22528, "processes": []},
        }
        r_idle = gpu_preflight.evaluate([0, 1], snapshot=snap_idle)
        self.assertEqual(r_idle["tier"], "dedicated")
        self.assertEqual(r_idle["reserve_mib"], 256)
        self.assertFalse(r_idle["blocked"])

        # 2. Light desktop shell (Ubuntu Xorg/GNOME) -> 700 MiB, allowed
        snap_desk = {
            0: {
                "index": 0,
                "used_mib": 240,
                "total_mib": 22528,
                "processes": [{"pid": 1420, "type": "G", "name": "gnome-shell", "used_mib": None}],
            },
            1: {"index": 1, "used_mib": 1, "total_mib": 22528, "processes": []},
        }
        r_desk = gpu_preflight.evaluate([0, 1], snapshot=snap_desk)
        self.assertEqual(r_desk["tier"], "shared")
        self.assertEqual(r_desk["reserve_mib"], 700)
        self.assertFalse(r_desk["blocked"])
        self.assertIn("gnome-shell", r_desk["reason"])

        # 3. Heavy compute process (>1536 MiB) -> blocked
        snap_busy = {
            0: {
                "index": 0,
                "used_mib": 20854,
                "total_mib": 22528,
                "processes": [{"pid": 99123, "type": "C", "name": "strata", "used_mib": 20500}],
            },
            1: {"index": 1, "used_mib": 1, "total_mib": 22528, "processes": []},
        }
        r_busy = gpu_preflight.evaluate([0, 1], snapshot=snap_busy)
        self.assertEqual(r_busy["tier"], "busy")
        self.assertTrue(r_busy["blocked"])
        self.assertIn("GPU 0", r_busy["reason"])
        self.assertIn("strata", r_busy["reason"])
        self.assertIn("99123", r_busy["reason"])

        # 4. Explicit reserve below 100 MiB rejected; >= 100 accepted
        with self.assertRaises(ValueError):
            gpu_preflight.evaluate([0, 1], reserve_spec="0", snapshot=snap_idle)
        with self.assertRaises(ValueError):
            gpu_preflight.evaluate([0, 1], reserve_spec="50", snapshot=snap_idle)
        r_exp = gpu_preflight.evaluate([0, 1], reserve_spec="300", snapshot=snap_idle)
        self.assertEqual(r_exp["reserve_mib"], 300)
        self.assertFalse(r_exp["blocked"])

        # 5. GPU_PREFLIGHT=off bypasses busy block and falls back to 700 when auto
        r_off = gpu_preflight.evaluate([0, 1], preflight_mode="off", reserve_spec="auto", snapshot=snap_busy)
        self.assertEqual(r_off["tier"], "off")
        self.assertFalse(r_off["blocked"])
        self.assertEqual(r_off["reserve_mib"], 700)

        # 6. Unavailable nvidia-smi gracefully falls back to 700 MiB
        r_unavail = gpu_preflight.evaluate([0, 1], probe_fn=lambda: None)
        self.assertEqual(r_unavail["tier"], "unavailable")
        self.assertEqual(r_unavail["reserve_mib"], 700)
        self.assertFalse(r_unavail["blocked"])

        # 7. Missing GPU index blocks on preflight
        r_miss = gpu_preflight.evaluate([0, 9], snapshot=snap_idle)
        self.assertEqual(r_miss["tier"], "missing")
        self.assertTrue(r_miss["blocked"])
        self.assertIn("[9]", r_miss["reason"])


class MaxContextAndPreflightIntegrationTests(unittest.TestCase):
    def _clean_env(self):
        return {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("STRATA_", "GGML_", "LLAMA_", "VISION_"))
            and k
            not in (
                "PROFILE",
                "GPU_DEVICES",
                "HOST",
                "PORT",
                "CONFIG_FILE",
                "ROUTE_DIR",
                "ROUTE_ID",
                "RUNTIME_DIR",
                "MAX_CONTEXT",
                "VRAM_RESERVE_MIB",
                "GPU_PREFLIGHT",
                "GPU_BUSY_ABORT_MIB",
            )
        }

    def test_max_context_defensive_bounds_for_flash_next_and_q4_lite(self):
        with tempfile.TemporaryDirectory() as temp:
            env = self._clean_env()
            env.update(
                CONFIG_FILE="/dev/null",
                PYTHON_BIN=sys.executable,
                RUNTIME_DIR=str(Path(temp) / "rt"),
                CPU_NUMA_POLICY="off",
                GPU_PREFLIGHT="off",
            )
            # Qwen4 (q4_lite) allows up to 1,048,576 (1M)
            for ctx in ("32768", "327680", "393216", "524288", "1048576"):
                res = subprocess.run(
                    [
                        "bash",
                        str(ROOT / "launcher.sh"),
                        "--route",
                        "qwen4-35b-sm75-2gpu-tp2-strata",
                        "--max-context",
                        ctx,
                        "--vram-reserve-mib",
                        "300",
                        "--print-config",
                    ],
                    env=env,
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(res.returncode, 0, f"ctx={ctx}: {res.stderr}")
                cfg = json.loads(res.stdout)
                self.assertEqual(cfg["args"][cfg["args"].index("--max-context") + 1], ctx)
                self.assertEqual(cfg["args"][cfg["args"].index("--vram-reserve-mib") + 1], "300")
                self.assertEqual(cfg["args"].count("--vram-reserve-mib"), 1)

            # Qwen4 rejects above 1M, below 4096, non-multiple of 256, or non-int
            for bad_ctx in ("2048", "100000", "1048832", "2097152", "big"):
                res = subprocess.run(
                    [
                        "bash",
                        str(ROOT / "launcher.sh"),
                        "--route",
                        "qwen4-35b-sm75-2gpu-tp2-strata",
                        "--max-context",
                        bad_ctx,
                        "--print-config",
                    ],
                    env=env,
                    capture_output=True,
                    text=True,
                )
                self.assertNotEqual(res.returncode, 0, f"Expected failure for q4_lite ctx={bad_ctx}")
                self.assertIn("MAX_CONTEXT", res.stderr)

            # Flash-Next allows <= 262144 and rejects > 262144
            ok_fn = subprocess.run(
                [
                    "bash",
                    str(ROOT / "launcher.sh"),
                    "--route",
                    "qwen3.8fn-sm75-2gpu-tp2-strata",
                    "--max-context",
                    "131072",
                    "--print-config",
                ],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(ok_fn.returncode, 0, ok_fn.stderr)
            self.assertEqual(
                json.loads(ok_fn.stdout)["args"][json.loads(ok_fn.stdout)["args"].index("--max-context") + 1],
                "131072",
            )
            bad_fn = subprocess.run(
                [
                    "bash",
                    str(ROOT / "launcher.sh"),
                    "--route",
                    "qwen3.8fn-sm75-2gpu-tp2-strata",
                    "--max-context",
                    "524288",
                    "--print-config",
                ],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(bad_fn.returncode, 0)
            self.assertIn("262144", bad_fn.stderr)

    def test_fake_nvidia_smi_end_to_end_dedicated_shared_and_busy_abort(self):
        with tempfile.TemporaryDirectory() as temp:
            tmp = Path(temp)
            fake_bin = tmp / "bin"
            fake_bin.mkdir()
            # Create dummy runtime files so --check reaches path checks cleanly
            for name in ("engine", "model.gguf", "ple.gguf", "draft.pack"):
                (tmp / name).write_text("")
            (tmp / "pack/tokenizer").mkdir(parents=True)
            (tmp / "libs").mkdir()
            base_env = self._clean_env()
            base_env.update(
                PATH=f"{fake_bin}:{os.environ.get('PATH', '')}",
                ROUTE_DIR=str(ROOT / "routes/qwen4-35b-sm75-2gpu-tp2-strata"),
                RUNTIME_DIR=str(tmp / "rt"),
                CPU_NUMA_POLICY="off",
                GPU_DEVICES="2,3",
                SERVER_BIN=str(tmp / "engine"),
                ENGINE_LIBRARY_PATH=str(tmp / "libs"),
                TARGET_MODEL=str(tmp / "model.gguf"),
                PLE_GGUF=str(tmp / "ple.gguf"),
                PACK_DIR=str(tmp / "pack"),
                DRAFT_PACK=str(tmp / "draft.pack"),
            )

            # Case 1: Dedicated idle GPUs -> 256 MiB, --check passes
            _make_fake_nvidia_smi(
                fake_bin,
                gpu_csv="2, GPU-2, 1, 22528\n3, GPU-3, 1, 22528",
                pmon_out="# gpu pid type sm mem enc dec jpg ofa command\n 2 - - - - - - - - -\n 3 - - - - - - - - -",
            )
            r1 = subprocess.run(
                [sys.executable, str(ROOT / "engines/strata/render_config.py"), "--check"],
                env=base_env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(r1.returncode, 0, r1.stderr)
            c1 = json.loads(r1.stdout)
            self.assertEqual(c1["gpu_preflight"]["tier"], "dedicated")
            self.assertEqual(c1["args"][c1["args"].index("--vram-reserve-mib") + 1], "256")

            # Case 2: Ubuntu shell / Xorg light occupancy (280 MiB) -> 700 MiB, --check passes with stderr note
            _make_fake_nvidia_smi(
                fake_bin,
                gpu_csv="2, GPU-2, 280, 22528\n3, GPU-3, 1, 22528",
                pmon_out="# gpu pid type sm mem enc dec jpg ofa command\n 2 2145 G 0 1 - - - - gnome-shell\n 3 - - - - - - - - -",
            )
            r2 = subprocess.run(
                [sys.executable, str(ROOT / "engines/strata/render_config.py"), "--check"],
                env=base_env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(r2.returncode, 0, r2.stderr)
            c2 = json.loads(r2.stdout)
            self.assertEqual(c2["gpu_preflight"]["tier"], "shared")
            self.assertEqual(c2["args"][c2["args"].index("--vram-reserve-mib") + 1], "700")
            self.assertIn("gnome-shell", r2.stderr)

            # Case 3: Heavy occupancy (20480 MiB) -> --print-config succeeds with blocked=True, --check aborts
            _make_fake_nvidia_smi(
                fake_bin,
                gpu_csv="2, GPU-2, 20480, 22528\n3, GPU-3, 1, 22528",
                pmon_out="# gpu pid type sm mem enc dec jpg ofa command\n 2 8888 C 80 50 - - - - strata\n 3 - - - - - - - - -",
                compute_csv="GPU-2, 8888, /usr/bin/strata, 20100",
            )
            r3_preview = subprocess.run(
                [sys.executable, str(ROOT / "engines/strata/render_config.py")],
                env=base_env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(r3_preview.returncode, 0, r3_preview.stderr)
            self.assertTrue(json.loads(r3_preview.stdout)["gpu_preflight"]["blocked"])

            r3_check = subprocess.run(
                [sys.executable, str(ROOT / "engines/strata/render_config.py"), "--check"],
                env=base_env,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(r3_check.returncode, 0)
            self.assertIn("refusing to start", r3_check.stderr)
            self.assertIn("strata", r3_check.stderr)

            # Case 4: GPU_PREFLIGHT=off bypasses the busy abort
            r4 = subprocess.run(
                [sys.executable, str(ROOT / "engines/strata/render_config.py"), "--check"],
                env={**base_env, "GPU_PREFLIGHT": "off"},
                capture_output=True,
                text=True,
            )
            self.assertEqual(r4.returncode, 0, r4.stderr)
            self.assertEqual(json.loads(r4.stdout)["gpu_preflight"]["tier"], "off")


if __name__ == "__main__":
    unittest.main()
