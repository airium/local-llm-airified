"""Tests for routes/ discovery, per-route config precedence, default templates, 1-GPU/DP rendering, and launcher.sh."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import launcher  # noqa: E402
import route_registry  # noqa: E402


class RouteRegistryAndLauncher(unittest.TestCase):
    def _clean_env(self):
        return {
            k: v
            for k, v in os.environ.items()
            if not k.startswith(("STRATA_", "GGML_", "LLAMA_", "VISION_"))
            and k not in ("PROFILE", "GPU_DEVICES", "HOST", "PORT", "CONFIG_FILE", "ROUTE_DIR", "ROUTE_ID", "RUNTIME_DIR")
        }

    def test_discovers_all_routes_and_validates_metadata(self):
        routes = route_registry.discover_routes(ROOT)
        ids = [r["id"] for r in routes]
        self.assertEqual(
            ids,
            [
                "qwen3.8fn-sm75-2gpu-tp2-strata",
                "qwen3.8fn-sm75-1gpu-strata",
                "qwen3.8fn-sm75-dp-1gpu-strata",
                "qwen3.8fn-sm75-dp-tp2-strata",
                "qwen4-35b-sm75-2gpu-tp2-strata",
                "qwen4-35b-sm75-1gpu-strata",
                "qwen4-35b-sm75-dp-1gpu-strata",
                "muse-glimmer-1.5-30b-sm75-2gpu-tp2-llamacpp",
                "qwen3.8-27b-sm75-2gpu-tp2-llamacpp",
            ],
        )
        by_id = {r["id"]: r for r in routes}
        self.assertEqual(by_id["qwen3.8fn-sm75-2gpu-tp2-strata"]["engine"], "strata")
        self.assertEqual(by_id["qwen3.8fn-sm75-2gpu-tp2-strata"]["gpus"], 2)
        self.assertEqual(by_id["qwen3.8fn-sm75-2gpu-tp2-strata"]["geometry"], "flash_next")
        self.assertEqual(by_id["qwen3.8fn-sm75-1gpu-strata"]["gpus"], 1)
        self.assertEqual(by_id["qwen3.8fn-sm75-dp-1gpu-strata"]["gpus"], "2+")
        self.assertEqual(by_id["qwen3.8fn-sm75-dp-1gpu-strata"]["min_gpus"], 2)
        self.assertEqual(by_id["qwen3.8fn-sm75-dp-tp2-strata"]["gpus"], "4+")
        self.assertEqual(by_id["qwen3.8fn-sm75-dp-tp2-strata"]["min_gpus"], 4)
        self.assertEqual(by_id["qwen3.8fn-sm75-dp-tp2-strata"]["gpu_step"], 2)
        self.assertEqual(by_id["qwen4-35b-sm75-2gpu-tp2-strata"]["gpus"], 2)
        self.assertEqual(by_id["qwen4-35b-sm75-2gpu-tp2-strata"]["geometry"], "q4_lite")
        self.assertEqual(by_id["qwen4-35b-sm75-1gpu-strata"]["gpus"], 1)
        self.assertEqual(by_id["qwen4-35b-sm75-1gpu-strata"]["geometry"], "q4_lite")
        self.assertEqual(by_id["qwen4-35b-sm75-dp-1gpu-strata"]["gpus"], "2+")
        self.assertEqual(by_id["qwen4-35b-sm75-dp-1gpu-strata"]["geometry"], "q4_lite")
        self.assertEqual(by_id["muse-glimmer-1.5-30b-sm75-2gpu-tp2-llamacpp"]["engine"], "llama-cpp")
        self.assertEqual(by_id["muse-glimmer-1.5-30b-sm75-2gpu-tp2-llamacpp"]["gpus"], 2)
        self.assertTrue(by_id["muse-glimmer-1.5-30b-sm75-2gpu-tp2-llamacpp"]["has_custom_manifest"])
        self.assertEqual(by_id["qwen3.8-27b-sm75-2gpu-tp2-llamacpp"]["engine"], "llama-cpp")
        self.assertEqual(by_id["qwen3.8-27b-sm75-2gpu-tp2-llamacpp"]["gpus"], 2)
        self.assertEqual(
            by_id["qwen3.8fn-sm75-1gpu-strata"]["profiles"][0]["name"],
            "q4km-int8kv-256k-dflash2-sm75-1gpu-32k-hcnative-persistent",
        )
        self.assertEqual(
            by_id["qwen3.8fn-sm75-dp-1gpu-strata"]["profiles"][0]["name"],
            "q4km-int8kv-256k-dflash2-sm75-dp-1gpu-32k-hcnative-shared",
        )
        self.assertEqual(
            by_id["qwen3.8fn-sm75-dp-tp2-strata"]["profiles"][0]["name"],
            "q4km-int8kv-256k-dflash2-sm75-dp-tp2-16k-hcnative-shared",
        )
        self.assertEqual(
            by_id["qwen4-35b-sm75-2gpu-tp2-strata"]["profiles"][0]["name"],
            "q8-int8kv-256k-dflash2-sm75-tp2-16k-persistent",
        )
        self.assertEqual(
            by_id["qwen4-35b-sm75-1gpu-strata"]["profiles"][0]["name"],
            "q8-int8kv-256k-dflash2-sm75-1gpu-32k-persistent",
        )
        self.assertEqual(
            by_id["qwen4-35b-sm75-dp-1gpu-strata"]["profiles"][0]["name"],
            "q8-int8kv-256k-dflash2-sm75-dp-1gpu-32k-shared",
        )
        self.assertEqual(
            by_id["qwen3.8-27b-sm75-2gpu-tp2-llamacpp"]["profiles"][0]["name"],
            "tp-q8kv-262144-q8draft-sharedhead-gpuvision-u1024",
        )

    def test_launcher_list_text_and_json(self):
        env = self._clean_env()
        env["PYTHON_BIN"] = sys.executable
        res = subprocess.run(["bash", str(ROOT / "launcher.sh"), "--list"], env=env, capture_output=True, text=True)
        self.assertEqual(res.returncode, 0, res.stderr)
        self.assertIn("qwen3.8fn-sm75-2gpu-tp2-strata", res.stdout)
        self.assertIn("qwen3.8fn-sm75-1gpu-strata", res.stdout)
        self.assertIn("qwen3.8fn-sm75-dp-1gpu-strata", res.stdout)
        self.assertIn("qwen3.8fn-sm75-dp-tp2-strata", res.stdout)
        self.assertIn("qwen4-35b-sm75-2gpu-tp2-strata", res.stdout)
        self.assertIn("qwen4-35b-sm75-1gpu-strata", res.stdout)
        self.assertIn("qwen4-35b-sm75-dp-1gpu-strata", res.stdout)
        self.assertIn("muse-glimmer-1.5-30b-sm75-2gpu-tp2-llamacpp", res.stdout)
        self.assertIn("qwen3.8-27b-sm75-2gpu-tp2-llamacpp", res.stdout)

        res_json = subprocess.run(
            ["bash", str(ROOT / "launcher.sh"), "--list", "--json"], env=env, capture_output=True, text=True
        )
        self.assertEqual(res_json.returncode, 0, res_json.stderr)
        payload = json.loads(res_json.stdout)
        self.assertEqual(
            [r["id"] for r in payload["routes"]],
            [
                "qwen3.8fn-sm75-2gpu-tp2-strata",
                "qwen3.8fn-sm75-1gpu-strata",
                "qwen3.8fn-sm75-dp-1gpu-strata",
                "qwen3.8fn-sm75-dp-tp2-strata",
                "qwen4-35b-sm75-2gpu-tp2-strata",
                "qwen4-35b-sm75-1gpu-strata",
                "qwen4-35b-sm75-dp-1gpu-strata",
                "muse-glimmer-1.5-30b-sm75-2gpu-tp2-llamacpp",
                "qwen3.8-27b-sm75-2gpu-tp2-llamacpp",
            ],
        )

    def test_launcher_non_tty_without_args_exits_cleanly(self):
        env = self._clean_env()
        env["PYTHON_BIN"] = sys.executable
        res = subprocess.run(
            ["bash", str(ROOT / "launcher.sh")], env=env, stdin=subprocess.DEVNULL, capture_output=True, text=True
        )
        self.assertEqual(res.returncode, 2)
        self.assertIn("--list", res.stderr)

    def test_launcher_rejects_unknown_route(self):
        env = self._clean_env()
        env["PYTHON_BIN"] = sys.executable
        res = subprocess.run(
            ["bash", str(ROOT / "launcher.sh"), "--route", "no-such-route", "--print-config"],
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(res.returncode, 2)
        self.assertIn("Unknown route", res.stderr)

    def test_1gpu_route_renders_single_card_profile_and_rejects_two_gpus(self):
        with tempfile.TemporaryDirectory() as temp:
            env = self._clean_env()
            env.update(
                CONFIG_FILE="/dev/null",
                PYTHON_BIN=sys.executable,
                RUNTIME_DIR=str(Path(temp) / "rt"),
                CPU_NUMA_POLICY="off",
                STRATA_HOST_CORE="last",
                STRATA_POOL_CORES="9-15,24-30,40-46,56-62",
            )
            res = subprocess.run(
                ["bash", str(ROOT / "launcher.sh"), "--route", "qwen3.8fn-sm75-1gpu-strata", "--gpu", "2", "--port", "3894", "--print-config"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            cfg = json.loads(res.stdout)
            self.assertEqual(cfg["gpu"], [2])
            self.assertEqual(cfg["port"], 3894)
            self.assertNotIn("--tp", cfg["args"])
            self.assertNotIn("layer_split", cfg)
            self.assertEqual(cfg["args"][cfg["args"].index("--prefill") + 1], "32768")
            self.assertIn("--kv-grow", cfg["args"])
            self.assertEqual(cfg["env"]["STRATA_PEER_HEAD_SPLIT"], "0")
            self.assertEqual(cfg["env"]["STRATA_HOST_CORE"], "last")
            self.assertEqual(cfg["env"]["STRATA_POOL_CORES"], "9-15,24-30,40-46,56-62")
            self.assertIn("slot_save_path", cfg)

            bad = subprocess.run(
                ["bash", str(ROOT / "launcher.sh"), "--route", "qwen3.8fn-sm75-1gpu-strata", "--gpu", "0,1", "--print-config"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(bad.returncode, 0)
            self.assertIn("requires 1 GPU(s)", bad.stderr)

    def test_auto_dp_1gpu_and_dp_tp2_rendering_and_validation(self):
        with tempfile.TemporaryDirectory() as temp:
            env = self._clean_env()
            env.update(
                CONFIG_FILE="/dev/null",
                PYTHON_BIN=sys.executable,
                RUNTIME_DIR=str(Path(temp) / "rt"),
                CPU_NUMA_POLICY="off",
                REPLICA_HOST_CORES="0,20,40,60",
            )
            # 1. DP=4 on 4 GPUs (3,2,1,0)
            r_dp4 = subprocess.run(
                [
                    "bash",
                    str(ROOT / "launcher.sh"),
                    "--route",
                    "qwen3.8fn-sm75-dp-1gpu-strata",
                    "--gpu",
                    "3,2,1,0",
                    "--port",
                    "3895",
                    "--print-config",
                ],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(r_dp4.returncode, 0, r_dp4.stderr)
            c4 = json.loads(r_dp4.stdout)
            self.assertEqual(c4["gpu"], [3, 2, 1, 0])
            self.assertEqual(c4["port"], 3895)
            self.assertTrue(c4["replica_shared_arena"])
            self.assertTrue(c4["replica_cpus"])
            self.assertTrue(c4["replica_cpu_stripe"])
            self.assertEqual(c4["args"][c4["args"].index("--prefill") + 1], "32768")
            self.assertIn("--kv-grow", c4["args"])
            self.assertEqual(c4["args"][c4["args"].index("--ple-io") + 1], "mmap")
            self.assertNotIn("--tp", c4["args"])
            self.assertEqual(c4["env"]["STRATA_GDN_TC"], "1")
            self.assertEqual(c4["env"]["STRATA_PEER_HEAD_SPLIT"], "0")
            self.assertEqual(
                c4["replicas"],
                [
                    {"gpus": [3], "args": ["--host-core", "0"]},
                    {"gpus": [2], "args": ["--host-core", "20"]},
                    {"gpus": [1], "args": ["--host-core", "40"]},
                    {"gpus": [0], "args": ["--host-core", "60"]},
                ],
            )

            # 2. DP=2 on 2 GPUs (0,1) and DP=3 on 3 GPUs (0,1,3) automatically scale replicas from --gpu!
            r_dp2_1g = subprocess.run(
                [
                    "bash",
                    str(ROOT / "launcher.sh"),
                    "--route",
                    "qwen3.8fn-sm75-dp-1gpu-strata",
                    "--gpu",
                    "0,1",
                    "--print-config",
                ],
                env={**env, "REPLICA_HOST_CORES": ""},
                capture_output=True,
                text=True,
            )
            self.assertEqual(r_dp2_1g.returncode, 0, r_dp2_1g.stderr)
            c2_1g = json.loads(r_dp2_1g.stdout)
            self.assertEqual(c2_1g["replicas"], [{"gpus": [0]}, {"gpus": [1]}])

            r_dp3_1g = subprocess.run(
                [
                    "bash",
                    str(ROOT / "launcher.sh"),
                    "--route",
                    "qwen3.8fn-sm75-dp-1gpu-strata",
                    "--gpu",
                    "0,1,3",
                    "--print-config",
                ],
                env={**env, "REPLICA_HOST_CORES": ""},
                capture_output=True,
                text=True,
            )
            self.assertEqual(r_dp3_1g.returncode, 0, r_dp3_1g.stderr)
            c3_1g = json.loads(r_dp3_1g.stdout)
            self.assertEqual(c3_1g["replicas"], [{"gpus": [0]}, {"gpus": [1]}, {"gpus": [3]}])

            # 3. Single GPU or duplicate GPUs are rejected for dp-1gpu.
            bad_gpu = subprocess.run(
                ["bash", str(ROOT / "launcher.sh"), "--route", "qwen3.8fn-sm75-dp-1gpu-strata", "--gpu", "0", "--print-config"],
                env={**env, "REPLICA_HOST_CORES": ""},
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(bad_gpu.returncode, 0)
            self.assertIn("at least 2 replicas", bad_gpu.stderr)

            dup_gpu = subprocess.run(
                ["bash", str(ROOT / "launcher.sh"), "--route", "qwen3.8fn-sm75-dp-1gpu-strata", "--gpu", "0,0", "--print-config"],
                env={**env, "REPLICA_HOST_CORES": ""},
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(dup_gpu.returncode, 0)
            self.assertIn("duplicate GPU indices", dup_gpu.stderr)

            # 4. Wrong REPLICA_HOST_CORES length is rejected.
            bad_cores = subprocess.run(
                ["bash", str(ROOT / "launcher.sh"), "--route", "qwen3.8fn-sm75-dp-1gpu-strata", "--gpu", "0,1,2,3", "--print-config"],
                env={**env, "REPLICA_HOST_CORES": "0,20"},
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(bad_cores.returncode, 0)
            self.assertIn("REPLICA_HOST_CORES must list 4", bad_cores.stderr)

            # 5. DP=2 x TP=2 on 4 GPUs and DP=3 x TP=2 on 6 GPUs; odd GPU count rejected.
            r_dp2 = subprocess.run(
                [
                    "bash",
                    str(ROOT / "launcher.sh"),
                    "--route",
                    "qwen3.8fn-sm75-dp-tp2-strata",
                    "--gpu",
                    "0,1,2,3",
                    "--port",
                    "3896",
                    "--print-config",
                ],
                env={**env, "REPLICA_HOST_CORES": "48,8"},
                capture_output=True,
                text=True,
            )
            self.assertEqual(r_dp2.returncode, 0, r_dp2.stderr)
            c2 = json.loads(r_dp2.stdout)
            self.assertEqual(c2["args"][c2["args"].index("--tp") + 1], "2")
            self.assertEqual(c2["args"][c2["args"].index("--prefill") + 1], "16384")
            self.assertEqual(c2["args"][c2["args"].index("--ple-io") + 1], "mmap")
            self.assertEqual(c2["env"]["STRATA_PEER_HEAD_SPLIT"], "1")
            self.assertTrue(c2["replica_shared_arena"])
            self.assertTrue(c2["replica_cpu_stripe"])
            self.assertEqual(
                c2["replicas"],
                [
                    {"gpus": [0, 1], "args": ["--host-core", "48"]},
                    {"gpus": [2, 3], "args": ["--host-core", "8"]},
                ],
            )

            r_dp3_tp2 = subprocess.run(
                [
                    "bash",
                    str(ROOT / "launcher.sh"),
                    "--route",
                    "qwen3.8fn-sm75-dp-tp2-strata",
                    "--gpu",
                    "0,1,2,3,4,5",
                    "--print-config",
                ],
                env={**env, "REPLICA_HOST_CORES": ""},
                capture_output=True,
                text=True,
            )
            self.assertEqual(r_dp3_tp2.returncode, 0, r_dp3_tp2.stderr)
            self.assertEqual(
                json.loads(r_dp3_tp2.stdout)["replicas"],
                [{"gpus": [0, 1]}, {"gpus": [2, 3]}, {"gpus": [4, 5]}],
            )

            odd_tp2 = subprocess.run(
                ["bash", str(ROOT / "launcher.sh"), "--route", "qwen3.8fn-sm75-dp-tp2-strata", "--gpu", "0,1,2", "--print-config"],
                env={**env, "REPLICA_HOST_CORES": ""},
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(odd_tp2.returncode, 0)
            self.assertIn("multiple of tp=2", odd_tp2.stderr)

            # 6. Multi-replica profile cannot enable persistent_cache; kv_grow rejected on TP2.
            fake_route = Path(temp) / "bad-route"
            (fake_route / "profiles").mkdir(parents=True)
            base = json.loads(
                (ROOT / "routes/qwen3.8fn-sm75-dp-1gpu-strata/profiles/q4km-int8kv-256k-dflash2-sm75-dp-1gpu-32k-hcnative-shared.json").read_text()
            )
            base["persistent_cache"] = True
            (fake_route / "profiles/bad-persist.json").write_text(json.dumps(base))
            bad_p = subprocess.run(
                [sys.executable, str(ROOT / "engines/strata/render_config.py")],
                env={
                    **env,
                    "ROUTE_DIR": str(fake_route),
                    "PROFILE": "bad-persist",
                    "GPU_DEVICES": "0,1,2,3",
                },
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(bad_p.returncode, 0)
            self.assertIn("persistent_cache is not supported", bad_p.stderr)

            tp2_base = json.loads(
                (ROOT / "routes/qwen3.8fn-sm75-2gpu-tp2-strata/profiles/q4km-int8kv-256k-dflash2-sm75-tp2-16k-hcnative.json").read_text()
            )
            tp2_base["kv_grow"] = True
            (fake_route / "profiles/bad-kvgrow-tp2.json").write_text(json.dumps(tp2_base))
            bad_kv = subprocess.run(
                [sys.executable, str(ROOT / "engines/strata/render_config.py")],
                env={
                    **env,
                    "ROUTE_DIR": str(fake_route),
                    "PROFILE": "bad-kvgrow-tp2",
                    "GPU_DEVICES": "0,1",
                },
                capture_output=True,
                text=True,
            )
            self.assertNotEqual(bad_kv.returncode, 0)
            self.assertIn("kv_grow requires single-GPU replicas", bad_kv.stderr)

    def test_vram_fit_does_not_inject_kv_resident_on_22g_cuda_32k_or_kv_grow(self):
        vram_fit_path = ROOT / "vendor/strata/terminal/strata_control"
        if not (vram_fit_path / "vram_fit.py").is_file():
            self.skipTest("vendor/strata not checked out")
        sys.path.insert(0, str(ROOT / "vendor/strata/terminal"))
        from strata_control import vram_fit  # noqa: E402

        cfg = {"model_name": "orcarouter-qwen3.8-flash-next-q4-k-m", "parallel": 1}
        base_args = [
            "--prefill", "32768", "--max-context", "262144", "--kv", "int8",
            "--draft", "dflash2", "--draft-fallback", "none",
        ]
        # 1. With --kv-grow, fit_start leaves args untouched and emits no warning.
        out_grow, par_grow, note_grow = vram_fit.fit_start(cfg, base_args + ["--kv-grow"], 22528.0, "cuda")
        self.assertEqual(out_grow, base_args + ["--kv-grow"])
        self.assertIsNone(par_grow)
        self.assertEqual(note_grow, "")
        # 2. Even without --kv-grow, borrowed 32K prefill on a 22 GiB CUDA card fits cleanly without --kv-resident.
        out_static, par_static, note_static = vram_fit.fit_start(cfg, base_args, 22528.0, "cuda")
        self.assertNotIn("--kv-resident", out_static)
        self.assertIsNone(par_static)
        self.assertEqual(note_static, "")

    def test_route_config_env_example_matches_builtin_defaults(self):
        routes = route_registry.discover_routes(ROOT)
        with tempfile.TemporaryDirectory() as temp:
            for route in routes:
                example = Path(route["dir"]) / "config.env.example"
                self.assertTrue(example.is_file(), f"Missing {example}")
                base_env = self._clean_env()
                base_env.update(
                    PYTHON_BIN=sys.executable,
                    RUNTIME_DIR=str(Path(temp) / route["id"]),
                    GPU_PREFLIGHT="off",
                )
                r_default = subprocess.run(
                    ["bash", route["serve_sh"], "--print-config"],
                    env={**base_env, "CONFIG_FILE": "/dev/null"},
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(r_default.returncode, 0, f"{route['id']} default failed: {r_default.stderr}")
                r_example = subprocess.run(
                    ["bash", route["serve_sh"], "--print-config"],
                    env={**base_env, "CONFIG_FILE": str(example)},
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(r_example.returncode, 0, f"{route['id']} example failed: {r_example.stderr}")
                self.assertEqual(
                    json.loads(r_example.stdout),
                    json.loads(r_default.stdout),
                    f"{route['id']}/config.env.example drifted from built-in defaults",
                )

    def test_per_route_config_precedence_isolation_and_per_route_manifest(self):
        with tempfile.TemporaryDirectory() as temp:
            fake = Path(temp)
            shutil.copytree(ROOT / "tools", fake / "tools")
            shutil.copytree(ROOT / "routes", fake / "routes")
            shutil.copytree(ROOT / "engines", fake / "engines")
            shutil.copy2(ROOT / "launcher.sh", fake / "launcher.sh")
            (fake / "vendor/strata/terminal/serve").mkdir(parents=True)
            (fake / "vendor/strata/terminal/serve/server.py").write_text("")
            (fake / "engines/strata/upstream.json").write_text(json.dumps({"engine": "strata", "revision": "root", "path": "vendor/strata"}))
            # A stray repo-root config.env must be ignored so routes never bleed into each other.
            (fake / "config.env").write_text(
                "PROFILE=q4km-int8kv-256k-dflash2-sm75-tp2-16k-hcnative-persistent\n"
                "GPU_DEVICES=0,1\n"
                "HOST=0.0.0.0\n"
                "PORT=4000\n"
                "VISION_MODE=cpu\n"
            )
            env = self._clean_env()
            env.update(PYTHON_BIN=sys.executable, CPU_NUMA_POLICY="off")

            # 1. Without a route-local config.env, each route uses its own built-in defaults (ignoring root config.env).
            r1 = subprocess.run(
                ["bash", str(fake / "routes/qwen3.8fn-sm75-1gpu-strata/serve.sh"), "--print-config"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(r1.returncode, 0, r1.stderr)
            c1 = json.loads(r1.stdout)
            self.assertEqual(c1["gpu"], [0])
            self.assertEqual(c1["port"], 3893)
            self.assertEqual(c1["host"], "127.0.0.1")
            self.assertNotIn("vision", c1)
            self.assertIn("runtime/routes/qwen3.8fn-sm75-1gpu-strata/", c1["log"])

            r_dp1 = subprocess.run(
                ["bash", str(fake / "routes/qwen3.8fn-sm75-dp-1gpu-strata/serve.sh"), "--print-config"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(r_dp1.returncode, 0, r_dp1.stderr)
            self.assertEqual(
                json.loads(r_dp1.stdout)["replicas"],
                [{"gpus": [0]}, {"gpus": [1]}, {"gpus": [2]}, {"gpus": [3]}],
            )

            # 2. Route-local config.env configures only that route.
            (fake / "routes/qwen3.8fn-sm75-1gpu-strata/config.env").write_text(
                "GPU_DEVICES=2\nHOST=0.0.0.0\nPORT=4001\nVISION_MODE=cpu\n"
                f"MODEL_ROOT={fake / 'custom-models'}\n"
                "PROFILE=q4km-int8kv-256k-dflash2-sm75-1gpu-auto\n"
            )
            r2 = subprocess.run(
                ["bash", str(fake / "routes/qwen3.8fn-sm75-1gpu-strata/serve.sh"), "--print-config"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(r2.returncode, 0, r2.stderr)
            c2 = json.loads(r2.stdout)
            self.assertEqual(c2["gpu"], [2])
            self.assertEqual(c2["host"], "0.0.0.0")
            self.assertEqual(c2["port"], 4001)
            self.assertFalse(c2["vision"]["gpu"])
            self.assertTrue(c2["args"][c2["args"].index("--native") + 1].startswith(str(fake / "custom-models")))
            self.assertNotIn("slot_save_path", c2)

            # 3. Caller env overrides route config.env, and CLI flags override caller env.
            r3 = subprocess.run(
                ["bash", str(fake / "routes/qwen3.8fn-sm75-1gpu-strata/serve.sh"), "--gpu", "3", "--port", "4003", "--vision", "off", "--print-config"],
                env={**env, "PORT": "4002", "GPU_DEVICES": "1"},
                capture_output=True,
                text=True,
            )
            self.assertEqual(r3.returncode, 0, r3.stderr)
            c3 = json.loads(r3.stdout)
            self.assertEqual(c3["gpu"], [3])
            self.assertEqual(c3["port"], 4003)
            self.assertNotIn("vision", c3)

            # 4. Optional per-route upstream.json automatically overrides UPSTREAM_MANIFEST.
            alt_src = fake / "alt-strata"
            (alt_src / "terminal/serve").mkdir(parents=True)
            (alt_src / "terminal/serve/server.py").write_text("")
            (fake / "routes/qwen3.8fn-sm75-1gpu-strata/upstream.json").write_text(
                json.dumps({"engine": "strata", "revision": "alt", "path": str(alt_src)})
            )
            r4 = subprocess.run(
                ["bash", str(fake / "routes/qwen3.8fn-sm75-1gpu-strata/serve.sh"), "--print-config"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(r4.returncode, 0, r4.stderr)
            c4 = json.loads(r4.stdout)
            self.assertEqual(Path(c4["cwd"]), alt_src / "terminal")

            # 5. serve_route.sh auto-selects repo-local .venv/bin/python when PYTHON_BIN is unset.
            venv_bin = fake / ".venv/bin"
            venv_bin.mkdir(parents=True)
            (venv_bin / "python").symlink_to(sys.executable)
            env_auto = {k: v for k, v in env.items() if k != "PYTHON_BIN"}
            r5 = subprocess.run(
                ["bash", str(fake / "routes/qwen3.8fn-sm75-1gpu-strata/serve.sh"), "--print-config"],
                env=env_auto,
                capture_output=True,
                text=True,
            )
            self.assertEqual(r5.returncode, 0, r5.stderr)
            self.assertEqual(json.loads(r5.stdout)["gpu"], [2])

    def test_relative_runtime_dir_and_engine_lib_resolve_before_chdir(self):
        with tempfile.TemporaryDirectory() as temp:
            fake = Path(temp) / "repo"
            outside_cwd = Path(temp) / "outside"
            outside_cwd.mkdir()
            shutil.copytree(ROOT / "tools", fake / "tools")
            shutil.copytree(ROOT / "routes", fake / "routes")
            shutil.copytree(ROOT / "engines", fake / "engines")
            (fake / "engines/strata/upstream.json").write_text(json.dumps({"engine": "strata", "revision": "root", "path": "vendor/strata"}))
            (fake / "build/strata/sm75").mkdir(parents=True)
            (fake / "build/strata/sm75/strata").write_text("")
            (fake / "runtime/packs/orca-q4_k_m/tokenizer").mkdir(parents=True)
            (fake / "runtime/dflash2").mkdir(parents=True)
            (fake / "runtime/dflash2/qwen3.8-flash-next-dflash2.strata1.q4_0-selq4.pack").write_text("")
            model = fake / "models/model.gguf"
            model.parent.mkdir(parents=True)
            model.write_text("")
            server_dir = fake / "vendor/strata/terminal/serve"
            server_dir.mkdir(parents=True)
            (server_dir / "__init__.py").write_text("")
            (server_dir / "server.py").write_text(
                "import json, os, sys\n"
                "from pathlib import Path\n"
                "cfg_path = sys.argv[sys.argv.index('--config') + 1]\n"
                "data = json.loads(Path(cfg_path).read_text())\n"
                "print(json.dumps({'cfg_path': cfg_path, 'cwd': os.getcwd(), 'ld': os.environ['LD_LIBRARY_PATH'], 'gpu': data['gpu']}))\n"
            )
            (fake / "routes/qwen3.8fn-sm75-1gpu-strata/config.env").write_text(
                f"TARGET_MODEL={model}\n"
                "RUNTIME_DIR=runtime/routes/qwen3.8fn-sm75-1gpu-strata\n"
                "ENGINE_LIBRARY_PATH=build/strata/sm75\n"
                "CPU_NUMA_POLICY=off\n"
            )
            env = self._clean_env()
            env["PYTHON_BIN"] = sys.executable
            res = subprocess.run(
                ["bash", str(fake / "routes/qwen3.8fn-sm75-1gpu-strata/serve.sh")],
                cwd=str(outside_cwd),
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(res.returncode, 0, res.stderr)
            got = json.loads(res.stdout)
            expected_cfg = str((fake / "runtime/routes/qwen3.8fn-sm75-1gpu-strata/resolved.json").resolve())
            self.assertEqual(Path(got["cfg_path"]).resolve(), Path(expected_cfg))
            self.assertTrue(Path(got["cfg_path"]).is_absolute())
            self.assertEqual(Path(got["cwd"]).resolve(), (fake / "vendor/strata/terminal").resolve())
            self.assertIn(str((fake / "build/strata/sm75").resolve()), got["ld"].split(os.pathsep))
            self.assertEqual(got["gpu"], [0])

    def test_qwen4_q4lite_routes_and_drafter_modes(self):
        with tempfile.TemporaryDirectory() as temp:
            env = self._clean_env()
            env.update(
                CONFIG_FILE="/dev/null",
                PYTHON_BIN=sys.executable,
                RUNTIME_DIR=str(Path(temp) / "rt"),
                CPU_NUMA_POLICY="off",
            )
            # 1. TP2 route selects build/strata/sm75-q4lite/strata, native-dense-gguf, split head, no DF2 native head.
            r_tp2 = subprocess.run(
                ["bash", str(ROOT / "launcher.sh"), "--route", "qwen4-35b-sm75-2gpu-tp2-strata", "--gpu", "2,3", "--print-config"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(r_tp2.returncode, 0, r_tp2.stderr)
            c_tp2 = json.loads(r_tp2.stdout)
            self.assertTrue(c_tp2["exe"].endswith("build/strata/sm75-q4lite/strata"))
            self.assertIn("--native-dense-gguf", c_tp2["args"])
            self.assertEqual(c_tp2["args"][c_tp2["args"].index("--tp") + 1], "2")
            self.assertEqual(c_tp2["args"][c_tp2["args"].index("--prefill") + 1], "16384")
            self.assertEqual(c_tp2["args"][c_tp2["args"].index("--draft-conf") + 1], "0.35")
            self.assertTrue(c_tp2["args"][c_tp2["args"].index("--expert-profile") + 1].endswith("qwen4_strp_ranks.bin"))
            self.assertTrue(c_tp2["args"][c_tp2["args"].index("--ple-gguf") + 1].endswith("00002-of-00002.gguf"))
            self.assertEqual(c_tp2["env"]["STRATA_Q8_INPLACE"], "1")
            self.assertEqual(c_tp2["env"]["STRATA_HC_Q8_TC"], "1")
            self.assertEqual(c_tp2["env"]["STRATA_DENSE_I8_TC_MIN_T"], "2")
            self.assertEqual(c_tp2["env"]["STRATA_PEER_HEAD_SPLIT"], "1")
            self.assertNotIn("STRATA_DF2_HEAD", c_tp2["env"])
            self.assertIn("slot_save_path", c_tp2)

            # 2. 1GPU route enables --kv-grow, 32K prefill, STRATA_DF2_HEAD=native.
            r_1g = subprocess.run(
                ["bash", str(ROOT / "launcher.sh"), "--route", "qwen4-35b-sm75-1gpu-strata", "--gpu", "2", "--print-config"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(r_1g.returncode, 0, r_1g.stderr)
            c_1g = json.loads(r_1g.stdout)
            self.assertTrue(c_1g["exe"].endswith("build/strata/sm75-q4lite/strata"))
            self.assertIn("--kv-grow", c_1g["args"])
            self.assertEqual(c_1g["args"][c_1g["args"].index("--prefill") + 1], "32768")
            self.assertEqual(c_1g["env"]["STRATA_DF2_HEAD"], "native")
            self.assertEqual(c_1g["env"]["STRATA_PEER_HEAD_SPLIT"], "0")
            self.assertIn("slot_save_path", c_1g)

            # 3. DP-1GPU route scales automatically to --gpu count with shared arena + mmap PLE + native DF2 head.
            r_dp = subprocess.run(
                ["bash", str(ROOT / "launcher.sh"), "--route", "qwen4-35b-sm75-dp-1gpu-strata", "--gpu", "2,3", "--print-config"],
                env=env,
                capture_output=True,
                text=True,
            )
            self.assertEqual(r_dp.returncode, 0, r_dp.stderr)
            c_dp = json.loads(r_dp.stdout)
            self.assertTrue(c_dp["exe"].endswith("build/strata/sm75-q4lite/strata"))
            self.assertTrue(c_dp["replica_shared_arena"])
            self.assertEqual(c_dp["replicas"], [{"gpus": [2]}, {"gpus": [3]}])
            self.assertEqual(c_dp["args"][c_dp["args"].index("--ple-io") + 1], "mmap")
            self.assertIn("--kv-grow", c_dp["args"])
            self.assertEqual(c_dp["env"]["STRATA_DF2_HEAD"], "native")

            # 4. Alternative drafter modes (mtp, auto, none) render cleanly via render_config.py.
            fake_route = Path(temp) / "drafter-modes"
            (fake_route / "profiles").mkdir(parents=True)
            for mode in ("mtp", "auto", "none"):
                prof = {
                    "extends": "engines/strata/presets/qwen4-q8-sm75-base.json",
                    "tp": 2,
                    "prefill": 16384,
                    "drafter": mode,
                }
                (fake_route / "profiles" / f"{mode}.json").write_text(json.dumps(prof))
                r_m = subprocess.run(
                    [sys.executable, str(ROOT / "engines/strata/render_config.py")],
                    env={**env, "ROUTE_DIR": str(fake_route), "PROFILE": mode, "GPU_DEVICES": "2,3"},
                    capture_output=True,
                    text=True,
                )
                self.assertEqual(r_m.returncode, 0, r_m.stderr)
                c_m = json.loads(r_m.stdout)
                if mode == "mtp":
                    self.assertIn("--mtp", c_m["args"])
                    self.assertNotIn("--draft-model", c_m["args"])
                elif mode == "auto":
                    self.assertIn("--mtp", c_m["args"])
                    self.assertIn("--draft-model", c_m["args"])
                    self.assertEqual(c_m["args"][c_m["args"].index("--draft") + 1], "auto")
                else:
                    self.assertNotIn("--draft", c_m["args"])
                    self.assertNotIn("--mtp", c_m["args"])

    def test_config_file_isolation_and_engine_overrides(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake = Path(tmp)
            for name in ("tools", "routes", "engines"):
                shutil.copytree(ROOT / name, fake / name)
            (fake / "config.variant.env").write_text("PORT=4999\n")
            env = dict(self._clean_env(), CONFIG_FILE="config.variant.env", GPU_PREFLIGHT="off",
                       PYTHON_BIN=sys.executable, LLAMA_DFLASH_SWA_PREFILL_SKIP="0",
                       GGML_META_LAZY_COMM="0", STRATA_HC_NATIVE="0")
            for route in ("qwen3.8fn-sm75-2gpu-tp2-strata", "muse-glimmer-1.5-30b-sm75-2gpu-tp2-llamacpp"):
                directory = fake / "routes" / route
                cmd = ["bash", str(directory / "serve.sh"), "--print-config"]
                def run(**extra):
                    return subprocess.run(cmd, cwd=fake, env={**env, **extra}, capture_output=True, text=True)

                # A same-named file in the working directory must not mask a missing variant.
                missing = run()
                self.assertEqual(missing.returncode, 2, missing.stderr)
                self.assertIn("CONFIG_FILE", missing.stderr)
                (directory / "config.variant.env").write_text(
                    "PORT=4000\nLLAMA_DFLASH_SWA_PREFILL_SKIP=1\nGGML_META_LAZY_COMM=1\nSTRATA_HC_NATIVE=1\n")
                result = run()
                self.assertEqual(result.returncode, 0, result.stderr)
                cfg = json.loads(result.stdout)
                self.assertEqual(cfg["port"], 4000)
                self.assertEqual(json.loads(run(CONFIG_FILE="./config.variant.env").stdout)["port"], 4999)
                if route.endswith("llamacpp"):
                    for cap in ("9", "32", "typo"):
                        invalid = run(GGML_CUDA_SM75_MMVQ_MAX_N=cap)
                        self.assertNotEqual(invalid.returncode, 0)
                        self.assertIn("GGML_CUDA_SM75_MMVQ_MAX_N", invalid.stderr)
                    self.assertEqual(run(GGML_CUDA_SM75_MMVQ_MAX_N="8").returncode, 0)
                    self.assertEqual(cfg["environment"]["LLAMA_DFLASH_SWA_PREFILL_SKIP"], "0")
                    self.assertEqual(cfg["environment"]["GGML_META_LAZY_COMM"], "0")
                    cfg = json.loads(run(CONFIG_FILE="config.env.example", PARALLEL="2").stdout)
                    self.assertIn("--kv-unified", cfg["command"])
                    self.assertNotIn("--kv-unified", json.loads(run(PARALLEL="2", KV_UNIFIED="0").stdout)["command"])
                else:
                    self.assertEqual(cfg["env"]["STRATA_HC_NATIVE"], "0")
                for bad in ("1,1", "-1,2", "0,,1"):
                    with self.subTest(route=route, gpu=bad):
                        failure = run(GPU_DEVICES=bad)
                        self.assertNotEqual(failure.returncode, 0)
                        self.assertIn("GPU_DEVICES", failure.stderr)

    def test_plain_menu_does_not_turn_display_defaults_into_cli_overrides(self):
        import contextlib, io
        route = route_registry.discover_routes(ROOT)[1]
        env = {"PROFILE": route["profiles"][1]["name"], "CONFIG_FILE": "/dev/null", "PORT": "4003"}
        with mock.patch.dict(os.environ, env), contextlib.redirect_stdout(io.StringIO()), \
                mock.patch("builtins.input", side_effect=["1", "s"]):
            defaults = route_registry.effective_route_defaults(ROOT, route)
            self.assertEqual(defaults["PROFILE"], env["PROFILE"])
            self.assertEqual(defaults["PORT"], "4003")
            self.assertEqual(launcher.run_plain_menu(ROOT, [route]), ["bash", route["serve_sh"]])

    def test_plain_menu_selects_route_profile_and_overrides(self):
        import contextlib, io
        routes = route_registry.discover_routes(ROOT)
        # Pick route 2 (1gpu), pick profile 2 (32k non-persistent), cycle vision once (-> cpu), set gpu=2, start ('s').
        answers = iter(["2", "2", "v", "g", "2", "s"])
        with contextlib.redirect_stdout(io.StringIO()), mock.patch("builtins.input", side_effect=lambda _prompt="": next(answers)):
            cmd = launcher.run_plain_menu(ROOT, routes)
        self.assertEqual(
            cmd,
            [
                "bash",
                str(ROOT / "routes/qwen3.8fn-sm75-1gpu-strata/serve.sh"),
                "--profile",
                "q4km-int8kv-256k-dflash2-sm75-1gpu-32k-hcnative",
                "--vision",
                "cpu",
                "--gpu",
                "2",
            ],
        )


if __name__ == "__main__":
    unittest.main()
