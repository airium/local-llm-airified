"""Portable renderer checks for the NVLink TP2 (--tp 2) default profile."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
TP2_PERSISTENT = "q4km-int8kv-256k-dflash2-sm75-tp2-16k-hcnative-persistent"
TP2_PLAIN = "q4km-int8kv-256k-dflash2-sm75-tp2-16k-hcnative"


class Tp2Profile(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        (self.root / "tools").mkdir()
        (self.root / "engines/strata").mkdir(parents=True)
        (self.root / "source/terminal/serve").mkdir(parents=True)
        (self.root / "source/terminal/serve/server.py").write_text("")
        for name in ["source_config.py", "gpu_preflight.py"]:
            shutil.copy2(ROOT / "tools" / name, self.root / "tools" / name)
        shutil.copy2(ROOT / "engines/strata/render_config.py", self.root / "engines/strata/render_config.py")
        shutil.copytree(ROOT / "routes/qwen3.8fn-sm75-2gpu-tp2-strata/profiles", self.root / "profiles")
        shutil.copytree(ROOT / "engines/strata/presets", self.root / "engines/strata/presets")
        manifest = self.root / "engines/strata/upstream.json"
        manifest.write_text(json.dumps({"engine": "strata", "revision": "fixture", "path": str(self.root / "source")}))
        self.env = {k: v for k, v in os.environ.items() if not k.startswith(("STRATA_", "GGML_", "LLAMA_", "VISION_"))}
        self.env.update(
            UPSTREAM_MANIFEST=str(manifest),
            STRATA_SOURCE_DIR=str(self.root / "source"),
            CPU_NUMA_POLICY="off",
            TARGET_MODEL=str(self.root / "models/first.gguf"),
            PACK_DIR=str(self.root / "pack"),
            DRAFT_PACK=str(self.root / "draft.pack"),
            SERVER_BIN=str(self.root / "build/strata"),
            ENGINE_LIBRARY_PATH=str(self.root / "build"),
            RUNTIME_DIR=str(self.root / "runtime"),
            PERSISTENT_CACHE_DIR=str(self.root / "kv"),
            VISION_MODE="cpu",
            VISION_BIN=str(self.root / "vision"),
            MMPROJ=str(self.root / "projector.gguf"),
            VISION_THREADS="16",
            VISION_MAX_TOKENS="1024",
            GPU_DEVICES="2,3",
            HOST="127.0.0.1",
            PORT="3893",
            CUDA_TOOLKIT=str(self.root / "cuda"),
        )

    def render(self, profile=None, **extra):
        env = {**self.env, **extra}
        if profile is not None:
            env["PROFILE"] = profile
        else:
            env.pop("PROFILE", None)
        return subprocess.run(
            [sys.executable, str(self.root / "engines/strata/render_config.py")],
            env=env,
            text=True,
            capture_output=True,
        )

    def test_default_profile_is_tp2_persistent_and_uses_terminal_layout(self):
        done = self.render()
        self.assertEqual(done.returncode, 0, done.stderr)
        cfg = json.loads(done.stdout)
        self.assertNotIn("layer_split", cfg)
        self.assertEqual(cfg["drafting"], "manual")
        self.assertEqual(cfg["args"][cfg["args"].index("--tp") + 1], "2")
        self.assertEqual(cfg["args"][cfg["args"].index("--prefill") + 1], "16384")
        self.assertIn("--prompt-cache-tail", cfg["args"])
        self.assertEqual(cfg["cwd"], str(self.root / "source/terminal"))
        self.assertEqual(
            cfg["args"][cfg["args"].index("--expert-profile") + 1],
            str(self.root / "source/terminal/data/expert-profile.bin"),
        )
        self.assertEqual(cfg["slot_save_path"], str(self.root / "kv/sessions"))
        self.assertEqual(cfg["env"]["STRATA_PERSISTENT_CACHE_DIR"], str(self.root / "kv"))
        self.assertEqual(cfg["env"]["STRATA_SESSION_ALL_CHECKPOINTS"], "1")
        self.assertEqual(cfg["env"]["STRATA_PEER_HEAD_SPLIT"], "1")
        self.assertEqual(cfg["env"]["STRATA_HC_NATIVE"], "1")

    def test_plain_tp2_omits_persistent_cache_and_host_overrides_win(self):
        done = self.render(TP2_PLAIN, STRATA_PEER_HEAD_SPLIT="0")
        self.assertEqual(done.returncode, 0, done.stderr)
        cfg = json.loads(done.stdout)
        self.assertNotIn("slot_save_path", cfg)
        self.assertNotIn("STRATA_PERSISTENT_CACHE_DIR", cfg["env"])
        self.assertNotIn("STRATA_SESSION_ALL_CHECKPOINTS", cfg["env"])
        self.assertEqual(cfg["env"]["STRATA_PEER_HEAD_SPLIT"], "0")
        self.assertEqual(cfg["env"]["STRATA_GDN_TC"], "1")

    def test_rejects_conflicting_or_invalid_tp(self):
        base = json.loads((self.root / "profiles" / f"{TP2_PERSISTENT}.json").read_text())
        both = dict(base, layer_split="24")
        (self.root / "profiles/bad-both.json").write_text(json.dumps(both))
        res = self.render("bad-both")
        self.assertNotEqual(res.returncode, 0)
        self.assertIn("both tp and layer_split", res.stderr)

        bad_tp = dict(base, tp=True)
        (self.root / "profiles/bad-tp.json").write_text(json.dumps(bad_tp))
        res2 = self.render("bad-tp")
        self.assertNotEqual(res2.returncode, 0)
        self.assertIn("tp must be an integer", res2.stderr)


if __name__ == "__main__":
    unittest.main()
