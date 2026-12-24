#!/usr/bin/env python3
"""Record exact llama.cpp build inputs and payload hashes beside the build tree."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from source_config import load_manifest, source_dir  # noqa: E402


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-dir", type=Path, required=True)
    args = parser.parse_args()
    build = args.build_dir.resolve()
    manifest_path, upstream = load_manifest(engine="llama-cpp")
    source = source_dir(upstream, engine="llama-cpp")
    cache: dict[str, str] = {}
    for line in (build / "CMakeCache.txt").read_text().splitlines():
        if "=" in line and ":" in line.split("=", 1)[0]:
            key, value = line.split("=", 1)
            cache[key.split(":", 1)[0]] = value
    if Path(cache["CMAKE_HOME_DIRECTORY"]).resolve() != source:
        raise SystemExit("Build source differs from the selected llama.cpp source; no provenance written")

    payloads = {}
    for name in ("llama-server", "llama-fit-params", "llama-quantize", "llama-bench"):
        bin_path = build / "bin" / name
        if bin_path.is_file():
            payloads[f"bin/{name}"] = {"bytes": bin_path.stat().st_size, "sha256": sha(bin_path)}

    metadata = {
        "engine": "llama-cpp",
        "source_revision": upstream["revision"],
        "source_dir": str(source),
        "manifest_file": str(manifest_path),
        "manifest_sha256": sha(manifest_path),
        "patches": [{"path": name, "sha256": sha(ROOT / name)} for name in upstream.get("patches", [])],
        "cmake": {
            k: v
            for k, v in cache.items()
            if k.startswith(("GGML_CUDA", "LLAMA_", "NCCL_"))
            or k in ["CMAKE_BUILD_TYPE", "CMAKE_CXX_COMPILER", "CMAKE_CUDA_COMPILER", "CMAKE_CUDA_ARCHITECTURES"]
        },
        "payloads": payloads,
    }
    (build / "BUILD.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(build / "BUILD.json")


if __name__ == "__main__":
    main()
