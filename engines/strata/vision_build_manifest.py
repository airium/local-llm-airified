#!/usr/bin/env python3
"""Record standalone Strata vision-reader provenance without changing the text build."""
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

from source_config import load_manifest, source_dir, terminal_dir  # noqa: E402

build = Path(sys.argv[1]).resolve()
_, manifest = load_manifest(engine="strata")
vision_src = terminal_dir(source_dir(manifest, engine="strata")) / "tools/vision"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


cache = {}
for line in (build / "CMakeCache.txt").read_text().splitlines():
    if "=" in line and ":" in line.split("=", 1)[0]:
        key, value = line.split("=", 1)
        cache[key.split(":", 1)[0]] = value
inputs = [
    name for name in ["CMakeLists.txt", "strata_vision.cpp", "gpu_arch.h", "own/CMakeLists.txt", "own/own_reader.cpp", "own/vit_gpu.cu"]
    if (vision_src / name).is_file()
]
binary = build / "bin/strata-vision"
record = {
    "engine": "strata-vision",
    "source_revision": manifest["revision"],
    "dependencies": manifest.get("dependencies", []),
    "source_files": {name: sha(vision_src / name) for name in inputs},
    "cmake": {
        key: value for key, value in cache.items()
        if key.startswith(("STRATA_", "GGML_")) or key in ["CMAKE_BUILD_TYPE", "CMAKE_CXX_COMPILER", "CMAKE_CUDA_COMPILER", "CMAKE_CUDA_ARCHITECTURES"]
    },
    "payload": {"path": "bin/strata-vision", "bytes": binary.stat().st_size, "sha256": sha(binary)},
}
(build / "BUILD.json").write_text(json.dumps(record, indent=2) + "\n")
print(build / "BUILD.json")
