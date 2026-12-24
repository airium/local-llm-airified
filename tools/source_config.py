"""Shared, explicit source/manifest selection across all Airified engines.

Manifest paths remain relative to the wrapper root; absolute paths are allowed
for private experiment manifests. Selecting another source never moves a checkout.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]

ENGINES = ("strata", "llama-cpp")
ENGINE_MANIFESTS = {
    "strata": "engines/strata/upstream.json",
    "llama-cpp": "engines/llama-cpp/upstream.json",
}
ENGINE_SOURCE_ENV = {
    "strata": "STRATA_SOURCE_DIR",
    "llama-cpp": "LLAMA_CPP_SOURCE_DIR",
}
ENGINE_PATCH_DIRS = {
    "strata": "engines/strata/patches",
    "llama-cpp": "engines/llama-cpp/patches",
}


def rooted(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return (ROOT / path).resolve() if not path.is_absolute() else path.resolve()


def default_manifest_for(engine: str | None = None) -> Path:
    if engine:
        if engine not in ENGINE_MANIFESTS:
            raise SystemExit(f"Unknown engine {engine!r}; expected one of {', '.join(ENGINES)}")
        return rooted(ENGINE_MANIFESTS[engine])
    legacy = ROOT / "upstream.json"
    if legacy.is_file():
        return legacy.resolve()
    return rooted(ENGINE_MANIFESTS["strata"])


def load_manifest(value: str | Path | None = None, engine: str | None = None) -> tuple[Path, dict]:
    if value:
        path = rooted(value)
    elif os.environ.get("UPSTREAM_MANIFEST"):
        path = rooted(os.environ["UPSTREAM_MANIFEST"])
    else:
        path = default_manifest_for(engine)
    return path, json.loads(path.read_text(encoding="utf-8"))


def infer_engine(manifest: dict, engine: str | None = None) -> str:
    if engine:
        return engine
    declared = manifest.get("engine")
    if declared in ENGINE_MANIFESTS:
        return str(declared)
    mpath = str(manifest.get("path", ""))
    if "llama.cpp" in mpath or "llama-cpp" in mpath:
        return "llama-cpp"
    return "strata"


def source_dir(manifest: dict, override: str | Path | None = None, engine: str | None = None) -> Path:
    if override:
        return rooted(override)
    eng = infer_engine(manifest, engine)
    env_key = ENGINE_SOURCE_ENV.get(eng, "STRATA_SOURCE_DIR")
    return rooted(os.environ.get(env_key) or manifest["path"])


def default_patch_dir(manifest: dict, engine: str | None = None) -> Path:
    eng = infer_engine(manifest, engine)
    if (ROOT / "upstream.json").is_file() and (ROOT / "patches").is_dir() and not (ROOT / "engines").is_dir():
        return (ROOT / "patches").resolve()
    return rooted(ENGINE_PATCH_DIRS.get(eng, "patches"))


def engine_dir(source: Path) -> Path:
    """Return the engine CMake root (Strata 0.1.78+ engine/ subdirectory or root)."""
    sub = source / "engine"
    return sub if (sub / "CMakeLists.txt").is_file() else source


def terminal_dir(source: Path) -> Path:
    """Return the Python server/tools root (Strata 0.1.78+ terminal/ subdirectory or root)."""
    sub = source / "terminal"
    return sub if (sub / "serve" / "server.py").is_file() else source


def checkout_revision(source: Path) -> str | None:
    """Return HEAD only if source is the root of a Git working tree."""
    result = subprocess.run(
        ["git", "-C", str(source), "rev-parse", "--show-toplevel", "HEAD"],
        capture_output=True,
        text=True,
    )
    if result.returncode == 0:
        top, revision = result.stdout.splitlines()
        if Path(top).resolve() == source.resolve():
            return revision
    return None


def main() -> None:
    parser = argparse.ArgumentParser(description="Resolve selected engine source paths.")
    parser.add_argument("--engine", choices=ENGINES, help="Engine name (strata or llama-cpp)")
    parser.add_argument("--manifest", help="Explicit manifest file override")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--cmake-dir", action="store_true", help="Print the CMake source root (e.g. vendor/strata/engine)")
    group.add_argument("--terminal", action="store_true", help="Print the Strata terminal/ directory")
    args = parser.parse_args()
    _, manifest = load_manifest(args.manifest, engine=args.engine)
    src = source_dir(manifest, engine=args.engine)
    if args.cmake_dir:
        print(engine_dir(src))
    elif args.terminal:
        print(terminal_dir(src))
    else:
        print(src)


if __name__ == "__main__":
    main()
