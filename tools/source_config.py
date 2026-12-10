"""Shared, explicit source/manifest selection for deployment and worktree builds.

Manifest paths remain relative to the wrapper root; absolute paths are allowed
for private experiment manifests. Selecting another source never moves a checkout.
"""
import json
import os
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def rooted(value):
    path = Path(value).expanduser()
    return (ROOT / path).resolve() if not path.is_absolute() else path.resolve()


def load_manifest(value=None):
    path = rooted(value or os.environ.get("UPSTREAM_MANIFEST") or "upstream.json")
    return path, json.loads(path.read_text())


def source_dir(manifest, override=None):
    return rooted(override or os.environ.get("STRATA_SOURCE_DIR") or manifest["path"])


def engine_dir(source):
    """Return the engine CMake root (Strata 0.1.78+ engine/ subdirectory or legacy root)."""
    sub = source / "engine"
    return sub if (sub / "CMakeLists.txt").is_file() else source


def terminal_dir(source):
    """Return the Python server/tools root (Strata 0.1.78+ terminal/ subdirectory or legacy root)."""
    sub = source / "terminal"
    return sub if (sub / "serve" / "server.py").is_file() else source


def checkout_revision(source):
    """Return HEAD only if source is the root of a Git working tree."""
    result = subprocess.run(
        ["git", "-C", str(source), "rev-parse", "--show-toplevel", "HEAD"],
        capture_output=True, text=True,
    )
    if result.returncode == 0:
        top, revision = result.stdout.splitlines()
        if Path(top).resolve() == source.resolve():
            return revision
    return None


if __name__ == "__main__":
    import sys
    _, manifest = load_manifest()
    src = source_dir(manifest)
    if "--engine" in sys.argv[1:]:
        print(engine_dir(src))
    elif "--terminal" in sys.argv[1:]:
        print(terminal_dir(src))
    else:
        print(src)
