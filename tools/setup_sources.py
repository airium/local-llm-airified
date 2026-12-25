#!/usr/bin/env python3
"""Prepare pinned upstream sources without changing existing checkouts."""
from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import tempfile

from source_config import ENGINES, checkout_revision, infer_engine, load_manifest, rooted, source_dir


def git(*args: str) -> None:
    subprocess.run(["git", *args], check=True)


def shallow_clone(url: str, revision: str, destination: Path) -> None:
    # Clone into a sibling so a failed fetch cannot leave a half-setup destination.
    with tempfile.TemporaryDirectory(prefix=f".{destination.name}-", dir=destination.parent) as temporary:
        checkout = Path(temporary) / "checkout"
        help_text = subprocess.run(["git", "clone", "-h"], capture_output=True, text=True)
        if "--revision" in help_text.stdout.replace("[no-]", ""):
            git("clone", "--no-tags", "--depth=1", f"--revision={revision}", "--", url, str(checkout))
        else:
            git("init", "--quiet", str(checkout))
            git("-C", str(checkout), "remote", "add", "origin", url)
            git("-C", str(checkout), "fetch", "--no-tags", "--depth=1", "origin", revision)
            git("-C", str(checkout), "checkout", "--detach", "FETCH_HEAD")
        if checkout_revision(checkout) != revision:
            raise SystemExit(f"Fetch did not provide the pinned revision {revision} for {destination}")
        checkout.rename(destination)


def prepare(entry: dict, destination: Path, base: Path | None = None) -> None:
    revision = entry["revision"]
    if destination.exists():
        if checkout_revision(destination) != revision:
            raise SystemExit(f"{destination} is not a checkout at {revision}; left unchanged.")
        print(f"Already pinned: {destination}", flush=True)
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    if base is None:
        shallow_clone(entry["url"], revision, destination)
    else:
        base = base.expanduser().resolve()
        if not checkout_revision(base):
            raise SystemExit(f"Not a Git checkout: {base}")
        git("-C", str(base), "cat-file", "-e", f"{revision}^{{commit}}")
        git("-C", str(base), "worktree", "add", "--detach", str(destination), revision)
    print(f"Pinned: {destination} at {revision}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--engine",
        choices=(*ENGINES, "all"),
        default="all",
        help="Engine source(s) to prepare (default: all when --manifest is unset)",
    )
    parser.add_argument("--manifest", help="Explicit manifest file (overrides --engine)")
    parser.add_argument("--strata-from", type=Path, help="Create the Strata worktree from this local clone")
    parser.add_argument("--llama-cpp-from", type=Path, help="Create the llama.cpp worktree from this local clone")
    options = parser.parse_args()

    def base_for(eng: str) -> Path | None:
        return options.strata_from if eng == "strata" else options.llama_cpp_from

    try:
        if options.manifest:
            _, manifest = load_manifest(options.manifest)
            eng = infer_engine(manifest)
            prepare(manifest, source_dir(manifest, engine=eng), base_for(eng))
            for entry in manifest.get("dependencies", []):
                prepare(entry, rooted(entry["path"]), options.llama_cpp_from)
            return

        targets = list(ENGINES) if options.engine == "all" else [options.engine]
        for eng in targets:
            _, manifest = load_manifest(engine=eng)
            prepare(manifest, source_dir(manifest, engine=eng), base_for(eng))
            for entry in manifest.get("dependencies", []):
                prepare(entry, rooted(entry["path"]), options.llama_cpp_from)
        for rmanifest in sorted((Path(__file__).resolve().parents[1] / "routes").glob("*/upstream.json")):
            _, manifest = load_manifest(rmanifest)
            eng = infer_engine(manifest)
            if eng in targets:
                prepare(manifest, source_dir(manifest, engine=eng), base_for(eng))
                for entry in manifest.get("dependencies", []):
                    prepare(entry, rooted(entry["path"]), options.llama_cpp_from)
    except (OSError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"Source setup failed: {error}") from None


if __name__ == "__main__":
    main()
