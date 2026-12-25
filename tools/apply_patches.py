#!/usr/bin/env python3
"""Apply manifest patches without resetting or staging the vendor worktree."""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import tempfile

from source_config import ENGINES, checkout_revision, infer_engine, load_manifest, rooted, source_dir


def git(source: Path, args: list[str], **kwargs):
    return subprocess.run(["git", "-C", str(source), *args], **kwargs)


def process_manifest(manifest_arg: str | None, engine: str | None, source_override: str | None, *, check_only: bool, allow_dirty: bool) -> None:
    manifest_path, manifest = load_manifest(manifest_arg, engine=engine)
    eng = infer_engine(manifest, engine)
    selected_source = source_dir(manifest, source_override, engine=eng)
    for entry in [manifest] + manifest.get("dependencies", []):
        source = selected_source if entry is manifest else rooted(entry["path"])
        if checkout_revision(source) != entry["revision"]:
            raise SystemExit(
                f"Missing checkout or unexpected revision in {source}: expected {entry['revision']}; "
                f"left unchanged. Use tools/setup_sources.py --engine {eng} to prepare missing sources."
            )
    for entry in manifest.get("dependencies", []):
        source = rooted(entry["path"])
        if git(source, ["diff", "--quiet", "HEAD", "--"]).returncode:
            raise SystemExit(f"Undeclared dependency edits in {entry['path']}; preserved.")
    source = selected_source
    patches = [rooted(p) for p in manifest["patches"]]
    # Build the declared series in an isolated index. Compare complete prefix
    # trees, not each patch's reverse applicability: later patches can edit the
    # same hunk and legitimately make earlier reverse checks fail.
    with tempfile.TemporaryDirectory(prefix="airified-patch-index-") as temp:
        env = dict(os.environ, GIT_INDEX_FILE=str(Path(temp) / "index"))
        git(source, ["read-tree", manifest["revision"]], env=env, check=True)
        trees = []
        matching_prefix = None
        for count in range(len(patches) + 1):
            if count:
                git(source, ["apply", "--cached", str(patches[count - 1])], env=env, check=True)
            tree = git(source, ["write-tree"], env=env, capture_output=True, text=True, check=True).stdout.strip()
            trees.append(tree)
            git(source, ["update-index", "--refresh"], env=env, capture_output=True)
            if git(source, ["diff-files", "--quiet"], env=env).returncode == 0:
                matching_prefix = count
        if matching_prefix == len(patches):
            print(f"[{eng}] Declared patch series already applied.")
        elif matching_prefix is not None and not check_only:
            diff = git(source, ["diff", "--binary", trees[matching_prefix], trees[-1]], capture_output=True, check=True).stdout
            check = git(source, ["apply", "--check"], input=diff, capture_output=True)
            if check.returncode:
                raise SystemExit(f"[{eng}] Patch conflict; local edits preserved: " + check.stderr.decode())
            git(source, ["apply"], input=diff, check=True)
            print(f"[{eng}] Applied patches {matching_prefix + 1} through {len(patches)}.")
        elif allow_dirty:
            diff = git(source, ["diff", "--binary", manifest["revision"], trees[-1]], capture_output=True, check=True).stdout
            reverse = git(source, ["apply", "--reverse", "--check"], input=diff, capture_output=True) if diff else None
            if reverse is not None and reverse.returncode:
                raise SystemExit(f"[{eng}] Cannot verify declared patches among local edits; preserved.")
            print(f"[{eng}] Diagnostic override: declared patches present; other edits preserved.")
        else:
            raise SystemExit(
                f"[{eng}] Vendor differs from the declared patch set ({manifest_path.name}); preserved. "
                "Review edits or use --allow-dirty for a diagnostic build."
            )
    print(f"[{eng}] Pinned source and patch set verified.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--allow-dirty", action="store_true", help="diagnostic build only; never reset local edits")
    parser.add_argument("--engine", choices=(*ENGINES, "all"), help="Engine manifest to apply/check")
    parser.add_argument("--manifest", help="Explicit manifest file; defaults to UPSTREAM_MANIFEST or engine manifest")
    parser.add_argument("--source", help="Source checkout override")
    options = parser.parse_args()

    if options.engine == "all":
        if options.manifest or options.source:
            raise SystemExit("--engine all cannot be combined with --manifest or --source")
        found_any = False
        for eng in ENGINES:
            _, manifest = load_manifest(engine=eng)
            src = source_dir(manifest, engine=eng)
            if not src.exists():
                print(f"[{eng}] Skipping (vendor checkout not present at {src}).")
                continue
            found_any = True
            process_manifest(None, eng, None, check_only=options.check, allow_dirty=options.allow_dirty)
        for rmanifest in sorted((Path(__file__).resolve().parents[1] / "routes").glob("*/upstream.json")):
            _, manifest = load_manifest(rmanifest)
            eng = infer_engine(manifest)
            src = source_dir(manifest, engine=eng)
            if not src.exists():
                print(f"[{rmanifest.parent.name}] Skipping (vendor checkout not present at {src}).")
                continue
            found_any = True
            process_manifest(str(rmanifest), eng, None, check_only=options.check, allow_dirty=options.allow_dirty)
        if not found_any:
            raise SystemExit("No vendor checkouts present; run tools/setup_sources.py first.")
        return

    process_manifest(
        options.manifest,
        options.engine,
        options.source,
        check_only=options.check,
        allow_dirty=options.allow_dirty,
    )


if __name__ == "__main__":
    main()
