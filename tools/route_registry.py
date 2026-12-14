#!/usr/bin/env python3
"""Discover and describe deployment routes under routes/*/route.json."""
from __future__ import annotations

import json
from pathlib import Path

DEFAULT_ROUTE = "qwen3.8fn-sm75-2gpu-tp2"
REQUIRED_ROUTE_FIELDS = ("id", "title", "model", "hardware", "gpus", "concurrency", "default_profile", "summary")


def read_env_file(path: Path) -> dict[str, str]:
    """Read simple KEY=VALUE entries from a config.env file for display/inspection."""
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].strip()
        if "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        if not key or not key.replace("_", "").isalnum():
            continue
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ("'", '"'):
            val = val[1:-1]
        else:
            # Strip trailing inline comments preceded by whitespace.
            for idx, ch in enumerate(val):
                if ch == "#" and idx > 0 and val[idx - 1].isspace():
                    val = val[:idx].rstrip()
                    break
        values[key] = val
    return values


def _gpu_count(value: str | None) -> int | None:
    if not value:
        return None
    parts = [p.strip() for p in value.split(",") if p.strip()]
    return len(parts) if parts else None


def load_profile_data(profile_path: Path, root: Path, _seen: set[Path] | None = None) -> dict:
    resolved = profile_path.resolve()
    seen = set(_seen or ())
    if resolved in seen:
        raise ValueError(f"Cyclic profile extends: {resolved}")
    seen.add(resolved)
    data = json.loads(resolved.read_text(encoding="utf-8"))
    parent_ref = data.pop("extends", None)
    if not parent_ref:
        return data
    parent_path = (root / parent_ref).resolve() if not Path(parent_ref).is_absolute() else Path(parent_ref).resolve()
    base = load_profile_data(parent_path, root, seen)
    merged = dict(base)
    base_env = dict(base.get("environment") or {})
    child_env = data.get("environment")
    for k, v in data.items():
        if k == "environment":
            continue
        if v is None:
            merged.pop(k, None)
        else:
            merged[k] = v
    if isinstance(child_env, dict):
        for ek, ev in child_env.items():
            if ev is None:
                base_env.pop(ek, None)
            else:
                base_env[ek] = ev
    if base_env:
        merged["environment"] = base_env
    return merged


def describe_profile(profile_path: Path, root: Path | None = None) -> dict:
    """Return compact metadata for one profile JSON file."""
    base_root = root or profile_path.resolve().parents[3]
    data = load_profile_data(profile_path, base_root)
    bits: list[str] = []
    replicas = data.get("replicas")
    if replicas == "auto":
        bits.append("DP=auto")
    elif isinstance(replicas, int) and replicas > 1:
        bits.append(f"DP={replicas}")
    if "tp" in data:
        tp = data["tp"]
        bits.append("1 GPU" if tp == 1 and not replicas else f"TP={tp}")
    elif "layer_split" in data:
        split = data["layer_split"]
        bits.append(f"layer-split={split}")
    if "prefill" in data:
        bits.append(f"prefill {data['prefill']}")
    if data.get("kv_grow"):
        bits.append("kv-grow")
    if data.get("replica_shared_arena"):
        bits.append("shared-arena")
    if data.get("trim_stage_weights"):
        bits.append("trim-weights")
    if data.get("environment", {}).get("STRATA_HC_NATIVE") == "1":
        bits.append("native-HC")
    if not replicas or replicas == 1:
        bits.append("persistent" if data.get("persistent_cache") else "ephemeral")
    return {
        "name": profile_path.stem,
        "path": str(profile_path),
        "persistent": bool(data.get("persistent_cache")),
        "summary": " · ".join(bits),
        "data": data,
    }


def _gpu_count_matches_route(count: int | None, route: dict) -> bool:
    if count is None or count < 1:
        return False
    gpus = route.get("gpus")
    if isinstance(gpus, int) and not isinstance(gpus, bool):
        return count == gpus
    min_gpus = int(route.get("min_gpus", 1))
    gpu_step = int(route.get("gpu_step", 1))
    return count >= min_gpus and count % gpu_step == 0


def load_route(route_dir: Path, root: Path | None = None) -> dict:
    """Load and validate one route directory."""
    meta_path = route_dir / "route.json"
    if not meta_path.is_file():
        raise ValueError(f"Missing route metadata: {meta_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    for field in REQUIRED_ROUTE_FIELDS:
        if field not in meta:
            raise ValueError(f"{meta_path} missing required field: {field}")
    if meta["id"] != route_dir.name:
        raise ValueError(f"{meta_path} id {meta['id']!r} does not match directory name {route_dir.name!r}")
    gpus_val = meta["gpus"]
    if isinstance(gpus_val, bool):
        raise ValueError(f"{meta_path} gpus cannot be a boolean")
    if isinstance(gpus_val, int):
        if gpus_val < 1:
            raise ValueError(f"{meta_path} gpus must be >= 1")
        min_gpus = gpus_val
        gpu_step = 1
    elif isinstance(gpus_val, str) and gpus_val.strip():
        min_gpus = meta.get("min_gpus")
        gpu_step = meta.get("gpu_step", 1)
        if isinstance(min_gpus, bool) or not isinstance(min_gpus, int) or min_gpus < 1:
            raise ValueError(f"{meta_path} variable gpus requires integer min_gpus >= 1")
        if isinstance(gpu_step, bool) or not isinstance(gpu_step, int) or gpu_step < 1:
            raise ValueError(f"{meta_path} gpu_step must be an integer >= 1")
    else:
        raise ValueError(f"{meta_path} gpus must be an integer >= 1 or a non-empty label with min_gpus")
    serve_script = route_dir / "serve.sh"
    if not serve_script.is_file():
        raise ValueError(f"Route {meta['id']} missing serve.sh")
    profiles_dir = route_dir / "profiles"
    if not profiles_dir.is_dir():
        raise ValueError(f"Route {meta['id']} missing profiles/")
    profile_files = sorted(profiles_dir.glob("*.json"))
    if not profile_files:
        raise ValueError(f"Route {meta['id']} has no profile JSON files")
    repo_root = root or route_dir.resolve().parents[1]
    profiles = [describe_profile(p, repo_root) for p in profile_files]
    default_profile = meta["default_profile"]
    names = [p["name"] for p in profiles]
    if default_profile not in names:
        raise ValueError(f"Route {meta['id']} default_profile {default_profile!r} not found in profiles/")
    profiles.sort(key=lambda item: (0 if item["name"] == default_profile else 1, item["name"]))
    default_gpus = meta.get("default_gpu_devices") or ",".join(str(i) for i in range(min_gpus))
    custom_manifest = route_dir / "upstream.json"
    return {
        **meta,
        "min_gpus": min_gpus,
        "gpu_step": gpu_step,
        "order": int(meta.get("order", 100)),
        "default_gpu_devices": str(default_gpus),
        "dir": str(route_dir),
        "serve_sh": str(serve_script),
        "profiles_dir": str(profiles_dir),
        "profiles": profiles,
        "has_route_config": (route_dir / "config.env").is_file(),
        "has_custom_manifest": custom_manifest.is_file(),
        "custom_manifest": str(custom_manifest) if custom_manifest.is_file() else None,
        "readme": str(route_dir / "README.md") if (route_dir / "README.md").is_file() else None,
    }


def discover_routes(root: Path) -> list[dict]:
    """Return all valid routes under root/routes sorted by (order, id)."""
    routes_root = root / "routes"
    if not routes_root.is_dir():
        return []
    found: list[dict] = []
    for entry in sorted(routes_root.iterdir()):
        if not entry.is_dir() or not (entry / "route.json").is_file():
            continue
        found.append(load_route(entry, root))
    found.sort(key=lambda r: (r["order"], r["id"]))
    return found


def resolve_route(root: Path, route_id: str | None = None) -> dict:
    """Resolve one route by id (or the default route when omitted)."""
    routes = discover_routes(root)
    if not routes:
        raise KeyError(f"No routes found under {root / 'routes'}")
    target = route_id or DEFAULT_ROUTE
    for route in routes:
        if route["id"] == target:
            return route
    available = ", ".join(r["id"] for r in routes)
    raise KeyError(f"Unknown route {target!r} (available: {available})")


def effective_route_defaults(root: Path, route: dict) -> dict[str, str]:
    """Compute effective display defaults using the same two-tier config.env rules as serve_route.sh."""
    root_env = read_env_file(root / "config.env")
    route_env = read_env_file(Path(route["dir"]) / "config.env")
    merged = dict(root_env)
    valid_profiles = {p["name"] for p in route["profiles"]}
    if merged.get("PROFILE") and merged["PROFILE"] not in valid_profiles:
        merged.pop("PROFILE", None)
    if merged.get("GPU_DEVICES") and not _gpu_count_matches_route(_gpu_count(merged["GPU_DEVICES"]), route):
        merged.pop("GPU_DEVICES", None)
    merged.update(route_env)
    return {
        "PROFILE": merged.get("PROFILE") or route["default_profile"],
        "GPU_DEVICES": merged.get("GPU_DEVICES") or route["default_gpu_devices"],
        "HOST": merged.get("HOST") or "127.0.0.1",
        "PORT": merged.get("PORT") or "3893",
        "VISION_MODE": merged.get("VISION_MODE") or "off",
        "SERVED_NAME": merged.get("SERVED_NAME") or "orcarouter-qwen3.8-flash-next-q4-k-m",
    }


def build_status(root: Path) -> dict[str, bool]:
    """Check whether shared engine and vision binaries and host config exist."""
    return {
        "engine_built": (root / "build/sm75/strata").is_file(),
        "vision_built": (root / "build/vision-sm75/bin/strata-vision").is_file(),
        "root_config": (root / "config.env").is_file(),
    }
