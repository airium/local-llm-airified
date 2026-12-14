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


def describe_profile(profile_path: Path) -> dict:
    """Return compact metadata for one profile JSON file."""
    data = json.loads(profile_path.read_text(encoding="utf-8"))
    bits: list[str] = []
    replicas = data.get("replicas")
    if isinstance(replicas, int) and replicas > 1:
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


def load_route(route_dir: Path) -> dict:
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
    if isinstance(meta["gpus"], bool) or not isinstance(meta["gpus"], int) or meta["gpus"] < 1:
        raise ValueError(f"{meta_path} gpus must be an integer >= 1")
    serve_script = route_dir / "serve.sh"
    if not serve_script.is_file():
        raise ValueError(f"Route {meta['id']} missing serve.sh")
    profiles_dir = route_dir / "profiles"
    if not profiles_dir.is_dir():
        raise ValueError(f"Route {meta['id']} missing profiles/")
    profile_files = sorted(profiles_dir.glob("*.json"))
    if not profile_files:
        raise ValueError(f"Route {meta['id']} has no profile JSON files")
    profiles = [describe_profile(p) for p in profile_files]
    default_profile = meta["default_profile"]
    names = [p["name"] for p in profiles]
    if default_profile not in names:
        raise ValueError(f"Route {meta['id']} default_profile {default_profile!r} not found in profiles/")
    profiles.sort(key=lambda item: (0 if item["name"] == default_profile else 1, item["name"]))
    default_gpus = meta.get("default_gpu_devices") or ",".join(str(i) for i in range(meta["gpus"]))
    custom_manifest = route_dir / "upstream.json"
    return {
        **meta,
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
        found.append(load_route(entry))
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
    if merged.get("GPU_DEVICES") and _gpu_count(merged["GPU_DEVICES"]) != route["gpus"]:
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
