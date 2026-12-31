#!/usr/bin/env python3
"""Discover and describe deployment routes across all Airified engines under routes/*/route.json."""
from __future__ import annotations

import json
import os
from pathlib import Path

DEFAULT_ROUTE = "qwen3.8fn-sm75-2gpu-tp2-strata"
SUPPORTED_ENGINES = ("strata", "llama-cpp")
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


def describe_profile(profile_path: Path, root: Path | None = None, engine: str = "strata") -> dict:
    """Return compact metadata for one profile JSON file."""
    base_root = root or profile_path.resolve().parents[3]
    data = load_profile_data(profile_path, base_root)
    bits: list[str] = []
    eff_engine = str(data.get("engine") or engine)
    if eff_engine == "llama-cpp":
        split_mode = str(data.get("split_mode", "tensor"))
        bits.append("TP" if split_mode == "tensor" else f"split={split_mode}")
        if "ubatch" in data:
            b_str = f"U{data['ubatch']}"
            if "batch" in data:
                b_str += f"/B{data['batch']}"
            if "draft_ubatch" in data:
                b_str += f"/D{data['draft_ubatch']}"
            bits.append(b_str)
        if data.get("kv_type_k"):
            kv = str(data["kv_type_k"]).upper()
            kv_v = str(data.get("kv_type_v", data["kv_type_k"])).upper()
            bits.append(f"{kv} KV" if kv == kv_v else f"K:{kv}/V:{kv_v} KV")
        if data.get("draft_enabled", True):
            dq = data.get("draft_quant", "Q8_0")
            dt = data.get("draft_tokens", 3)
            bits.append(f"{dq} DFlash2-{dt}")
        if data.get("vision_mode") and data.get("vision_mode") != "off":
            bits.append(f"{str(data['vision_mode']).upper()} vision")
        bits.append("persistent" if data.get("persistent_cache") else "ephemeral")
    else:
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
        elif data.get("environment", {}).get("STRATA_HC_Q8_TC") == "1":
            bits.append("Q8-TC-HC")
        if data.get("environment", {}).get("STRATA_DF2_HEAD") == "native":
            bits.append("native-df2-head")
        if not replicas or replicas == 1:
            bits.append("persistent" if data.get("persistent_cache") else "ephemeral")
    return {
        "name": profile_path.stem,
        "path": str(profile_path),
        "persistent": bool(data.get("persistent_cache")),
        "summary": " · ".join(bits),
        "data": data,
    }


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
    engine = str(meta.get("engine") or "strata")
    if engine not in SUPPORTED_ENGINES:
        raise ValueError(f"{meta_path} unsupported engine {engine!r} (expected one of {SUPPORTED_ENGINES})")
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
    profiles = [describe_profile(p, repo_root, engine=engine) for p in profile_files]
    default_profile = meta["default_profile"]
    names = [p["name"] for p in profiles]
    if default_profile not in names:
        raise ValueError(f"Route {meta['id']} default_profile {default_profile!r} not found in profiles/")
    profiles.sort(key=lambda item: (0 if item["name"] == default_profile else 1, item["name"]))
    default_gpus = meta.get("default_gpu_devices") or ",".join(str(i) for i in range(min_gpus))
    custom_manifest = route_dir / "upstream.json"
    default_geometry = "llama_cpp" if engine == "llama-cpp" else "flash_next"
    return {
        **meta,
        "engine": engine,
        "geometry": str(meta.get("geometry") or default_geometry),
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
    """Preview simple assignments without executing shell config during discovery."""
    config = os.environ.get("CONFIG_FILE") or "config.env"
    base = root if "/" in config else Path(route["dir"])
    route_env = read_env_file(base / config)
    for key in ("PROFILE", "GPU_DEVICES", "HOST", "PORT", "VISION_MODE", "VISION_DEVICE",
                "SERVED_NAME", "MAX_CONTEXT", "CONTEXT", "VRAM_RESERVE_MIB"):
        if key in os.environ:
            route_env[key] = os.environ[key]
    profile = route_env.get("PROFILE") or route["default_profile"]
    default_prof_data = next((p["data"] for p in route["profiles"] if p["name"] == profile),
                             route["profiles"][0]["data"])
    if route.get("engine") == "llama-cpp":
        default_port = "3847"
        default_vision = str(default_prof_data.get("vision_mode", "gpu"))
        default_served = str(default_prof_data.get("served_name", "qwen3.8-27b-llamacpp"))
        vision_val = route_env.get("VISION_MODE") or route_env.get("VISION_DEVICE") or default_vision
        ctx_val = route_env.get("MAX_CONTEXT") or route_env.get("CONTEXT") or str(default_prof_data.get("context", 262144))
        vram_res = "n/a"
    else:
        default_port = "3893"
        default_served = (
            "qwen4-35b-a3b-q8-0"
            if route.get("geometry") == "q4_lite"
            else "orcarouter-qwen3.8-flash-next-q4-k-m"
        )
        vision_val = route_env.get("VISION_MODE") or "off"
        ctx_val = route_env.get("MAX_CONTEXT") or str(default_prof_data.get("context", 262144))
        vram_res = route_env.get("VRAM_RESERVE_MIB") or "auto"
    return {
        "PROFILE": profile,
        "GPU_DEVICES": route_env.get("GPU_DEVICES") or route["default_gpu_devices"],
        "HOST": route_env.get("HOST") or "127.0.0.1",
        "PORT": route_env.get("PORT") or default_port,
        "VISION_MODE": vision_val,
        "SERVED_NAME": route_env.get("SERVED_NAME") or default_served,
        "MAX_CONTEXT": ctx_val,
        "VRAM_RESERVE_MIB": vram_res,
    }


def build_status(root: Path) -> dict[str, bool]:
    """Check whether shared engine and vision binaries exist."""
    strata_fn = (root / "build/strata/sm75/strata").is_file()
    strata_q4 = (root / "build/strata/sm75-q4lite/strata").is_file()
    strata_vis = (root / "build/strata/vision-sm75/bin/strata-vision").is_file()
    llama_srv = (root / "build/llama-cpp/sm75-q8-persist/bin/llama-server").is_file()
    llama_muse = (root / "build/llama-cpp/sm75-muse-glimmer/bin/llama-server").is_file()
    return {
        "strata_flash_next_built": strata_fn,
        "strata_q4lite_built": strata_q4,
        "strata_vision_built": strata_vis,
        "llama_cpp_built": llama_srv,
        "llama_cpp_muse_built": llama_muse,
        # Backwards-compatible aliases
        "engine_built": strata_fn,
        "engine_q4lite_built": strata_q4,
        "vision_built": strata_vis,
    }
