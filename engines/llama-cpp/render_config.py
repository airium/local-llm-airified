#!/usr/bin/env python3
"""Resolve one portable llama.cpp route profile plus host overrides into a launch plan."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

try:
    import gpu_preflight
except ImportError:
    gpu_preflight = None

try:
    import gguf_preflight
except ImportError:
    gguf_preflight = None

DEFAULT_ROUTE = "qwen3.8-27b-sm75-2gpu-tp2-llamacpp"
MIN_CONTEXT = 4096


def resolve_path(name: str, default: str) -> str:
    raw = os.environ.get(name) or default
    p = Path(raw).expanduser()
    return str((ROOT / p).resolve() if not p.is_absolute() else p)


def resolve_model_path(name: str, default_subpath: str, model_root: Path, *, placeholders: dict[str, str] | None = None) -> str:
    """Resolve model GGUF path: bare subpaths resolve under MODEL_ROOT; absolute/./../runtime/ resolve as explicit."""
    raw = os.environ.get(name)
    raw = raw.strip() if raw is not None else ""
    if not raw:
        raw = default_subpath
    if not raw:
        return ""
    if placeholders:
        for k, v in placeholders.items():
            raw = raw.replace(k, v)
    p = Path(raw).expanduser()
    # Keep the last path component: split GGUFs may be symlinks to
    # unnumbered blob files. Both preflight and llama.cpp need the shard name.
    if p.is_absolute():
        return str(p)
    under_root = (ROOT / p.parent).resolve() / p.name
    if raw.startswith(("./", "../", "runtime/")):
        return str(under_root)
    under_models = (model_root / p.parent).resolve() / p.name
    if under_models.exists() or not under_root.exists():
        return str(under_models)
    return str(under_root)


def parse_int(name: str, raw: str | int, minimum: int = 0) -> int:
    try:
        val = int(str(raw).strip())
    except ValueError:
        raise SystemExit(f"{name} must be an integer >= {minimum} (got {raw!r})") from None
    if val < minimum:
        raise SystemExit(f"{name} must be an integer >= {minimum} (got {val})")
    return val


def parse_bool_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    low = raw.strip().lower()
    if low in ("1", "true", "yes", "on"):
        return True
    if low in ("0", "false", "no", "off"):
        return False
    raise SystemExit(f"{name} must be 0 or 1 (got {raw!r})")


def load_profile_json(profile_path: Path, root: Path, _seen: set[Path] | None = None) -> dict:
    resolved = profile_path.resolve()
    seen = set(_seen or ())
    if resolved in seen:
        raise SystemExit(f"Cyclic profile extends: {resolved}")
    seen.add(resolved)
    data = json.loads(resolved.read_text(encoding="utf-8"))
    parent_ref = data.pop("extends", None)
    if not parent_ref:
        return data
    parent_path = (root / parent_ref).resolve() if not Path(parent_ref).is_absolute() else Path(parent_ref).resolve()
    try:
        parent_path.relative_to(root.resolve())
    except ValueError:
        raise SystemExit(f"Profile extends must stay within repository root: {parent_ref!r}") from None
    if not parent_path.is_file():
        raise SystemExit(f"Base preset not found: {parent_path}")
    base = load_profile_json(parent_path, root, seen)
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


def detect_nccl_lib_dir() -> str | None:
    nccl_root = os.environ.get("NCCL_ROOT", "").strip()
    if nccl_root:
        cand = Path(nccl_root).expanduser() / "lib"
        if cand.is_dir():
            return str(cand.resolve())
    try:
        import nvidia.nccl  # type: ignore
        cand = Path(next(iter(nvidia.nccl.__path__))) / "lib"
        if cand.is_dir():
            return str(cand.resolve())
    except Exception:
        pass
    return None


def resolve_route_context() -> tuple[Path, Path, dict | None]:
    if os.environ.get("ROUTE_DIR"):
        rdir = Path(os.environ["ROUTE_DIR"]).expanduser()
        rdir = (ROOT / rdir).resolve() if not rdir.is_absolute() else rdir.resolve()
    else:
        rdir = ROOT / "routes" / DEFAULT_ROUTE
    pdir = rdir / "profiles"
    meta = json.loads((rdir / "route.json").read_text(encoding="utf-8")) if (rdir / "route.json").is_file() else None
    return rdir, pdir, meta


def main() -> None:
    route_dir, profiles_dir, route_meta = resolve_route_context()
    default_profile = (route_meta or {}).get(
        "default_profile",
        "tp-q8kv-262144-q8draft-sharedhead-gpuvision-u1024",
    )
    profile_name = os.environ.get("PROFILE") or default_profile
    if "/" in profile_name or "\\" in profile_name:
        raise SystemExit("PROFILE must name a file in profiles/")
    profile_path = profiles_dir / f"{profile_name}.json"
    if not profile_path.is_file():
        raise SystemExit(f"Profile not found: {profile_path}")
    profile = load_profile_json(profile_path, ROOT)

    model_root = Path(resolve_path("MODEL_ROOT", "../models"))
    server_build = str(profile.get("server_build", "build/llama-cpp/sm75-q8-persist"))
    server_bin = resolve_path("SERVER_BIN", str(Path(server_build) / "bin" / "llama-server"))
    target_model = resolve_model_path(
        "TARGET_MODEL",
        str(profile.get("target_model_subpath", "")),
        model_root,
    )
    vision_model = resolve_model_path(
        "VISION_MODEL",
        str(profile.get("vision_model_subpath", "")),
        model_root,
    )
    draft_quant = os.environ.get("DRAFT_QUANT") or str(profile.get("draft_quant", "Q8_0"))
    draft_subpath_tmpl = os.environ.get("DRAFT_MODEL_SUBPATH") or str(profile.get("draft_model_subpath", ""))
    draft_model = resolve_model_path(
        "DRAFT_MODEL",
        draft_subpath_tmpl,
        model_root,
        placeholders={"{DRAFT_QUANT}": draft_quant},
    )

    default_gpus = (route_meta or {}).get("default_gpu_devices", "2,3")
    gpu_raw = (os.environ.get("GPU_DEVICES") or default_gpus).strip()
    try:
        gpu_list = [int(x.strip()) for x in gpu_raw.split(",")]
    except ValueError:
        raise SystemExit(f"GPU_DEVICES must be a comma-separated list of GPU indices (got {gpu_raw!r})") from None
    if any(g < 0 for g in gpu_list):
        raise SystemExit("GPU_DEVICES must list non-negative GPU indices")
    if len(set(gpu_list)) != len(gpu_list):
        raise SystemExit(f"GPU_DEVICES cannot contain duplicate GPU indices (got {gpu_raw!r})")

    expected_gpus = (route_meta or {}).get("gpus")
    if isinstance(expected_gpus, int) and len(gpu_list) != expected_gpus:
        raise SystemExit(f"route requires {expected_gpus} GPU(s), got GPU_DEVICES={gpu_raw!r}")

    max_allowed_context = int(profile.get("max_context") or (route_meta or {}).get("max_context") or 262144)
    ctx_raw = (os.environ.get("MAX_CONTEXT") or os.environ.get("CONTEXT") or "").strip()
    if ctx_raw:
        context_len = parse_int("MAX_CONTEXT", ctx_raw, minimum=1)
    else:
        context_len = int(profile.get("context", 262144))
    if context_len < MIN_CONTEXT or context_len > max_allowed_context:
        raise SystemExit(
            f"MAX_CONTEXT must be between {MIN_CONTEXT} and {max_allowed_context} (got {context_len})"
        )

    host = os.environ.get("HOST") or "127.0.0.1"
    port = parse_int("PORT", os.environ.get("PORT") or "3847", minimum=1)
    served_name = os.environ.get("SERVED_NAME") or str(profile.get("served_name", "qwen3.8-27b-llamacpp"))
    batch = parse_int("BATCH", os.environ.get("BATCH") or profile.get("batch", 2048), minimum=1)
    ubatch = parse_int("UBATCH", os.environ.get("UBATCH") or profile.get("ubatch", 1024), minimum=1)
    cpu_threads = parse_int("CPU_THREADS", os.environ.get("CPU_THREADS") or profile.get("cpu_threads", 16), minimum=1)
    verbosity = parse_int("VERBOSITY", os.environ.get("VERBOSITY") or profile.get("verbosity", 4), minimum=0)
    split_mode = (os.environ.get("SPLIT_MODE") or str(profile.get("split_mode", "tensor"))).strip()
    if split_mode not in ("none", "layer", "row", "tensor"):
        raise SystemExit(f"SPLIT_MODE must be none, layer, row or tensor (got {split_mode!r})")
    tensor_split = (os.environ.get("TENSOR_SPLIT") or str(profile.get("tensor_split", "1,1"))).strip()
    kv_type_k = (os.environ.get("KV_TYPE_K") or str(profile.get("kv_type_k", "q8_0"))).strip()
    kv_type_v = (os.environ.get("KV_TYPE_V") or str(profile.get("kv_type_v", "q8_0"))).strip()
    reasoning = (os.environ.get("REASONING") or str(profile.get("reasoning", "off"))).strip()
    parallel = parse_int("PARALLEL", os.environ.get("PARALLEL") or profile.get("parallel", 1), minimum=1)
    default_kv_unified = bool(profile.get("kv_unified", False)) or parallel > 1
    kv_unified = parse_bool_env("KV_UNIFIED", default_kv_unified)

    vision_mode = (
        os.environ.get("VISION_MODE")
        or os.environ.get("VISION_DEVICE")
        or str(profile.get("vision_mode", "gpu"))
    ).strip().lower()
    if vision_mode not in ("off", "cpu", "gpu"):
        raise SystemExit(f"VISION_MODE must be off, cpu or gpu (got {vision_mode!r})")
    vision_gpu = (os.environ.get("VISION_GPU") or str(profile.get("vision_gpu", "CUDA0"))).strip()
    image_min_tokens = parse_int(
        "IMAGE_MIN_TOKENS",
        os.environ.get("IMAGE_MIN_TOKENS") or profile.get("image_min_tokens", 64),
        minimum=1,
    )
    image_max_tokens = parse_int(
        "IMAGE_MAX_TOKENS",
        os.environ.get("IMAGE_MAX_TOKENS") or profile.get("image_max_tokens", 4096),
        minimum=image_min_tokens,
    )

    draft_enabled = parse_bool_env("DRAFT_ENABLED", bool(profile.get("draft_enabled", True)))
    draft_tokens = parse_int("DRAFT_TOKENS", os.environ.get("DRAFT_TOKENS") or profile.get("draft_tokens", 3), minimum=1)
    draft_ubatch = parse_int("DRAFT_UBATCH", os.environ.get("DRAFT_UBATCH") or profile.get("draft_ubatch", 64), minimum=1)
    draft_device = (os.environ.get("DRAFT_DEVICE") or str(profile.get("draft_device", "CUDA1"))).strip()
    draft_type_k = (os.environ.get("DRAFT_TYPE_K") or str(profile.get("draft_type_k", "f16"))).strip()
    draft_type_v = (os.environ.get("DRAFT_TYPE_V") or str(profile.get("draft_type_v", "f16"))).strip()
    spec_type = (os.environ.get("SPEC_TYPE") or str(profile.get("spec_type", "draft-dflash"))).strip()

    persistent_cache = parse_bool_env("PERSISTENT_CACHE", bool(profile.get("persistent_cache", True)))

    cmd = [
        server_bin,
        "--model", target_model,
        "--alias", served_name,
        "--host", host,
        "--port", str(port),
        "--ctx-size", str(context_len),
        "--parallel", str(parallel),
        "--batch-size", str(batch),
        "--ubatch-size", str(ubatch),
        "--n-gpu-layers", "all",
        "--split-mode", split_mode,
    ]
    if kv_unified:
        cmd.append("--kv-unified")
    if tensor_split and len(gpu_list) > 1:
        cmd.extend(["--tensor-split", tensor_split])
    cmd.extend([
        "--cache-type-k", kv_type_k,
        "--cache-type-v", kv_type_v,
        "--flash-attn", "on",
        "--fit", "off",
        "--no-context-shift",
        "--metrics",
        "--verbosity", str(verbosity),
        "--threads", str(cpu_threads),
        "--threads-batch", str(cpu_threads),
    ])
    if profile.get("jinja", False):
        cmd.append("--jinja")
    if reasoning and reasoning.lower() != "auto":
        cmd.extend(["--reasoning", reasoning])

    target_overrides = os.environ.get("TARGET_TENSOR_OVERRIDES", profile.get("target_tensor_overrides", "")).strip()
    if target_overrides:
        cmd.extend(["--override-tensor", target_overrides])

    if vision_mode != "off":
        cmd.extend([
            "--mmproj", vision_model,
            "--image-min-tokens", str(image_min_tokens),
            "--image-max-tokens", str(image_max_tokens),
        ])
        if vision_mode == "gpu":
            cmd.extend(["--mmproj-offload", "--mmproj-device", vision_gpu])
        else:
            cmd.append("--no-mmproj-offload")

    if draft_enabled:
        draft_model_flag = str(profile.get("draft_model_flag", "--model-draft"))
        cmd.extend([
            draft_model_flag, draft_model,
            "--spec-type", spec_type,
            "--spec-draft-n-max", str(draft_tokens),
            "--spec-draft-p-min", "0",
            "--spec-draft-ngl", "all",
            "--spec-draft-n-ubatch", str(draft_ubatch),
            "--spec-draft-type-k", draft_type_k,
            "--spec-draft-type-v", draft_type_v,
        ])
        if draft_device != "inherit":
            cmd.extend(["--spec-draft-device", draft_device])
        draft_overrides = os.environ.get("DRAFT_TENSOR_OVERRIDES", profile.get("draft_tensor_overrides", "")).strip()
        if draft_overrides:
            cmd.extend(["--spec-draft-override-tensor", draft_overrides])

    kv_cache_dir = None
    if persistent_cache:
        cache_mode = str(profile.get("cache_disk_mode", "airified")).strip().lower()
        default_cache_dir = str(profile.get("kv_cache_dir", "../llama-cpp-kv-caches/prefix-v1"))
        kv_cache_dir = resolve_path("KV_CACHE_DIR", default_cache_dir)
        default_ram = str(profile.get("kv_cache_ram_mib", 512))
        kv_ram = parse_int("KV_CACHE_RAM_MIB", os.environ.get("KV_CACHE_RAM_MIB") or default_ram, minimum=0)
        if cache_mode == "upstream":
            default_max = str(profile.get("kv_cache_max_mib", 32768))
            default_min_tok = str(profile.get("kv_cache_min_tokens", 1024))
            kv_max = parse_int("KV_CACHE_MAX_MIB", os.environ.get("KV_CACHE_MAX_MIB") or default_max, minimum=1)
            kv_min_tok = parse_int("KV_CACHE_MIN_TOKENS", os.environ.get("KV_CACHE_MIN_TOKENS") or default_min_tok, minimum=0)
            cmd.extend([
                "--cache-ram", str(kv_ram),
                "--cache-disk", kv_cache_dir,
                "--cache-disk-max-size", str(kv_max),
                "--cache-disk-min-tokens", str(kv_min_tok),
            ])
        else:
            kv_max = parse_int("KV_CACHE_MAX_MIB", os.environ.get("KV_CACHE_MAX_MIB") or "163840", minimum=1)
            kv_target = parse_int("KV_CACHE_TARGET_MIB", os.environ.get("KV_CACHE_TARGET_MIB") or "131072", minimum=1)
            kv_min_free = parse_int("KV_CACHE_MIN_FREE_MIB", os.environ.get("KV_CACHE_MIN_FREE_MIB") or "16384", minimum=0)
            if kv_target > kv_max:
                raise SystemExit(f"KV_CACHE_TARGET_MIB ({kv_target}) must not exceed KV_CACHE_MAX_MIB ({kv_max})")
            cmd.extend([
                "--slots",
                "--cache-dir", kv_cache_dir,
                "--cache-ram", str(kv_ram),
                "--cache-dir-max", str(kv_max),
                "--cache-dir-target", str(kv_target),
                "--cache-dir-min-free", str(kv_min_free),
            ])

    env: dict[str, str] = {
        "CUDA_VISIBLE_DEVICES": ",".join(str(g) for g in gpu_list),
        "CUDA_DEVICE_ORDER": "PCI_BUS_ID",
    }
    lib_dirs: list[str] = [str(Path(server_bin).parent)]
    nccl_dir = detect_nccl_lib_dir()
    if nccl_dir and nccl_dir not in lib_dirs:
        lib_dirs.append(nccl_dir)
    env["LD_LIBRARY_PATH"] = os.pathsep.join(lib_dirs)

    for k, v in (profile.get("environment") or {}).items():
        env[str(k)] = str(v)
    for k, v in os.environ.items():
        if k in ("GGML_META_ASYNC_BROADCAST", "GGML_META_LAZY_COMM", "LLAMA_DFLASH_MODE_RESERVE", "LLAMA_DFLASH_SWA_PREFILL_SKIP") or k.startswith("GGML_CUDA_SM75_"):
            env[k] = v

    # The SM75 MMVQ kernel switch only instantiates batches up to 8.
    mmvq = env.get("GGML_CUDA_SM75_MMVQ_MAX_N", "")
    if mmvq not in ("", "auto") and not (len(mmvq) == 1 and "0" <= mmvq <= "8"):
        raise SystemExit("GGML_CUDA_SM75_MMVQ_MAX_N must be auto, empty, or 0 through 8")

    preflight_mode = (os.environ.get("GPU_PREFLIGHT") or "auto").strip().lower() or "auto"
    busy_abort_mib = parse_int("GPU_BUSY_ABORT_MIB", os.environ.get("GPU_BUSY_ABORT_MIB") or "1536", minimum=64)
    if gpu_preflight is not None:
        try:
            gpu_report = gpu_preflight.evaluate(
                gpu_list,
                preflight_mode=preflight_mode,
                reserve_spec="auto",
                busy_abort_mib=busy_abort_mib,
            )
        except ValueError as exc:
            raise SystemExit(str(exc)) from None
    else:
        gpu_report = {
            "mode": preflight_mode,
            "tier": "unavailable",
            "blocked": False,
            "reason": "gpu_preflight helper absent",
            "gpus": {},
        }

    cfg = {
        "engine": "llama-cpp",
        "route": (route_meta or {}).get("id", route_dir.name),
        "profile": profile_name,
        "exe": server_bin,
        "command": cmd,
        "environment": env,
        "gpu": gpu_list,
        "host": host,
        "port": port,
        "model_name": served_name,
        "context": context_len,
        "parallel": parallel,
        "kv_unified": kv_unified,
        "vision_mode": vision_mode,
        "persistent_cache": persistent_cache,
        "kv_cache_dir": kv_cache_dir,
        "gpu_preflight": gpu_report,
    }

    if "--check" in sys.argv:
        if gpu_report.get("blocked"):
            raise SystemExit(gpu_report["reason"])
        if gpu_report.get("tier") == "shared":
            print(f"[local-llm-airified] {gpu_report['reason']}", file=sys.stderr)
        req_paths = [server_bin, target_model]
        if vision_mode != "off":
            req_paths.append(vision_model)
        if draft_enabled:
            req_paths.append(draft_model)
        for p in req_paths:
            if not p or not Path(p).is_file():
                raise SystemExit("Missing runtime input: " + str(p))
        if gguf_preflight is not None:
            try:
                advisories = gguf_preflight.validate_gguf_inputs(
                    target_path=Path(target_model),
                    expected_arch=profile.get("expected_arch"),
                    vision_path=Path(vision_model) if vision_mode != "off" else None,
                    draft_path=Path(draft_model) if draft_enabled else None,
                    spec_type=spec_type if draft_enabled else None,
                )
            except (OSError, ValueError) as exc:
                raise SystemExit(str(exc)) from None
            for note in advisories:
                print(f"[local-llm-airified] note: {note}", file=sys.stderr)

    print(json.dumps(cfg, indent=2))


if __name__ == "__main__":
    main()
