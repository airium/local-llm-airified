#!/usr/bin/env python3
"""Resolve one portable route profile plus explicit host environment into Strata JSON."""
import json
import importlib.util
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = ROOT / "tools"
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from source_config import load_manifest, source_dir, terminal_dir
try:
    import gpu_preflight
except ImportError:
    gpu_preflight = None

DEFAULT_ROUTE = "qwen3.8fn-sm75-2gpu-tp2-strata"
MIN_CONTEXT = 4096
MODEL_MAX_CONTEXT = {"flash_next": 262144, "q4_lite": 1048576}
_, selected_manifest = load_manifest(engine="strata")
SOURCE = terminal_dir(source_dir(selected_manifest, engine="strata"))


def path(name, default):
    p = Path(os.environ.get(name) or default).expanduser()
    return str((ROOT / p).resolve() if not p.is_absolute() else p)


def model_path(name, default, model_root: Path):
    raw = os.environ.get(name)
    raw = raw.strip() if raw is not None else ""
    if not raw:
        raw = default
    p = Path(raw).expanduser()
    if p.is_absolute():
        return str(p.resolve())
    if raw.startswith(("./", "../", "runtime/")):
        return str((ROOT / p).resolve())
    under_models = (model_root / p).resolve()
    under_root = (ROOT / p).resolve()
    if under_models.exists() or not under_root.exists():
        return str(under_models)
    return str(under_root)


def integer(name, default, minimum=1):
    try:
        value = int(os.environ.get(name, str(default)))
    except ValueError:
        raise SystemExit(f"{name} must be an integer >= {minimum}") from None
    if value < minimum:
        raise SystemExit(f"{name} must be an integer >= {minimum}")
    return value


def resolve_route_context():
    if os.environ.get("ROUTE_DIR"):
        rdir = Path(os.environ["ROUTE_DIR"]).expanduser()
        rdir = (ROOT / rdir).resolve() if not rdir.is_absolute() else rdir.resolve()
        pdir = rdir / "profiles"
    elif (ROOT / "profiles").is_dir():
        rdir = None
        pdir = ROOT / "profiles"
    else:
        rdir = ROOT / "routes" / DEFAULT_ROUTE
        pdir = rdir / "profiles"
    meta = None
    if rdir is not None and (rdir / "route.json").is_file():
        meta = json.loads((rdir / "route.json").read_text())
    return rdir, pdir, meta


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


route_dir, profiles_dir, route_meta = resolve_route_context()
default_profile = (route_meta or {}).get(
    "default_profile",
    "q4km-int8kv-256k-dflash2-sm75-tp2-16k-hcnative-persistent",
)
profile_name = os.environ.get("PROFILE") or default_profile
if "/" in profile_name or "\\" in profile_name:
    raise SystemExit("PROFILE must name a file in profiles/")
profile_path = profiles_dir / (profile_name + ".json")
if not profile_path.is_file():
    raise SystemExit(f"Profile not found: {profile_path}")
profile = load_profile_json(profile_path, ROOT)
geometry = str(profile.get("geometry") or (route_meta or {}).get("geometry") or "flash_next")
if geometry not in ("flash_next", "q4_lite"):
    raise SystemExit(f"Unsupported profile geometry: {geometry!r}")
model_root = Path(path("MODEL_ROOT", "../models"))
if geometry == "q4_lite":
    default_model = "runtime/models/qwen4-35b-a3b-q8_0-trunk40.gguf"
    default_ple = str(model_root / "unsloth/Qwen4-35B-A3B-GGUF/Q8_0/Qwen4-35B-A3B-Q8_0-00002-of-00002.gguf")
    default_pack = "runtime/packs/qwen4-35b-q8_0"
    default_draft = "runtime/dflash2/qwen4-35b-a3b-radixark-dflash2.q4_0-selq4.pack"
    default_mtp = "runtime/mtp/qwen4-35b-unsloth-q4_k-native"
    default_engine = "build/strata/sm75-q4lite/strata"
    default_profile_bin = str(SOURCE / "data/qwen4_strp_ranks.bin")
    default_served_name = "qwen4-35b-a3b-q8-0"
    default_mmproj = str(model_root / "unsloth/Qwen4-35B-A3B-GGUF/mmproj-F16.gguf")
else:
    default_model = str(model_root / "orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF/Qwen3.8-Flash-Next-Uncensored-Q4_K_M-00001-of-00003.gguf")
    default_ple = None
    default_pack = "runtime/packs/orca-q4_k_m"
    default_draft = "runtime/dflash2/qwen3.8-flash-next-dflash2.strata1.q4_0-selq4.pack"
    default_mtp = "runtime/mtp/orca-q4_k_m"
    default_engine = "build/strata/sm75/strata"
    default_profile_bin = str(SOURCE / "data/expert-profile.bin")
    default_served_name = "orcarouter-qwen3.8-flash-next-q4-k-m"
    default_mmproj = None
first = model_path("TARGET_MODEL", default_model, model_root)
ple_gguf = model_path("PLE_GGUF", default_ple if default_ple is not None else first, model_root)
pack = path("PACK_DIR", default_pack)
draft = path("DRAFT_PACK", default_draft)
mtp_dir = path("MTP_DIR", default_mtp)
engine = path("SERVER_BIN", default_engine)
default_runtime = f"runtime/routes/{route_meta['id']}" if route_meta else "runtime"
runtime = Path(path("RUNTIME_DIR", default_runtime))
runtime.mkdir(parents=True, exist_ok=True)
env = {"CUDA_DEVICE_ORDER": "PCI_BUS_ID", "LD_LIBRARY_PATH": path("ENGINE_LIBRARY_PATH", str(Path(engine).parent))}
env.update(profile.get("environment", {}))
for key in [
    "STRATA_SM75_PERF", "STRATA_BF16_TC", "STRATA_BF16_TC_SCOPE",
    "STRATA_BF16_TC_WIDE_X", "STRATA_BF16_F32", "STRATA_BF16_F32_SCOPE", "STRATA_XN_F16",
    "STRATA_EXPERT_V2K", "STRATA_EXPERT_V2K_Q50", "STRATA_PF_HC_REGION",
    "STRATA_TSUM", "STRATA_PA_V2T", "STRATA_AUX_CPUS", "STRATA_HOST_CORE", "STRATA_POOL_CORES",
    "STRATA_MANIFEST", "STRATA_NUMA_SPLIT", "STRATA_POOL_SUMMARY",
    "STRATA_FUSE_CONVAB", "STRATA_FUSE_HITS", "STRATA_SM75_HEAD_PF",
    "STRATA_HC_NATIVE", "STRATA_HC_NATIVE_NO_BF16", "STRATA_HC_Q8", "STRATA_HC_Q8_TC",
    "STRATA_NATIVE_DENSE_ARENA", "STRATA_Q8_INPLACE", "STRATA_Q8_INPLACE_MIN_OUT",
    "STRATA_DENSE_I8_TC", "STRATA_DENSE_I8_TC_MIN_T", "STRATA_GU_NT512", "STRATA_DF2_HEAD",
    "STRATA_QFUSE",
    "STRATA_ADAPT_LAG", "STRATA_ATTN_DAILY", "STRATA_B6_MMVQ_ROWS",
    "STRATA_DEQUANT_SIDE", "STRATA_DF_PLE", "STRATA_EXP_MODE",
    "STRATA_FUSE_DECODE", "STRATA_FUSE_WAIT", "STRATA_GDN_CONVL2",
    "STRATA_GDN_SPLIT", "STRATA_GDN_TC", "STRATA_GR_UP75", "STRATA_GU_SWIGLU",
    "STRATA_HC_UPMIX", "STRATA_LFUSE", "STRATA_PEER_HEAD_SPLIT",
    "STRATA_PF_FUSE_COMBINE_WRITE", "STRATA_PF_FUSE_INJECT", "STRATA_PF_SG_DOT",
    "STRATA_PLE_COMPACT", "STRATA_PLE_COPY_STREAM", "STRATA_PREFILL_RING",
    "STRATA_Q80_ROWS1", "STRATA_QSA_ROWS", "STRATA_SCORES_HALVE",
    "STRATA_SCORES_THREAD", "STRATA_SELECT_SIMT", "STRATA_SH_STREAM",
    "STRATA_SIDE_MIXER", "STRATA_TOPK_REG_MIN_BLOCKS", "STRATA_TOPK_SAMPLE",
    "STRATA_VERIFY_DEVICE_HITS", "STRATA_SESSION_ALL_CHECKPOINTS", "STRATA_SESSION_VERIFY",
    "STRATA_KV_GROW", "STRATA_KV_GROW_INIT", "STRATA_KV_GROW_STEP",
]:
    if key in os.environ:
        env[key] = os.environ[key]
args = ["--pack", pack, "--native", first]
native_dense_gguf = profile.get("native_dense_gguf", geometry == "q4_lite")
if not isinstance(native_dense_gguf, bool):
    raise SystemExit("profile native_dense_gguf must be a boolean")
if native_dense_gguf:
    args.extend(["--native-dense-gguf", first])
max_allowed_context = MODEL_MAX_CONTEXT[geometry]
context_raw = os.environ.get("MAX_CONTEXT", "").strip()
if context_raw:
    try:
        context_len = int(context_raw)
    except ValueError:
        raise SystemExit(
            f"MAX_CONTEXT must be an integer in [{MIN_CONTEXT}, {max_allowed_context}] (got {context_raw!r})"
        ) from None
else:
    context_len = int(profile["context"])
if context_len < MIN_CONTEXT or context_len > max_allowed_context:
    raise SystemExit(
        f"MAX_CONTEXT must be between {MIN_CONTEXT} and {max_allowed_context} for geometry {geometry!r} (got {context_len})"
    )
if context_len % 256 != 0:
    raise SystemExit(f"MAX_CONTEXT must be a multiple of 256 (got {context_len})")
args.extend([
    "--ple-gguf", ple_gguf,
    "--expert-profile", default_profile_bin, "--expert-cache", "auto",
    "--prefill", str(profile["prefill"]), "--spec", str(profile["spec"]),
    "--spec-min-p", str(profile["spec_min_p"]), "--max-context", str(context_len),
    "--kv", profile["kv"], "--prompt-cache", str(profile["prompt_cache"]),
    "--prompt-cache-every", str(profile.get("prompt_cache_every", 0)), "--conversation-cache-mib", "0",
])
drafter = str(profile.get("drafter", "dflash2")).lower()
if drafter not in ("dflash2", "mtp", "auto", "none"):
    raise SystemExit(f"profile drafter must be dflash2, mtp, auto or none (got {drafter!r})")
if drafter == "dflash2":
    args.extend([
        "--draft", "dflash2",
        "--draft-model", draft, "--draft-fallback", "none",
        "--mtp-draft-vocab", str(SOURCE / "data/draft_vocab.bin"),
        "--draft-conf", str(profile["draft_conf"]),
    ])
    if profile.get("draft_tap"):
        args.extend(["--draft-tap", str(profile["draft_tap"])])
elif drafter == "mtp":
    args.extend([
        "--mtp", mtp_dir,
        "--mtp-draft-vocab", str(SOURCE / "data/draft_vocab.bin"),
    ])
elif drafter == "auto":
    args.extend([
        "--draft", "auto",
        "--draft-model", draft,
        "--mtp", mtp_dir,
        "--mtp-draft-vocab", str(SOURCE / "data/draft_vocab.bin"),
        "--draft-conf", str(profile["draft_conf"]),
    ])
    if profile.get("draft_tap"):
        args.extend(["--draft-tap", str(profile["draft_tap"])])
if profile.get("spec_long_ctx"):
    args.extend(["--spec-long-ctx", str(profile["spec_long_ctx"])])
trim_weights = profile.get("trim_stage_weights", False)
if not isinstance(trim_weights, bool):
    raise SystemExit("profile trim_stage_weights must be a boolean")
if trim_weights:
    args.append("--trim-stage-weights")
if profile.get("prompt_cache_tail"):
    args.append("--prompt-cache-tail")
if profile.get("ple_io"):
    args.extend(["--ple-io", str(profile["ple_io"])])
kv_grow = profile.get("kv_grow", False)
if not isinstance(kv_grow, bool):
    raise SystemExit("profile kv_grow must be a boolean")
has_tp = "tp" in profile
has_split = "layer_split" in profile
if has_tp and has_split:
    raise SystemExit("profile cannot set both tp and layer_split")
if has_tp:
    tp = profile["tp"]
    if isinstance(tp, bool) or not isinstance(tp, int) or tp < 1:
        raise SystemExit("profile tp must be an integer >= 1")
    if tp > 1:
        args.extend(["--tp", str(tp)])
elif not has_split:
    raise SystemExit("profile must set tp or layer_split")
if kv_grow:
    if has_split or (has_tp and profile["tp"] > 1):
        raise SystemExit("profile kv_grow requires single-GPU replicas (tp=1, no layer_split)")
    args.append("--kv-grow")
replicas_raw = profile.get("replicas", 1)
if replicas_raw != "auto" and (isinstance(replicas_raw, bool) or not isinstance(replicas_raw, int) or replicas_raw < 1):
    raise SystemExit("profile replicas must be 'auto' or an integer >= 1")
default_gpus = (route_meta or {}).get("default_gpu_devices", "2,3")
gpu_raw = os.environ.get("GPU_DEVICES") or default_gpus
try:
    gpu_list = [int(x.strip()) for x in gpu_raw.split(",") if x.strip()]
except ValueError:
    raise SystemExit(f"GPU_DEVICES must be a comma-separated list of GPU indices (got {gpu_raw!r})") from None
if not gpu_list:
    raise SystemExit("GPU_DEVICES must list at least one GPU index")
if replicas_raw == "auto":
    if not has_tp:
        raise SystemExit("profile replicas='auto' requires tp (not layer_split)")
    tp_val = profile["tp"]
    if len(gpu_list) % tp_val != 0 or len(gpu_list) // tp_val < 2:
        raise SystemExit(
            f"profile requires at least 2 replicas (a multiple of tp={tp_val}, >= {tp_val * 2} GPU(s)), got GPU_DEVICES={gpu_raw!r}"
        )
    replicas = len(gpu_list) // tp_val
else:
    replicas = replicas_raw
    if has_tp:
        expected_gpus = profile["tp"] * replicas
        if len(gpu_list) != expected_gpus:
            raise SystemExit(
                f"profile requires {expected_gpus} GPU(s) (replicas={replicas}, tp={profile['tp']}), got GPU_DEVICES={gpu_raw!r}"
            )
if replicas > 1 and len(set(gpu_list)) != len(gpu_list):
    raise SystemExit(f"GPU_DEVICES cannot contain duplicate GPU indices for multi-replica mode (got {gpu_raw!r})")
if profile.get("persistent_cache") and replicas > 1:
    raise SystemExit("profile persistent_cache is not supported with multi-replica data parallelism")
if profile.get("persistent_cache"):
    cache_root = path("PERSISTENT_CACHE_DIR", "../strata-kv-caches")
    env.update(STRATA_PERSISTENT_CACHE_DIR=cache_root,
               STRATA_PERSISTENT_CACHE_GIB=os.environ.get("PERSISTENT_CACHE_GIB", "64"),
               STRATA_PERSISTENT_CACHE_MIN_TOKENS=os.environ.get("PERSISTENT_CACHE_MIN_TOKENS", "1024"))
cfg = {"exe": engine, "args": args, "cwd": str(SOURCE), "tokenizer": str(Path(pack) / "tokenizer"),
       "model_name": os.environ.get("SERVED_NAME", default_served_name),
       "gpu": gpu_list, "gpu_order": "as_given",
       "parallel": 1, "host": os.environ.get("HOST", "127.0.0.1"),
       "port": int(os.environ.get("PORT", "3893")), "fit_max_tokens": False, "env": env,
       "log": str(runtime / (profile_name + ".engine.log"))}
if replicas > 1:
    per_replica = len(gpu_list) // replicas
    host_cores_raw = os.environ.get("REPLICA_HOST_CORES", "").strip()
    host_cores = [x.strip() for x in host_cores_raw.split(",") if x.strip()] if host_cores_raw else []
    if host_cores and len(host_cores) != replicas:
        raise SystemExit(f"REPLICA_HOST_CORES must list {replicas} values (got {host_cores_raw!r})")
    rep_entries = []
    for i in range(replicas):
        entry = {"gpus": gpu_list[i * per_replica:(i + 1) * per_replica]}
        if host_cores:
            entry["args"] = ["--host-core", host_cores[i]]
        rep_entries.append(entry)
    cfg["replicas"] = rep_entries
    if "replica_shared_arena" in profile:
        cfg["replica_shared_arena"] = bool(profile["replica_shared_arena"])
    if "replica_cpus" in profile:
        cfg["replica_cpus"] = bool(profile["replica_cpus"])
    if "replica_cpu_stripe" in profile:
        cfg["replica_cpu_stripe"] = bool(profile["replica_cpu_stripe"])
if has_split:
    cfg["layer_split"] = profile["layer_split"]
if "drafting" in profile:
    cfg["drafting"] = profile["drafting"]
elif has_tp and profile["tp"] > 1:
    cfg["drafting"] = "manual"
cpu_mode = os.environ.get("CPU_NUMA_POLICY", "auto").lower()
if cpu_mode not in ("auto", "off"):
    raise SystemExit("CPU_NUMA_POLICY must be auto or off")
cpu_module = SOURCE / "serve/numa_lifecycle.py"
env["AIRIFIED_NPS4_GUARD"] = "0"
if cpu_module.is_file():
    spec = importlib.util.spec_from_file_location("airified_cpu_policy", cpu_module)
    cpu_policy = importlib.util.module_from_spec(spec); spec.loader.exec_module(cpu_policy)
    report = cpu_policy.configuration(engine, env, cpu_mode, str(runtime / "numa-lifecycle"))
    if report["enabled"]:
        env.update(STRATA_NUMA_SPLIT="4", AIRIFIED_NPS4_GUARD="1",
                   AIRIFIED_NPS4_STATE_DIR=str(runtime / "numa-lifecycle"))
    cfg["cpu_numa_policy"] = report
else:
    cfg["cpu_numa_policy"] = {"mode": cpu_mode, "enabled": False, "reason": "selected source lacks managed NUMA lifecycle support"}
if profile.get("persistent_cache"):
    cfg["slot_save_path"] = str(Path(cache_root) / "sessions")
vision_mode = os.environ.get("VISION_MODE", "off").lower()
if vision_mode not in ("off", "cpu", "gpu"):
    raise SystemExit("VISION_MODE must be off, cpu or gpu")
if vision_mode != "off":
    vision_bin = path("VISION_BIN", "build/strata/vision-sm75/bin/strata-vision")
    projector = model_path("MMPROJ", default_mmproj if default_mmproj is not None else str(Path(first).parent / "mmproj-Qwen3.8-Flash-Next-Uncensored-F16.gguf"), model_root)
    # auto: the per-image budget follows the reader's device (CPU encoding cost grows steeply with size)
    cap = os.environ.get("VISION_MAX_TOKENS", "auto").strip().lower() or "auto"
    limit = (4096 if vision_mode == "gpu" else 1024) if cap == "auto" else integer("VISION_MAX_TOKENS", 1024)
    threads = integer("VISION_THREADS", 16)
    cfg["vision"] = {"exe": vision_bin, "mmproj": projector, "model": first,
                     "gpu": vision_mode == "gpu", "max_tokens": limit, "threads": threads,
                     "elastic": False}
    args.append("--vision")
    toolkit = Path(path("CUDA_TOOLKIT", "/usr/local/cuda-13.4"))
    libraries = path("VISION_LIBRARY_PATH", str(toolkit / "lib64"))
    env["LD_LIBRARY_PATH"] += os.pathsep + libraries
    if vision_mode == "gpu":
        cfg["vision"]["cuda_device"] = integer("VISION_CUDA_DEVICE", cfg["gpu"][0], minimum=0)
        cfg["vision"]["cpu_exe"] = vision_bin
preflight_mode = os.environ.get("GPU_PREFLIGHT", "auto").strip().lower() or "auto"
reserve_raw = os.environ.get("VRAM_RESERVE_MIB", "").strip()
if not reserve_raw and vision_mode == "gpu" and os.environ.get("VISION_VRAM_RESERVE_MIB", "").strip():
    reserve_raw = os.environ["VISION_VRAM_RESERVE_MIB"].strip()
if not reserve_raw:
    reserve_raw = "auto"
busy_abort_mib = integer("GPU_BUSY_ABORT_MIB", 1536, minimum=64)
target_gpus = list(gpu_list)
if vision_mode == "gpu" and cfg["vision"]["cuda_device"] not in target_gpus:
    target_gpus.append(cfg["vision"]["cuda_device"])
if gpu_preflight is not None:
    try:
        gpu_report = gpu_preflight.evaluate(
            target_gpus,
            preflight_mode=preflight_mode,
            reserve_spec=reserve_raw,
            busy_abort_mib=busy_abort_mib,
        )
    except ValueError as exc:
        raise SystemExit(str(exc)) from None
else:
    if reserve_raw.lower() == "auto":
        fallback_mib = 700
    else:
        fallback_mib = integer("VRAM_RESERVE_MIB", 700, minimum=100)
    gpu_report = {
        "mode": preflight_mode,
        "reserve_spec": reserve_raw.lower(),
        "reserve_mib": fallback_mib,
        "busy_abort_mib": busy_abort_mib,
        "tier": "unavailable",
        "blocked": False,
        "reason": f"gpu_preflight helper absent; using --vram-reserve-mib {fallback_mib}",
        "gpus": {},
    }
cfg["gpu_preflight"] = gpu_report
args.extend(["--vram-reserve-mib", str(gpu_report["reserve_mib"])])
if "--check" in sys.argv:
    if gpu_report.get("blocked"):
        raise SystemExit(gpu_report["reason"])
    if gpu_report.get("tier") == "shared":
        print(f"[local-llm-airified] {gpu_report['reason']}", file=sys.stderr)
    req_paths = [engine, first, ple_gguf, pack, cfg["tokenizer"], *env["LD_LIBRARY_PATH"].split(os.pathsep), str(SOURCE / "serve/server.py")]
    if drafter in ("dflash2", "auto"):
        req_paths.append(draft)
    if drafter in ("mtp", "auto"):
        req_paths.append(mtp_dir)
    for p in req_paths:
        if not Path(p).exists(): raise SystemExit("Missing runtime input: " + p)
    if vision_mode != "off":
        for p in [vision_bin, projector, libraries]:
            if not Path(p).exists(): raise SystemExit("Missing vision input: " + p)
print(json.dumps(cfg, indent=2))
