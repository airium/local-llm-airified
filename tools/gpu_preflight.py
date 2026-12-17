#!/usr/bin/env python3
"""Pre-start GPU occupancy probe and adaptive --vram-reserve-mib policy."""
from __future__ import annotations

import shutil
import subprocess
from typing import Any

DEDICATED_RESERVE_MIB = 256
DESKTOP_RESERVE_MIB = 700
FALLBACK_RESERVE_MIB = 700
MIN_RESERVE_MIB = 100
IDLE_USED_MAX_MIB = 64
BUSY_ABORT_DEFAULT_MIB = 1536


def _run_nvidia_smi(args: list[str], timeout: float = 5.0) -> tuple[int, str]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return -1, ""
    try:
        done = subprocess.run(
            [exe, *args],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return done.returncode, done.stdout
    except (OSError, subprocess.SubprocessError):
        return -1, ""


def probe_gpus() -> dict[int, dict[str, Any]] | None:
    """Inspect physical GPUs via nvidia-smi (PCI_BUS_ID / nvidia-smi index order).

    Returns `{gpu_index: {"used_mib": int, "total_mib": int, "processes": [...]}}`,
    or `None` when `nvidia-smi` is unavailable or fails.
    """
    rc, out = _run_nvidia_smi(
        ["--query-gpu=index,uuid,memory.used,memory.total", "--format=csv,noheader,nounits"]
    )
    if rc != 0 or not out.strip():
        return None

    gpus: dict[int, dict[str, Any]] = {}
    uuid_to_idx: dict[str, int] = {}
    for raw in out.splitlines():
        parts = [p.strip() for p in raw.split(",")]
        if len(parts) < 4:
            continue
        try:
            idx = int(parts[0])
            uuid = parts[1]
            used_mib = int(float(parts[2]))
            total_mib = int(float(parts[3]))
        except ValueError:
            continue
        gpus[idx] = {
            "index": idx,
            "used_mib": used_mib,
            "total_mib": total_mib,
            "processes": [],
        }
        if uuid:
            uuid_to_idx[uuid] = idx

    if not gpus:
        return None

    # Enrich with compute-app memory usage (PID -> (name, used_mib)) where available.
    compute_apps: dict[tuple[int, int], dict[str, Any]] = {}
    rc_ca, out_ca = _run_nvidia_smi(
        ["--query-compute-apps=gpu_uuid,pid,process_name,used_memory", "--format=csv,noheader,nounits"]
    )
    if rc_ca == 0 and out_ca.strip():
        for raw in out_ca.splitlines():
            parts = [p.strip() for p in raw.split(",")]
            if len(parts) < 4:
                continue
            idx = uuid_to_idx.get(parts[0])
            if idx is None:
                continue
            try:
                pid = int(parts[1])
            except ValueError:
                continue
            name = parts[2].rsplit("/", 1)[-1] or "compute"
            try:
                used = int(float(parts[3]))
            except ValueError:
                used = None
            compute_apps[(idx, pid)] = {"pid": pid, "type": "C", "name": name, "used_mib": used}

    # Query `pmon -c 1` to catch BOTH Compute (C) and Graphics (G, e.g. Xorg/gnome-shell) processes.
    seen_pids: set[tuple[int, int]] = set()
    rc_pm, out_pm = _run_nvidia_smi(["pmon", "-c", "1"])
    if rc_pm == 0 and out_pm.strip():
        for raw in out_pm.splitlines():
            line = raw.strip()
            if not line or line.startswith("#"):
                continue
            cols = line.split()
            if len(cols) < 3:
                continue
            try:
                idx = int(cols[0])
            except ValueError:
                continue
            if idx not in gpus or cols[1] == "-":
                continue
            try:
                pid = int(cols[1])
            except ValueError:
                continue
            ptype = cols[2]
            name = cols[-1] if len(cols) >= 10 else cols[3] if len(cols) >= 4 else "unknown"
            entry = compute_apps.get((idx, pid))
            if entry is not None:
                proc = dict(entry)
                if ptype and ptype != "-":
                    proc["type"] = ptype
            else:
                proc = {"pid": pid, "type": ptype, "name": name, "used_mib": None}
            gpus[idx]["processes"].append(proc)
            seen_pids.add((idx, pid))

    for key, proc in compute_apps.items():
        if key not in seen_pids and key[0] in gpus:
            gpus[key[0]]["processes"].append(proc)

    return gpus


def _format_procs(procs: list[dict[str, Any]]) -> str:
    if not procs:
        return "unattributed allocation"
    bits: list[str] = []
    for p in procs[:4]:
        desc = f"{p['name']}(pid={p['pid']}"
        if p.get("type"):
            desc += f",{p['type']}"
        if p.get("used_mib") is not None:
            desc += f",{p['used_mib']}MiB"
        desc += ")"
        bits.append(desc)
    if len(procs) > 4:
        bits.append(f"+{len(procs) - 4} more")
    return ", ".join(bits)


def evaluate(
    target_gpus: list[int],
    *,
    preflight_mode: str = "auto",
    reserve_spec: str = "auto",
    busy_abort_mib: int = BUSY_ABORT_DEFAULT_MIB,
    snapshot: dict[int, dict[str, Any]] | None = None,
    probe_fn=probe_gpus,
) -> dict[str, Any]:
    """Evaluate GPU occupancy and resolve the effective `--vram-reserve-mib`.

    Returns a structured report suitable for `resolved.json["gpu_preflight"]`:
      - mode: "auto" | "off"
      - reserve_spec: "auto" | "<int>"
      - reserve_mib: resolved integer MiB (>= MIN_RESERVE_MIB)
      - tier: "dedicated" | "shared" | "busy" | "missing" | "off" | "unavailable"
      - blocked: bool (True on busy/missing target GPUs when preflight_mode == "auto")
      - reason: concise human-readable explanation
      - gpus: per-GPU summary dict
    """
    mode = str(preflight_mode or "auto").strip().lower()
    if mode not in ("auto", "off"):
        raise ValueError(f"GPU_PREFLIGHT must be auto or off (got {preflight_mode!r})")

    spec_raw = str(reserve_spec or "auto").strip().lower()
    explicit_reserve: int | None = None
    if spec_raw != "auto":
        try:
            explicit_reserve = int(spec_raw)
        except ValueError:
            raise ValueError(
                f"VRAM_RESERVE_MIB must be 'auto' or an integer >= {MIN_RESERVE_MIB} (got {reserve_spec!r})"
            ) from None
        if explicit_reserve < MIN_RESERVE_MIB:
            raise ValueError(
                f"VRAM_RESERVE_MIB must be >= {MIN_RESERVE_MIB} MiB (got {explicit_reserve}; "
                "below 100 MiB risks CUDA graph/prefill OOM on TP2 GPU 1)"
            )

    if busy_abort_mib < IDLE_USED_MAX_MIB:
        raise ValueError(f"GPU_BUSY_ABORT_MIB must be >= {IDLE_USED_MAX_MIB} (got {busy_abort_mib})")

    ordered_gpus = list(dict.fromkeys(int(g) for g in target_gpus))

    if mode == "off":
        resolved = explicit_reserve if explicit_reserve is not None else FALLBACK_RESERVE_MIB
        return {
            "mode": "off",
            "reserve_spec": spec_raw,
            "reserve_mib": resolved,
            "busy_abort_mib": busy_abort_mib,
            "tier": "off",
            "blocked": False,
            "reason": f"GPU preflight disabled; using --vram-reserve-mib {resolved}",
            "gpus": {},
        }

    data = snapshot if snapshot is not None else probe_fn()
    if data is None:
        resolved = explicit_reserve if explicit_reserve is not None else FALLBACK_RESERVE_MIB
        return {
            "mode": "auto",
            "reserve_spec": spec_raw,
            "reserve_mib": resolved,
            "busy_abort_mib": busy_abort_mib,
            "tier": "unavailable",
            "blocked": False,
            "reason": f"nvidia-smi unavailable; keeping conservative --vram-reserve-mib {resolved}",
            "gpus": {},
        }

    per_gpu: dict[str, dict[str, Any]] = {}
    missing: list[int] = []
    busy_msgs: list[str] = []
    shared_msgs: list[str] = []

    for idx in ordered_gpus:
        info = data.get(idx)
        if info is None:
            missing.append(idx)
            per_gpu[str(idx)] = {"tier": "missing"}
            continue
        used = int(info["used_mib"])
        total = int(info["total_mib"])
        procs = list(info.get("processes") or [])
        if used > busy_abort_mib:
            gtier = "busy"
            busy_msgs.append(f"GPU {idx}: {used}/{total} MiB used ({_format_procs(procs)})")
        elif used > IDLE_USED_MAX_MIB or procs:
            gtier = "shared"
            shared_msgs.append(f"GPU {idx}: {used}/{total} MiB ({_format_procs(procs)})")
        else:
            gtier = "dedicated"
        per_gpu[str(idx)] = {
            "tier": gtier,
            "used_mib": used,
            "total_mib": total,
            "processes": procs,
        }

    if missing:
        resolved = explicit_reserve if explicit_reserve is not None else FALLBACK_RESERVE_MIB
        return {
            "mode": "auto",
            "reserve_spec": spec_raw,
            "reserve_mib": resolved,
            "busy_abort_mib": busy_abort_mib,
            "tier": "missing",
            "blocked": True,
            "reason": (
                f"Target GPU(s) {missing} not reported by nvidia-smi "
                f"(available: {sorted(data.keys())}); check GPU_DEVICES or set GPU_PREFLIGHT=off"
            ),
            "gpus": per_gpu,
        }

    if busy_msgs:
        resolved = explicit_reserve if explicit_reserve is not None else DESKTOP_RESERVE_MIB
        return {
            "mode": "auto",
            "reserve_spec": spec_raw,
            "reserve_mib": resolved,
            "busy_abort_mib": busy_abort_mib,
            "tier": "busy",
            "blocked": True,
            "reason": (
                f"GPU VRAM occupancy exceeds {busy_abort_mib} MiB threshold — refusing to start: "
                + "; ".join(busy_msgs)
                + " (free the GPU(s), choose idle --gpu indices, or set GPU_PREFLIGHT=off / GPU_BUSY_ABORT_MIB to override)"
            ),
            "gpus": per_gpu,
        }

    if shared_msgs:
        resolved = explicit_reserve if explicit_reserve is not None else DESKTOP_RESERVE_MIB
        return {
            "mode": "auto",
            "reserve_spec": spec_raw,
            "reserve_mib": resolved,
            "busy_abort_mib": busy_abort_mib,
            "tier": "shared",
            "blocked": False,
            "reason": (
                f"Light GPU occupancy detected ({'; '.join(shared_msgs)}); "
                f"using --vram-reserve-mib {resolved}"
            ),
            "gpus": per_gpu,
        }

    resolved = explicit_reserve if explicit_reserve is not None else DEDICATED_RESERVE_MIB
    return {
        "mode": "auto",
        "reserve_spec": spec_raw,
        "reserve_mib": resolved,
        "busy_abort_mib": busy_abort_mib,
        "tier": "dedicated",
        "blocked": False,
        "reason": f"All target GPUs ({','.join(str(g) for g in ordered_gpus)}) dedicated/idle; using --vram-reserve-mib {resolved}",
        "gpus": per_gpu,
    }
