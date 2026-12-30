#!/usr/bin/env python3
"""Lightweight stdlib-only GGUF header reader and preflight validator."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import re
import struct

GGML_TYPES: dict[int, str] = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 8: "Q8_0", 9: "Q8_1",
    10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 15: "Q8_K",
    16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS", 19: "IQ1_S", 20: "IQ4_NL",
    21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS", 24: "I8", 25: "I16", 26: "I32", 27: "I64",
    28: "F64", 29: "IQ1_M", 30: "BF16", 34: "TQ1_0", 35: "TQ2_0", 39: "MXFP4", 40: "NVFP4",
}

_SCALAR_SIZES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_SCALAR_FMTS = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}
_SHARD_RE = re.compile(r"^(.*-)(\d{5})-of-(\d{5})(\.gguf)$")


def _read_str(f) -> str:
    raw_len = f.read(8)
    if len(raw_len) < 8:
        raise ValueError("Truncated GGUF string length")
    n = struct.unpack("<Q", raw_len)[0]
    data = f.read(n)
    if len(data) < n:
        raise ValueError("Truncated GGUF string payload")
    return data.decode("utf-8", errors="replace")


def _skip_or_read_val(f, vtype: int, keep: bool):
    if vtype in _SCALAR_SIZES:
        raw = f.read(_SCALAR_SIZES[vtype])
        if len(raw) < _SCALAR_SIZES[vtype]:
            raise ValueError("Truncated GGUF scalar value")
        return struct.unpack(_SCALAR_FMTS[vtype], raw)[0] if keep else None
    if vtype == 8:
        if keep:
            return _read_str(f)
        raw_len = f.read(8)
        if len(raw_len) < 8:
            raise ValueError("Truncated GGUF string length")
        f.seek(struct.unpack("<Q", raw_len)[0], 1)
        return None
    if vtype == 9:
        hdr = f.read(12)
        if len(hdr) < 12:
            raise ValueError("Truncated GGUF array header")
        et, cnt = struct.unpack("<IQ", hdr)
        if et in _SCALAR_SIZES:
            f.seek(_SCALAR_SIZES[et] * cnt, 1)
        else:
            for _ in range(cnt):
                _skip_or_read_val(f, et, False)
        return None
    raise ValueError(f"Unsupported GGUF metadata type id: {vtype}")


def inspect_gguf(path: Path) -> dict | None:
    """Parse GGUF header metadata and tensor quant histogram.

    Returns None for tiny (<24 byte) placeholder stubs used by unit tests.
    Raises ValueError if a real file is corrupt or not a valid GGUF file.
    """
    st = path.stat()
    if st.st_size < 24:
        return None
    keep_keys = {"general.architecture", "general.name", "general.file_type", "split.count", "split.no"}
    with path.open("rb") as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a valid GGUF file (bad magic {magic!r}): {path}")
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        if ver < 2 or ver > 4:
            raise ValueError(f"Unsupported GGUF version {ver}: {path}")
        meta: dict = {}
        for _ in range(n_kv):
            k = _read_str(f)
            vt_raw = f.read(4)
            if len(vt_raw) < 4:
                raise ValueError(f"Truncated GGUF metadata type for {k!r}: {path}")
            vt = struct.unpack("<I", vt_raw)[0]
            keep = k in keep_keys or k.endswith(".context_length")
            val = _skip_or_read_val(f, vt, keep)
            if keep and val is not None:
                meta[k] = val
        tcounts: Counter[str] = Counter()
        for _ in range(n_tensors):
            _read_str(f)
            nd_raw = f.read(4)
            if len(nd_raw) < 4:
                raise ValueError(f"Truncated GGUF tensor dims: {path}")
            nd = struct.unpack("<I", nd_raw)[0]
            f.seek(8 * nd, 1)
            tt_raw = f.read(12)
            if len(tt_raw) < 12:
                raise ValueError(f"Truncated GGUF tensor type/offset: {path}")
            tt, _off = struct.unpack("<IQ", tt_raw)
            tcounts[GGML_TYPES.get(tt, f"T{tt}")] += 1
    return {
        "version": ver,
        "n_tensors": n_tensors,
        "meta": meta,
        "tensor_types": dict(tcounts),
    }


def validate_gguf_inputs(
    *,
    target_path: Path,
    expected_arch: str | None = None,
    vision_path: Path | None = None,
    draft_path: Path | None = None,
    spec_type: str | None = None,
) -> list[str]:
    """Validate GGUF headers and return non-fatal SM75 efficiency advisories.

    Raises ValueError on hard incompatibilities (wrong architecture, corrupt header, missing shard).
    """
    advisories: list[str] = []

    def check_shards(p: Path, meta: dict) -> None:
        split_count = int(meta.get("split.count") or 0)
        if split_count <= 1:
            return
        m = _SHARD_RE.match(p.name)
        if not m:
            return
        prefix, _idx, total_str, ext = m.groups()
        total = max(split_count, int(total_str))
        missing = [
            p.parent / f"{prefix}{i:05d}-of-{total:05d}{ext}"
            for i in range(1, total + 1)
            if not (p.parent / f"{prefix}{i:05d}-of-{total:05d}{ext}").is_file()
        ]
        if missing:
            raise ValueError(f"Missing GGUF shard(s) for {p.name}: {', '.join(x.name for x in missing)}")

    def check_sm75_types(role: str, p: Path, info: dict) -> None:
        ttypes = info["tensor_types"]
        if ttypes.get("BF16", 0) > 0:
            hint = " (consider F16 or Q8_0 mmproj on SM75 for faster GPU vision)" if role == "vision" else ""
            advisories.append(
                f"{role} GGUF {p.name} has {ttypes['BF16']} BF16 tensor(s); Turing SM75 runs BF16 via FP32 compatibility fallback{hint}"
            )
        if ttypes.get("NVFP4", 0) > 0:
            advisories.append(
                f"{role} GGUF {p.name} has {ttypes['NVFP4']} NVFP4 tensor(s); Turing SM75 runs NVFP4 via software MMQ emulation (Q8_0/Q4_0/Q4_K preferred)"
            )

    t_info = inspect_gguf(target_path)
    if t_info is not None:
        arch = t_info["meta"].get("general.architecture")
        if expected_arch and arch and arch != expected_arch:
            raise ValueError(
                f"TARGET_MODEL architecture mismatch: got {arch!r} ({target_path.name}), expected {expected_arch!r} for this route"
            )
        check_shards(target_path, t_info["meta"])
        check_sm75_types("target", target_path, t_info)

    if vision_path is not None:
        v_info = inspect_gguf(vision_path)
        if v_info is not None:
            v_arch = v_info["meta"].get("general.architecture")
            if v_arch and v_arch != "clip":
                raise ValueError(
                    f"VISION_MODEL architecture mismatch: got {v_arch!r} ({vision_path.name}), expected 'clip' mmproj GGUF"
                )
            check_sm75_types("vision", vision_path, v_info)

    if draft_path is not None:
        d_info = inspect_gguf(draft_path)
        if d_info is not None:
            d_arch = d_info["meta"].get("general.architecture")
            if spec_type and spec_type.startswith("draft-dflash") and d_arch and d_arch != "dflash":
                raise ValueError(
                    f"DRAFT_MODEL architecture mismatch: got {d_arch!r} ({draft_path.name}), expected 'dflash' for SPEC_TYPE={spec_type!r}"
                )
            check_sm75_types("draft", draft_path, d_info)

    return advisories
