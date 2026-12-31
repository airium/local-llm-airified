#!/usr/bin/env python3
"""Lightweight stdlib-only GGUF header reader and preflight validator."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import mmap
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


_LENGTH = struct.Struct("<Q")
_MAX_STRING = 1 << 30  # GGUF_MAX_STRING_LENGTH in the pinned reader


def _skip(f, size: int) -> None:
    if size > len(f) - f.tell():
        raise ValueError("Truncated GGUF field")
    f.seek(size, 1)


def _string_length(f) -> int:
    raw = f.read(8)
    if len(raw) < 8:
        raise ValueError("Truncated GGUF string length")
    n, = _LENGTH.unpack(raw)
    if n > _MAX_STRING or n > len(f) - f.tell():
        raise ValueError("Invalid GGUF string size")
    return n


def _read_str(f) -> str:
    return f.read(_string_length(f)).decode("utf-8", errors="replace")


def _skip_or_read_val(f, vtype: int, keep: bool):
    if vtype in _SCALAR_SIZES:
        raw = f.read(_SCALAR_SIZES[vtype])
        if len(raw) < _SCALAR_SIZES[vtype]:
            raise ValueError("Truncated GGUF scalar value")
        return struct.unpack(_SCALAR_FMTS[vtype], raw)[0] if keep else None
    if vtype == 8:
        if keep:
            return _read_str(f)
        _skip(f, _string_length(f))
        return None
    if vtype == 9:
        hdr = f.read(12)
        if len(hdr) < 12:
            raise ValueError("Truncated GGUF array header")
        et, cnt = struct.unpack("<IQ", hdr)
        if et in _SCALAR_SIZES:
            _skip(f, _SCALAR_SIZES[et] * cnt)
        elif et == 8:
            # Tokenizers contain hundreds of thousands of strings. Walk their
            # lengths in place, without a read/seek pair or a copy per token.
            pos, end = f.tell(), len(f)
            unpack = _LENGTH.unpack_from
            for _ in range(cnt):
                if pos + 8 > end:
                    raise ValueError("Truncated GGUF string array")
                n, = unpack(f, pos)
                pos += 8 + n
                if n > _MAX_STRING or pos > end:
                    raise ValueError("Invalid GGUF string array element")
            f.seek(pos)
        else:
            raise ValueError(f"Unsupported GGUF array element type: {et}")
        return None
    raise ValueError(f"Unsupported GGUF metadata type id: {vtype}")


def inspect_gguf(path: Path) -> dict:
    """Inspect header and tensor descriptors only, not the weight payload."""
    if path.stat().st_size < 24:
        raise ValueError(f"Truncated GGUF header: {path}")
    keep_keys = {"general.architecture", "general.name", "general.file_type", "split.count", "split.no"}
    with path.open("rb") as stream, mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ) as f:
        magic = f.read(4)
        if magic != b"GGUF":
            raise ValueError(f"Not a valid GGUF file (bad magic {magic!r}): {path}")
        ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))
        if ver < 2 or ver > 3:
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
            _skip(f, _string_length(f))
            nd_raw = f.read(4)
            if len(nd_raw) < 4:
                raise ValueError(f"Truncated GGUF tensor dims: {path}")
            nd = struct.unpack("<I", nd_raw)[0]
            if nd > 4:
                raise ValueError(f"Invalid GGUF tensor rank {nd}: {path}")
            _skip(f, 8 * nd)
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

    def inspect_model(p: Path) -> dict:
        info = inspect_gguf(p)
        meta = info["meta"]
        count = meta.get("split.count", 1)
        if type(count) is not int or not 0 <= count <= 65535:
            raise ValueError(f"Invalid GGUF split.count for {p.name}: {count!r}")
        if count <= 1:  # gguf-split --merge writes zero.
            return info

        arch = meta.get("general.architecture")
        match = _SHARD_RE.fullmatch(p.name)
        if not match or int(match[3]) != count or match[2] != "00001" or meta.get("split.no") != 0:
            raise ValueError(f"Expected first GGUF shard of {count} with matching split metadata: {p.name}")
        types = Counter(info["tensor_types"])
        for idx in range(1, count):
            shard = p.with_name(f"{match[1]}{idx + 1:05d}-of-{count:05d}.gguf")
            if not shard.is_file():
                raise ValueError(f"Missing GGUF shard for {p.name}: {shard.name}")
            part = inspect_gguf(shard)
            part_meta = part["meta"]
            if (part_meta.get("split.no") != idx or part_meta.get("split.count") != count
                    or part_meta.get("general.architecture", arch) != arch):
                raise ValueError(f"Inconsistent GGUF shard metadata: {shard.name}")
            types.update(part["tensor_types"])
        info["tensor_types"] = dict(types)
        return info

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

    inputs = [("target", target_path, expected_arch), ("vision", vision_path, "clip")]
    draft_arch = "dflash" if spec_type and spec_type.startswith("draft-dflash") else None
    inputs.append(("draft", draft_path, draft_arch))
    for role, path, expected in inputs:
        if path is None:
            continue
        info = inspect_model(path)
        arch = info["meta"].get("general.architecture")
        if not isinstance(arch, str) or not arch:
            raise ValueError(f"Missing general.architecture in {path.name}")
        if expected and arch != expected:
            raise ValueError(
                f"{role.upper()}_MODEL architecture mismatch: got {arch!r} ({path.name}), "
                f"expected {expected!r}"
            )
        check_sm75_types(role, path, info)
    return advisories
