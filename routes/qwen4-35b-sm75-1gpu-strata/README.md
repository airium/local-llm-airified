# Route: `qwen4-35b-sm75-1gpu-strata`

[English](README.md) · [简体中文](README.zh-CN.md) · [Repository overview](../../README.md)

Single-card deployment for **Qwen4-35B-A3B** (`Q8_0`, 40 trunk layers) on **one 22 GiB RTX 2080 Ti
(SM75)** using the `q4_lite` SM75 build (`build/strata/sm75-q4lite/strata`), **32K prefill chunking**,
**elastic VMM KV↔expert sharing (`--kv-grow`)**, **zero-VRAM native 248K DFlash2 output head
(`STRATA_DF2_HEAD=native`)**, full 256K INT8 KV context, adaptive GPU expert caching (`5,362` slots,
**93.0–94.7%** decode hit rate), RAM expert offload, and restart-surviving `v2` prefix persistence.

## Target configuration

| Component | Default |
| --- | --- |
| Target model | [Unsloth Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), **Q8_0** (40-layer trunk split from shard 1 via `qwen4_split_gguf.py` + shard 2 `--ple-gguf`, native dense GGUF arena) |
| Engine geometry | `build/strata/sm75-q4lite/strata` (`-DSTRATA_GEOMETRY=q4_lite` via `bash build.sh --geometry q4_lite` or `--geometry all`) |
| Experts | 40 layers × 256 experts, 8 routed per token; **5,362 / 10,240 slots (52.4%, 16.69 GiB VRAM)** at ≤16K via `--kv-grow` + `STRATA_DF2_HEAD=native`, dynamically shrinking to **4,596 slots** at full 262K (`93.0–94.7%` decode cache hit rate at 32K–128K); remainder computed from RAM by CPU |
| KV cache | **INT8**, fully on GPU, **elastic (`--kv-grow`)**: maps `16,384` cells (`0.20 GiB`) at start and grows/trims in 8K steps up to `262,144` cells (`2.58 GiB`) without invalidating CUDA graphs |
| Context | **262,144 cells** (eight reserved by the engine) |
| Speculative decoding | **RadixArk DFlash2** `q4_0-selq4` (`213 MiB`, `tap=block-input`), `--spec 6`, `--draft-conf 0.35`, `--spec-min-p 0.5`, **`STRATA_DF2_HEAD=native`** (drops the 213 MiB pruned head, adds +70 expert slots, and unlocks the full 248K vocab) |
| Parallelism | **1 GPU** (`tp=1`, `STRATA_PEER_HEAD_SPLIT=0`); **one request at a time** |
| SM75 Q8_0 kernels | In-place packed Q8_0 + `T≥2` INT8 TC dense projections, Turing `m8n8k16` INT8 TC hyper-connections (`STRATA_HC_Q8=1`, `STRATA_HC_Q8_TC=1`), `STRATA_GU_NT512=1`, `STRATA_ADAPT_LAG=2` |
| Prefill | **32,768-token** chunks (`--prefill 32768`, borrowing 1,958 cache slots / 6.09 GiB during prefill) |
| Vision | F16 projector on the **CPU** recommended (`VISION_MODE=cpu`) to preserve VRAM for the expert cache |
| Session reuse | Native `v2` single-stage (`0:40`) persistent prefix snapshots (`-persistent` default; verified byte-exact across restarts with `--kv-grow`) |

## Performance

Measured uncontended on **1× RTX 2080 Ti 22 GiB** (SM75, PCIe 3.0 x16, EPYC 7B13 NPS4, 256 GiB
DDR4-3200) on Unsloth `Qwen4-35B-A3B` `Q8_0`:

| Route / Harness | GPUs | 32K code | 128K code | 32K prose | 128K prose |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Default `1gpu` (raw tokens, 2-run fresh-process mean)** | **1** | **3,544.7 / 177.30** | **3,336.1 / 156.86** | **3,412.7 / 129.46** | **3,320.1 / 125.77** |
| **Default `1gpu` (`/v1/chat/completions` streaming, client C=1)** | **1** | **3,510 / 161.3** | **3,300 / 162.5** | **3,381 / 123.7** | **3,300 / 122.5** |
| *Default `1gpu` (`/v1/chat/completions`, native engine counters)* | *1* | *3,526 / 161.1* | *3,309 / 162.3* | *3,395 / 123.6* | *3,309 / 122.5* |
| Reference: `qwen4-35b-sm75-dp-1gpu-strata` (2 GPUs `DP=2`, C=1) | 2 | 3,485 / 156.8 | 3,291 / 164.5 | 3,372 / 122.0 | 3,282 / 114.1 |
| Reference: `qwen4-35b-sm75-2gpu-tp2-strata` (2 GPUs NVLink TP2, raw mean) | 2 | 5,805.4 / 223.12 | 5,581.2 / 208.86 | 5,715.3 / 170.64 | 5,549.0 / 170.67 |

Cells show **prefill / decode tokens/s** for **32,768 or 131,072 cold input tokens and 1,024 natural
output tokens** (greedy sampling, normal EOS, zero prefix reuse, warm-up excluded).

### Observed gains, resources & validation notes

- **Why `STRATA_DF2_HEAD=native` + `--kv-grow` + `--prefill 32768` wins on 1 GPU:** On controlled
  `STRATA_FOLLOW_DIR` replay, sharing the target's native 248K output head (`STRATA_DF2_HEAD=native`)
  eliminates the 213 MiB pruned draft head (+70 expert slots → `5,362` slots) and lifts 4-case mean
  decode from `130.6 → 133.7 tok/s` (**+9.4 tok/s on 32K code**: `156.4 → 165.8`, `77.6%` acc).
  `--prefill 32768` adds `+61 tok/s` to 128K prefill (`3,355 → 3,416`) at identical decode, and
  `STRATA_ADAPT_LAG=2` edges `lag=3` (`133.7` vs `133.1`).
- **Peak GPU VRAM & RAM:** **20.81 GiB** (`21,312 MiB`, **1,123 MiB** free after capture; peak power
  **326–330 W**), **54.16 GiB** peak host RAM (`0` swap, **14 s** cold HTTP boot). Fits cleanly on
  **64 GiB RAM** hosts; ordinary 11 GiB 2080 Ti cards cannot fit this route.
- **Decode expert cache hit rate:** **93.03–94.66%** across all four 32K/128K code & prose cases,
  with **71.8–75.4%** DFlash2 acceptance on code (`3.07–3.62 tok/win`) and **58.8–59.8%** on prose.
- **Full-window 262K grow + trim verification:** Verified `short → 258,266-token needle → short` in
  one process: KV grew elastically from `16,384` (`0.20 GiB`) to `262,144` cells (`2.58 GiB`,
  `5,362 → 4,596` slots, `-766` slots), recalled **`ORBIT-9421`** verbatim at **3,089.9 tok/s PP /
  68.7 tok/s TG**, peak **20.81 GiB VRAM / 54.09 GiB RAM**, and trimmed cleanly back to `8,192`
  cells with all 766 expert slots refilled.
- **Restart prefix reuse (`STRATA_SESSION_VERIFY=1`):** Verified byte-exact `v2` single-stage
  (`0:40`) save/restore across a process restart with `--kv-grow`: cold `37,722` tokens (`10,469.4 ms`)
  → fresh process grew KV to `40,960` cells (`-76` slots) and reused `18,859` tokens on the equal-cut
  periodic branch (`5,520.1 ms`) and `37,717` tokens on exact rehit (`30.5 ms`, verbatim output match).

## Quick start

Complete the [shared setup and Qwen4-35B-A3B preparation](../../README.md#setup) once from the
repository root (including `bash build.sh --geometry q4_lite` or `--geometry all`), then:

```bash
# Optional per-route config (copy default-matching template and edit GPU_DEVICES, PORT, etc.)
cp routes/qwen4-35b-sm75-1gpu-strata/config.env.example routes/qwen4-35b-sm75-1gpu-strata/config.env

# Launch interactively via the root TUI menu:
bash launcher.sh

# Or launch directly via CLI:
bash launcher.sh --route qwen4-35b-sm75-1gpu-strata --gpu 0 --port 3894 --print-config
bash launcher.sh --route qwen4-35b-sm75-1gpu-strata --gpu 0 --port 3894
bash routes/qwen4-35b-sm75-1gpu-strata/serve.sh --gpu 2 --port 3894
```

**Run as your normal user, not with `sudo`.**

## Profiles

All profiles live in [`profiles/`](profiles/) and extend [`presets/qwen4-q8-sm75-base.json`](../../engines/strata/presets/qwen4-q8-sm75-base.json):

| Profile | Use |
| --- | --- |
| `q8-int8kv-256k-dflash2-sm75-1gpu-32k-persistent` (**default**) | Single 22 GiB SM75 card, `--prefill 32768`, elastic `--kv-grow`, `STRATA_DF2_HEAD=native`, SM75 Q8_0 kernels, persistent `v2` prefixes. |
| `q8-int8kv-256k-dflash2-sm75-1gpu-32k` | Same single-card 32K + `--kv-grow` + native DF2 head route without automatic disk prefix snapshots. |
