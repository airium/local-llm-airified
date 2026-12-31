# Local LLM Airified

[English](README.md) · [简体中文](README.zh-CN.md)

A unified, patch-based local LLM deployment suite for Turing (`SM75`, 22 GiB RTX 2080 Ti) and
multi-GPU workstations, combining pinned upstream engines ([Strata](https://github.com/Niko1221/Strata)
and [llama.cpp](https://github.com/ggml-org/llama.cpp)) with reviewed SM75/TP2/persistence patch
series, engine-isolated build trees, pre-start GPU occupancy protection, and one interactive
[`launcher.sh`](launcher.sh).

- **Engines** live under [`engines/`](engines/) (`engines/strata/` and `engines/llama-cpp/`), each
  with its own pinned `upstream.json`, ordered `patches/`, reusable `presets/`, and `build.sh`.
- **Routes** live under [`routes/`](routes/) as `<model>-<hardware>-<topology>-<engine>/` (for
  example `qwen4-35b-sm75-2gpu-tp2-strata` or `qwen3.8-27b-sm75-2gpu-tp2-llamacpp`), so the same
  model/hardware setup can cleanly support multiple engines side by side.

[Routes & Performance](#routes--performance) · [Setup](#setup) · [Launcher & Configuration](#launcher--configuration) · [Shared Capabilities](#shared-capabilities) · [Troubleshooting](#troubleshooting)

## Routes & Performance

All routes below target **22 GiB RTX 2080 Ti (SM75)** cards with 262,144-token context (~8-bit KV),
DFlash2 speculative decoding, and restart-surviving prefix reuse.

### Qwen4-35B-A3B (`Q8_0` · Strata `q4_lite`)

Targets [Unsloth Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (**Q8_0**,
40 trunk layers split via `qwen4_split_gguf.py` + shard 2 PLE) with **RadixArk DFlash2
`q4_0-selq4`** (`213 MiB`, `--spec 6`, `--draft-conf 0.35`; Inco `q4_0-selq4` ties at `0.45`). Fits
comfortably on **64 GiB RAM** hosts (~54–57 GiB peak RAM, 0 swap).

#### Single-request routes (1–2 GPUs)

| Route | GPUs / Topology | Concurrency | 32K code | 128K code | 32K prose | 128K prose | Peak VRAM / RAM | Guide |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| **`qwen4-35b-sm75-2gpu-tp2-strata`** | 2× 2080 Ti 22 GiB, NVLink `--tp 2` (100% resident `5,120+5,120` experts, zero-doorbell) | 1 req | **5,805.4 / 223.12** | **5,581.2 / 208.86** | **5,715.3 / 170.64** | **5,549.0 / 170.67** | 20.37 / 19.81 GiB · ~55.4 GiB | [README](routes/qwen4-35b-sm75-2gpu-tp2-strata/README.md) |
| **`qwen4-35b-sm75-1gpu-strata`** | 1× 2080 Ti 22 GiB, standalone (`--prefill 32768`, `--kv-grow`, `STRATA_DF2_HEAD=native`, 5,362 slots) | 1 req | **3,544.7 / 177.30** | **3,336.1 / 156.86** | **3,412.7 / 129.46** | **3,320.1 / 125.77** | 20.81 GiB · ~54.2 GiB | [README](routes/qwen4-35b-sm75-1gpu-strata/README.md) |

#### Multi-replica concurrent route (2+ GPUs, shared 4-node NUMA RAM arena)

| Route | GPUs / Topology | Concurrency | C=1 32K · 128K code (PP / TG) | C=2 32K code · prose (agg PP / sum TG) | C=2 128K code · prose (agg PP / sum TG) | Peak VRAM / RAM (`/dev/shm`) | Guide |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| **`qwen4-35b-sm75-dp-1gpu-strata`** *(2 GPUs, `DP=2`)* | 2+ × 2080 Ti 22 GiB, `DP=N` (auto replicas from `--gpu`, no NVLink, 32K, `--kv-grow`, native DF2 head) | **N req** | **3,485 / 156.8** · **3,291 / 164.5** | **6,671 / 348.0** · **6,801 / 254.4** | **6,524 / 341.2** · **6,516 / 232.9** | 20.81 GiB/GPU · ~57.2 GiB (`34.4 GiB`) | [README](routes/qwen4-35b-sm75-dp-1gpu-strata/README.md) |

### Qwen3.8-Flash-Next (`Q4_K_M` · Strata `flash_next`)

Targets [OrcaRouter Qwen3.8-Flash-Next-Uncensored GGUF](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF)
(**Q4_K_M**, 262,144-cell INT8 KV, Strata **DFlash2** drafter at confidence 0.5).

#### Single-request routes (1–2 GPUs)

| Route | GPUs / Topology | Concurrency | 32K code | 128K code | 32K prose | 128K prose | Peak VRAM / RAM | Guide |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| **`qwen3.8fn-sm75-2gpu-tp2-strata`** *(default)* | 2× 2080 Ti 22 GiB, NVLink `--tp 2` *(layer-split fallbacks included)* | 1 req | **3,333 / 121.25** | **3,288 / 122.80** | **3,412 / 106.34** | **3,302 / 102.74** | 20.86 / 20.91 GiB · ~113 GiB | [README](routes/qwen3.8fn-sm75-2gpu-tp2-strata/README.md) |
| **`qwen3.8fn-sm75-1gpu-strata`** | 1× 2080 Ti 22 GiB, standalone (`--prefill 32768`, `--kv-grow`) | 1 req | **1,958 / 102.34** | **1,926 / 102.53** | **2,041 / 81.03** | **1,934 / 78.98** | 20.89 GiB · ~102 GiB | [README](routes/qwen3.8fn-sm75-1gpu-strata/README.md) |

#### Multi-replica concurrent routes (2+ GPUs, shared 4-node NUMA RAM arena)

| Route | GPUs / Topology | Concurrency | C=1 32K code (PP / TG) | C=2 32K · 128K (agg PP / sum TG) | C=4 32K · 128K (wall · agg PP · TG) | Peak VRAM / RAM | Guide |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| **`qwen3.8fn-sm75-dp-1gpu-strata`** *(4 GPUs, `DP=4`)* | 2+ × 2080 Ti 22 GiB, `DP=N` (auto replicas from `--gpu`, no NVLink, 32K, `--kv-grow`) | **N req** | **1,697.8 / 99.2** | **3,428 / 173.9** · **3,673 / 167.2** | **34.5 s** (6,671 · **310.0**) · **87.6 s** (7,171 · **296.0**) | 20.89 GiB/GPU · ~112 GiB | [README](routes/qwen3.8fn-sm75-dp-1gpu-strata/README.md) |
| *`qwen3.8fn-sm75-dp-1gpu-strata` (2 GPUs, `--gpu 3,2`)* | *2× 2080 Ti 22 GiB, `DP=2` (same route)* | *2 req* | *1,701.6 / 100.9* | ***3,405 / 175.3** · **3,692 / 169.9*** | *62.8 s (2,654 · 87.5×2) · 169.9 s (3,349 · 85.8×2)* | *20.89 GiB/GPU · ~103 GiB* | [README](routes/qwen3.8fn-sm75-dp-1gpu-strata/README.md) |
| **`qwen3.8fn-sm75-dp-tp2-strata`** *(4 GPUs, `DP=2 × TP=2`)* | 4+ (even) × 2080 Ti 22 GiB, `DP=N/2 × TP=2` (NVLink pairs, 16K prefill) | **N/2 req** | **3,288.9 / 127.7** | **6,327 / 236.3** · **6,425 / 227.4** | **40.2 s** (4,240 · 109.8×2) · **101.6 s** (5,618 · 109.6×2) | 20.91 GiB/GPU · ~104 GiB | [README](routes/qwen3.8fn-sm75-dp-tp2-strata/README.md) |

### Muse Glimmer 1.5 30B Dense (`Q8_0` · `llama.cpp`)

Targets [AtomicChat Muse-Glimmer-1.5-30B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF)
(**Q8_0** target + fused **Q8_0** 256K KV, expandable to 384K–512K GPU vision / 896K–1M CPU vision)
with fixed **TP2** shared-head **Q8_0 DFlash2-7**, fixed **PP2** layer-split **4.2 MP** GPU vision
(`64–4096` visual tokens), optional `PARALLEL=2` unified-KV concurrency, and upstream `--cache-disk`
SSD prefix reuse.

| Route | GPUs / Topology | Concurrency | 32K code | 128K code | 32K prose | 128K prose | Peak VRAM / RAM | Guide |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| **`muse-glimmer-1.5-30b-sm75-2gpu-tp2-llamacpp`** | 2× 2080 Ti 22 GiB, NVLink TP2 (`U1024/B2048/D64`, GQA-16 fused Q8 FA, TP2 DFlash2, PP2 GPU vision, `--cache-disk`) | 1–2 req (`PARALLEL`) | **1,344.6 / 73.12** | **1,143.5 / 66.13** | **1,345.6 / 50.80** | **1,142.9 / 45.67** | 20.34 / 20.55 GiB · ≥32 GiB RAM | [README](routes/muse-glimmer-1.5-30b-sm75-2gpu-tp2-llamacpp/README.md) |

### Qwen3.8-27B Dense (`Q8_0` · `llama.cpp`)

Targets [OrcaRouter Qwen3.8-27B-Uncensored GGUF](https://huggingface.co/orcarouter/Qwen3.8-27B-Uncensored-GGUF)
(**Q8_0** target + **Q8_0** 256K KV) with original shared-head
[Inco Qwen3.8-27B-DFlash2 GGUF](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2-GGUF) (**Q8_0**, 3
proposals), GPU vision (64–4096 visual tokens), and automatic GPU/RAM/SSD persistent prefix reuse.

| Route | GPUs / Topology | Concurrency | 32K code | 128K code | 32K prose | 128K prose | Peak VRAM / RAM | Guide |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| **`qwen3.8-27b-sm75-2gpu-tp2-llamacpp`** | 2× 2080 Ti 22 GiB, NVLink TP2 (`U1024/B2048/D64`, GPU vision, SSD prefix cache) | 1 req | **1,148.1 / 73.3** | **793.9 / 63.2** | **1,144.9 / 55.4** | **793.2 / 49.8** | 41.3 GiB total · ≥14 GiB RAM | [README](routes/qwen3.8-27b-sm75-2gpu-tp2-llamacpp/README.md) |

Cells show **prefill / decode tokens/s** for **32,768 or 131,072 cold input tokens and 1,024 natural
output tokens** (greedy sampling, normal EOS, no prefix reuse, model loading and warm-up excluded).
Full baseline comparisons, SSD restore latencies, and validation provenance live in each route's
README.

## Engines & Patches

| Engine | Upstream Pin | Patch Series | Build Outputs |
| --- | --- | --- | --- |
| **Strata** (`engines/strata/`) | [`3c18849d`](https://github.com/Niko1221/Strata/tree/3c18849d1ec6a9d737c05a691b0f339f502da6e5) (engine `0.1.78`) | [9 modular patches](engines/strata/patches/README.md): NVLink TP2, SM75 CUDA/HC kernels, v2 multi-rank persistence, automatic prefixes, EPYC/NPS4 placement & lifecycle, multi-replica NUMA shared arena, `--kv-grow` guard, Qwen4 `q4_lite` & SM75 Q8_0 | `build/strata/sm75/strata`, `build/strata/sm75-q4lite/strata`, `build/strata/vision-sm75/bin/strata-vision` |
| **llama.cpp** (`engines/llama-cpp/`) | [`5aeac37a`](https://github.com/ggml-org/llama.cpp/tree/5aeac37a35b44fde4bdffaec9159f2fcb253b622) (Qwen3.8-27B) · [`38eff1303`](https://github.com/ggml-org/llama.cpp/tree/38eff1303a14f3a2e8fd0f8a3258622b5d633299) (Muse Glimmer 1.5) | [7 patches (`5aeac37a`)](engines/llama-cpp/patches/README.md) · [7 patches (`38eff1303`)](engines/llama-cpp/patches-38eff1303/README.md): SM75 Q8/GQA-16 attention, generalized 18-quant SM75 MMVQ/MMQ table (`auto`), TP2 shared-head DFlash2 + shared NCCL comm, PP2 multi-GPU `libmtmd` vision, SWA prefill skip, speculative context-end, lazy collectives, persistent SSD caching | `build/llama-cpp/sm75-q8-persist/bin/llama-server`, `build/llama-cpp/sm75-muse-glimmer/bin/llama-server` |

## Assumed Environment

| Item | Reference configuration |
| --- | --- |
| GPUs | **22 GiB** RTX 2080 Ti card(s), SM75; **NVLink** (`NV2`) for `*-2gpu-tp2-*` and `*-dp-tp2-*` (`1gpu`, `dp-1gpu`, and layer-split fallback profiles do not require NVLink). Ordinary 11 GiB 2080 Ti cards are not qualified. |
| RAM | **Qwen3.8-27B (`llama.cpp`)**: ≥**14 GiB** available; **Muse Glimmer 1.5 30B (`llama.cpp`)**: ≥**32 GiB** available (~38 GiB with 8 GiB `--cache-ram`); **Qwen4-35B-A3B (`Strata`)**: ~54–57 GiB peak (practical on **64 GiB RAM**, ≥40 GiB `/dev/shm` for `dp-1gpu`); **Qwen3.8-Flash-Next (`Strata`)**: ~103–113 GiB peak (≥128 GiB RAM, ≥85 GiB `/dev/shm` for `dp-*`). |
| Host & toolchain | Linux x86-64, CUDA **13.4**, GCC **15.2**, CMake **4.2+**, Ninja, OpenSSL dev (`libssl-dev`), Python **3.10+**, NCCL **2.29.7** (provided via `.venv` wheel or system NCCL). |

## Setup

### 1. Install prerequisites, clone, and prepare pinned sources

```bash
sudo apt-get update
sudo apt-get install -y build-essential git cmake ninja-build python3 python3-venv pkg-config libssl-dev

git clone https://github.com/airium/local-llm-airified.git
cd local-llm-airified

# Prepare both engines, or only the one you need (--engine strata | --engine llama-cpp):
python3 tools/setup_sources.py --engine all
```

To share Git objects with existing local clones as detached worktrees, see
[docs/DEVELOPMENT.md](docs/DEVELOPMENT.md#repository-model).

### 2. Create the unified Python environment (no PyTorch)

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

This single lightweight `.venv` serves both engines (including `huggingface_hub` and
`nvidia-nccl-cu13==2.29.7` headers/libraries for `llama.cpp` TP2).

### 3. Build engine(s)

Build only what your chosen route needs, or build everything:

```bash
# Build for one specific route:
bash build.sh --route qwen4-35b-sm75-2gpu-tp2-strata
bash build.sh --route muse-glimmer-1.5-30b-sm75-2gpu-tp2-llamacpp
bash build.sh --route qwen3.8-27b-sm75-2gpu-tp2-llamacpp

# Or build by engine:
bash build.sh --engine strata --geometry all --vision
bash build.sh --engine llama-cpp
bash build.sh --engine all --geometry all --vision
```

Defaults: `CUDA_TOOLKIT=/usr/local/cuda-13.4` (Strata) / `/usr/local/cuda` (llama.cpp),
`BUILD_JOBS=16`. Stale CMake paths refresh automatically after checkout moves; recreate `.venv`
after moving the checkout.

### 4. Download weights & prepare packs

Each route's README under [`routes/`](routes/) lists the exact download commands (and Strata
`iq_pack.py` / `qwen4_split_gguf.py` / `dflash2_pack.py` steps when applicable).

## Launcher & Configuration

Run `bash launcher.sh` for an interactive TUI across all engines and routes, or launch directly via
CLI:

```bash
bash launcher.sh                                                          # interactive TUI (--plain fallback)
bash launcher.sh --list                                                   # list all routes, engines & build status
bash launcher.sh --route qwen4-35b-sm75-2gpu-tp2-strata --print-config
bash launcher.sh --route qwen4-35b-sm75-2gpu-tp2-strata --gpu 0,1         # Strata Qwen4-35B TP2
bash launcher.sh --route qwen3.8fn-sm75-2gpu-tp2-strata --gpu 0,1               # Strata Flash-Next TP2
bash launcher.sh --route muse-glimmer-1.5-30b-sm75-2gpu-tp2-llamacpp --gpu 2,3  # llama.cpp Muse Glimmer 1.5 TP2
bash launcher.sh --route qwen3.8-27b-sm75-2gpu-tp2-llamacpp --gpu 2,3           # llama.cpp Qwen3.8-27B TP2
```

Every route also runs standalone via `bash routes/<route-id>/serve.sh`. **Run as your normal user,
not with `sudo`.**

### Per-route `config.env` & Model Switching

Each route has an optional, Git-ignored `routes/<route-id>/config.env` copied from its richly
documented `routes/<route-id>/config.env.example` (whose uncommented keys match built-in defaults
and include commented-out blocks for every validated model/quant variant). Precedence is uniform
across every engine:

1. **Built-in profile defaults** (JSON profiles inheriting shared presets under `engines/<engine>/presets/`)
2. **Per-route `routes/<route-id>/config.env`** (or `CONFIG_FILE`; Git ignores both `config.env` and `routes/*/config.*.env`)
3. **Caller environment variables** (using the exact same key names as `config.env`, e.g. `TARGET_MODEL`, `VISION_MODEL`, `DRAFT_MODEL`, `MAX_CONTEXT`, `PARALLEL`, `VRAM_RESERVE_MIB`)
4. **Core model-free CLI flags** (`--profile`, `--gpu`, `--port`, `--host`, `--vision`, `--print-config`)

To switch checkpoints or quantizations cleanly without editing `config.env`:

- **One-off via env vars** (bare subpaths resolve automatically under `MODEL_ROOT`):
  ```bash
  TARGET_MODEL=unsloth/Muse-Glimmer-1.5-30B-GGUF/Muse-Glimmer-1.5-30B-Q8_0.gguf \
  VISION_MODEL=unsloth/Muse-Glimmer-1.5-30B-GGUF/mmproj-Muse-Glimmer-1.5-30B-Q8_0.gguf \
  DRAFT_MODEL=unsloth/Muse-Glimmer-1.5-30B-GGUF/dflash/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf \
  bash launcher.sh --route muse-glimmer-1.5-30b-sm75-2gpu-tp2-llamacpp
  ```
- **Repeatable via sibling `CONFIG_FILE`** (create Git-ignored `routes/<route-id>/config.<variant>.env` starting with `source "${ROUTE_DIR}/config.env"` plus only the model overrides):
  ```bash
  CONFIG_FILE=config.atomic.env bash launcher.sh --route muse-glimmer-1.5-30b-sm75-2gpu-tp2-llamacpp
  ```
  Bare `CONFIG_FILE` names resolve only inside the route directory. Missing files stop launch.
  Use `CONFIG_FILE=/dev/null` to skip local config. Caller env vars still win.

## Shared Capabilities

- **Pre-start GPU occupancy guard (`GPU_PREFLIGHT=auto`):** Inspects every target GPU via
  `nvidia-smi` (`memory.used` + `pmon` compute/graphics processes) before launching either engine.
  Aborts before weight loading if a target GPU exceeds `GPU_BUSY_ABORT_MIB` (default `1536 MiB`),
  reporting GPU index, memory used, and offending PIDs. On Strata routes (`VRAM_RESERVE_MIB=auto`),
  dedicated idle GPUs (`≤64 MiB`, 0 procs) automatically pass `--vram-reserve-mib 256` to the engine
  while shared desktop GPUs keep `700 MiB`. Set `GPU_PREFLIGHT=off` to bypass.
- **Lightweight GGUF preflight (`tools/gguf_preflight.py`):** Reads only GGUF headers (zero weight
  I/O) before launch to catch wrong-architecture checkpoints, missing multi-shard splits, and
  swapped target/mmproj/draft files, while emitting non-fatal SM75 advisories for non-native
  `BF16` / `NVFP4` tensors.
- **Model-aware `MAX_CONTEXT` override:** Default stays `262144` (256K), validated defensively
  against each model's native context ceiling (`262144` for Flash-Next and Qwen3.8-27B; `1048576`
  for Qwen4-35B-A3B and Muse Glimmer 1.5 30B).
- **Automatic persistent prefix caches:** Both Strata (`v2` native sessions under
  `../strata-kv-caches`) and `llama.cpp` (deduplicated SSD chunks under
  `../llama-cpp-kv-caches/prefix-v1` or `muse-glimmer-1.5`) key entries by model/mmproj/draft
  identity so switching models inside one cache directory is safe and automatic.
- **Vision input (`--vision off|cpu|gpu`):** Uniform CLI switch across Strata (`strata-vision`)
  and `llama.cpp` (`--mmproj` + `--mmproj-offload`/`--no-mmproj-offload`).
- **EPYC/NPS4 CPU placement (Strata):** Automatic four-node NUMA expert placement and owned-PID
  `numad` leases when verified (`CPU_NUMA_POLICY=auto`; set `off` to disable).

## Troubleshooting

- **Do not run as root (`sudo`).** Root runs leave root-owned cache/lease files that normal runs
  cannot reuse or clean up.
- **GPU busy preflight abort:** Free the busy GPU, pass different `--gpu` indices, or set
  `GPU_PREFLIGHT=off`.
- **Missing `libnccl.so.2` (`llama.cpp`):** Ensure `.venv` has `nvidia-nccl-cu13==2.29.7` installed
  (from `requirements.txt`) or export `NCCL_ROOT` pointing to a system NCCL installation.
- **EPYC `numad` permission error (Strata):** Set `CPU_NUMA_POLICY=off` or enable passwordless
  `sudo -n` for `numad`'s PID-control client.

## Development

Multi-engine patch workflow, adding routes, experiment worktrees, tests, and diagnostics:
[docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).

## Upstream and Model Attribution

Wrapper code and patches: [MIT](LICENSE). Upstream [Strata](https://github.com/Niko1221/Strata)
(MIT) and [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT) retain their respective licenses
under `vendor/`. Download checkpoints and drafters separately from AtomicChat, OrcaRouter, Unsloth,
RadixArk, and Inco; their model cards specify licensing.
