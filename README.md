# Airified Strata

[English](README.md) · [简体中文](README.zh-CN.md)

A [Strata](https://github.com/Niko1221/Strata)-based local inference deployment suite for
mixture-of-experts models on Turing (`SM75`) GPUs with RAM expert offload, targeted SM75 CUDA
optimizations, NVLink tensor parallelism (`--tp 2`), 4-node NUMA shared-arena multi-replica data
parallelism (`DP=N`, `DP=N/2 × TP=2`), and automatic restart-surviving `v2` prefix reuse.

The repository shares one pinned engine and patch stack at the root (`upstream.json`, `patches/`,
`build.sh`) and organizes each hardware/topology deployment in its own folder under [`routes/`](routes/),
managed through the interactive [`launcher.sh`](launcher.sh).

[Routes & Performance](#routes--performance) · [Setup](#setup) · [Launcher & Configuration](#launcher--configuration) · [Shared Capabilities](#shared-capabilities) · [Troubleshooting](#troubleshooting)

## Routes & Performance

All routes currently target [OrcaRouter Qwen3.8-Flash-Next-Uncensored GGUF](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF)
(**Q4_K_M**, 262144-cell INT8 KV, Strata **DFlash2** drafter at confidence 0.5) on **22 GiB RTX
2080 Ti (SM75)** cards with CPU RAM expert offload.

### Single-request routes (1–2 GPUs)

| Route | GPUs / Topology | Concurrency | 32K code | 128K code | 32K prose | 128K prose | Peak VRAM / RAM | Guide |
| --- | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| **`qwen3.8fn-sm75-2gpu-tp2`** *(default)* | 2× 2080 Ti 22 GiB, NVLink `--tp 2` *(layer-split fallbacks included)* | 1 req | **3333 / 121.25** | **3288 / 122.80** | **3412 / 106.34** | **3302 / 102.74** | 20.86 / 20.91 GiB · ~113 GiB | [README](routes/qwen3.8fn-sm75-2gpu-tp2/README.md) |
| **`qwen3.8fn-sm75-1gpu`** | 1× 2080 Ti 22 GiB, standalone (`--prefill 32768`, `--kv-grow`) | 1 req | **1958 / 102.34** | **1926 / 102.53** | **2041 / 81.03** | **1934 / 78.98** | 20.89 GiB · ~102 GiB | [README](routes/qwen3.8fn-sm75-1gpu/README.md) |

### Multi-replica concurrent routes (2+ GPUs, shared 4-node NUMA RAM arena)

| Route | GPUs / Topology | Concurrency | C=1 32K code (PP / TG) | C=2 32K · 128K (agg PP / sum TG) | C=4 32K · 128K (wall · agg PP · TG) | Peak VRAM / RAM | Guide |
| --- | --- | --- | ---: | ---: | ---: | --- | --- |
| **`qwen3.8fn-sm75-dp-1gpu`** *(4 GPUs, `DP=4`)* | 2+ × 2080 Ti 22 GiB, `DP=N` (auto replicas from `--gpu`, no NVLink, 32K, `--kv-grow`) | **N req** | **1697.8 / 99.2** | **3428 / 173.9** · **3673 / 167.2** | **34.5 s** (6671 · **310.0**) · **87.6 s** (7171 · **296.0**) | 20.89 GiB/GPU · ~112 GiB | [README](routes/qwen3.8fn-sm75-dp-1gpu/README.md) |
| *`qwen3.8fn-sm75-dp-1gpu` (2 GPUs, `--gpu 3,2`)* | *2× 2080 Ti 22 GiB, `DP=2` (same route)* | *2 req* | *1701.6 / 100.9* | ***3405 / 175.3** · **3692 / 169.9*** | *62.8 s (2654 · 87.5×2) · 169.9 s (3349 · 85.8×2)* | *20.89 GiB/GPU · ~103 GiB* | [README](routes/qwen3.8fn-sm75-dp-1gpu/README.md) |
| **`qwen3.8fn-sm75-dp-tp2`** *(4 GPUs, `DP=2 × TP=2`)* | 4+ (even) × 2080 Ti 22 GiB, `DP=N/2 × TP=2` (NVLink pairs, 16K prefill) | **N/2 req** | **3288.9 / 127.7** | **6327 / 236.3** · **6425 / 227.4** | **40.2 s** (4240 · 109.8×2) · **101.6 s** (5618 · 109.6×2) | 20.91 GiB/GPU · ~104 GiB | [README](routes/qwen3.8fn-sm75-dp-tp2/README.md) |

For any `N ≥ 2` GPUs (`--gpu 0,1` → `DP=2`, `--gpu 0,1,3` → `DP=3`, `--gpu 0,1,2,3` → `DP=4`),
choose **`dp-1gpu`** for maximum stream concurrency or hosts without NVLink; choose **`dp-tp2`**
when you have multiple NVLink pairs and want lowest per-request latency at 1–2 concurrent streams.

Cells show **prefill / decode tokens/s** for **32768 or 131072 cold input tokens and 1024 natural
output tokens** (greedy sampling, normal EOS, no prefix reuse, model loading and warm-up excluded).
Both single-request routes are uncontended 2-run means on exact `32,768` / `131,072` raw token
fixtures; the multi-replica concurrency table uses `/v1/chat/completions` streaming (whose chat
template adds ~24 tokens, splitting `32,792` tokens across the 32K chunk boundary into two `16.4K`
chunks). Under that identical `/v1/chat/completions` C=1 harness, standalone `1gpu` (**1683 / 96.7**
32K code, **1684 / 77.9** prose, **1836 / 102.4** 128K code) matches `dp-1gpu` C=1
(**1698–1702 / 99.2–100.9**, **1726–1743 / 78.7–80.5**), and standalone `2gpu-tp2` (**3291 / 125.3**
32K code, **3224 / 96.3** prose) matches `dp-tp2` C=1 (**3289 / 127.7**, **3258 / 100.1**). In the
multi-replica table, `agg PP` is wave input tokens / TTFT wall span and `sum TG` is the sum of
concurrent streaming decode rates (`109.8×2` / `87.5×2` denote two in-flight requests per wave on
`DP=2`).
Strata versions its C++ engine (`0.1.x`) separately from its GitHub release tags (`v0.2.x`):
[upstream `3c18849d`](https://github.com/Niko1221/Strata/tree/3c18849d1ec6a9d737c05a691b0f339f502da6e5)
is 62 commits after [`v0.2.29`](https://github.com/Niko1221/Strata/releases/tag/v0.2.29) and reports
engine `0.1.78`. Full baseline comparisons, hit rates, and validation details live in each route's
README.

## Assumed environment

| Item | Reference configuration |
| --- | --- |
| GPUs | **22 GiB** RTX 2080 Ti card(s), SM75; **NVLink** (`NV2`) for `2gpu-tp2` and `dp-tp2` (`dp-1gpu`, `1gpu`, and layer-split fallback profiles do not require NVLink) |
| PCIe | Full **PCIe 3.0 x16** per GPU; experts stream from RAM over PCIe, so narrower links reduce speed |
| CPU | AMD EPYC 7B13, one socket, **NPS4**; other x86-64 CPUs work without [EPYC/NPS4 placement](#automatic-epycnps4-cpu-placement) |
| RAM | **256 GiB** DDR4-3200 on the reference host; observed peak **~103–113 GiB** per standalone or multi-replica shared-arena deployment (ensure ≥**85 GiB** free in `/dev/shm` for multi-replica shared-arena routes) |
| Storage | ~**120 GB** for model shards + projector, 1.5 GB for the pack, plus persistent-prefix budget (64 GiB default) |
| Host & toolchain | Linux x86-64 (Ubuntu 26.04.1 LTS, NVIDIA driver 615.71.09), CUDA **13.4**, GCC **15.2**, CMake **4.2.3**, Ninja, Python **3.10+** |
| Strata base | [`3c18849d`](https://github.com/Niko1221/Strata/tree/3c18849d1ec6a9d737c05a691b0f339f502da6e5) (engine `0.1.78`, 62 commits post-`v0.2.29`) + [8 modular local patches](upstream.json); ggml and vision tower vendored in Strata |

**Ordinary 11 GiB 2080 Ti cards are not qualified.** The build targets `75-real`; RAM below about
128 GiB is untested.

## Features and optimizations

All routes share the root patch series ([patches/README.md](patches/README.md)):

| Change | Benefit |
| --- | --- |
| [NVLink TP2 engine](patches/nvlink-tp2-engine.patch) | CUDA-graph-capturable P2P NVLink all-reduce/reduce-scatter (`--tp 2`), 48-layer sequence-parallel hyper-connections, fused combine+exchange+write, parallel H2D borrow refill, balanced top-10,090 expert partitioning and split Q6_K output head (`STRATA_PEER_HEAD_SPLIT=1`). |
| [SM75 CUDA & native HC kernels](patches/sm75-cuda-and-hc-native-kernels.patch) | Turing BF16→FP16 tensor-core projections, Q5_0 grouped/fused experts, 2-tile SM75 GDN TC recurrence, hybrid 6-token native Q4_K/Q6_K/Q5_0 hyper-connection reads (`STRATA_HC_NATIVE=1`, `STRATA_HC_NATIVE_NO_BF16=1`) and SM75 fusions. |
| [Multi-rank session persistence](patches/multi-rank-session-persistence.patch) | Version-2 native `SAVE`/`RESTORE` across TP2 ranks (`tp2:0:48,0:48`), layer-split stages, and single-GPU (`0:48`), plus DFlash2 ring-log persistence, race-free TP2 chunk-sync checkpoints, canonical spare-row export and `STRATA_SESSION_VERIFY=1`. |
| [Automatic persistent prefixes](patches/automatic-persistent-prefix-cache.patch) | Atomic, file-locked restart-surviving prefix reuse with 16K branch checkpoints, LRU eviction, EOS-safe post-`DONE` finalization and bounded image wire keys. |
| [EPYC/NPS4 expert placement](patches/nps4-expert-row-placement.patch), [service lifecycle](patches/epyc-nps4-service-lifecycle.patch) | Four-node NUMA expert-row placement (4 KiB pages) and CPU worker pinning with cgroup-bounded eligibility and owned-PID `numad` leases. |
| [Multi-replica NUMA shared arena](patches/multi-replica-numa-shared-arena.patch) | 100% 4-node NUMA-placed `/dev/shm` shared expert arena (fixing parallel `posix_fallocate` vs. `cudaHostRegister` startup races), 4-node striped per-replica CPU pools with numeric `--host-core`, and balanced cold-prompt routing across replicas (+2.2× `DP=4` decode, −34% `DP=2 × TP=2` burst wall time). |
| [CUDA `--kv-grow` VRAM-fit guard](patches/cuda-kv-grow-vram-fit-guard.patch) | Prevents `vram_fit.py` from mischarging borrowed CUDA `--prefill 32768` buffers or injecting `--kv-resident 4096` when `--kv-grow` is active, unlocking dynamic VMM KV↔expert sharing (`4,981` expert slots at ≤16K, shrinking cleanly to `4,043` at 262K; up to +11.5% `DP=4` C=4 decode to **310 tok/s**). |

Several SM75 operators are explicit rounding-changing choices enabled by profiles; whole requests are
not bitwise identical to upstream.

## Setup

The setup and build steps below run **once** and are shared by every route under `routes/`.

### 1. Install prerequisites and clone

Install CUDA 13.4 and a compatible driver ([NVIDIA guide](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/)), then:

```bash
sudo apt-get update
sudo apt-get install -y build-essential git cmake ninja-build python3 python3-venv pkg-config

git clone https://github.com/airium/strata-airified.git
cd strata-airified
python3 tools/setup_sources.py
```

Setup fetches only the Strata revision pinned in `upstream.json`, without its history. To reuse an
existing local Strata clone as a worktree base, see [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md#repository-model).

### 2. Create the Python environment

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r vendor/strata/terminal/requirements.txt 'huggingface_hub[cli]'
```

### 3. Download the model, projector and drafter

Download into the sibling `models/` directory (~120 GB). Run `.venv/bin/hf auth login` first if needed.

```bash
MODEL_ROOT="$(pwd)/../models"
.venv/bin/hf download orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF \
  Qwen3.8-Flash-Next-Uncensored-Q4_K_M-00001-of-00003.gguf \
  Qwen3.8-Flash-Next-Uncensored-Q4_K_M-00002-of-00003.gguf \
  Qwen3.8-Flash-Next-Uncensored-Q4_K_M-00003-of-00003.gguf \
  mmproj-Qwen3.8-Flash-Next-Uncensored-F16.gguf \
  --local-dir "$MODEL_ROOT/orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF"

mkdir -p runtime/dflash2
curl -L -o runtime/dflash2/qwen3.8-flash-next-dflash2.strata1.q4_0-selq4.pack \
  https://github.com/Niko1221/Strata/releases/download/v0.2.12/qwen3.8-flash-next-dflash2.strata1.q4_0-selq4.pack
echo '4df2e5ab2b47c064afbe662e16e4f06569877125c2d0e2123a4ac755266c664c  runtime/dflash2/qwen3.8-flash-next-dflash2.strata1.q4_0-selq4.pack' | sha256sum -c
```

### 4. Build the shared engine and image reader

```bash
bash build.sh          # engine -> build/sm75/strata (incremental; --rebuild for clean build)
bash build-vision.sh   # image reader -> build/vision-sm75/bin/strata-vision
```

Defaults: `CUDA_TOOLKIT=/usr/local/cuda-13.4`, `BUILD_DIR=build/sm75`, `BUILD_JOBS=16` (8 for the
reader). Stale CMake paths refresh automatically after moves; recreate `.venv` after moving the
checkout.

### 5. Prepare the compatibility pack

Build the ~1.5 GB compatibility pack once (experts are not copied):

```bash
.venv/bin/python vendor/strata/terminal/tools/iq_pack.py \
  --gguf "$MODEL_ROOT/orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF/Qwen3.8-Flash-Next-Uncensored-Q4_K_M-00001-of-00003.gguf" \
  --out runtime/packs/orca-q4_k_m --compat-bf16
```

## Launcher & Configuration

### Interactive TUI and CLI (`launcher.sh`)

Run `bash launcher.sh` in a terminal to pick a route, choose a profile, adjust `GPU_DEVICES` /
`PORT` / `VISION_MODE`, preview resolved JSON, or trigger builds:

```bash
bash launcher.sh                                              # interactive TUI menu (fallback: --plain)
bash launcher.sh --list                                       # list all routes, profiles and build status
bash launcher.sh --route qwen3.8fn-sm75-2gpu-tp2 --print-config
bash launcher.sh --route qwen3.8fn-sm75-2gpu-tp2 --gpu 0,1    # direct CLI launch
bash launcher.sh --route qwen3.8fn-sm75-1gpu --gpu 2 --port 3894
bash launcher.sh --route qwen3.8fn-sm75-dp-1gpu --gpu 0,1 --port 3895         # DP=2 (any N >= 2 GPUs)
bash launcher.sh --route qwen3.8fn-sm75-dp-1gpu --gpu 0,1,3 --port 3895       # DP=3 (leaves GPU 2 idle)
bash launcher.sh --route qwen3.8fn-sm75-dp-1gpu --gpu 0,1,2,3 --port 3895     # DP=4
bash launcher.sh --route qwen3.8fn-sm75-dp-tp2 --gpu 0,1,2,3 --port 3896      # DP=2 x TP=2 (any even N >= 4)
```

Every route also works standalone via its own entrypoint:

```bash
bash routes/qwen3.8fn-sm75-2gpu-tp2/serve.sh --vision cpu
bash routes/qwen3.8fn-sm75-1gpu/serve.sh --gpu 0 --port 3894
```

**Run as your normal user, not with `sudo`.**

### Per-route `config.env`

Each route has its own optional, Git-ignored `routes/<route>/config.env` (template matching every
built-in default: `routes/<route>/config.env.example`), so you can switch routes or co-host two
routes cleanly with zero cross-route interference:

1. **Built-in defaults:** Repo-local `.venv/bin/python`, `runtime/packs/orca-q4_k_m`,
   `runtime/dflash2/…selq4.pack`, `runtime/routes/<route>/`, sibling `../models`,
   `../strata-kv-caches`, `HOST=127.0.0.1`, `PORT=3893`, `CPU_NUMA_POLICY=auto`, `VISION_MODE=off`,
   plus the route's `default_profile` and `default_gpu_devices`.
2. **Per-route `routes/<route>/config.env`** (optional, ignored by Git): copy
   `routes/<route>/config.env.example` and customize `GPU_DEVICES`, `PORT`, `HOST`, `VISION_MODE`,
   `SERVED_NAME`, `PERSISTENT_CACHE_DIR`, or `STRATA_HOST_CORE` / `REPLICA_HOST_CORES`.
3. **Environment variables and CLI flags** (`--profile`, `--gpu`, `--port`, `--host`, `--vision`)
   always win. Setting `CONFIG_FILE=/path/to/file.env` loads only that file for isolated
   experiments.

Shared packs and drafters default to repo-root `runtime/`; per-route resolved configs, engine logs,
and NUMA lease records default to `runtime/routes/<route>/` unless `RUNTIME_DIR` is overridden.

| Setting | Default / purpose |
| --- | --- |
| `PROFILE` | Route's `default_profile` from `route.json` |
| `GPU_DEVICES` | Route's `default_gpu_devices` (`2,3` for `2gpu-tp2`, `0` for `1gpu`, `0,1,2,3` for `dp-*` routes, auto-scaling replicas to GPU count); **set to your physical GPUs** |
| `HOST` / `PORT` | `127.0.0.1` / `3893` |
| `SERVED_NAME` | `orcarouter-qwen3.8-flash-next-q4-k-m` |
| `MODEL_ROOT` | Sibling `../models`; `TARGET_MODEL` and `MMPROJ` override individual files |
| `PACK_DIR` / `DRAFT_PACK` | `runtime/packs/orca-q4_k_m` / `runtime/dflash2/…selq4.pack` |
| `PYTHON_BIN` | Auto-selects repo-local `.venv/bin/python` when present, else `python3` |
| `CPU_NUMA_POLICY` | `auto`; `off` disables EPYC/NPS4 placement |
| `PERSISTENT_CACHE_DIR` / `_GIB` / `_MIN_TOKENS` | Sibling `../strata-kv-caches` / `64` / `1024` |
| `VISION_MODE` / `VISION_MAX_TOKENS` | `off` (`off`, `cpu` or `gpu`; set `cpu` after `build-vision.sh`) / `auto` (1024 CPU, 4096 GPU) |
| `STRATA_HOST_CORE` / `STRATA_POOL_CORES` | Optional explicit CPU pinning (e.g. disjoint cores when co-hosting two routes) |
| `REPLICA_HOST_CORES` | Optional comma-separated per-replica `--host-core` CPU IDs for `dp-*` routes (one CPU ID per replica, matching each GPU's PCIe NUMA node) |

## Shared Capabilities

### Persistent prefixes

The `-persistent` profiles save native `v2` session snapshots at completed request boundaries and
reuse the longest compatible prefix across requests and restarts. Only the uncached suffix is
prefilled. Checkpoints every 16K tokens allow branched follow-ups to resume at an earlier boundary.

- `PERSISTENT_CACHE_DIR` is created with private permissions outside the repository (`prefixes/`
  automatic, `sessions/` explicit `/slots/0`).
- Build, operator, model, KV, context and rank/layer-layout changes select a separate namespace.
- `"cache_prompt": false` bypasses reuse and saving; `"strata_checkpoint": false` reuses without
  saving. Image-bearing requests skip the disk tier (repeated images reuse the in-process cache).
- Confirm reuse via native counters (`prompt_tokens_details.cached_tokens`), not file creation alone.

### Image input

`VISION_MODE=cpu` runs the F16 projector on the CPU (`VISION_THREADS`, default 16) with zero VRAM
overhead. `VISION_MODE=gpu` encodes on `VISION_CUDA_DEVICE` (default: first text GPU) before engine
cache sizing, taking VRAM from that card's expert cache. `VISION_MAX_TOKENS=auto` budgets 1024
tokens/image on CPU and 4096 on GPU. Override per launch with `--vision off|cpu|gpu`.

### Automatic EPYC/NPS4 CPU placement

With `CPU_NUMA_POLICY=auto`, the launcher verifies a single AMD EPYC socket with four balanced
CPU/memory NUMA nodes inside cgroup limits and an NPS4-capable build before assigning expert rows
and workers per node. Other topologies keep the default route (`--print-config` reports
`cpu_numa_policy`). If `numad` is active, only the engine PID is excluded via `sudo -n` and released
on exit; set `CPU_NUMA_POLICY=off` if passwordless sudo is not configured.

### API

OpenAI-compatible endpoint (`/health`, `/v1/models`, `/v1/chat/completions`, `/slots`, `/metrics`):

```bash
curl http://127.0.0.1:3893/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"orcarouter-qwen3.8-flash-next-q4-k-m","messages":[{"role":"user","content":"Explain binary search briefly."}],"max_tokens":256,"temperature":0}'
```

Images use `image_url` data URLs; `"reasoning_effort":"none"` disables thinking per request.

## Troubleshooting

- **Do not use `sudo`.** Nothing in the server needs root; root runs create root-owned cache/lease
  files that later normal runs cannot reuse or clean up.
- **Out of RAM:** each running engine holds ~75 GiB of experts plus ~32.8 GiB PLE table (~113 GiB
  total); close other large processes or ensure ≥128 GiB RAM per resident instance.
- **`numad exclusion requires noninteractive permission`:** set `CPU_NUMA_POLICY=off`, or allow
  passwordless `sudo` for numad's client.
- Route-specific VRAM/NVLink checks are documented in each route's README under [`routes/`](routes/).

## Development

Patch workflow, adding new routes, experiment worktrees, tests and diagnostics:
[docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).

## Upstream and model attribution

Wrapper code and patches: [MIT](LICENSE). [Strata](https://github.com/Niko1221/Strata) (MIT) and its
vendored components keep their licenses in `vendor/strata/`; [upstream.json](upstream.json) records
the pin and patch order. Download the weights separately from OrcaRouter and the drafter from the
Strata release; their pages specify licensing. Results apply to the named checkpoints and settings.
