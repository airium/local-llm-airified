# Airified Strata

[English](README.md) · [简体中文](README.zh-CN.md)

A [Strata](https://github.com/Niko1221/Strata)-based local inference deployment for the
**Qwen3.8-Flash-Next** mixture-of-experts model, with two-GPU NVLink tensor parallelism (`--tp 2`),
targeted SM75 kernel optimizations, RAM expert offload and automatic restart-surviving prefix reuse.

The validated profile runs the **Q4_K_M** checkpoint on **two NVLink-connected RTX 2080 Ti 22-GiB
cards** with the experts streamed from system RAM: full 256K context, DFlash2 speculative decoding
and image input. Configuration and measurements below refer to this setup.

[Performance](#performance) · [Setup](#setup) · [Configuration](#configuration) · [Persistent prefixes](#persistent-prefixes) · [Validation](#validation)

## Target configuration

| Component | Default |
| --- | --- |
| Target model | [OrcaRouter Qwen3.8-Flash-Next-Uncensored GGUF](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF), **Q4_K_M** (three shards) |
| Experts | 48 layers × 512 experts, 10 routed per token; top-10,090 hot experts balanced across both GPUs (`4,913 + 5,177`), the rest computed from RAM by the CPU |
| KV cache | **INT8**, fully on GPU |
| Context | **262144 cells** (eight reserved by the engine), incl. text input, image input and output |
| Speculative decoding | Strata **DFlash2** drafter pack, confidence 0.5 |
| Parallelism | Two-GPU **NVLink tensor parallelism (`--tp 2`)** across all 48 layers with split Q6_K output head; **one request at a time** |
| Prefill | **16384-token** chunks (`STRATA_PREFILL_RING=128`) |
| Vision | F16 projector on the **CPU** (Strata's own vision tower); up to **1024 visual tokens per image** (4096 with `VISION_MODE=gpu`) |
| Session reuse | **Automatic persistent prefix snapshots** (`v2` multi-rank bundle covering both TP2 ranks and DFlash2 lineage), enabled by default |

Other checkpoints or quants need their own preparation and qualification. The `--tp 2` default is
for a symmetric NVLink-connected pair of 22 GiB cards; use a [layer-split fallback](#profiles) on
non-NVLink or asymmetric pairs.

## Performance

The promoted **NVLink TP2 default** (post-`v0.2.29`, engine `0.1.78`) gains **+28.9–52.2% prefill
and +23.8–31.6% decode** over the previous engine `0.1.59.1` layer-split default, and **+64.6–92.6%
prefill / +39.1–42.6% decode** over unmodified upstream engine `0.1.78`.

| Route | 32K code | 128K code | 32K prose | 128K prose |
| --- | ---: | ---: | ---: | ---: |
| Upstream release engine 0.1.58, Orca guide settings (512-token prefill) | 406.0 / 78.75 | 397.5 / 75.30 | 414.6 / 65.62 | 401.7 / 61.61 |
| Historical unmodified-operator source build, automatic prefill chunking | 1644.1 / 77.0 | 1697.0 / 75.4 | 1648.6 / 64.8 | 1700.2 / 61.8 |
| Upstream engine 0.1.78 (`3c18849d`), unmodified (layer split) | 1730 / 87.17 | 1997 / 87.35 | 1787 / 74.56 | 2002 / 72.87 |
| Engine 0.1.78 with SM75 layer-split port | 2137 / 91.43 | 2465 / 93.87 | 2186 / 79.12 | 2482 / 76.96 |
| Previous engine 0.1.59.1 default (24/24 layer split, native HC) | 2207 / 96.49 | 2550 / 99.21 | 2242 / 80.78 | 2556 / 81.40 |
| **This repo, default profile (post-`v0.2.29`, engine 0.1.78, NVLink TP2)** | **3333 / 121.25** | **3288 / 122.80** | **3412 / 106.34** | **3302 / 102.74** |

Cells show **prefill / decode tokens/s**: **32768 or 131072 input tokens, 1024 natural output
tokens**, greedy sampling, normal EOS, one request, no prefix reuse, model loading and a warm-up
excluded. Prefill = input tokens / client time to first token; decode excludes the first streamed
batch. Strata versions its C++ engine (`0.1.x`) separately from its GitHub release tags (`v0.2.x`);
[upstream `3c18849d`](https://github.com/Niko1221/Strata/tree/3c18849d1ec6a9d737c05a691b0f339f502da6e5)
is 62 commits after [`v0.2.29`](https://github.com/Niko1221/Strata/releases/tag/v0.2.29) and reports
engine `0.1.78`. The default, SM75 layer-split port and previous `0.1.59.1` (`13eedf55`) default are
means of two fresh-process runs; unmodified `0.1.78` is one run from the same comparison. Older rows
are historical. The prompts, GPU pair and timing definitions are the same.

Peak usage of the default profile across full-window text and CPU-vision runs: **20.86 / 20.91 GiB
per GPU** (NVML process memory excluding driver reservation; about **21.5 GiB** total, ≥1.09 GiB
headroom per GPU) and **112.4–112.7 GiB process RSS**. Prefill streams uncached experts from RAM
across both PCIe links in parallel; decode depends on the expert-cache hit rate (92–97% observed),
so code and prose differ.

## Assumed environment

| Item | Reference configuration |
| --- | --- |
| GPUs | Two **22 GiB** RTX 2080 Ti cards, SM75, **NVLink-connected** (`NV2`, 44.6 GB/s uni / 89.2 GB/s bidir measured) for the `--tp 2` default; use a layer-split fallback without NVLink |
| PCIe | A full **PCIe 3.0 x16** link per GPU; experts stream from RAM over it, so narrower or slower links cut speed sharply |
| CPU | AMD EPYC 7B13, one socket, **NPS4**; other x86-64 CPUs work without the [NUMA placement](#automatic-epycnps4-cpu-placement) |
| RAM | **256 GiB** DDR4-3200 on the reference host; observed peak **about 113 GiB** for the server with the 32.8 GiB PLE table held in RAM |
| Storage | About **120 GB** for the shards and projector, 1.5 GB for the pack, plus the persistent-prefix budget (64 GiB by default) |
| Host | Linux x86-64; Ubuntu 26.04.1 LTS, NVIDIA driver 615.71.09 |
| CUDA / compiler | CUDA **13.4**, GCC **15.2** |
| Build tools | CMake **4.2.3**, Ninja, Python **3.10+** (3.13.2 tested) |
| Strata base | [`3c18849d`](https://github.com/Niko1221/Strata/tree/3c18849d1ec6a9d737c05a691b0f339f502da6e5) (62 commits after [`v0.2.29`](https://github.com/Niko1221/Strata/releases/tag/v0.2.29); C++ engine `0.1.78`) plus [6 modular local patches](upstream.json); ggml and the vision tower are vendored in Strata |

**Ordinary 11-GiB 2080 Ti cards are not qualified.** The build targets `75-real`; other GPU
architectures and toolchains are not covered by these results. RAM below about 128 GiB is untested.

## Features and optimizations

| Change | Benefit |
| --- | --- |
| [NVLink TP2 engine](patches/nvlink-tp2-engine.patch) | Custom CUDA-graph-capturable P2P NVLink all-reduce/reduce-scatter (`--tp 2`), 48-layer sequence-parallel hyper-connections, fused combine+exchange+write, parallel H2D borrow refill, balanced top-10,090 expert partitioning and split Q6_K output head (`STRATA_PEER_HEAD_SPLIT=1`). |
| [SM75 CUDA & native HC kernels](patches/sm75-cuda-and-hc-native-kernels.patch) | Turing BF16→FP16 tensor-core projections, Q5_0 grouped/fused experts, 2-tile SM75 GDN TC recurrence, hybrid 6-token native Q4_K/Q6_K/Q5_0 hyper-connection reads (`STRATA_HC_NATIVE=1`, `STRATA_HC_NATIVE_NO_BF16=1`) and SM75 fusions. |
| [Multi-rank session persistence](patches/multi-rank-session-persistence.patch) | Version-2 native `SAVE`/`RESTORE` across both TP2 ranks (`tp2:0:48,0:48`) and layer-split stages, DFlash2 ring-log persistence, race-free TP2 chunk-sync checkpoints, canonical spare-row export and `STRATA_SESSION_VERIFY=1`. |
| [Automatic persistent prefixes](patches/automatic-persistent-prefix-cache.patch) | Atomic, file-locked restart-surviving prefix reuse with 16K branch checkpoints, LRU eviction, EOS-safe post-`DONE` finalization and bounded image wire keys. |
| [EPYC/NPS4 expert placement](patches/nps4-expert-row-placement.patch), [service lifecycle](patches/epyc-nps4-service-lifecycle.patch) | Four-node NUMA expert-row placement (4 KiB pages) and CPU worker pinning with cgroup-bounded eligibility and owned-PID `numad` leases. |

Every patch and its activation are listed in [patches/README.md](patches/README.md). Several SM75
operators are explicit rounding-changing choices enabled by the profiles; whole requests are not
bitwise identical to upstream.

## Setup

### 1. Install prerequisites and clone

Install CUDA 13.4 and a compatible driver ([NVIDIA guide](https://docs.nvidia.com/cuda/cuda-installation-guide-linux/)), then:

```bash
sudo apt-get update
sudo apt-get install -y build-essential git cmake ninja-build python3 python3-venv pkg-config

git clone https://github.com/airium/strata-airified.git
cd strata-airified
python3 tools/setup_sources.py
```

Setup fetches only the Strata revision pinned in `upstream.json`, without its history. If you
already have a local Strata clone, you can [reuse it as a worktree base](docs/DEVELOPMENT.md#repository-model).
`build.sh` applies the patches and rejects unexpected revisions or conflicts.

### 2. Create the Python environment

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r vendor/strata/terminal/requirements.txt 'huggingface_hub[cli]'
```

### 3. Download the model, projector and drafter

Download only these files into the sibling `models/` directory (about 120 GB). Run `.venv/bin/hf auth login` first if needed.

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

The drafter pack is used as published. Keep all three shards together; the projector stays F16.

### 4. Build

```bash
bash build.sh          # the engine (incremental; --rebuild for a clean build)
bash build-vision.sh   # the image reader
```

Defaults: `CUDA_TOOLKIT=/usr/local/cuda-13.4`, `BUILD_DIR=build/sm75`, `BUILD_JOBS=16` (8 for the
reader). Stale CMake paths are refreshed automatically after a move; recreate `.venv` after moving
the checkout. `build/sm75/BUILD.json` and `build/vision-sm75/BUILD.json` record source, patch and
binary hashes.

### 5. Prepare the pack

Strata reads a few small projections as BF16 and serves everything else from the GGUF itself. Make the
compatibility pack once (about 1.5 GB; the experts are not copied):

```bash
.venv/bin/python vendor/strata/terminal/tools/iq_pack.py \
  --gguf "$MODEL_ROOT/orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF/Qwen3.8-Flash-Next-Uncensored-Q4_K_M-00001-of-00003.gguf" \
  --out runtime/packs/orca-q4_k_m --compat-bf16
```

This also exports the model's tokenizer into the pack. See the upstream
[Orca workflow](https://github.com/Niko1221/Strata/blob/3c18849d1ec6a9d737c05a691b0f339f502da6e5/docs/ORCA.md) for background.

### 6. Select your GPUs and launch

```bash
test -f config.env || cp config.example.env config.env
```

**Edit `config.env` first.** Set `GPU_DEVICES` to your pair, usually `0,1` on a two-card host; the
template uses `2,3`. Model, pack and drafter paths match the steps above.

```bash
bash serve.sh --print-config
bash serve.sh                 # image reader from VISION_MODE in config.env (cpu in the template)
bash serve.sh --vision gpu    # this launch only: off, cpu or gpu
```

The server stays in the foreground at `http://127.0.0.1:3893/v1`; Ctrl-C stops it. Startup loads
about 75 GiB of experts into RAM and fills the VRAM expert caches, which takes under a minute on
fast NVMe/RAM. **Run it as your normal user, not with `sudo`** (see [Troubleshooting](#troubleshooting)).

## Configuration

Host settings live in the ignored `config.env` ([template](config.example.env)); explicit values
override the built-in defaults and the profile.

| Setting | Default / purpose |
| --- | --- |
| `PROFILE` | `q4km-int8kv-256k-dflash2-sm75-tp2-16k-hcnative-persistent` |
| `GPU_DEVICES` | `2,3` in the template; **set this to your pair** |
| `HOST` / `PORT` | `127.0.0.1` / `3893` |
| `SERVED_NAME` | `orcarouter-qwen3.8-flash-next-q4-k-m` |
| `MODEL_ROOT` | Sibling `../models`; `TARGET_MODEL` (first shard) and `MMPROJ` can override individual files |
| `PACK_DIR` / `DRAFT_PACK` | `runtime/packs/orca-q4_k_m` / `runtime/dflash2/…selq4.pack` |
| `PYTHON_BIN` | `.venv/bin/python` in the template |
| `CPU_NUMA_POLICY` | `auto`; `off` disables the EPYC/NPS4 placement |
| `PERSISTENT_CACHE_DIR` / `_GIB` / `_MIN_TOKENS` | Sibling `../strata-kv-caches` / `64` / `1024` |
| `VISION_MODE` / `VISION_MAX_TOKENS` | `cpu` in the template (`off`, `cpu` or `gpu`) / `auto` (1024 CPU, 4096 GPU) |
| `RUNTIME_DIR` | `runtime/`: resolved config, logs and lease records |

### Profiles

| Profile | Use |
| --- | --- |
| `…-sm75-tp2-16k-hcnative-persistent` (**default**) | Two-GPU NVLink tensor parallelism (`--tp 2`), 16384-token prefill, split Q6_K output head, native HC reads, SM75 kernels, persistent multi-rank prefixes. Symmetric NVLink pair of 22 GiB SM75 cards. |
| `…-sm75-tp2-16k-hcnative` | Same NVLink TP2 route without automatic disk prefix snapshots. |
| `…-trim24-fused-hcnative-persistent` (**24/24 fallback**) | Fixed 24/24 layer split with stage-local dense weights, native HC reads, SM75 fusions, persistent prefixes. Symmetric 22 GiB pairs without NVLink. |
| `…-sm75-tcwide-c50-persistent` (**auto-split fallback**) | Automatic layer split with SM75 operators and persistent prefixes. Asymmetric or other GPU pairs. |
| `…-trim24-fused-persistent` | Fixed 24/24 layer split without native hyper-connection reads. |
| `…-sm75-tcwide-c50` | Automatic layer split without persistent prefixes. |
| `q4km-int8kv-256k-dflash2` | Original operator baseline, DFlash confidence 0.35. |

All share the checkpoint, INT8 KV, 262144 cells and DFlash2. The SM75 operators change rounding, and
residency differs between profiles, so outputs are not bitwise identical across them. Requalify
quality, memory and speed after changing the checkpoint, toolkit or hardware.

## Persistent prefixes

The `-persistent` profiles save native `v2` session snapshots at completed request boundaries and
reuse the longest compatible prefix on later requests, including after a restart. Only the uncached
suffix is prefilled. Snapshots hold INT8 KV, recurrent/indexer state for both TP2 ranks
(`tp2:0:48,0:48`) or layer-split stages, periodic/tail checkpoints and the DFlash2 ring lineage;
checkpoints every 16K tokens let a changed question resume at an earlier boundary.

- `PERSISTENT_CACHE_DIR` is created with private permissions and holds conversation content; keep it
  outside the repository. `prefixes/` is automatic; `sessions/` is for explicit `/slots/0` save/restore.
- Committed snapshots share an LRU-like budget (`PERSISTENT_CACHE_GIB`); replacement needs temporary
  extra space. Saving and restoring add latency at request boundaries (~240–460 ms observed for 6–22K tokens).
- Build, operator, model, KV, context and rank/layer-layout changes select a different namespace;
  corrupt or incompatible files fall back to a normal read.
- `"cache_prompt": false` bypasses reuse and saving; `"strata_checkpoint": false` reuses without
  saving. Image-bearing requests skip the disk tier (repeated images still reuse the in-process cache).

Reuse is confirmed by the native counters in the response (`prompt_tokens_details.cached_tokens`), not
by file creation.

## Image input

`VISION_MODE=cpu` runs the F16 projector on the CPU (`VISION_THREADS`, default 16) using Strata's
own vision tower and takes no GPU memory. `VISION_MODE=gpu` encodes on `VISION_CUDA_DEVICE`
(default: the first text GPU) instead. Because the reader starts before the engine, a shared GPU
reader takes VRAM from that card's expert cache. Choose `cpu` for text-heavy work and `gpu` for
frequent or large images; switching is a restart, and `bash serve.sh --vision gpu` (or `cpu`, `off`)
overrides `config.env` for one launch.

`VISION_MAX_TOKENS` is a per-image resolution budget, not a fixed count. `auto` (default) gives 1024
on the CPU and 4096 on a GPU; a number overrides it. Smaller images keep their own size. Image tokens
count against the 262144-cell context. `/health` reports `"images": true`; clients that define model
capabilities manually must enable image input.

## Automatic EPYC/NPS4 CPU placement

With `CPU_NUMA_POLICY=auto`, the launcher checks for one AMD EPYC socket with four balanced
CPU-and-memory NUMA nodes inside the service's cgroup limits and an NPS4-capable build. Only then does
it assign expert rows and CPU workers per node. Intel, Ryzen, dual-socket, other node counts and
restricted cgroups keep the default route; `--print-config` shows the decision under `cpu_numa_policy`.

If a `numad` daemon is running, only the engine process is excluded from it, before model loading,
and a watcher removes the exclusion when the engine exits. This uses `sudo -n` for numad's client, so
the user needs passwordless sudo for it; otherwise set `CPU_NUMA_POLICY=off`. Without numad nothing is
needed. Changes take effect at the next start.

## API

OpenAI-compatible endpoint:

```bash
curl http://127.0.0.1:3893/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"orcarouter-qwen3.8-flash-next-q4-k-m","messages":[{"role":"user","content":"Explain binary search briefly."}],"max_tokens":256,"temperature":0}'
```

Images use `image_url` content parts (data URLs). `"reasoning_effort":"none"` disables thinking for a
request. Endpoints: `/health`, `/v1/models`, `/v1/chat/completions`, `/slots`,
`/metrics`.

## Validation

Passed on the reference host with the default NVLink TP2 profile:

- **Full window:** `261,112` cold input (`3,136 tok/s`) + `1,024` natural output tokens (`91.7 tok/s`)
  filling all `262,136` usable cells; needle recovered (`ORBIT-7319`); peak `20.86 / 20.91 GiB` per
  GPU and `112.42 GiB` RSS.
- **Restart reuse (`STRATA_SESSION_VERIFY=1` byte-exact on both TP2 ranks):** fresh processes reused
  `6,213` (prose), `8,041` (code), `16,384` (16K periodic branch checkpoint from a `22,383`-token
  session), and `8,242` tokens via promoted `serve.sh`, with native counters matching API
  `cached_tokens`; `cache_prompt: false`, `strata_checkpoint: false`, CPU vision, and manual
  `/slots/0` save/restore across restart all passed.
- **Quality:** `31/31` functional tasks and `8/8` executed Python functions; 104-prompt logit parity
  (`top1=0.93`, `4/4` long prompts `top1_equal=true`); dense teacher-forced next-token loss over
  `12,295` tokens in 25 held-out documents **`-0.0016` nats** vs. stock (95% interval `−0.0052` to
  `+0.0020`, `force_check=PASS`).
- **CPU vision:** `3/3` image checks over `/v1/chat/completions` plus in-process repeat reuse (`498/505`).
- **Tests:** 47/47 wrapper tests (`.venv/bin/python -m unittest discover -s tests`) and native
  conversation codec/snapshot tests (`conversation_file_test`, `conversation_snapshot_test`,
  `session_save_reclaim_test`).

These are functional, capacity and finite quality checks on one host, not a broad model evaluation
or a guarantee for other hardware or checkpoints.

## Troubleshooting

- **Do not use `sudo`.** Nothing in the server needs root. A root run creates root-owned cache and
  lease files that later normal runs cannot reuse or clean up, and runs the model server as root.
- **Out of VRAM or no NVLink at startup:** another process is using the GPUs, the cards lack NVLink
  P2P, or they have less than 22 GiB; use a layer-split fallback profile and check `--print-config`.
- **Out of RAM:** the experts alone take about 75 GiB; close other large processes.
- **`numad exclusion requires noninteractive permission`:** set `CPU_NUMA_POLICY=off`, or allow
  passwordless `sudo` for numad's client.
- The startup log reports `--tp 2 active over NVLink`, balanced expert-cache sizes (`4913 + 5177`),
  `STRATA_PEER_HEAD_SPLIT=1`, `STRATA_HC_NATIVE=1: 288 … read natively` and 4-node NUMA placement.

## Development

Patch workflow, experiment worktrees, tests and diagnostics: [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md).

## Upstream and model attribution

Wrapper code and patches: [MIT](LICENSE). [Strata](https://github.com/Niko1221/Strata) (MIT) and its
vendored components keep their licenses in `vendor/strata/`; [upstream.json](upstream.json) records
the pin and patch order. Download the weights separately from OrcaRouter and the drafter from the
Strata release; their pages specify licensing. Results apply to the named checkpoint and settings,
not to every Qwen variant.
