# Muse Glimmer 1.5 30B · 2× RTX 2080 Ti 22 GiB NVLink (TP2, llama.cpp)

English · [简体中文](README.zh-CN.md) · [Back to main guide](../../README.md)

Tensor-parallel (`--split-mode tensor`) `llama.cpp` deployment for **Muse Glimmer 1.5 30B `Q8_0`** on **two NVLink-connected RTX 2080 Ti 22 GiB cards**, with symmetric VRAM usage across both cards: ~8-bit target weights (`27.58 GiB`), fused `Q8_0` KV at **262,144** context (expandable up to **384K–512K** with GPU vision or **896K–1M** with CPU/off vision), fixed **TP2** shared-head `Q8_0` DFlash2-7 speculative decoding, fixed **PP2** layer-split **4.2 MP** GPU vision (`64–4096` visual tokens), optional `PARALLEL=2` unified-KV concurrency, and restart-surviving SSD prefix caching (`--cache-disk`).

## Target configuration

| Component | Default |
| --- | --- |
| Engine | Pinned `llama.cpp` ([`38eff1303`](https://github.com/ggml-org/llama.cpp/tree/38eff1303a14f3a2e8fd0f8a3258622b5d633299)) + [7 SM75/TP2/PP2/GQA-16/DFlash2 patches](../../engines/llama-cpp/patches-38eff1303/README.md) |
| Target model | [AtomicChat Muse-Glimmer-1.5-30B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF), **Q8_0** (`27.58 GiB`, 52 layers: 39 SWA-2048 + 13 Global, 32 Q / 2 KV = 16:1 GQA) |
| Target KV cache | **Q8_0 K and V**, **262,144 tokens** default (`F16` KV optional profile included) |
| Speculative decoding | `dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf` (`2.76 GiB`), fixed **TP2** across both GPUs (`1,183 MiB/GPU` split layers, shared target head/embeddings, direct GPU device features, shared NCCL comm), **7 proposals** (8-token target verify = 2 exact FA tiles) |
| Vision | `mmproj-Muse-Glimmer-1.5-30B-Uncensored-F16.gguf` (`3.58 GiB`), fixed **PP2** layer-split (`CUDA0,CUDA1`: `1,845 / 1,826 MiB`), **64–4096 visual tokens/image** |
| Batching & slots | Target microbatch **1024**, logical batch **2048**, draft microbatch **64**, default `PARALLEL=1` (`PARALLEL=2` auto-enables `--kv-unified`) |
| Session reuse | Upstream `--cache-disk` + `--cache-ram 8192` (automatic SSD spill/flush + corruption recovery) |
| Practical host RAM | **>= 32 GiB** available (**~38 GiB** with 8 GiB `--cache-ram`; process RSS ~28.3 GiB mmap'd weights) |

## Performance

Means of two sequential uncontended fresh-process runs on 2× RTX 2080 Ti 22 GiB NVLink (100% bitwise-identical outputs across runs): **32,768 or 131,072 cold input tokens, 1,024 natural output tokens**, greedy sampling, normal EOS, no prefix reuse (`prefill / decode` tok/s, GPU vision loaded `64–4096`).

| Route (`262K` ctx, GPU vision `64–4096`) | Peak VRAM (`GPU0 / GPU1`) | 4.2 MP OCR | 32K code | 128K code | 32K prose | 128K prose |
| --- | ---: | :---: | ---: | ---: | ---: | ---: |
| Unmodified `38eff1303`, TP2 + DFlash2 | — | CRASH | *Assertion fail (`SPLIT_AXIS_0`)* | — | — | — |
| Unmodified `38eff1303`, TP2 target-only (`Q8_0` KV) | 20.35 / 15.27 GiB | PASS | 1,339.2 / 29.71 | 1,072.3 / 24.09 | 1,327.5 / 29.70 | 1,071.7 / 24.09 |
| Unmodified `38eff1303`, Layer-split (`0.47,0.53`)* + Q8 DFlash2-7 | 20.64 / 21.33 GiB (`174 MiB` free) | PASS | 936.8 / 36.01 | 766.4 / 33.61 | 955.8 / 24.09 | 767.0 / 23.00 |
| Airified TP2 target-only (`Q8_0` KV, no draft) | 20.22 / 15.13 GiB | PASS | 1,367.5 / 32.17 | 1,149.8 / 31.25 | 1,361.5 / 32.17 | 1,149.5 / 31.26 |
| **This route: TP2 + `Q8_0` KV + TP2 Q8 DFlash2-7 + PP2 GPU vision (default)** | **20.34 / 20.55 GiB** (`1,182 / 968 MiB` free) | **PASS** (`18.3 s`) | **1,344.6 / 73.12** | **1,143.5 / 66.13** | **1,345.6 / 50.80** | **1,142.9 / 45.67** |
| *Optional `F16` KV profile: TP2 + `F16` KV + TP2 Q8 DFlash2-7 + PP2 GPU vision* | *21.13 / 21.33 GiB* (`380 / 168 MiB` free) | *PASS (`18.8 s`)* | *1,349.8 / 75.89* | *1,148.4 / 78.07* | *1,352.2 / 46.50* | *1,148.4 / 43.84* |

*\*Unmodified layer-split OOMs on `CUDA0` at default `-ts 1,1` with GPU vision (`22,008 MiB`); even manually rebalanced to `0.47,0.53`, this balanced TP2/PP2 route is **1.97×–2.11× faster in decode** and **+41–49% faster in prefill**, while keeping both GPUs symmetric within `~162–214 MiB` (`1,262 / 1,100 MiB` free during text, `1,182 / 968 MiB` during 4.2 MP OCR).*

### 2-Slot Concurrency (`PARALLEL=2`, `--kv-unified`)

With `PARALLEL=2` (`--kv-unified` enabled automatically), two active sessions share the unified KV pool with balanced VRAM across both GPUs:
- **Short-prompt concurrent decode (C=2):** **`149.1 tok/s`** aggregate at `256K` with PP2 GPU vision (`20.31 / 20.50 GiB`, `1,212 / 1,024 MiB` free) and **`144.6 tok/s`** aggregate at `512K` with CPU vision (`18.60 / 18.77 GiB`, `2,968 / 2,792 MiB` free) — **+54%–59%** over solo short-prompt decode (`94.0 tok/s`).
- **Simultaneous cold 32K/128K waves (`512K` unified KV, `VISION_MODE=cpu`, `1,024` output each, `0` cached):** `32K code` **`69.1 s`** (`1.11×` faster wall-clock than 2 sequential C=1 runs), `32K prose` **`77.8 s`** (`1.15×` faster), `128K code` **`284.2 s`**, `128K prose` **`291.0 s`**, peaking at **`18.61 / 18.78 GiB`** (`2,954 / 2,780 MiB` free).

### Restart prefix reuse latency (verified NVMe SSD reads, `--cache-disk`)

| Workload | Cold TTFT / Total | Fresh-process SSD restore | Reused tokens | SSD read time / size | Parity |
| --- | ---: | ---: | ---: | ---: | :---: |
| 32K code (`32,768` tok) | 27.85 s | **0.64 s** (`43×` faster) | 32,763 / 32,768 | `0.14 s` (`466 MiB`) | Bitwise identical |
| 128K code (`131,072` tok) | ~115 s | **1.41 s** (`81×` faster) | 131,067 / 131,072 | `0.39 s` (`1,131 MiB`) | Bitwise identical |
| 4.2 MP image (`2560×1600`, `4,166` tok, PP2 GPU vision) | 18.40 s | **5.57 s** (`3.3×` faster) | 4,161 / 4,166 | `0.06 s` (`197 MiB`) | Bitwise identical |

Corrupt/truncated `.cache` files are automatically purged on load with clean cold recovery.

## Context length turning points (`MAX_CONTEXT`)

Muse Glimmer 1.5 supports up to **1,048,576** native context tokens, while default stays at **262,144** (256K). Measured symmetric 2× 22 GiB RTX 2080 Ti limits (`U1024/B2048`, TP2 DFlash2-7 + PP2 GPU vision):

| `MAX_CONTEXT` | KV / Draft | `VISION_MODE` | Peak VRAM (`GPU0 / GPU1`) | Free VRAM (`GPU0 / GPU1`) | Status |
| ---: | :---: | :---: | ---: | ---: | :---: |
| **262,144 (256K, default)** | `Q8_0` / `Q8_0` | `gpu` PP2 (`64–4096`) | 20.34 / 20.55 GiB | 1,182 / 968 MiB | **PASS** (4.2 MP OCR + 256K needle + `PARALLEL=2`) |
| **393,216 (384K)** | `Q8_0` / `Q8_0` | `gpu` PP2 (`64–4096`) | 21.09 / 21.30 GiB | 420 / 206 MiB | **PASS** (4.2 MP OCR `18.6 s`) |
| 524,288 (512K) | `Q8_0` / `Q8_0` | `gpu` PP2 (`64–4096`) | — | — | **OOM** (`~260 MiB` short on GPU 0) |
| **524,288 (512K)** | `Q8_0` / `Q8_0` | `gpu` PP2 (`IMAGE_MAX_TOKENS=2048`) | 21.03 / 21.22 GiB | 476 / 280 MiB | **PASS** (4.2 MP OCR `9.5 s`) |
| **524,288 (512K)** | `Q8_0` / `Q4_0` | `gpu` PP2 (`64–4096`) | 21.13 / 21.30 GiB | 374 / 208 MiB | **PASS** (4.2 MP OCR `18.7 s`) |
| **524,288 (512K)** | `Q8_0` / `Q8_0` | `cpu` or `off` (`PARALLEL=2`) | 18.60 / 18.77 GiB | 2,968 / 2,792 MiB | **PASS** (`144.6 tok/s` C=2 decode) |
| **786,432 (768K)** | `Q8_0` / `Q8_0` | `cpu` or `off` | 20.02 / 20.17 GiB | 1,512 / 1,362 MiB | **PASS** |
| **917,504 (896K)** | `Q8_0` / `Q8_0` | `cpu` or `off` | 20.77 / 20.91 GiB | 750 / 600 MiB | **PASS** |
| **1,048,576 (1M)** | `Q8_0` / `Q4_0` | `cpu` or `off` | 20.81 / 20.91 GiB | 704 / 604 MiB | **PASS** (full native 1M context) |
| 262,144 (256K) | `F16` / `Q8_0` | `gpu` PP2 (`64–4096`) | 21.13 / 21.33 GiB | 380 / 168 MiB | **PASS** (4.2 MP OCR `18.8 s`) |

## Model & quantization switching

This route accepts any standard Muse Glimmer 1.5 GGUF checkpoint and quantization (`Q8_0`, `Q6_K`,
`Q6_K_P`, `Q5_K_M`, `Q4_K_M`, `UD-*`, `IQ4_*`, etc.) via `TARGET_MODEL`, `VISION_MODEL`, and
`DRAFT_MODEL` in `config.env`, a sibling `CONFIG_FILE=config.<variant>.env`, or caller env vars.
Bare subpaths resolve automatically under `MODEL_ROOT`, `tools/gguf_preflight.py` validates GGUF
headers before launch, and Patch 04 (`GGML_CUDA_SM75_MMVQ_MAX_N=auto`) applies a Turing SM75
per-quant crossover across all 18 MMQ-supported types (lifting end-to-end 32K code decode by
**+40.3%** on `Q4_K_M` and **+48.4%** on `Q6_K` vs. stock MMVQ at `N=8`). Non-native `BF16` and
`NVFP4` tensors (for example Unsloth `dflash-BF16` / `dflash-NVFP4`) also run cleanly via
compatibility fallback without SM75-specific optimization.

### Validated variants (262K `Q8_0` KV, TP2 DFlash2-7, PP2 GPU vision `64–4096`, cold 1,024 output)

| Variant (`TARGET` · `DRAFT` · `MMPROJ`) | 32K code | 128K code | 32K prose | 128K prose | Peak VRAM (`GPU0 / GPU1`) | 4.2 MP OCR |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| **Unsloth `Q8_0`** · `unsloth/dflash-Q8_0` · `mmproj-Q8_0` *(recommended projector)* | **1,342.4 / 76.09** | **1,139.6 / 61.47** | **1,346.1 / 50.64** | **1,139.2 / 38.40** | **19.78 / 20.00 GiB** (`1,760 / 1,534 MiB` free)* | **PASS (`10.7 s`)** |
| **AtomicChat Uncensored `Q8_0`** *(default)* · `AtomicChat/dflash-Q8_0` · `mmproj-F16` | **1,344.6 / 73.12** | **1,143.5 / 66.13** | **1,345.6 / 50.80** | **1,142.9 / 45.67** | 20.34 / 20.55 GiB (`1,182 / 968 MiB` free) | **PASS (`14.6 s`)** |
| **AtomicChat Uncensored `Q4_K_M`** (`15.8 GiB`) · `AtomicChat/dflash-Q8_0` · `mmproj-F16` | **1,249.4 / 86.31** | **1,066.9 / 78.26** | **1,249.3 / 56.42** | **1,067.5 / 52.91** | **14.84 / 15.07 GiB** (`6,818 / 6,580 MiB` free) | PASS |
| **HauhauCS Aggressive `Q6_K_P`** (`24.6 GiB`) · `HauhauCS/dflash-Q8_0` · `mmproj-f16` | 1,255.3 / 69.46 | 1,076.2 / 62.64 | 1,260.4 / 48.74 | 1,077.4 / 46.13 | 19.00 / 19.31 GiB (`2,562 / 2,236 MiB` free) | **PASS (`15.3 s`)** |
| **HauhauCS Aggressive `Q6_K_P`** · `HauhauCS/dflash-Q4_K` (`1.53 GiB`) · `mmproj-f16` | 1,252.4 / 70.35 | 1,075.9 / 62.70 | 1,259.3 / 48.68 | 1,076.4 / 44.19 | 18.33 / 18.60 GiB (`3,242 / 2,966 MiB` free) | PASS |
| **Abiray Abliterated `Q6_K`** (`21.9 GiB`) · `AtomicChat/dflash-Q8_0` · `mmproj-BF16` | 1,197.5 / 73.85 | 1,032.2 / 67.38 | 1,201.7 / 49.15 | 1,032.9 / 50.05 | 17.68 / 17.96 GiB (`3,906 / 3,622 MiB` free) | **PASS (`14.5 s`)** |
| *Abiray Abliterated `Q6_K` target-only (`DRAFT_ENABLED=0`)* · `mmproj-BF16` | *1,210.6 / 33.73* | *1,032.9 / 25.46* | *1,208.5 / 33.69* | *1,033.3 / 25.46* | *15.67 / 15.72 GiB (`5,970 / 5,912 MiB` free)* | *PASS* |

*\*Unsloth `Q8_0` text rates were measured with `mmproj-BF16` (`20.43 / 20.66 GiB`); switching to `unsloth/mmproj-Q8_0` (`1.91 GiB`) runs 4.2 MP PP2 OCR **29% faster** (`10.73 s` vs. `14.53–14.57 s`, identical `ORBIT 7319` output) while freeing **`+730 MiB/GPU`** (`20,254 / 20,480 MiB` peak = `1,760 / 1,534 MiB` free). `unsloth/mmproj-Q4_K_M` (`1.55 GiB`) also passes OCR (`11.44 s`, `1,958 / 1,696 MiB` free).*

All five validated variant blocks are pre-populated as commented presets inside
[`config.env.example`](config.env.example) for one-step comment-in/out switching. To toggle between
e.g. Unsloth (daily driver) and AtomicChat (uncensored) without editing `config.env`, create a
Git-ignored sibling file `routes/muse-glimmer-1.5-30b-sm75-2gpu-tp2-llamacpp/config.atomic.env`:

```bash
source "${ROUTE_DIR}/config.env"
TARGET_MODEL=AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF/Muse-Glimmer-1.5-30B-Uncensored-Q8_0.gguf
VISION_MODEL=AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF/mmproj-Muse-Glimmer-1.5-30B-Uncensored-F16.gguf
DRAFT_MODEL=AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF/dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf
SERVED_NAME=muse-glimmer-1.5-30b-atomic-q8
```

Then launch either one with the same shared `--cache-disk` directory (entries are keyed by
model/mmproj/draft identity automatically):

```bash
bash launcher.sh --route muse-glimmer-1.5-30b-sm75-2gpu-tp2-llamacpp                             # default config.env
CONFIG_FILE=config.atomic.env bash launcher.sh --route muse-glimmer-1.5-30b-sm75-2gpu-tp2-llamacpp
```

## Download weights

```bash
MODEL_ROOT="$(pwd)/../models"
mkdir -p "$MODEL_ROOT"

hf download AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF \
  Muse-Glimmer-1.5-30B-Uncensored-Q8_0.gguf \
  mmproj-Muse-Glimmer-1.5-30B-Uncensored-F16.gguf \
  dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf \
  --local-dir "$MODEL_ROOT/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF"
```

*(Optional `Q4_0` drafter `dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf` saves `~670 MiB/GPU` under TP2 — unlocking `512K` with 4,096-token PP2 GPU vision and full `1M` with CPU vision — at `-6% to -11%` decode speed.)*

## Build & launch

```bash
# Prepare the pinned llama.cpp 38eff1303 worktree (does not disturb Qwen3.8-27B's 5aeac37a pin):
python3 tools/setup_sources.py \
  --manifest routes/muse-glimmer-1.5-30b-sm75-2gpu-tp2-llamacpp/upstream.json

# Build into build/llama-cpp/sm75-muse-glimmer/:
bash build.sh --route muse-glimmer-1.5-30b-sm75-2gpu-tp2-llamacpp

cp routes/muse-glimmer-1.5-30b-sm75-2gpu-tp2-llamacpp/config.env.example \
   routes/muse-glimmer-1.5-30b-sm75-2gpu-tp2-llamacpp/config.env
# Edit GPU_DEVICES, HOST, PORT, MAX_CONTEXT, PARALLEL, VISION_MODE, KV_CACHE_DIR as needed

bash launcher.sh --route muse-glimmer-1.5-30b-sm75-2gpu-tp2-llamacpp --print-config
bash launcher.sh --route muse-glimmer-1.5-30b-sm75-2gpu-tp2-llamacpp
```

### Profiles

| Profile | Description |
| --- | --- |
| `tp-q8kv-262144-q8draft-sharedhead-gpuvision-u1024` *(default)* | TP2, `U1024/B2048/D64`, fused `Q8_0` KV, TP2 shared-head `Q8_0` DFlash2-7, PP2 GPU vision (`64–4096`), `--cache-disk`. |
| `tp-f16kv-262144-q8draft-sharedhead-gpuvision-u1024` | TP2, lossless `F16` KV, TP2 shared-head `Q8_0` DFlash2-7, PP2 GPU vision (`380 / 168 MiB` free). |
| `tp-q8kv-262144-q4draft-sharedhead-gpuvision-u1024` | TP2 with TP2 `Q4_0` shared-head DFlash2-7 (`~670 MiB/GPU` extra headroom; enables `512K` PP2 GPU vision or `1M` CPU vision). |
| `layer-q8kv-262144-q8draft-gpuvision` | Non-NVLink layer-split (`0.47,0.53`) fallback (single-GPU `CUDA1` draft / `CUDA0` vision). |

### Notes on Harmony reasoning & persistent cache

- **Reasoning:** Muse Glimmer 1.5 uses Harmony reasoning channels (`to=self` / `to=user`). Keep `REASONING=auto` (default) so `--jinja` renders the native template cleanly without prematurely cutting off `to=user` responses on low `max_tokens`.
- **Disk cache sizing:** Upstream `--cache-disk` spills entries from `--cache-ram` on eviction and flushes active RAM entries on graceful `SIGTERM` shutdown. Keep `KV_CACHE_RAM_MIB >= 4096` (default `8192`) so 128K–256K states (`~1.1–2.0 GiB`) fit in RAM and persist cleanly across restarts.
