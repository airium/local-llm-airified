# Muse Glimmer 1.5 30B · 2× RTX 2080 Ti 22 GiB NVLink (TP2, llama.cpp)

English · [简体中文](README.zh-CN.md) · [Back to main guide](../../README.md)

Tensor-parallel (`--split-mode tensor`) `llama.cpp` deployment for **Muse Glimmer 1.5 30B `Q8_0`** on **two NVLink-connected RTX 2080 Ti 22 GiB cards**, preserving ~8-bit target weights (`27.58 GiB`), fused `Q8_0` KV at **262,144** context (expandable up to **384K** with GPU vision or **512K** with CPU/off vision), shared-head `Q8_0` DFlash2-7 speculative decoding, full **4.2 MP** GPU vision (`64–4096` visual tokens), and restart-surviving SSD prefix caching (`--cache-disk`).

## Target configuration

| Component | Default |
| --- | --- |
| Engine | Pinned `llama.cpp` ([`38eff1303`](https://github.com/ggml-org/llama.cpp/tree/38eff1303a14f3a2e8fd0f8a3258622b5d633299)) + [5 SM75/TP2/GQA-16/DFlash2 patches](../../engines/llama-cpp/patches-38eff1303/README.md) |
| Target model | [AtomicChat Muse-Glimmer-1.5-30B-Uncensored-GGUF](https://huggingface.co/AtomicChat/Muse-Glimmer-1.5-30B-Uncensored-GGUF), **Q8_0** (`27.58 GiB`, 52 layers: 39 SWA-2048 + 13 Global, 32 Q / 2 KV = 16:1 GQA) |
| Target KV cache | **Q8_0 K and V**, **262,144 tokens** default (`F16` KV optional profile included) |
| Speculative decoding | `dflash-Muse-Glimmer-1.5-30B-Q8_0.gguf` (`2.76 GiB`), shared target head/embeddings on `CUDA1`, **7 proposals** (8-token target verify = 2 exact FA tiles) |
| Vision | `mmproj-Muse-Glimmer-1.5-30B-Uncensored-F16.gguf` (`3.58 GiB`), GPU (`CUDA0`), **64–4096 visual tokens/image** |
| Batching | Target microbatch **1024**, logical batch **2048**, draft microbatch **64** |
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
| **This route: TP2 + `Q8_0` KV + Q8 DFlash2-7 (default)** | **20.48 / 18.12 GiB** (`1,040 / 3,464 MiB` free) | **PASS** (`18.3 s`) | **1,340.5 / 73.42** | **1,142.0 / 67.28** | **1,338.6 / 50.67** | **1,142.2 / 46.53** |
| *Optional `F16` KV profile: TP2 + `F16` KV + Q8 DFlash2-7* | *21.27 / 18.90 GiB* (`236 / 2,662 MiB` free) | *PASS (`17.6 s`)* | *1,351.0 / 77.09* | *1,150.3 / 79.74* | *1,348.2 / 47.06* | *1,149.6 / 44.35* |

*\*Unmodified layer-split OOMs on `CUDA0` at default `-ts 1,1` with GPU vision (`22,008 MiB`); even manually rebalanced to `0.47,0.53`, this TP2 route is **2.00×–2.10× faster in decode**, **+40–49% faster in prefill**, and frees **+3.29 GiB** more VRAM on GPU 1.*

### Restart prefix reuse latency (verified NVMe SSD reads, `--cache-disk`)

| Workload | Cold TTFT / Total | Fresh-process SSD restore | Reused tokens | SSD read time / size | Parity |
| --- | ---: | ---: | ---: | ---: | :---: |
| 32K code (`32,768` tok) | 27.85 s | **0.64 s** (`43×` faster) | 32,763 / 32,768 | `0.14 s` (`466 MiB`) | Bitwise identical |
| 128K code (`131,072` tok) | ~115 s | **1.41 s** (`81×` faster) | 131,067 / 131,072 | `0.39 s` (`1,131 MiB`) | Bitwise identical |
| 4.2 MP image (`2560×1600`, `4,166` tok) | 18.24 s | **5.46 s** (`3.3×` faster) | 4,161 / 4,166 | `0.06 s` (`197 MiB`) | Exact OCR match |

Corrupt/truncated `.cache` files are automatically purged on load with clean cold recovery.

## Context length turning points (`MAX_CONTEXT`)

Muse Glimmer 1.5 supports up to **1,048,576** native context tokens, while default stays at **262,144** (256K). Measured 2× 22 GiB RTX 2080 Ti limits (`U1024/B2048`, `Q8_0` DFlash2-7):

| `MAX_CONTEXT` | KV Format | `VISION_MODE` | Peak VRAM (`GPU0 / GPU1`) | Free VRAM (`GPU0 / GPU1`) | Status |
| ---: | :---: | :---: | ---: | ---: | :---: |
| **262,144 (256K, default)** | `Q8_0` | `gpu` (`64–4096`) | 20.48 / 18.12 GiB | 1,040 / 3,464 MiB | **PASS** (4.2 MP OCR + 256K needle `MUSE-ORBIT-9421`) |
| **393,216 (384K)** | `Q8_0` | `gpu` (`64–4096`) | 21.05 / 18.78 GiB | 458 / 2,780 MiB | **PASS** |
| 524,288 (512K) | `Q8_0` | `gpu` (`64–4096`) | — | — | **OOM** (`mmproj` 1.43 GiB CUDA0 compute buffer) |
| **524,288 (512K)** | `Q8_0` | `cpu` or `off` | 16.71 / 19.53 GiB | 4,906 / 2,018 MiB | **PASS** |
| 262,144 (256K) | `F16` | `gpu` (`64–4096`) | 21.27 / 18.90 GiB | 236 / 2,662 MiB | **PASS** (4.2 MP OCR, tight GPU 0 headroom) |
| 393,216 (384K) | `F16` | `cpu` or `off` | 17.06 / 19.90 GiB | 4,540 / 1,638 MiB | **PASS** |
| 524,288 (512K) | `F16` | `cpu` or `off` | 18.13 / 20.95 GiB | 3,452 / 564 MiB | **PASS** |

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

*(Optional `Q4_0` drafter `dflash-Muse-Glimmer-1.5-30B-Q4_0.gguf` saves `1.29 GiB` on `CUDA1` at the cost of `-6% to -11%` decode speed.)*

## Build & launch

```bash
# Prepare the pinned llama.cpp 38eff1303 worktree (does not disturb Qwen3.8-27B's 5aeac37a pin):
python3 tools/setup_sources.py \
  --manifest routes/muse-glimmer-1.5-30b-sm75-2gpu-tp2-llamacpp/upstream.json

# Build into build/llama-cpp/sm75-muse-glimmer/:
bash build.sh --route muse-glimmer-1.5-30b-sm75-2gpu-tp2-llamacpp

cp routes/muse-glimmer-1.5-30b-sm75-2gpu-tp2-llamacpp/config.env.example \
   routes/muse-glimmer-1.5-30b-sm75-2gpu-tp2-llamacpp/config.env
# Edit GPU_DEVICES, HOST, PORT, MAX_CONTEXT, KV_CACHE_DIR as needed

bash launcher.sh --route muse-glimmer-1.5-30b-sm75-2gpu-tp2-llamacpp --print-config
bash launcher.sh --route muse-glimmer-1.5-30b-sm75-2gpu-tp2-llamacpp
```

### Profiles

| Profile | Description |
| --- | --- |
| `tp-q8kv-262144-q8draft-sharedhead-gpuvision-u1024` *(default)* | TP2, `U1024/B2048/D64`, fused `Q8_0` KV, shared-head `Q8_0` DFlash2-7, GPU vision (`64–4096`), `--cache-disk`. |
| `tp-f16kv-262144-q8draft-sharedhead-gpuvision-u1024` | TP2, lossless `F16` KV, shared-head `Q8_0` DFlash2-7, GPU vision (`236 MiB` free on GPU 0). |
| `tp-q8kv-262144-q4draft-sharedhead-gpuvision-u1024` | TP2 with `Q4_0` shared-head DFlash2-7 (`+1.29 GiB` extra GPU 1 headroom). |
| `layer-q8kv-262144-q8draft-gpuvision` | Non-NVLink layer-split (`0.47,0.53`) fallback. |

### Notes on Harmony reasoning & persistent cache

- **Reasoning:** Muse Glimmer 1.5 uses Harmony reasoning channels (`to=self` / `to=user`). Keep `REASONING=auto` (default) so `--jinja` renders the native template cleanly without prematurely cutting off `to=user` responses on low `max_tokens`.
- **Disk cache sizing:** Upstream `--cache-disk` spills entries from `--cache-ram` on eviction and flushes active RAM entries on graceful `SIGTERM` shutdown. Keep `KV_CACHE_RAM_MIB >= 4096` (default `8192`) so 128K–256K states (`~1.1–2.0 GiB`) fit in RAM and persist cleanly across restarts.
