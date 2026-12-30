# Qwen3.8-27B · 2× RTX 2080 Ti 22 GiB NVLink (TP2, llama.cpp)

English · [简体中文](README.zh-CN.md) · [Back to main guide](../../README.md)

Tensor-parallel (`--split-mode tensor`) llama.cpp deployment for **Qwen3.8-27B Q8_0** on **two NVLink-connected RTX 2080 Ti 22 GiB cards**, preserving 8-bit target weights, 8-bit KV at full 262,144 context, original shared-head Q8_0 DFlash2 drafting, GPU vision (64–4096 visual tokens), and automatic GPU/RAM/SSD persistent prefix reuse.

## Target configuration

| Component | Default |
| --- | --- |
| Engine | Pinned `llama.cpp` (`5aeac37a`) + [7 SM75/TP/cache patches](../../engines/llama-cpp/patches/README.md) |
| Target model | [OrcaRouter Qwen3.8-27B-Uncensored GGUF](https://huggingface.co/orcarouter/Qwen3.8-27B-Uncensored-GGUF), **Q8_0** |
| Target KV cache | **Q8_0 K and V**, **262,144 tokens** |
| Speculative decoding | [Inco Qwen3.8-27B-DFlash2 GGUF](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2-GGUF), **Q8_0**, shared target head, **3 proposals** |
| Vision | GPU (`CUDA0`); **64–4096 visual tokens/image** |
| Batching | Target microbatch **1024**, logical batch **2048**, draft microbatch **64** |
| Session reuse | Automatic tiered persistent prefix cache (GPU + RAM + SSD) |
| Practical host RAM | **>= 14 GiB** available for inference (incl. default 512 MiB cache buffer) |

## Performance

Medians of two sequential fresh-process runs on 2× RTX 2080 Ti 22 GiB NVLink: **32,768 or 131,072 cold input tokens, 1,024 natural output tokens**, greedy sampling, normal EOS, no prefix reuse (`prefill / decode` tok/s).

| Route | Peak VRAM (GiB) | 4.2 MP image | 32K code | 128K code | 32K prose | 128K prose |
| --- | ---: | :---: | ---: | ---: | ---: | ---: |
| Unmodified llama.cpp, Q8/Q8 KV/256K, MTP3 | 42.0 | OOM | 941.7 / 65.3 | 633.4 / 44.2 | 939.1 / 49.9 | 631.8 / 35.3 |
| Unmodified llama.cpp, Q8/Q8 KV/256K, Q4 DFlash2-3 | 41.4 | PASS | 944.0 / 71.0 | 652.5 / 49.1 | 942.8 / 51.3 | 650.9 / 38.4 |
| **This route: Q8/Q8 KV/256K, Q8 DFlash2-3** | **41.3** | PASS | **1,148.1 / 73.3** | **793.9 / 63.2** | **1,144.9 / 55.4** | **793.2 / 49.8** |
| vLLM reference: FP8/FP8 KV/220K, MTP3 | 41.6 | PASS | 1,361.3 / 62.2 | 915.6 / 58.9 | 1,368.7 / 49.9 | 915.1 / 48.1 |

### Restart and conversation-switch latency (verified SSD reads)

| Input | Prose TTFT: cold → SSD restore | Code TTFT: cold → SSD restore |
| --- | ---: | ---: |
| 32K | 28.75 s → **2.80 s** | 28.36 s → **2.86 s** |
| 128K | 165.47 s → **7.26 s** | 165.41 s → **6.93 s** |

## Download weights

```bash
MODEL_ROOT="$(pwd)/../models"
mkdir -p "$MODEL_ROOT"

hf download orcarouter/Qwen3.8-27B-Uncensored-GGUF \
  Qwen3.8-27B-Uncensored-Q8_0.gguf \
  mmproj-Qwen3.8-27B-Uncensored-f16.gguf \
  --local-dir "$MODEL_ROOT/orcarouter/Qwen3.8-27B-Uncensored-GGUF"

hf download incoai/Qwen3.8-27B-DFlash2-GGUF \
  Qwen3.8-27B-DFlash2-Q8_0.gguf \
  --local-dir "$MODEL_ROOT/incoai/Qwen3.8-27B-DFlash2-GGUF"
```

## Build & launch

```bash
python3 tools/setup_sources.py --engine llama-cpp
bash build.sh --route qwen3.8-27b-sm75-2gpu-tp2-llamacpp

cp routes/qwen3.8-27b-sm75-2gpu-tp2-llamacpp/config.env.example \
   routes/qwen3.8-27b-sm75-2gpu-tp2-llamacpp/config.env
# Edit GPU_DEVICES, HOST, PORT, KV_CACHE_DIR as needed

bash launcher.sh --route qwen3.8-27b-sm75-2gpu-tp2-llamacpp --print-config
bash launcher.sh --route qwen3.8-27b-sm75-2gpu-tp2-llamacpp
```

### Profiles

| Profile | Description |
| --- | --- |
| `tp-q8kv-262144-q8draft-sharedhead-gpuvision-u1024` *(default)* | TP2, `U1024/B2048/D64`, Q8 shared-head DFlash2-3, GPU vision, persistent cache. |
| `tp-q8kv-262144-q8draft-sharedhead-gpuvision-u512` | TP2, `U512/B2048/D128`, Q8 shared-head DFlash2-3, GPU vision, persistent cache. |
| `tp-q8kv-262144-q4draft-sharedhead-gpuvision-u512` | TP2 fallback using `Q4_K_M` shared-head DFlash2-3. |
| `layer-q8kv-262144-q8draft-gpuvision` | Non-NVLink layer-split (`35,31`) historical fallback. |

### Model switching & alternate quants

Override `TARGET_MODEL`, `VISION_MODEL`, or `DRAFT_MODEL` in `config.env`, via a Git-ignored
sibling `CONFIG_FILE=config.<variant>.env`, or via caller env vars (bare subpaths resolve under
`MODEL_ROOT`; the SSD prefix cache content-hashes model identity automatically). Validated
commented blocks are included in [`config.env.example`](config.env.example), including:
- **Unsloth `Qwen3.8-27B-Q8_0`** (`27.1 GiB`): passes full 256K with `DRAFT_QUANT=Q4_K_M` + `UBATCH=512` (single-GPU `CUDA1` draft fits with `~1,058 / 866 MiB` free).
- **Unsloth `Qwen3.8-27B-UD-Q8_K_XL`** (`29.3 GiB`, 53 `BF16` tensors): compatibility-verified via SM75 FP32 fallback at `MAX_CONTEXT=196608` + `DRAFT_QUANT=Q4_K_M` + `UBATCH=512`, or full `262144` with `DRAFT_ENABLED=0`.

### Optional code-focused tuning

For approx. **+11% 32K code decode** (at the cost of slower prefill and ~20% slower prose decode), override all four values in `config.env`:

```dotenv
UBATCH=1280
BATCH=2560
DRAFT_UBATCH=256
DRAFT_TOKENS=6
```
