# Route: `qwen3.8fn-sm75-1gpu`

[English](README.md) · [简体中文](README.zh-CN.md) · [Repository overview](../../README.md)

Single-card deployment for **Qwen3.8-Flash-Next** (`Q4_K_M`) on **one 22 GiB RTX 2080 Ti (SM75)**
using the shared promoted Strata `0.1.78` SM75 build, **32K prefill chunking**, full 256K INT8 KV
context, DFlash2 speculative decoding, adaptive GPU expert caching, RAM expert offload, and
restart-surviving `v2` prefix persistence.

## Target configuration

| Component | Default |
| --- | --- |
| Target model | [OrcaRouter Qwen3.8-Flash-Next-Uncensored GGUF](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF), **Q4_K_M** (three shards) |
| Experts | 48 layers × 512 experts, 10 routed per token; **4,038 / 24,576 slots (16.4%, 12.31 GiB VRAM)** managed by Strata's mid-coverage adaptive cache, the rest computed from RAM by the CPU |
| KV cache | **INT8**, fully on GPU |
| Context | **262144 cells** (eight reserved by the engine) |
| Speculative decoding | Strata **DFlash2** drafter pack, confidence 0.5 |
| Parallelism | **1 GPU** (`tp=1`, `STRATA_PEER_HEAD_SPLIT=0`); **one request at a time** |
| Prefill | **32768-token** chunks (`--prefill 32768`, borrowing 2,654 cache slots / 8.08 GiB during prefill; `auto` 8192-token profiles also included) |
| Vision | F16 projector on the **CPU** recommended (`VISION_MODE=cpu`) to keep VRAM for the expert cache |
| Session reuse | Native `v2` single-stage (`0:48`) persistent prefix snapshots (`-persistent` default; verified byte-exact across restarts) |

## Performance

Measured uncontended on **1× RTX 2080 Ti 22 GiB** (SM75, PCIe 3.0 x16, EPYC 7B13 NPS4, 2-run
fresh-process mean) using the exact same raw-token harness as `qwen3.8fn-sm75-2gpu-tp2` on the same
OrcaRouter `Q4_K_M` checkpoint:

| Route | GPUs | 32K code | 128K code | 32K prose | 128K prose |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Default (`qwen3.8fn-sm75-1gpu`, `--prefill 32768`, client stream)** | **1** | **1952 / 98.67** | **1906 / 99.24** | **1983 / 80.91** | **1907 / 76.55** |
| *Default (native engine counters)* | *1* | *1956 / 98.55* | *1908 / 99.08* | *1987 / 80.87* | *1909 / 76.48* |
| *Earlier `auto` (8192) profile, contended host (28 cores)* | *1* | *1221 / 91.50* | *1186 / 91.78* | *1236 / 63.26* | *1190 / 76.78* |
| 2× 2080 Ti `0.1.78` SM75 layer-split (uncontended) | 2 | 2137 / 91.43 | 2465 / 93.87 | 2186 / 79.12 | 2482 / 76.96 |
| 2× 2080 Ti `0.1.78` NVLink TP2 (`qwen3.8fn-sm75-2gpu-tp2`) | 2 | 3333 / 121.25 | 3288 / 122.80 | 3412 / 106.34 | 3302 / 102.74 |

Cells show **prefill / decode tokens/s** for **32768 or 131072 cold input tokens and 1024 natural
output tokens** (greedy, normal EOS, no prefix reuse, warm-up excluded).

### Observed resource, alignment & validation notes

- **Peak GPU VRAM & RAM:** **21,394 MiB** (`20.89 GiB`) on a 22 GiB 2080 Ti (**861 MiB** free after
  loading, **777 MiB** free after 6-token CUDA graph capture; peak power `271 W`); **156.6 GiB** RAM
  free out of 256 GiB (~**100 GiB** used, `100.0%` 4-node NUMA locality, `0` swap, `19.5 s` cold
  startup). Ordinary 11 GiB 2080 Ti cards cannot fit this route.
- **Decode expert cache hit rate:** **72.0%–76.3%** despite holding only 16.4% of experts in VRAM
  (`4,038` slots), surpassing 2× 2080 Ti layer-split on code decode (`98.7–99.2` vs. `91.4–93.9 tok/s`)
  and reaching 75–81% of 2× NVLink TP2 decode.
- **Alignment with `4gpu-dp4` C=1:** Under the `/v1/chat/completions` streaming harness used for the
  4-GPU concurrency study (whose chat template adds ~24 tokens, pushing `32,792` tokens across the
  `32,768` chunk boundary into two `16,396`-token chunks and `131,096` into five `26,219`-token
  chunks), standalone `1gpu` measures **1652 / 96.7** (32K code), **1649 / 78.6** (32K prose),
  **1831 / 98.7** (128K code), and **1830 / 75.9** (128K prose) — matching `qwen3.8fn-sm75-4gpu-dp4`
  C=1 (`1645 / 97.2`, `1681 / 76.3`) within 1–2%.
- **Full-window 262K verification:** Verified **260,651 cold input tokens** (`1,796.4 tok/s` native
  prefill) + `229` output tokens (`74.0 tok/s`), needle `ORBIT-9421` recovered verbatim at `21,394 MiB`
  peak VRAM and `0` swap.
- **Restart prefix reuse (`STRATA_SESSION_VERIFY=1`):** Verified byte-exact `v2` single-stage
  (`0:48`) save/restore (`246 ms` save, `381 ms` restore) on `q4km-int8kv-256k-dflash2-sm75-1gpu-32k-hcnative-persistent`:
  a fresh process reused **6,361 / 6,386** tokens (`prompt_tokens_details.cached_tokens=6361`),
  cutting turn wall time from `6.86 s` to `1.44 s`.

## Quick start

Complete the [shared setup and build](../../README.md#setup) once from the repository root, then:

```bash
# Optional route-specific overrides (inherits shared paths from repo-root config.env)
cp routes/qwen3.8fn-sm75-1gpu/config.example.env routes/qwen3.8fn-sm75-1gpu/config.env

# Launch interactively via the root TUI menu:
bash launcher.sh

# Or launch directly via CLI:
bash launcher.sh --route qwen3.8fn-sm75-1gpu --gpu 0 --port 3894 --print-config
bash launcher.sh --route qwen3.8fn-sm75-1gpu --gpu 0 --port 3894
bash routes/qwen3.8fn-sm75-1gpu/serve.sh --gpu 2 --port 3894
```

When co-hosting this route alongside a 2-GPU instance on one 64-core EPYC host, set disjoint cores
in `routes/qwen3.8fn-sm75-1gpu/config.env` (`STRATA_HOST_CORE` accepts `first`, `last`, or a numeric
CPU ID matching the card's local PCIe NUMA node):

```bash
STRATA_HOST_CORE=last
STRATA_POOL_CORES=9-15,24-30,40-46,56-62
```

## Profiles

All profiles live in [`profiles/`](profiles/):

| Profile | Use |
| --- | --- |
| `…-sm75-1gpu-32k-hcnative-persistent` (**default**) | Single 22 GiB SM75 card, `--prefill 32768`, native HC reads, SM75 kernels, verified persistent `v2` prefixes. |
| `…-sm75-1gpu-32k-hcnative` | Same 32K-prefill single-card SM75 route without automatic disk prefix snapshots. |
| `…-sm75-1gpu-auto-persistent` | Conservative `auto` (`8192`-token) prefill chunking (borrows fewer slots during prefill) with persistent `v2` prefixes. |
| `…-sm75-1gpu-auto` | Conservative `auto` (`8192`-token) prefill chunking without automatic disk prefix snapshots. |
