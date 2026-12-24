# Route: `qwen3.8fn-sm75-1gpu-strata`

[English](README.md) · [简体中文](README.zh-CN.md) · [Repository overview](../../README.md)

Single-card deployment for **Qwen3.8-Flash-Next** (`Q4_K_M`) on **one 22 GiB RTX 2080 Ti (SM75)**
using the shared promoted Strata `0.1.78` SM75 build, **32K prefill chunking**, **elastic VMM KV↔expert
sharing (`--kv-grow`)**, full 256K INT8 KV context, DFlash2 speculative decoding, adaptive GPU expert
caching, RAM expert offload, and restart-surviving `v2` prefix persistence.

## Target configuration

| Component | Default |
| --- | --- |
| Target model | [OrcaRouter Qwen3.8-Flash-Next-Uncensored GGUF](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF), **Q4_K_M** (three shards) |
| Experts | 48 layers × 512 experts, 10 routed per token; **4,981 / 24,576 slots (20.3%, 15.17 GiB VRAM)** at ≤16K via `--kv-grow`, dynamically shrinking to **4,889 slots** at 32K, **4,504** at 128K, and **4,043** at full 262K; remainder computed from RAM by CPU |
| KV cache | **INT8**, fully on GPU, **elastic (`--kv-grow`)**: maps `16,384` cells (`0.23 GiB`) at start and grows/trims in 8K steps up to `262,144` cells (`3.09 GiB`) without invalidating CUDA graphs |
| Context | **262144 cells** (eight reserved by the engine) |
| Speculative decoding | Strata **DFlash2** drafter pack, confidence 0.5 |
| Parallelism | **1 GPU** (`tp=1`, `STRATA_PEER_HEAD_SPLIT=0`); **one request at a time** |
| Prefill | **32768-token** chunks (`--prefill 32768`, borrowing 2,654 cache slots / 8.08 GiB during prefill; `auto` 8192-token profiles also included) |
| Vision | F16 projector on the **CPU** recommended (`VISION_MODE=cpu`) to keep VRAM for the expert cache |
| Session reuse | Native `v2` single-stage (`0:48`) persistent prefix snapshots (`-persistent` default; verified byte-exact across restarts) |

## Performance

Measured uncontended on **1× RTX 2080 Ti 22 GiB** (SM75, PCIe 3.0 x16, EPYC 7B13 NPS4, 2-run
fresh-process mean) using the exact same raw-token harness as `qwen3.8fn-sm75-2gpu-tp2-strata` on the same
OrcaRouter `Q4_K_M` checkpoint:

| Route | GPUs | 32K code | 128K code | 32K prose | 128K prose |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Default (`qwen3.8fn-sm75-1gpu-strata`, `--prefill 32768 --kv-grow`, client stream)** | **1** | **1958 / 102.34** | **1926 / 102.53** | **2041 / 81.03** | **1934 / 78.98** |
| *Default (native engine counters)* | *1* | *1962 / 102.23* | *1927 / 102.41* | *2045 / 81.00* | *1935 / 78.92* |
| *Static-KV `--prefill 32768` (uncontended, 2-run mean)* | *1* | *1952 / 98.67* | *1906 / 99.24* | *1983 / 80.91* | *1907 / 76.55* |
| *Earlier `auto` (8192) profile, contended host (28 cores)* | *1* | *1221 / 91.50* | *1186 / 91.78* | *1236 / 63.26* | *1190 / 76.78* |
| 2× 2080 Ti `0.1.78` SM75 layer-split (uncontended) | 2 | 2137 / 91.43 | 2465 / 93.87 | 2186 / 79.12 | 2482 / 76.96 |
| 2× 2080 Ti `0.1.78` NVLink TP2 (`qwen3.8fn-sm75-2gpu-tp2-strata`) | 2 | 3333 / 121.25 | 3288 / 122.80 | 3412 / 106.34 | 3302 / 102.74 |

Cells show **prefill / decode tokens/s** for **32768 or 131072 cold input tokens and 1024 natural
output tokens** (greedy, normal EOS, no prefix reuse, warm-up excluded).

### Observed resource, alignment & validation notes

- **Peak GPU VRAM & RAM:** **21,394 MiB** (`20.89 GiB`) on a 22 GiB 2080 Ti (**861–863 MiB** free after
  loading, **777–779 MiB** free after 6-token CUDA graph capture; peak power `304 W`); **154.5 GiB**
  RAM free out of 256 GiB (~**102 GiB** used, `100.0%` 4-node NUMA locality, `0` swap, `21 s` cold
  startup). Ordinary 11 GiB 2080 Ti cards cannot fit this route.
- **Decode expert cache hit rate:** **76.5%–79.9%** with `--kv-grow` (up from `72.0%–76.3%` static KV),
  pushing single-card code decode past **102 tok/s** and 32K prose prefill past **2,040 tok/s**.
- **Alignment with `dp-1gpu` C=1:** Under the `/v1/chat/completions` streaming harness used for the
  multi-replica concurrency study (whose chat template adds ~24 tokens, pushing `32,792` tokens across the
  `32,768` chunk boundary into two `16,396`-token chunks and `131,096` into five `26,219`-token
  chunks), standalone `1gpu` with `--kv-grow` measures **1683 / 96.7** (32K code), **1684 / 77.9**
  (32K prose), **1836 / 102.4** (128K code), and **1840 / 78.6** (128K prose) — matching
  `qwen3.8fn-sm75-dp-1gpu-strata` C=1 (`1698–1702 / 99.2–100.9`, `1726–1743 / 78.7–80.5`) within ~1–2%.
- **Full-window 262K grow + trim verification:** Verified `short → 32K → 260,220-token needle → short`
  in one process (`4,979 → 4,887 → 4,043 → 4,979` expert slots), needle `ORBIT-9421` recovered
  verbatim, peak `21,392 MiB` VRAM, `0` swap, cleanly trimming KV back to `8,192` cells afterward.
- **Restart prefix reuse (`STRATA_SESSION_VERIFY=1`):** Verified byte-exact `v2` single-stage
  (`0:48`) save/restore with `--kv-grow` on a `>16K` conversation: fresh-process `RESTORE`
  automatically grew KV from `16K → 24K` (`869 ms`) and reused **23,466 / 23,492** tokens
  (`cached_tokens=23466`), cutting turn wall time from `13.33 s` to `2.05 s`.

## Quick start

Complete the [shared setup and build](../../README.md#setup) once from the repository root, then:

```bash
# Optional per-route config (copy default-matching template and edit GPU_DEVICES, PORT, etc.)
cp routes/qwen3.8fn-sm75-1gpu-strata/config.env.example routes/qwen3.8fn-sm75-1gpu-strata/config.env

# Launch interactively via the root TUI menu:
bash launcher.sh

# Or launch directly via CLI:
bash launcher.sh --route qwen3.8fn-sm75-1gpu-strata --gpu 0 --port 3894 --print-config
bash launcher.sh --route qwen3.8fn-sm75-1gpu-strata --gpu 0 --port 3894
bash routes/qwen3.8fn-sm75-1gpu-strata/serve.sh --gpu 2 --port 3894
```

When co-hosting this route alongside a 2-GPU instance on one 64-core EPYC host, set disjoint cores
in `routes/qwen3.8fn-sm75-1gpu-strata/config.env` (`STRATA_HOST_CORE` accepts `first`, `last`, or a numeric
CPU ID matching the card's local PCIe NUMA node):

```bash
STRATA_HOST_CORE=last
STRATA_POOL_CORES=9-15,24-30,40-46,56-62
```

## Profiles

All profiles live in [`profiles/`](profiles/):

| Profile | Use |
| --- | --- |
| `…-sm75-1gpu-32k-hcnative-persistent` (**default**) | Single 22 GiB SM75 card, `--prefill 32768`, elastic `--kv-grow`, native HC reads, SM75 kernels, verified persistent `v2` prefixes. |
| `…-sm75-1gpu-32k-hcnative` | Same 32K-prefill + `--kv-grow` single-card SM75 route without automatic disk prefix snapshots. |
| `…-sm75-1gpu-auto-persistent` | Conservative static-KV `auto` (`8192`-token) prefill chunking with persistent `v2` prefixes (set `STRATA_KV_GROW=0` on any profile to disable `--kv-grow`). |
| `…-sm75-1gpu-auto` | Conservative static-KV `auto` (`8192`-token) prefill chunking without automatic disk prefix snapshots. |
