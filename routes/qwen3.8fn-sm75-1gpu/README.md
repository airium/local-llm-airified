# Route: `qwen3.8fn-sm75-1gpu`

[English](README.md) · [简体中文](README.zh-CN.md) · [Repository overview](../../README.md)

Single-card deployment for **Qwen3.8-Flash-Next** (`Q4_K_M`) on **one 22 GiB RTX 2080 Ti (SM75)**
using the shared promoted Strata `0.1.78` SM75 build, full 256K INT8 KV context, DFlash2 speculative
decoding, adaptive GPU expert caching, and RAM expert offload.

## Target configuration

| Component | Default |
| --- | --- |
| Target model | [OrcaRouter Qwen3.8-Flash-Next-Uncensored GGUF](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF), **Q4_K_M** (three shards) |
| Experts | 48 layers × 512 experts, 10 routed per token; **4,038 / 24,576 slots (16.4%, 12.31 GiB VRAM)** managed by Strata's mid-coverage adaptive cache, the rest computed from RAM by the CPU |
| KV cache | **INT8**, fully on GPU |
| Context | **262144 cells** (eight reserved by the engine) |
| Speculative decoding | Strata **DFlash2** drafter pack, confidence 0.5 |
| Parallelism | **1 GPU** (`tp=1`, `STRATA_PEER_HEAD_SPLIT=0`); **one request at a time** |
| Prefill | `auto` (**8192-token** chunks on 22 GiB 2080 Ti, borrowing 912 cache slots / 2.76 GiB) |
| Vision | F16 projector on the **CPU** recommended (`VISION_MODE=cpu`) to keep VRAM for the expert cache |
| Session reuse | Native `v2` single-stage (`0:48`) persistent prefix snapshots (`-persistent` default; see notes below) |

## Performance

Measured on **1× RTX 2080 Ti 22 GiB** (SM75, PCIe 3.0 x16, EPYC 7B13 NPS4) alongside our two-GPU
baselines on the same OrcaRouter `Q4_K_M` checkpoint:

| Route | GPUs | 32K code | 128K code | 32K prose | 128K prose |
| --- | ---: | ---: | ---: | ---: | ---: |
| **This route (`qwen3.8fn-sm75-1gpu`, client stream)** | **1** | **1220.5 / 91.50** | **1185.9 / 91.78** | **1235.8 / 63.26** | **1190.2 / 76.78** |
| *This route (native engine counters)* | *1* | *1222.0 / 91.40* | *1186.5 / 91.67* | *1237.5 / 63.25* | *1190.8 / 76.72* |
| 2× 2080 Ti `0.1.78` SM75 layer-split (uncontended) | 2 | 2137 / 91.43 | 2465 / 93.87 | 2186 / 79.12 | 2482 / 76.96 |
| 2× 2080 Ti `0.1.78` NVLink TP2 (`qwen3.8fn-sm75-2gpu-tp2`) | 2 | 3333 / 121.25 | 3288 / 122.80 | 3412 / 106.34 | 3302 / 102.74 |

Cells show **prefill / decode tokens/s** for **32768 or 131072 cold input tokens and 1024 natural
output tokens** (greedy, normal EOS, no prefix reuse, warm-up excluded).

### Observed resource & concurrency notes

- **Peak GPU VRAM:** **21,360 MiB** (`20.86 GiB`) on a 22 GiB 2080 Ti (**895 MiB** free after
  loading, **811 MiB** free after 6-token CUDA graph capture). Ordinary 11 GiB 2080 Ti cards cannot
  fit this profile.
- **Decode expert cache hit rate:** **72.0%–75.4%** across the four matrix cases despite holding
  only 16.4% of experts in VRAM (`4,038` slots), allowing single-card decode to match 2× layer-split
  on code and 128K prose (~75% of 2× TP2).
- **Measurement conditions:** The benchmark ran with disjoint CPU cores (`STRATA_HOST_CORE=last`,
  `STRATA_POOL_CORES=9-15,24-30,40-46,56-62`, 96.5–100% 4-node NUMA locality) while a separate live
  TP2 instance on GPUs 0/1 served active traffic during `128k-prose`, `32k-code`, and `128k-code`
  (with 72.0 GiB host RAM free and 0 swap across both resident instances). `32k-prose` ran while
  GPUs 0/1 were idle and reflects lower DFlash2 acceptance (`62.5%` vs. `67.7%`) and initial
  adaptive-cache warm-up (`34.4` vs. `29.5 ms/window`).
- **Optional 32K prefill chunking (`…-32k-hcnative-persistent`):** Strata's `auto` heuristic caps
  prefill chunks at `8192` tokens on SM75 (`cc < 8.0`). Explicitly setting `--prefill 32768` borrows
  `2,654` of the `4,038` expert slots (`8.08 GiB` of `12.31 GiB`) during prefill and leaves
  `777–861 MiB` VRAM free (`21,394 MiB` peak). Measured on a single 22 GiB replica in our 4-GPU
  Stage 3 study (16 striped cores, shared arena), `--prefill 32768` raised cold prefill to
  **1,644.5 / 97.2 tok/s** (32K code) and **1,680.7 / 76.3 tok/s** (32K prose), **1,813–1,821 tok/s**
  prefill at 128K (two active replicas), and passed a full-window **260,651-token** needle check
  (`1,796.4 tok/s` native prefill, `ORBIT-9421` recovered verbatim). Because standalone 64-core
  single-card runs were not separately re-timed across all eight cells, `auto` remains this route's
  default while the `32k` profiles are included ready to select.
- **Persistence status:** The `-persistent` profile uses the engine's native `v2` single-stage
  (`0:48`) codec; the Stage 1 matrix above ran cold (`--prompt-cache 0`), so single-GPU restart
  reuse has not been separately re-timed on this route.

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
in `routes/qwen3.8fn-sm75-1gpu/config.env`:

```bash
STRATA_HOST_CORE=last
STRATA_POOL_CORES=9-15,24-30,40-46,56-62
```

## Profiles

All profiles live in [`profiles/`](profiles/):

| Profile | Use |
| --- | --- |
| `…-sm75-1gpu-auto-persistent` (**default**) | Single 22 GiB SM75 card, `auto` prefill (`8192` tokens), native HC reads, SM75 kernels, persistent `v2` prefixes. |
| `…-sm75-1gpu-auto` | Same single-card SM75 route without automatic disk prefix snapshots. |
| `…-sm75-1gpu-32k-hcnative-persistent` | Single 22 GiB SM75 card with explicit `--prefill 32768` (+35–53% prefill, 262K verified at `21,394 MiB` peak VRAM) and persistent `v2` prefixes. |
| `…-sm75-1gpu-32k-hcnative` | Same 32K-prefill single-card SM75 profile without automatic disk prefix snapshots. |
