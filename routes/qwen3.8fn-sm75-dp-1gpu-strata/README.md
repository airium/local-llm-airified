# Route: `qwen3.8fn-sm75-dp-1gpu-strata`

[English](README.md) · [简体中文](README.zh-CN.md) · [Repository overview](../../README.md)

Scalable multi-GPU concurrency deployment for **Qwen3.8-Flash-Next** (`Q4_K_M`) on **any `N ≥ 2`
22 GiB RTX 2080 Ti (SM75)** cards using **automatic data parallelism (`DP=N`, 1 GPU per replica,
derived directly from `--gpu`)**, one shared 4-node NUMA-placed `/dev/shm` expert arena, `mmap`
shared PLE table, NUMA-striped per-replica CPU pools, 32K prefill chunks, **elastic VMM KV↔expert
sharing (`--kv-grow`)**, full 256K INT8 KV per GPU, and DFlash2 speculative decoding.

## When to pick this route

- **Pick `qwen3.8fn-sm75-dp-1gpu-strata`** whenever you want **maximum concurrent streams (`DP=2, 3, 4, …`)**
  or have **no NVLink bridges**: pass `--gpu 0,1` for `DP=2` (**3,405–3,692 tok/s** PP / **170–175
  tok/s** TG across 2 streams), `--gpu 0,1,3` for `DP=3`, or `--gpu 0,1,2,3` for `DP=4`
  (**6,671–7,171 tok/s** PP / **296–310 tok/s** TG across 4 streams) — all sharing **one ~103–112 GiB**
  RAM footprint.
- **Pick [`qwen3.8fn-sm75-dp-tp2-strata`](../qwen3.8fn-sm75-dp-tp2-strata/README.md)** when you have NVLink pairs
  and serve **1–2 concurrent users** where lowest solo latency matters most (2× faster solo TTFT and
  ~30% faster solo decode).

## Target configuration

| Component | Default |
| --- | --- |
| Target model | [OrcaRouter Qwen3.8-Flash-Next-Uncensored GGUF](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF), **Q4_K_M** (three shards) |
| Parallelism | **`N` replicas × 1 GPU** (`tp=1`, `"replicas": "auto"` → `len(GPU_DEVICES)` replicas, `N ≥ 2`); **`N` concurrent requests**, zero inter-GPU synchronization |
| Shared RAM layout | **One shared `/dev/shm` expert arena (~75 GiB)** placed 100% across all 4 EPYC NPS4 NUMA nodes (Patch #7) + **`--ple-io mmap`** shared PLE (~32.8 GiB) → **~103–112 GiB total RAM** regardless of `N` |
| CPU scheduling | `replica_cpus=true`, `replica_cpu_stripe=true`: physical cores are automatically partitioned across all `N` replicas and striped across all 4 NUMA nodes (e.g., `32/32` for `DP=2`, `24/20/20` for `DP=3`, `16×4` for `DP=4` on 64-core EPYC); optional `REPLICA_HOST_CORES` pins each replica's host thread to its GPU's local PCIe NUMA node |
| Experts | **4,981 / 24,576 slots (20.3%, 15.17 GiB VRAM)** per GPU at ≤16K via `--kv-grow`, dynamically scaling to **4,889** at 32K, **4,504** at 128K, and **4,043** at full 262K |
| KV cache & context | **INT8**, fully on GPU, **elastic (`--kv-grow`)**, up to **262,144 cells** per replica (`N` independent 256K contexts; starts at 16K and trims back on short prompts) |
| Prefill | **32,768-token** chunks (`--prefill 32768`; `16384` fallback included) |
| Speculative decoding | Strata **DFlash2** drafter pack, confidence 0.5 (active on all `N` replicas simultaneously) |
| Vision | `VISION_MODE=cpu` recommended so every card keeps its full elastic expert cache |
| Prefix cache | In-process RAM checkpoints (`--prompt-cache 6`, every 16K tokens) per replica; disk `persistent_cache` is disabled in multi-replica mode |

## Performance

Measured on **RTX 2080 Ti 22 GiB** cards (SM75, PCIe 3.0 x16, EPYC 7B13 NPS4, 256 GiB DDR4-3200) via
live `/v1/chat/completions` streaming (`reasoning_effort=none`, greedy, cold unique prefixes with
`cached_tokens=0`, **1,024 natural output tokens** per request):

| Variant | RAM free (swap) | Startup | C=1 32K code (PP / TG) | C=1 32K prose (PP / TG) | C=2 32K wall (agg PP / sum TG) | C=4 32K wall (TTFT · agg PP · req / sum TG) | C=2 128K wall (agg PP / sum TG) | C=4 128K wall (TTFT · agg PP · req / sum TG) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Default on 4 GPUs (`DP=4`, `--gpu 3,2,1,0`, `--kv-grow`)** | **143.4 GiB (0)** | **36 s** | **1697.8 / 99.2** | **1726.1 / 78.7** | **32.5 s** (**3428 / 173.9**) | **34.5 s** (`19.3..19.7s` · **6671** · **77.5 / 310.0**) | **85.4 s** (**3673 / 167.2**) | **87.6 s** (`70.8..73.1s` · **7171** · **74.0 / 296.0**) |
| **Default on 2 GPUs (`DP=2`, `--gpu 3,2`, `--kv-grow`)** | **152.5 GiB (0)** | **33 s** | **1701.6 / 100.9** | **1742.6 / 80.5** | **32.1 s** (**3405 / 175.3**) | 62.8 s (`19.6..49.4s` · 2654 · 87.5×2) | **84.4 s** (**3692 / 169.9**) | 169.9 s (`72.5..156.6s` · 3349 · 85.8×2) |
| `DP=4` (`32k`, static KV) | 146.0 GiB (0) | 32 s | 1644.5 / 97.2 | 1680.7 / 76.3 | 34.3 s (3335 / 160.8) | 36.3 s (`19.9..20.2s` · 6481 · 69.5 / 278.1) | 86.5 s (3626 / 165.5) | 89.9 s (`71.2..73.9s` · 7098 · 72.0 / 288.0) |
| `DP=4` (`16k`, static KV) | 147.1 GiB (0) | 32 s | 1399.0 / 94.1 | 1424.2 / 75.4 | 37.3 s (2834 / 160.8) | 40.1 s (`23.4..23.7s` · 5545 · 71.2 / 284.9) | 100.1 s (3033 / 166.6) | 104.6 s (`85.8..88.2s` · 5947 · 71.4 / 285.7) |
| `DP=4` + NUMA4 + `auto` (8K prefill) | 147.5 GiB (0) | 36 s | 1064.8 / 100.1 | 1081.6 / 77.7 | 44.8 s (2147 / 159.3) | 47.3 s (`30.7..31.1s` · 4221 · 69.5 / 278.2) | 128.9 s (2270 / 165.8) | 131.6 s (`114.5..116.1s` · 4516 · 71.7 / 287.0) |
| Upstream `DP=4` shared (before Patch #7) | 146.8 GiB (0) | 46 s | 1076.3 / 64.0 | 1074.6 / 52.6 | 53.9 s (2133 / 96.3) | 69.5 s (`31.4..32.2s` · 4070 · 31.8 / 127.4) | 138.0 s (2284 / 96.8) | 154.9 s (`116.5..118.5s` · 4423 · 32.2 / 128.9) |
| Reference: `PP=4 --batch 4` (18,483 slots) | 151.9 GiB (0) | 40 s | 3973.9 / 89.8 | 3982.1 / 71.4 | 42.5 s (2644 / 87.7) | 63.7 s (`8.7..41.9s` · 3133 · 31.5 / 125.8) | 87.7 s (3769 / 72.5) | 139.2 s (`24.5..116.9s` · 4486 · 23.1 / 92.3) |
| Reference: `DP=2 × TP=2` shared (`dp-tp2`) | 151.8 GiB (0) | 36 s | 3288.9 / 127.7 | 3258.0 / 100.1 | 20.2 s (6327 / 236.3) | 40.2 s (`10.5..30.9s` · 4240 · 109.8×2) | 50.6 s (6425 / 227.4) | 101.6 s (`41.2..93.3s` · 5618 · 109.6×2) |
| Reference: standalone `1gpu` (`--prefill 32768 --kv-grow`, same API) | 154.5 GiB (0) | 21 s | 1683.3 / 96.7 | 1683.5 / 77.9 | — | — | *C=1: 1836 / 102.4 (code), 1840 / 78.6 (prose)* | — |

`agg PP` is total wave input tokens divided by wave TTFT wall span; `sum TG` is the sum of per-request
streaming decode rates during concurrent execution (`87.5×2` denotes two in-flight requests per wave
on `DP=2`).

### Observed gains & validation notes

- **+2.4× concurrent decode (`127.4 → 310.0 tok/s` at 32K, `128.9 → 296.0 tok/s` at 128K) and +62–64%
  prefill (`4,070 → 6,671` at 32K, `4,423 → 7,171` at 128K)** on 4 GPUs over unmodified upstream
  `DP=4`, cutting C=4 32K wall time from **69.5 s → 34.5 s** and C=4 128K from **154.9 s → 87.6 s**.
- **Elastic KV (`--kv-grow`) lift:** Reclaiming unused KV VRAM adds `+849` expert slots per card at
  32K (`+3,396` across 4 cards, raising decode hit rate to `76.2%–77.7%`), relieving shared DDR4-3200
  contention for **+11.5% C=4 32K decode (`278.1 → 310.0 tok/s`)** and **+2.8% C=4 128K decode
  (`288.0 → 296.0 tok/s`)** with zero peak-VRAM penalty.
- **`DP=2` and `DP=3` live validation:** `DP=2` (`--gpu 3,2`) kept GPUs `0,1` completely idle (`1 MiB`),
  peaked at `581 W` combined and `152.5 GiB` RAM free (`0` swap), and hit **3,405–3,692 tok/s** PP /
  **170–175 tok/s** TG across 2 parallel streams. `DP=3` (`--gpu 0,1,3`) booted in `34.0 s` with GPU `2`
  idle (`1 MiB`), `100.0%` 4-node NUMA locality and active `--kv-grow` on all 3 replicas, and 3/3
  concurrent requests passing.
- **Peak GPU VRAM & power (`DP=4`):** **21,394 MiB** (`20.89 GiB`) per GPU (**777–779 MiB** free
  after 6-token CUDA graph capture); peak 4-GPU combined power **1,037 W**; **143.4 GiB** host RAM
  free out of 256 GiB, **0 MiB swap**.
- **Full-window 262K grow + trim check (`--prefill 32768 --kv-grow`):** Verified `short → 32K →
  260,220-token needle → short` on a 1-GPU replica (`4,979 → 4,887 → 4,043 → 4,979` expert slots),
  needle `ORBIT-9421` recovered verbatim, peak `21,392 MiB` VRAM, `0` swap.
- **Why `PP=4 --batch 4` lost:** Although 4-GPU pipeline parallelism fits 18,483 experts in VRAM
  (98.5% hit rate), `--batch` disables DFlash2 (`1` token/window instead of `~3`) and serializes
  prefill admission, capping C=4 decode at `23–32 tok/s/req` (`92–126 tok/s` aggregate).

## Quick start

Complete the [shared setup and build](../../README.md#setup) once from the repository root, then:

```bash
# Optional per-route config (copy default-matching template and edit GPU_DEVICES, PORT, etc.)
cp routes/qwen3.8fn-sm75-dp-1gpu-strata/config.env.example routes/qwen3.8fn-sm75-dp-1gpu-strata/config.env

# Launch interactively via the root TUI menu:
bash launcher.sh

# Or launch directly via CLI — pass any 2+ GPUs to set DP=N automatically:
bash launcher.sh --route qwen3.8fn-sm75-dp-1gpu-strata --gpu 0,1 --port 3895         # DP=2
bash launcher.sh --route qwen3.8fn-sm75-dp-1gpu-strata --gpu 0,1,3 --port 3895       # DP=3 (GPU 2 stays free)
bash launcher.sh --route qwen3.8fn-sm75-dp-1gpu-strata --gpu 0,1,2,3 --port 3895     # DP=4
bash routes/qwen3.8fn-sm75-dp-1gpu-strata/serve.sh --gpu 0,1,2,3 --vision cpu
```

### Optional GPU-local host core pinning (EPYC NPS4)

Inspect your PCIe-to-NUMA mapping with `nvidia-smi topo -m` (`NUMA Affinity` column). To pin each
replica's host thread to its GPU's local NUMA node inside that replica's striped CPU set, set both
`GPU_DEVICES` and `REPLICA_HOST_CORES` (one entry per GPU) in
`routes/qwen3.8fn-sm75-dp-1gpu-strata/config.env` (examples for a 64-core EPYC 7B13 where GPUs `3,2,1,0`
sit on NUMA nodes `0,1,2,3`):

```bash
# DP=4:
GPU_DEVICES=3,2,1,0
REPLICA_HOST_CORES=0,20,40,60

# DP=2:
# GPU_DEVICES=3,2
# REPLICA_HOST_CORES=0,24
```

## Profiles

All profiles live in [`profiles/`](profiles/) and extend [`presets/q4km-sm75-base.json`](../../engines/strata/presets/q4km-sm75-base.json):

| Profile | Use |
| --- | --- |
| `…-sm75-dp-1gpu-32k-hcnative-shared` (**default**) | `DP=auto` (`N× 1 GPU`, `N ≥ 2`), 4-node NUMA shared `/dev/shm` arena, `mmap` PLE, 4-node striped CPU cores, `--prefill 32768`, elastic `--kv-grow`, native HC reads, SM75 kernels. |
| `…-sm75-dp-1gpu-16k-hcnative-shared` | Same `DP=auto` shared-arena + `--kv-grow` route with `--prefill 16384` (pass `STRATA_KV_GROW=0` to disable elastic KV). |

## Troubleshooting

- **Shared memory (`/dev/shm`) size:** The shared expert arena creates a ~75 GiB file in `/dev/shm`.
  Verify `df -h /dev/shm` has at least **85 GiB** available (`mount -o remount,size=128G /dev/shm` if
  the system defaults to a smaller tmpfs).
- **Expected startup markers:** Look for `ArenaExpertSource: NUMA placement: node 0 … (100.0 % of its slices)`,
  `strata cpu pool: NUMA split on: slice 0 = node 0 … slice 3 = node 3`, and
  `elastic K/V: 16384 of 262144 cells in VRAM` across all replica logs (`r0..r{N-1}`); total cold
  startup takes ~32–36 s.
- For shared troubleshooting (`sudo`, RAM budget, `numad`), see the [repository README](../../README.md#troubleshooting).
