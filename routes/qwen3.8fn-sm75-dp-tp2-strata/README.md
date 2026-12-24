# Route: `qwen3.8fn-sm75-dp-tp2-strata`

[English](README.md) · [简体中文](README.zh-CN.md) · [Repository overview](../../README.md)

Low-latency multi-replica deployment for **Qwen3.8-Flash-Next** (`Q4_K_M`) on **any even `N ≥ 4`
22 GiB RTX 2080 Ti (SM75)** cards wired as **NVLink pairs** (e.g., `0-1` and `2-3`), running
**`N/2` TP=2 replicas (`DP=N/2 × TP=2`, derived automatically from `--gpu`)** over one shared 4-node
NUMA-placed `/dev/shm` expert arena, `mmap` shared PLE table, NUMA-striped replica CPU pools, full
256K INT8 KV per pair, and DFlash2 speculative decoding.

## When to pick this route

- **Pick `qwen3.8fn-sm75-dp-tp2-strata`** when serving **1–2 concurrent users/agents** per two NVLink pairs
  (with occasional bursts) and **single-request latency** is top priority: **10 s TTFT** at 32K
  (**3,289 tok/s** solo, **6,327–6,604 tok/s** at C=2) and **100–128 tok/s** per stream, while using
  **~104 GiB RAM** (identical footprint to one 2-GPU instance, leaving ~152 GiB free on a 256 GiB host).
- **Pick [`qwen3.8fn-sm75-dp-1gpu-strata`](../qwen3.8fn-sm75-dp-1gpu-strata/README.md)** when running **3–4
  simultaneous streams** continuously, using 2–3 GPUs for `DP=2/3`, or when your cards lack NVLink
  bridges.

## Target configuration

| Component | Default |
| --- | --- |
| Target model | [OrcaRouter Qwen3.8-Flash-Next-Uncensored GGUF](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF), **Q4_K_M** (three shards) |
| Parallelism | **`N/2` replicas × NVLink `--tp 2`** (`"replicas": "auto"`, `N ≥ 4` even, `STRATA_PEER_HEAD_SPLIT=1`); **`N/2` concurrent requests** in flight (burst requests queue cleanly across pairs via Patch #7's cold-queue router fix) |
| Shared RAM layout | **One shared `/dev/shm` expert arena (~75 GiB)** placed 100% across all 4 EPYC NPS4 NUMA nodes (Patch #7) + **`--ple-io mmap`** shared PLE (~32.8 GiB) → **~100–104 GiB total RAM** (a private-arena profile is also included for ≥256 GiB hosts) |
| CPU scheduling | `replica_cpus=true`, `replica_cpu_stripe=true`: each replica gets an exclusive 32-core slice striped across all 4 NUMA nodes (8 cores/node on 64-core EPYC); optional `REPLICA_HOST_CORES` pins each pair's host thread to its local PCIe NUMA node |
| Experts | Top-10,090 hot experts balanced per NVLink pair (`4,913 + 5,177` slots, **92–97%** decode hit rate) |
| KV cache & context | **INT8**, fully on GPU, **262,144 cells** per replica (two independent 256K contexts) |
| Prefill | **16,384-token** chunks (`--prefill 16384`; `32768` optional profile included for slightly faster 128K prefill) |
| Speculative decoding | Strata **DFlash2** drafter pack, confidence 0.5 |
| Vision | `VISION_MODE=cpu` recommended |
| Prefix cache | In-process RAM checkpoints (`--prompt-cache 6`, every 16K tokens) per replica; disk `persistent_cache` is disabled in multi-replica mode |

## Performance

Measured on **4× RTX 2080 Ti 22 GiB** (two `NV2` NVLink pairs `0-1` & `2-3`, PCIe 3.0 x16, EPYC 7B13
NPS4, 256 GiB DDR4-3200) via live `/v1/chat/completions` streaming (`reasoning_effort=none`, greedy,
cold unique prefixes with `cached_tokens=0`, **1,024 natural output tokens** per request):

| Variant | RAM free (swap) | Startup | C=1 32K code (PP / TG) | C=1 32K prose (PP / TG) | C=2 32K wall (agg PP / sum TG) | C=4 32K wall (TTFT · agg PP · per-req TG) | C=2 128K wall (agg PP / sum TG) | C=4 128K wall (TTFT · agg PP · per-req TG) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Default (`dp-tp2-16k-hcnative-shared`, 4 GPUs)** | **151.8 GiB (0)** | **36 s** | **3288.9 / 127.7** | **3258.0 / 100.1** | **20.2 s** (**6327 / 236.3**) | **40.2 s** (`10.5..30.9s` · 4240 · **109.8×2**) | **50.6 s** (**6425 / 227.4**) | **101.6 s** (`41.2..93.3s` · 5618 · **109.6×2**) |
| `dp-tp2-32k-hcnative-shared` | 151.0 GiB (0) | 34 s | 3292.0 / 122.0 | 3260.1 / 99.9 | 20.1 s (6348 / 233.2) | 41.0 s (`10.5..31.0s` · 4234 · 113.6×2) | **49.2 s** (**6604 / 224.2**) | **99.7 s** (`40.2..91.2s` · **5749** · 109.3×2) |
| `dp-tp2-16k-hcnative-private` (2 private arenas) | 75.6 GiB (0) | 38 s | 3294.7 / 109.0 | 3282.9 / 91.0 | 20.9 s (6396 / 211.4) | 40.0 s (`10.3..30.4s` · 4317 · 108.1×2) | 50.9 s (6438 / 212.8) | 101.4 s (`41.0..91.0s` · 5764 · 110.6×2) |
| Upstream `dp2-tp2` shared (before Patch #7) | 151.7 GiB (0) | 40 s | 3299.0 / 105.5 | 3221.4 / 85.1 | *r0 crashed* | 83.4 s *(1 replica)* | 51.3 s (6440 / 185.0) | 154.9 s *(1+3 queue bug)* |
| Reference: `DP=4` shared + `--kv-grow` (`qwen3.8fn-sm75-dp-1gpu-strata`) | 143.4 GiB (0) | 36 s | 1697.8 / 99.2 | 1726.1 / 78.7 | 32.5 s (3428 / 173.9) | **34.5 s** (`19.3..19.7s` · **6671** · **77.5×4**) | 85.4 s (3673 / 167.2) | **87.6 s** (`70.8..73.1s` · **7171** · **74.0×4**) |
| Reference: standalone `2gpu-tp2` (same API) | ~152 GiB (0) | 23 s | 3290.9 / 125.3 | 3224.2 / 96.3 | — | — | *C=1: 3268 / 125.2 (code), 3260 / 97.7 (prose)* | — |

At `C=4`, `DP=2 × TP=2` runs two waves of two concurrent requests (`×2` in flight simultaneously), so
two requests start immediately (`10.5 s` / `41.2 s` TTFT) and two finish in the second wave.

### Why Patch #7 matters here

- **Eliminates the upstream shared-arena startup crash:** Unmodified upstream raced parallel
  `posix_fallocate` against `cudaHostRegister` (`EINVAL`), leaving Replica 0 with an unpinned arena
  that crashed on the first adaptive refill (`C=2 32K`). Patch #7 serializes shared-arena placement
  with `flock` + an atomic readiness barrier so all 4 NUMA slices are placed 100% before pinning.
- **Fixes 128K cold-queue imbalance:** Unmodified upstream routed 3 of 4 cold 128K prompts to one
  replica (`154.9 s` wall) because its fixed `LOAD_TOKENS = 3000` was smaller than minor EWMA skew.
  Patch #7 guarantees balanced 2+2 queuing (`101.6 s` wall, **−34.4%**).
- **Beats even private dual arenas in half the RAM:** Shared 4-node NUMA arena + striped 32-core
  pools reaches **236.3 tok/s** at C=2 32K and **227.4 tok/s** at C=2 128K (**+7–12% faster** than
  two private arenas while saving **~76 GiB RAM**).
- **Peak GPU VRAM & power:** **21,408 MiB** (`20.91 GiB`) per GPU (`21,432 MiB` with `32k` prefill);
  peak 4-GPU power **1,030 W**; **151.8 GiB** RAM free, **0 MiB swap**.

## Quick start

Complete the [shared setup and build](../../README.md#setup) once from the repository root, then:

```bash
# Optional per-route config (copy default-matching template and edit GPU_DEVICES, PORT, etc.)
cp routes/qwen3.8fn-sm75-dp-tp2-strata/config.env.example routes/qwen3.8fn-sm75-dp-tp2-strata/config.env

# Launch interactively via the root TUI menu:
bash launcher.sh

# Or launch directly via CLI (order GPU_DEVICES as NVLink pairs: p0a,p0b,p1a,p1b,...):
bash launcher.sh --route qwen3.8fn-sm75-dp-tp2-strata --print-config
bash launcher.sh --route qwen3.8fn-sm75-dp-tp2-strata --gpu 0,1,2,3 --port 3896
bash routes/qwen3.8fn-sm75-dp-tp2-strata/serve.sh --vision cpu
```

### Optional GPU-local host core pinning (EPYC NPS4)

Check `nvidia-smi topo -m` to verify which pairs share NVLink (`NV2`) and their `NUMA Affinity`.
To pin each pair's host thread to its local PCIe NUMA node (example for a 64-core EPYC 7B13 where
`0-1` sits on Node 3/2 and `2-3` sits on Node 1/0), set in
`routes/qwen3.8fn-sm75-dp-tp2-strata/config.env`:

```bash
GPU_DEVICES=0,1,2,3
REPLICA_HOST_CORES=48,8
```

## Profiles

All profiles live in [`profiles/`](profiles/) and extend [`presets/q4km-sm75-base.json`](../../engines/strata/presets/q4km-sm75-base.json):

| Profile | Use |
| --- | --- |
| `…-sm75-dp-tp2-16k-hcnative-shared` (**default**) | `DP=auto × TP=2` over NVLink pairs (`N ≥ 4` even), 4-node NUMA shared `/dev/shm` arena, `mmap` PLE, striped CPU pools, `--prefill 16384`. Best C=1–2 latency and ~104 GiB RAM. |
| `…-sm75-dp-tp2-32k-hcnative-shared` | Same shared-arena `DP=auto × TP=2` route with `--prefill 32768` (slightly faster 128K prefill: `6,604 tok/s` at C=2, `99.7 s` at C=4). |
| `…-sm75-dp-tp2-16k-hcnative-private` | Private 4-node NUMA expert arenas per replica (`replica_shared_arena=false`); requires ≥192 GiB RAM (~180 GiB used on 2 replicas) if `/dev/shm` is unavailable. |

## Troubleshooting

- **NVLink pairing:** Each consecutive pair of IDs in `GPU_DEVICES` forms one `--tp 2` replica. If
  paired GPUs lack NVLink P2P, `--tp 2` will refuse to start; reorder `GPU_DEVICES` to match
  `nvidia-smi topo -m` or switch to [`qwen3.8fn-sm75-dp-1gpu-strata`](../qwen3.8fn-sm75-dp-1gpu-strata/README.md).
- **Shared memory (`/dev/shm`) size:** Ensure `df -h /dev/shm` has at least **85 GiB** free for the
  shared-arena profiles, or switch to the `-private` profile on ≥256 GiB hosts.
- For shared troubleshooting (`sudo`, RAM budget, `numad`), see the [repository README](../../README.md#troubleshooting).
