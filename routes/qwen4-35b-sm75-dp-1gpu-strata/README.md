# Route: `qwen4-35b-sm75-dp-1gpu-strata`

[English](README.md) · [简体中文](README.zh-CN.md) · [Repository overview](../../README.md)

Scalable multi-GPU concurrency deployment for **Qwen4-35B-A3B** (`Q8_0`, 40 trunk layers) on **any
`N ≥ 2` 22 GiB RTX 2080 Ti (SM75)** cards using **automatic data parallelism (`DP=N`, 1 GPU per
replica, derived directly from `--gpu`)**, one shared 4-node NUMA-placed `/dev/shm` expert arena
(**34.4 GiB**), `mmap` shared PLE table, NUMA-striped per-replica CPU pools, 32K prefill chunks,
**elastic VMM KV↔expert sharing (`--kv-grow`)**, native 248K DFlash2 head (`STRATA_DF2_HEAD=native`),
and full 256K INT8 KV per GPU.

## When to pick this route

- **Pick `qwen4-35b-sm75-dp-1gpu-strata`** whenever you want **concurrent streams (`DP=2, 3, 4, …`)** or
  have **no NVLink bridges**: on 2 GPUs (`DP=2`, `--gpu 2,3`), two simultaneous 32K/128K requests
  achieve **6,516–6,801 tok/s aggregate prefill** and **232.9–348.0 tok/s aggregate decode** —
  nearly **2.0× linear scaling** over single-card `1gpu` — in just **57.15 GiB** total host RAM.
- **Pick [`qwen4-35b-sm75-2gpu-tp2-strata`](../qwen4-35b-sm75-2gpu-tp2-strata/README.md)** when you have an NVLink
  pair and prioritize the fastest solo latency (`5,549–5,805 tok/s` PP, `170.6–223.1 tok/s` TG).

## Target configuration

| Component | Default |
| --- | --- |
| Target model | [Unsloth Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), **Q8_0** (40-layer trunk split from shard 1 via `qwen4_split_gguf.py` + shard 2 `--ple-gguf`, native dense GGUF arena) |
| Engine geometry | `build/strata/sm75-q4lite/strata` (`-DSTRATA_GEOMETRY=q4_lite` via `bash build.sh --geometry q4_lite` or `--geometry all`) |
| Parallelism | **`N` replicas × 1 GPU** (`tp=1`, `"replicas": "auto"` → `len(GPU_DEVICES)` replicas, `N ≥ 2`); **`N` concurrent requests**, zero inter-GPU synchronization |
| Shared RAM layout | **One shared `/dev/shm` expert arena (~34.4 GiB)** placed 100% across all 4 EPYC NPS4 NUMA nodes + **`--ple-io mmap`** shared PLE → **~57 GiB total host RAM** (fits on **64 GiB RAM** hosts) |
| CPU scheduling | `replica_cpus=true`, `replica_cpu_stripe=true`: physical cores are automatically partitioned across all `N` replicas and striped across all 4 NUMA nodes; optional `REPLICA_HOST_CORES` pins each replica's host thread to its GPU's local PCIe NUMA node |
| Experts | **5,362 / 10,240 slots (52.4%, 16.69 GiB VRAM)** per GPU at ≤16K via `--kv-grow` + `STRATA_DF2_HEAD=native`, shrinking cleanly to **4,596 slots** at full 262K |
| KV cache & context | **INT8**, fully on GPU, **elastic (`--kv-grow`)**, up to **262,144 cells** per replica (`N` independent 256K contexts) |
| Prefill | **32,768-token** chunks (`--prefill 32768`) |
| Speculative decoding | **RadixArk DFlash2** `q4_0-selq4` (`213 MiB`, `tap=block-input`), `--spec 6`, `--draft-conf 0.35`, `STRATA_DF2_HEAD=native` (active on all `N` replicas simultaneously) |
| Vision | `VISION_MODE=cpu` recommended so every card keeps its full elastic expert cache |
| Prefix cache | In-process RAM checkpoints (`--prompt-cache 6`, every 16K tokens) per replica; disk `persistent_cache` is disabled in multi-replica mode |

## Performance

Measured on **2× RTX 2080 Ti 22 GiB** (`DP=2`, `--gpu 2,3`, SM75, PCIe 3.0 x16, EPYC 7B13 NPS4,
256 GiB DDR4-3200) via live `/v1/chat/completions` streaming (`reasoning_effort=none`, greedy,
cold unique prefixes with `cached_tokens=0`, **1,024 natural output tokens** per request):

| Workload | C=1 solo (PP / TG) | C=2 wall | C=2 agg PP | C=2 sum TG (per-request TG) | Scaling vs C=1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| **32K code** | 3,485 / 156.8 | **15.8 s** | **6,671.4** | **348.0** (`175.7 + 172.3`) | 1.91× PP · 2.22× TG |
| **32K prose** | 3,372 / 122.0 | **17.9 s** | **6,801.4** | **254.4** (`124.0 + 130.4`) | 2.02× PP · 2.09× TG |
| **128K code** | 3,291 / 164.5 | **46.4 s** | **6,523.6** | **341.2** (`174.9 + 166.3`) | 1.98× PP · 2.07× TG |
| **128K prose** | 3,282 / 114.1 | **49.1 s** | **6,516.3** | **232.9** (`115.2 + 117.7`) | 1.99× PP · 2.04× TG |

*Reference standalone `qwen4-35b-sm75-1gpu-strata` under the same HTTP C=1 harness:* `3,510 / 161.3` (32K
code), `3,381 / 123.7` (32K prose), `3,300 / 162.5` (128K code), `3,300 / 122.5` (128K prose) —
matching `dp-1gpu` C=1 within ~1–2%.

`agg PP` is total wave input tokens divided by wave TTFT wall span; `sum TG` is the sum of
per-request streaming decode rates during concurrent execution.

### Observed resource budgets (`DP=2`)

- **Peak GPU VRAM & power:** **20.81 / 20.81 GiB** (`21,312 MiB` per GPU), peak combined GPU power
  **560.2 W**, cold startup **19.0 s** (zero activity on GPUs 0,1).
- **Peak Host RAM & `/dev/shm`:** **57.15 GiB** host RAM used (`194.55 GiB` available, **0 MiB swap**),
  **34.44 GiB** `/dev/shm` shared arena. Ensure `/dev/shm` has at least **40 GiB** free.
- **Why Qwen4-35B-A3B scales nearly 2.0× at `DP=2`:** each 22 GiB GPU caches `5,362 / 10,240`
  experts (`93–95%` decode hit rate), so CPU/DDR4 traffic from the ~5–7% miss tail is tiny and
  barely contends across replicas.

## Quick start

Complete the [shared setup and Qwen4-35B-A3B preparation](../../README.md#setup) once from the
repository root (including `bash build.sh --geometry q4_lite` or `--geometry all`), then:

```bash
# Optional per-route config (copy default-matching template and edit GPU_DEVICES, PORT, etc.)
cp routes/qwen4-35b-sm75-dp-1gpu-strata/config.env.example routes/qwen4-35b-sm75-dp-1gpu-strata/config.env

# Launch interactively via the root TUI menu:
bash launcher.sh

# Or launch directly via CLI — pass any 2+ GPUs to set DP=N automatically:
bash launcher.sh --route qwen4-35b-sm75-dp-1gpu-strata --gpu 2,3 --port 3895         # DP=2
bash launcher.sh --route qwen4-35b-sm75-dp-1gpu-strata --gpu 0,1,3 --port 3895       # DP=3
bash launcher.sh --route qwen4-35b-sm75-dp-1gpu-strata --gpu 0,1,2,3 --port 3895     # DP=4
bash routes/qwen4-35b-sm75-dp-1gpu-strata/serve.sh --gpu 2,3 --vision cpu
```

**Run as your normal user, not with `sudo`.**

## Profiles

All profiles live in [`profiles/`](profiles/) and extend [`presets/qwen4-q8-sm75-base.json`](../../engines/strata/presets/qwen4-q8-sm75-base.json):

| Profile | Use |
| --- | --- |
| `q8-int8kv-256k-dflash2-sm75-dp-1gpu-32k-shared` (**default**) | `DP=auto` (`N× 1 GPU`, `N ≥ 2`), 4-node NUMA shared `/dev/shm` arena, `mmap` PLE, 4-node striped CPU cores, `--prefill 32768`, elastic `--kv-grow`, `STRATA_DF2_HEAD=native`, SM75 Q8_0 kernels. |

## Troubleshooting

- **Shared memory (`/dev/shm`) size:** The Qwen4-35B-A3B Q8_0 shared expert arena creates a ~34.4 GiB
  file in `/dev/shm`. Verify `df -h /dev/shm` has at least **40 GiB** free
  (`mount -o remount,size=64G /dev/shm` if the system defaults to a smaller tmpfs).
- **Expected startup markers:** `ArenaExpertSource: NUMA placement: node 0 … (100.0 % of its slices)`,
  `elastic K/V: 16384 of 262144 cells in VRAM`, and `5362 slots` across all replica logs (`r0..r{N-1}`).
- For shared troubleshooting (`sudo`, RAM budget, `numad`), see the [repository README](../../README.md#troubleshooting).
