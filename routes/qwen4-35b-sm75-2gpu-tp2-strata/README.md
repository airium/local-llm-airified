# Route: `qwen4-35b-sm75-2gpu-tp2-strata`

[English](README.md) · [简体中文](README.zh-CN.md) · [Repository overview](../../README.md)

Flagship single-request deployment for **Qwen4-35B-A3B** (`Q8_0`, 40 trunk layers) on **two
NVLink-connected 22 GiB RTX 2080 Ti (SM75)** cards with tensor parallelism (`--tp 2`), **100%
VRAM-resident experts (`5,120 + 5,120 = 10,240`)**, zero-doorbell all-resident CUDA graphs, full
256K INT8 KV context, RadixArk `Q4_0-selq4` DFlash2 speculative decoding, CPU/GPU vision input,
and automatic restart-surviving `v2` prefix reuse.

## Target configuration

| Component | Default |
| --- | --- |
| Target model | [Unsloth Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF), **Q8_0** (40-layer trunk split from shard 1 via `qwen4_split_gguf.py` + shard 2 `--ple-gguf`, native dense GGUF arena) |
| Engine geometry | `build/strata/sm75-q4lite/strata` (`-DSTRATA_GEOMETRY=q4_lite` via `bash build.sh --geometry q4_lite` or `--geometry all`) |
| Experts | 40 layers × 256 experts, 8 routed per token; **100% resident across both GPUs (`5,120 + 5,120 = 10,240` Q8_0 slots, max per-layer owner imbalance 0)** — zero CPU expert misses |
| KV cache | **INT8**, fully on GPU |
| Context | **262,144 cells** (eight reserved by the engine), incl. text input, image input, and output |
| Speculative decoding | **RadixArk DFlash2** `q4_0-selq4` (`213 MiB`, `tap=block-input`), `--spec 6`, `--draft-conf 0.35`, `--spec-min-p 0.5` *(Inco `q4_0-selq4` ties at `--draft-conf 0.45`)* |
| Parallelism | Two-GPU **NVLink tensor parallelism (`--tp 2`)** across all 40 layers with split output head (`STRATA_PEER_HEAD_SPLIT=1`) and zero-doorbell `tp_ar_on()` fast path; **one request at a time** |
| SM75 Q8_0 kernels | In-place packed Q8_0 + `T≥2` INT8 TC dense projections (`STRATA_Q8_INPLACE=1`, `STRATA_DENSE_I8_TC=1`, `STRATA_DENSE_I8_TC_MIN_T=2`), Turing `m8n8k16` INT8 TC hyper-connections (`STRATA_HC_Q8=1`, `STRATA_HC_Q8_TC=1`), `STRATA_GU_NT512=1` |
| Prefill | **16,384-token** chunks (`STRATA_PREFILL_RING=128`, borrowing 1,071 slots / 3.33 GiB per GPU during prefill) |
| Vision | F16 projector on the **CPU** (`VISION_MODE=cpu`, 1024 visual tokens/image) or **GPU** (`VISION_MODE=gpu`, 4096 visual tokens/image) |
| Session reuse | **Automatic persistent prefix snapshots** (`v2` multi-rank bundle `tp2:0:40,0:40` + DFlash2 lineage), enabled by default |

## Performance

Measured uncontended on **2× RTX 2080 Ti 22 GiB** (SM75, NVLink `NV2`, PCIe 3.0 x16, EPYC 7B13
NPS4, 256 GiB DDR4-3200) on Unsloth `Qwen4-35B-A3B` `Q8_0`:

| Variant / Harness | 32K code | 128K code | 32K prose | 128K prose |
| --- | ---: | ---: | ---: | ---: |
| **Default TP2 (raw tokens, 2-run fresh-process mean)** | **5,805.4 / 223.12** | **5,581.2 / 208.86** | **5,715.3 / 170.64** | **5,549.0 / 170.67** |
| **Default TP2 (`/v1/chat/completions` streaming, client C=1)** | **5,660 / 213.7** | **5,574 / 218.2** | **5,573 / 170.3** | **5,521 / 162.8** |
| *Default TP2 (`/v1/chat/completions`, native engine counters)* | *5,700 / 213.5* | *5,599 / 217.9* | *5,613 / 170.2* | *5,545 / 162.7* |
| Reference: `qwen4-35b-sm75-1gpu-strata` (1 GPU, raw 2-run mean) | 3,544.7 / 177.30 | 3,336.1 / 156.86 | 3,412.7 / 129.46 | 3,320.1 / 125.77 |
| Reference: `qwen4-35b-sm75-dp-1gpu-strata` (2 GPUs `DP=2`, C=2 agg) | 6,671 / 348.0 | 6,524 / 341.2 | 6,801 / 254.4 | 6,516 / 232.9 |

Cells show **prefill / decode tokens/s** for **32,768 or 131,072 cold input tokens and 1,024 natural
output tokens** (greedy sampling, normal EOS, zero prefix reuse, warm-up excluded). On the raw
matrix, DFlash2 averaged **66.6–67.0% acceptance** (`3.02–3.19 tok/win`, `14.28–14.45 ms/win`) on
code and **58.8% acceptance** (`2.16–2.25 tok/win`, `12.63–13.21 ms/win`) on prose.

### Speculative decoding comparison (unconfounded `STRATA_FOLLOW_DIR`, 4-case mean)

Controlled replay of the exact same `4 × 1,024` natural target tokens on GPUs 2,3 (`spec=6` unless
noted):

| Drafter / Pack | Size | Conf | 4-case mean TG | Notes |
| --- | ---: | ---: | ---: | --- |
| **RadixArk DFlash2 `q4_0-selq4`** *(default)* | **213 MiB** | `0.35` | **193.4 tok/s** | Matches `q4_0-bf16sel` (`193.9`, 387 MiB) while saving 174 MiB VRAM; **+64.2%** over no draft |
| Inco DFlash2 `q4_0-selq4` | 213 MiB | `0.45` | **193.9 tok/s** | Needs higher confidence (`0.45` vs RadixArk `0.35`; scores `190.9` at `0.35`) |
| Unsloth GGUF DFlash2 `q4_0-selq4` | 213 MiB | `0.40` | **193.5 tok/s** | Converted from Unsloth Q4_K_M DFlash2 GGUF |
| RadixArk DFlash2 `q8_0-selq4` | 341 MiB | `0.35` | 192.4 tok/s | Slightly slower draft step (`+0.25–0.50 ms/win`) and +128 MiB VRAM |
| Native MTP (`Q8_0` / `Q4_K`, `spec=5`) | 0.9–1.7 GiB | — | 169.9 tok/s | `-12.2%` vs DFlash2 (`spec=4` optimal on natural runs); all 7 MTP quants perform within 1% |
| No drafter (`none`, `spec=2`) | 0 MiB | — | 117.8 tok/s | Baseline without speculative decoding |

*Keep `STRATA_PEER_HEAD_SPLIT=1` on TP2:* disabling it to use `STRATA_DF2_HEAD=native` drops
unconfounded TP2 decode from `195.2 → 184.4 tok/s` (`-10.8 tok/s`) because a single-GPU 248K head
costs more than the split head saves.

### Observed resource budgets

- **Text inference peak:** **20.37 / 19.81 GiB per GPU** (`1,771 MiB` VRAM free after CUDA graph
  capture), **55.38 GiB** host RAM used (`0` swap), peak combined GPU power **576 W**, cold HTTP
  boot **15 s**.
- **Vision inference peak (`VISION_MODE=cpu` / `gpu`):** CPU F16 (1024 visual tokens) peaked at
  **20.34 / 19.79 GiB VRAM** and **55.64 GiB RAM**; GPU F16 (4096 visual tokens) peaked at
  **20.76 / 20.76 GiB VRAM** and **55.09 GiB RAM**.
- **Practical host RAM budget:** **64 GiB** minimum (128 GiB recommended with persistent caches and
  OS page cache). Ordinary 11 GiB 2080 Ti cards cannot fit this route.

### Choosing `MAX_CONTEXT` (measured VRAM & residency turning points)

Qwen4-35B-A3B natively supports up to `1,048,576` tokens (`qwen4exp.context_length`), while this
route keeps **`262,144` (256K)** as the default. Override via `MAX_CONTEXT` in `config.env` or
`MAX_CONTEXT=<N>` in `config.env` or caller environment. Measured INT8 KV turning points on 2× 2080 Ti 22 GiB (`--tp 2`):

| `MAX_CONTEXT` | Reserve | Expert Slots (GPU 0 + GPU 1) | 100% Resident / Zero-Doorbell? | Notes |
| --- | ---: | --- | :---: | --- |
| **`262144` (256K, default)** | `auto` (`256` / `700`) | **`5,120 + 5,120 = 10,240`** | **Yes** (`imbalance 0`) | Best headroom; stays 100% resident even with 4096-tok `VISION_MODE=gpu` (place `VISION_CUDA_DEVICE` on Rank 1 at `256–300 MiB` reserve for `5,120+5,120` `imbalance 0`) |
| **`327680` (320K)** | `700` (desktop) or `256` | **`5,120 + 5,120 = 10,240`** | **Yes** (`imbalance 0`) | Max symmetric 100%-resident context even at `700 MiB` reserve (`734 / 1,298 MiB` free during >16K prefill) |
| `360448` (352K) | `700` | `5,053 + 5,187 = 10,240` | **Yes** (`imbalance 12`) | Exact 100%-resident ceiling at `700 MiB` reserve (`368K` drops 1 expert) |
| **`393216` (384K)** | `auto` (`256`) | **`5,120 + 5,120 = 10,240`** | **Yes** (`imbalance 0`) | Max 100%-resident zero-doorbell context on dedicated GPUs (`306 / 870 MiB` free during >16K prefill, CPU/off vision; `5,111+5,129` at `300 MiB`); GPU vision drops 264 cold experts (`9,976/10,240`) without OOM |
| `524288` (512K) | `700` / `256` | `9,636–9,850 / 10,240` | **No** | Boots and runs cleanly, but evicts cold experts to RAM and disables the zero-doorbell graph |

## Quick start

Complete the [shared setup and Qwen4-35B-A3B preparation](../../README.md#setup) once from the
repository root (including `bash build.sh --geometry q4_lite` or `--geometry all`), then:

```bash
# Optional per-route config (copy default-matching template and edit GPU_DEVICES, PORT, etc.)
cp routes/qwen4-35b-sm75-2gpu-tp2-strata/config.env.example routes/qwen4-35b-sm75-2gpu-tp2-strata/config.env

# Launch interactively via the root TUI menu:
bash launcher.sh

# Or launch directly via CLI:
bash launcher.sh --route qwen4-35b-sm75-2gpu-tp2-strata --print-config
bash launcher.sh --route qwen4-35b-sm75-2gpu-tp2-strata --gpu 2,3
bash routes/qwen4-35b-sm75-2gpu-tp2-strata/serve.sh --vision gpu
```

**Run as your normal user, not with `sudo`.**

## Profiles

All profiles live in [`profiles/`](profiles/) and extend [`presets/qwen4-q8-sm75-base.json`](../../engines/strata/presets/qwen4-q8-sm75-base.json):

| Profile | Use |
| --- | --- |
| `q8-int8kv-256k-dflash2-sm75-tp2-16k-persistent` (**default**) | Two-GPU NVLink `--tp 2`, 100% resident Q8_0 experts, 16K prefill, split head, RadixArk `q4_0-selq4` DFlash2, persistent `v2` multi-rank prefixes. |
| `q8-int8kv-256k-dflash2-sm75-tp2-16k` | Same NVLink TP2 route without automatic disk prefix snapshots. |

## Validation

Passed on the reference host (`2× RTX 2080 Ti 22 GiB` NVLink `NV2`, EPYC 7B13 NPS4, 256 GiB DDR4-3200):

- **Teacher-forced logit parity (stock vs. SM75 Q8_0 stack):** `100.00%` top-1 agreement at 4K (`0`
  mismatches), `96.88%` at 32K (`agree_q8=97.85%`, `0` events `>1.0`), `94.14%` at 128K (`0` events
  `>1.0`).
- **Full-window 256K needle:** `258,266` cold input tokens (`5,267.7 tok/s` PP, `161.0 tok/s` TG)
  recalled **`ORBIT-9421`** verbatim; peak **20.36 / 19.81 GiB VRAM**, **55.04 GiB RAM**, `0` swap.
- **Restart prefix reuse (`STRATA_SESSION_VERIFY=1`):** Fresh-process restore verified byte-exact on
  both TP2 ranks (`stage=0 layers=0:40`, `stage=1 layers=0:40`); cold `23,625` tokens (`4,223.9 ms`)
  → warm branch `cached=16,384` (`1,445.5 ms`) → exact rehit `cached=23,620` (`27.2 ms`, verbatim
  output match).
- **Vision:** CPU `mmproj-F16.gguf` (1024 tok, `215.6 tok/s`), GPU `mmproj-F16.gguf` (4096 tok,
  `210.5 tok/s`), and CPU `mmproj-BF16.gguf` (1024 tok, `188.7 tok/s`) all recalled `ORBIT 7319`.

## Troubleshooting

- **Missing `build/strata/sm75-q4lite/strata`:** build the `q4_lite` geometry once via
  `bash build.sh --geometry q4_lite` (or `bash build.sh --geometry all` to build both `flash_next`
  and `q4_lite`).
- **Expected startup markers:** `--tp 2 CUDA1 expert cache 5120 slots ... combined top-10240 contiguous hot experts resident (max per-layer owner imbalance 0)`,
  `STRATA_HC_Q8=1`, `STRATA_Q8_INPLACE=1`, and `STRATA_PEER_HEAD_SPLIT=1`.
- **Using Inco DFlash2 instead of RadixArk:** set `DRAFT_PACK` to your Inco `q4_0-selq4.pack` and
  raise `draft_conf` to `0.45` in a custom profile.
- For shared troubleshooting (`sudo`, RAM budget, `numad`), see the [repository README](../../README.md#troubleshooting).
