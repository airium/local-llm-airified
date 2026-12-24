# Route: `qwen3.8fn-sm75-2gpu-tp2-strata`

[English](README.md) · [简体中文](README.zh-CN.md) · [Repository overview](../../README.md)

Flagship single-request deployment for **Qwen3.8-Flash-Next** (`Q4_K_M`) on **two NVLink-connected
22 GiB RTX 2080 Ti (SM75)** cards with tensor parallelism (`--tp 2`), RAM expert offload, full
256K INT8 KV context, DFlash2 speculative decoding, CPU/GPU vision input, and automatic
restart-surviving `v2` prefix reuse. Non-NVLink and asymmetric GPU pairs are covered by included
layer-split fallback profiles.

## Target configuration

| Component | Default |
| --- | --- |
| Target model | [OrcaRouter Qwen3.8-Flash-Next-Uncensored GGUF](https://huggingface.co/orcarouter/Qwen3.8-Flash-Next-Uncensored-GGUF), **Q4_K_M** (three shards) |
| Experts | 48 layers × 512 experts, 10 routed per token; top-10,090 hot experts balanced across both GPUs (`4,913 + 5,177`), the rest computed from RAM by the CPU |
| KV cache | **INT8**, fully on GPU |
| Context | **262144 cells** (eight reserved by the engine), incl. text input, image input and output |
| Speculative decoding | Strata **DFlash2** drafter pack, confidence 0.5 |
| Parallelism | Two-GPU **NVLink tensor parallelism (`--tp 2`)** across all 48 layers with split Q6_K output head; **one request at a time** |
| Prefill | **16384-token** chunks (`STRATA_PREFILL_RING=128`) |
| Vision | F16 projector on the **CPU** (Strata's own vision tower); up to **1024 visual tokens per image** (4096 with `VISION_MODE=gpu`) |
| Session reuse | **Automatic persistent prefix snapshots** (`v2` multi-rank bundle `tp2:0:48,0:48` + DFlash2 lineage), enabled by default |

## Performance

The promoted **NVLink TP2 default** (post-`v0.2.29`, engine `0.1.78`) gains **+28.9–52.2% prefill
and +23.8–31.6% decode** over the previous engine `0.1.59.1` layer-split default, and **+64.6–92.6%
prefill / +39.1–42.6% decode** over unmodified upstream engine `0.1.78`.

| Variant | 32K code | 128K code | 32K prose | 128K prose |
| --- | ---: | ---: | ---: | ---: |
| Upstream release engine 0.1.58, Orca guide settings (512-token prefill) | 406.0 / 78.75 | 397.5 / 75.30 | 414.6 / 65.62 | 401.7 / 61.61 |
| Historical unmodified-operator source build, automatic prefill chunking | 1644.1 / 77.0 | 1697.0 / 75.4 | 1648.6 / 64.8 | 1700.2 / 61.8 |
| Upstream engine 0.1.78 (`3c18849d`), unmodified (layer split) | 1730 / 87.17 | 1997 / 87.35 | 1787 / 74.56 | 2002 / 72.87 |
| Engine 0.1.78 with SM75 layer-split port | 2137 / 91.43 | 2465 / 93.87 | 2186 / 79.12 | 2482 / 76.96 |
| Previous engine 0.1.59.1 default (24/24 layer split, native HC) | 2207 / 96.49 | 2550 / 99.21 | 2242 / 80.78 | 2556 / 81.40 |
| **Default profile (post-`v0.2.29`, engine 0.1.78, NVLink TP2)** | **3333 / 121.25** | **3288 / 122.80** | **3412 / 106.34** | **3302 / 102.74** |

Cells show **prefill / decode tokens/s**: **32768 or 131072 input tokens, 1024 natural output
tokens**, greedy sampling, normal EOS, one request, no prefix reuse, model loading and a warm-up
excluded. Prefill = input tokens / client time to first token; decode excludes the first streamed
batch. The default, SM75 layer-split port and previous `0.1.59.1` default are means of two
fresh-process runs; unmodified `0.1.78` is one run from the same comparison.

Peak usage across full-window text and CPU-vision runs: **20.86 / 20.91 GiB per GPU** (NVML process
memory excluding driver reservation; about **21.5 GiB** total, ≥1.09 GiB headroom per GPU) and
**112.4–112.7 GiB process RSS** (decode expert-cache hit rate 92–97%).

## Quick start

Complete the [shared setup and build](../../README.md#setup) once from the repository root, then
configure and launch:

```bash
# Optional per-route config (copy default-matching template and edit GPU_DEVICES, PORT, etc.)
cp routes/qwen3.8fn-sm75-2gpu-tp2-strata/config.env.example routes/qwen3.8fn-sm75-2gpu-tp2-strata/config.env

# Launch interactively via the root TUI menu:
bash launcher.sh

# Or launch this route directly via CLI:
bash launcher.sh --route qwen3.8fn-sm75-2gpu-tp2-strata --print-config
bash launcher.sh --route qwen3.8fn-sm75-2gpu-tp2-strata --gpu 0,1
bash routes/qwen3.8fn-sm75-2gpu-tp2-strata/serve.sh --vision gpu
```

**Run as your normal user, not with `sudo`.**

## Profiles

All profiles live in [`profiles/`](profiles/):

| Profile | Use |
| --- | --- |
| `…-sm75-tp2-16k-hcnative-persistent` (**default**) | Two-GPU NVLink tensor parallelism (`--tp 2`), 16384-token prefill, split Q6_K output head, native HC reads, SM75 kernels, persistent multi-rank prefixes. Symmetric NVLink pair of 22 GiB SM75 cards. |
| `…-sm75-tp2-16k-hcnative` | Same NVLink TP2 route without automatic disk prefix snapshots. |
| `…-trim24-fused-hcnative-persistent` (**24/24 fallback**) | Fixed 24/24 layer split with stage-local dense weights, native HC reads, SM75 fusions, persistent prefixes. Symmetric 22 GiB pairs without NVLink. |
| `…-sm75-tcwide-c50-persistent` (**auto-split fallback**) | Automatic layer split with SM75 operators and persistent prefixes. Asymmetric or other GPU pairs. |
| `…-trim24-fused-persistent` | Fixed 24/24 layer split without native hyper-connection reads. |
| `…-sm75-tcwide-c50` | Automatic layer split without persistent prefixes. |
| `q4km-int8kv-256k-dflash2` | Original operator baseline, DFlash confidence 0.35. |

## Validation

Passed on the reference host (`2× RTX 2080 Ti 22 GiB` NVLink `NV2`, EPYC 7B13 NPS4, 256 GiB DDR4-3200):

- **Full window:** `261,112` cold input (`3,136 tok/s`) + `1,024` natural output tokens (`91.7 tok/s`)
  filling all `262,136` usable cells; needle recovered (`ORBIT-7319`); peak `20.86 / 20.91 GiB` per
  GPU and `112.42 GiB` RSS.
- **Restart reuse (`STRATA_SESSION_VERIFY=1` byte-exact on both TP2 ranks):** fresh processes reused
  `6,213` (prose), `8,041` (code), `16,384` (16K periodic branch checkpoint from a `22,383`-token
  session), and `8,242` tokens via `serve.sh`, with native counters matching API `cached_tokens`;
  `cache_prompt: false`, `strata_checkpoint: false`, CPU vision, and manual `/slots/0` save/restore
  across restart all passed.
- **Quality:** `31/31` functional tasks and `8/8` executed Python functions; 104-prompt logit parity
  (`top1=0.93`, `4/4` long prompts `top1_equal=true`); dense teacher-forced next-token loss over
  `12,295` tokens in 25 held-out documents **`-0.0016` nats** vs. stock (95% interval `−0.0052` to
  `+0.0020`, `force_check=PASS`).
- **CPU vision:** `3/3` image checks over `/v1/chat/completions` plus in-process repeat reuse (`498/505`).

## Troubleshooting

- **Out of VRAM or no NVLink at startup:** another process is using the GPUs, the cards lack NVLink
  P2P, or they have less than 22 GiB; switch to a layer-split fallback profile (`--profile q4km-int8kv-256k-dflash2-sm75-tcwide-c50-persistent`) and check `--print-config`.
- **Expected startup markers:** `--tp 2 active over NVLink`, balanced expert-cache sizes (`4913 + 5177`),
  `STRATA_PEER_HEAD_SPLIT=1`, `STRATA_HC_NATIVE=1: 288 … read natively` and 4-node NUMA placement.
- For shared troubleshooting (`sudo`, RAM budget, `numad`), see the [repository README](../../README.md#troubleshooting).
