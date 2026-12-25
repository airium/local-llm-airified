# Airified llama.cpp Patch Series (`38eff1303` · Muse Glimmer 1.5 30B)

All local modifications to `vendor/llama.cpp-muse-glimmer` are tracked as ordered patch files in [`routes/muse-glimmer-1.5-30b-sm75-2gpu-tp2-llamacpp/upstream.json`](../../../routes/muse-glimmer-1.5-30b-sm75-2gpu-tp2-llamacpp/upstream.json) and applied without mutating upstream commit history via `tools/apply_patches.py --manifest routes/muse-glimmer-1.5-30b-sm75-2gpu-tp2-llamacpp/upstream.json`.

| # | Patch | Purpose |
| --- | --- | --- |
| 1 | `01-tp-workspace-peer-and-lazy-comm.patch` | Split-aware TP FlashAttention workspace sizing, `ggml_backend_meta_row_slice`, direct Turing GPU peer gather (`GGML_CUDA_SM75_META_GATHER=1`), and lazy TP collective allocation (`GGML_META_LAZY_COMM=1`). |
| 2 | `02-tp-shared-dflash-and-swa-skip.patch` | Enables shared-head/shared-embedding DFlash2 drafters under TP2 (`dflash_logits_gather`), separate generation-block vs. feature-injection reservation (`LLAMA_DFLASH_MODE_RESERVE=1`), and all-SWA DFlash2 prefill skip (`LLAMA_DFLASH_SWA_PREFILL_SKIP=1`). |
| 3 | `03-server-swa-skip-and-context-end.patch` | Checkpoint-safe server-side SWA prefill skip (`LLAMA_DFLASH_SWA_PREFILL_SKIP=1`, saving +11–15% prefill latency with bitwise-identical output) and exact context-boundary stopping with accepted-but-unemitted speculative tokens. |
| 4 | `04-sm75-mmvq-threshold.patch` | Configurable Turing SM75 `Q8_0` MMVQ/MMQ crossover (`GGML_CUDA_SM75_MMVQ_MAX_N=4`), lifting `N=5..8` verification GEMM throughput by up to +25%. |
| 5 | `05-sm75-d128-fattn-q8-gqa16.patch` | Turing SM75 `DKQ=128, DV=128` FlashAttention MMA extensions: `ncols2=16` (16:1 GQA single KV pass) and `ncols=64` (`GGML_CUDA_SM75_FA_D128_OPT=1`), plus fused native `Q8_0` KV `__byte_perm` swizzled loader (`GGML_CUDA_SM75_FA_Q8_D128=1`, `GGML_CUDA_SM75_FA_Q8_D128_MAX_Q=64`), delivering +29.8% target 128K decode and +7.2% 128K prefill. |
