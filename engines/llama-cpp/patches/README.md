# Airified llama.cpp Patch Series

All local modifications to `vendor/llama.cpp` are tracked as ordered patch files in [`upstream.json`](../upstream.json) and applied without mutating upstream commit history via `tools/apply_patches.py --engine llama-cpp`.

| # | Patch | Purpose |
| --- | --- | --- |
| 1 | `sm75-q8-attention.patch` | Fused multi-query verification and tuned GQA prefill on Turing SM75 (Q8_0 KV storage, FP16 attention arithmetic). |
| 2 | `tp-shared-dflash.patch` | Allows original Q8_0 DFlash2 drafts to share the tensor-parallel target LM head and embedding table with no private head copy. |
| 3 | `tp-workspace-and-peer-copy.patch` | Split-aware TP workspace sizing and direct GPU peer transfers replacing CPU-staging paths. |
| 4 | `speculative-context-end.patch` | Correct stopping at the exact context boundary with accepted-but-unemitted speculative tokens. |
| 5 | `tp-lazy-collectives.patch` | Avoids allocating unused TP collective contexts and buffers. |
| 6 | `dflash-mode-reserve.patch` | Separate graph reservations for draft generation blocks vs. full feature injection. |
| 7 | `persistent-prefix-cache.patch` | Automatic GPU/RAM/disk prefix cache with atomic commits, deduplicated chunks, checksums, quotas, and corruption recovery. |
