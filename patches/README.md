# Local patch series

`upstream.json` records application order and the exact Strata base (62 commits after release
`v0.2.29`, C++ engine `0.1.78`, revision `3c18849d`).
Apply/check with `python3 tools/apply_patches.py [--check]`; export focused vendor edits with
`python3 tools/record_patch.py NAME.patch PATH...`. Neither helper stages the vendor's real
index. Unexpected revisions, conflicts and undeclared tracked edits are preserved and reported.

| Patch | Purpose | Runtime activation |
| --- | --- | --- |
| `nps4-expert-row-placement` | Four-node EPYC/NPS4 CPU pool planning before arena allocation, per-node 4 KiB expert-row placement, mapped-arena guard and native pool tests. | `STRATA_NUMA_SPLIT=4` (enabled automatically by `CPU_NUMA_POLICY=auto` on verified single-socket EPYC/NPS4 hosts). |
| `epyc-nps4-service-lifecycle` | Linux EPYC/NPS4 topology/build verification, cgroup-bounded CPU eligibility and owned-PID `numad` lease lifecycle for the native engine. | `CPU_NUMA_POLICY=auto` (wrapper default); `off` disables automation. |
| `sm75-cuda-and-hc-native-kernels` | SM75 Turing BF16→FP16 tensor-core GEMM (`STRATA_BF16_TC`, wide-X, operator scope, direct FP16, optional FP32 SGEMM), Q5_0 grouped experts and 2-row GU (`STRATA_EXPERT_V2K`, `STRATA_EXPERT_V2K_Q50`), SM75 prefill/decode fusions (GDN TC/conv/split, QSA/MMVQ/expert fusions, head prefetch), and native Q4_K/Q6_K/Q5_0 hyper-connection reads (`STRATA_HC_NATIVE`, `STRATA_HC_NATIVE_NO_BF16`) plus parity tests. | Explicit environment flags in the SM75 profiles; several change floating-point rounding/accumulation order. |
| `nvlink-tp2-engine` | Two-GPU NVLink tensor parallelism (`--tp 2`) for Qwen3.8-Flash-Next: per-rank GDN/QSA/shared-expert slicing, peer-to-peer NVLink all-reduce and split Q6_K output head (`STRATA_PEER_HEAD_SPLIT=1`), balanced hot-expert partitioning across both cards, and SM75/HC-native/NPS4 engine wiring. | `--tp 2` in the `-tp2-` profiles; layer-split fallback profiles leave `--tp` unset. |
| `multi-rank-session-persistence` | Version-2 multi-rank and multi-stage disk session codec (`SAVE`/`RESTORE`), DFlash2 quantized ring-log lineage persistence, race-free TP2 mid-prompt chunk barrier for periodic/tail checkpoints, canonical moving spare-row export for speculative-decode bit-exactness, `STRATA_SESSION_ALL_CHECKPOINTS=1`, `STRATA_SESSION_VERIFY=1`, per-request `cache=0` opt-out, bounded `img_keys` parsing and codec tests. | Native `SAVE`/`RESTORE` and `--prompt-cache > 0`; `STRATA_SESSION_ALL_CHECKPOINTS=1` in `-persistent` profiles; `STRATA_SESSION_VERIFY=1` for diagnostic read-back. |
| `automatic-persistent-prefix-cache` | Atomic, file-locked, bounded automatic prefix cache (`terminal/serve/persistent_prefix.py`), EOS-safe post-`DONE` finalization, TP2 startup reporting, build/model/layout namespace isolation, manual `/slots/0` save/restore locking and build-key consistency. | `-persistent` profiles (`STRATA_PERSISTENT_CACHE_DIR`). |
| `multi-replica-numa-shared-arena` | 4-node NUMA-placed shared expert arena (`pinned.cu`, `expert_source.cpp`) with `flock` + `SharedArenaHeader::reserved[1]` leader-placement barrier eliminating parallel-startup `cudaHostRegister` races, numeric `--host-core <cpu>` (`pool.hpp`, `pool.cpp`, `generate.cpp`), NUMA-striped disjoint replica CPU partitioning (`serve/cpu_affinity.py`, `serve/server.py`, `serve/numa_lifecycle.py`), and long-prompt cold-queue load balancing in `ReplicaEngine.route()` (`serve/replicas.py`). | Multi-replica routes (`replicas > 1`, `replica_shared_arena`, `replica_cpu_stripe`, `STRATA_NUMA_SPLIT=4`). |
| `cuda-kv-grow-vram-fit-guard` | Fixes `strata_control/vram_fit.py` on CUDA/HIP so borrowed large explicit prefill chunks (`--prefill 32768`) are not double-counted as extra VRAM above the expert cache, and skips `--kv-resident` injection whenever `--kv-grow` is active (preventing `vram_fit` from silently disabling `--kv-grow` on `flash-next` model names). | Always active in `serve.server` pre-start fit checks. |

A compiled opt-in is not a qualified deployment default. Keep arithmetic-changing
paths off unless separately validated for the checkpoint, GPU and library build.
Host-specific measurements and rejected/selected experiments belong in the
workspace archives, not this portable source tree. Only CUDA SM75 has been built
and tested locally; this is not multi-backend qualification.
