# Airified Strata contracts

Portable rules for this repository. Host-specific deployment preferences belong in the
operator's own workspace instructions (for example a parent directory's `AGENTS.md`).

- Keep upstream in pinned `vendor/strata`; local engine changes are shared reviewed
  patch files listed in `upstream.json`, not commits in the vendor history. Prepare
  `vendor/strata` via `tools/setup_sources.py` as a shallow detached clone or linked
  worktree; keep the pin in `upstream.json` only (Strata 0.1.78 vendors its own ggml
  and vision tower, so no external `llama.cpp` checkout is required).
- Organize each hardware/model/topology deployment as a flattened directory under
  `routes/<route-id>/` (`route.json`, `serve.sh`, `profiles/`, `config.example.env`,
  `README.md`, `README.zh-CN.md`), managed by root `launcher.sh`. Keep `patches/`
  and `upstream.json` shared at the repo root; only add a per-route `upstream.json`
  override when a route genuinely requires a different Strata revision or patch set.
- Preserve two-tier config inheritance (optional root `config.env` -> optional
  `routes/<route>/config.env` -> caller env / CLI flags) and explicit `CONFIG_FILE`
  isolation for experiments and tests. Keep ignored per-route configs and runtime
  state out of Git.
- Build and patch helpers must reject unexpected revisions or conflicts without
  resetting, cleaning or staging unrelated vendor edits. Preserve explicit host
  overrides, checkpoints and caches. Refresh stale generated CMake paths after moves.
- Worktree experiments select `STRATA_SOURCE_DIR` and `UPSTREAM_MANIFEST` explicitly;
  normal deployment defaults remain the pinned vendor tree. Keep source/module,
  build/library and runtime/cache paths consistent, and never build an experiment
  by switching the live vendor checkout underneath its server.
- Use Conventional Commits and the configured signing policy for authorized
  commits. Do not commit or push without explicit user authorization.
- `README.md` and `README.zh-CN.md` are synchronized deployment-first public guides;
  developer workflow lives in `docs/DEVELOPMENT.md`. Keep personal paths, hosts and
  private network setup in ignored `config.env`, not public examples.
- Do not commit weights, packs, caches, logs or benchmark evidence to this repository.
- Do not run the server as root. The numad integration only needs noninteractive
  `sudo -n` for its PID-control client; root runs leave root-owned cache/lease files.
- CPU placement defaults to automatic only for a verified single-socket Linux
  EPYC/four-node topology and matching NPS4 build. Keep native-PID numad leases
  before exec, cgroup-bounded eligibility and identity-checked exit cleanup together.
  Do not exclude the API/vision processes or change daemon-wide policy. Other
  topologies keep their existing route; `CPU_NUMA_POLICY=off` disables automation.
- Persistent prefixes use the native version-2 session codec, covering every TP2
  rank or layer-split stage's KV, recurrent/indexer state (with canonical moving
  spare rows) and DFlash2 ring lineage. Keep payloads outside source.
  File creation/restore alone is not a hit: verify native reused/read counts across
  fresh processes. Preserve request opt-out and build/layout isolation. Finalize
  snapshots only after native DONE, including when HTTP closes at EOS.
- Keep vision-reader placement explicit and separate from the text GPU pair. A
  shared GPU reader must load and warm up before auto-sizing the expert cache;
  do not assume multi-GPU caches support dynamic VRAM lending. Preserve image
  content-key matching. Automatic disk snapshots remain text-only until image
  identity and encoder compatibility are qualified for restart reuse.
- Do not promote an experimental arithmetic path solely on speed. Separate
  operator/logit checks, functional checks and full-window execution from configured
  capacity or health-ready. Treat profiled rates separately from headline rates.
- Fused q8_1 producers must preserve the actual consumer's division/rounding
  contract. CUDA dense and routed-expert quantizers are not universally byte-
  equivalent; validate both contracts rather than only the dense reference.
- Native hyper-connection reads must use the checkpoint's own block values and FP32
  activations. Drop BF16 rows only where a native copy exists; any BF16 rebuild must
  reproduce the pack's bytes exactly (gguf-py order, round-to-nearest-even).
- The NVLink TP2 (`--tp 2`) default profile targets a symmetric, NVLink-connected
  pair of 22 GiB SM75 cards, and the fixed 24/24 stage-local profiles target
  symmetric 22 GiB pairs without TP2. Keep the automatic layer-split fallback
  profile available; do not silently apply `--tp 2` or a fixed split to incompatible
  model geometries or hardware.
