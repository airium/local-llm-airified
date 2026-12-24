# Local LLM Airified contracts

Portable rules for this repository (`airium/local-llm-airified`). Host-specific deployment
preferences belong in the operator's workspace instructions (for example a parent directory's
`AGENTS.md` / `AGENTS.local-llm-airified.md`).

## Multi-engine repository contracts

- Keep upstream engines in ignored pinned checkouts under `vendor/` (`vendor/strata`,
  `vendor/llama.cpp`) without `.gitmodules`. Prepare them via `tools/setup_sources.py` as shallow
  detached clones or linked worktrees.
- Keep engine-specific manifests, reviewed patch series, presets, build scripts, renderers, and
  runners isolated under `engines/<engine>/` (`engines/strata/`, `engines/llama-cpp/`). Local
  engine changes are ordered patch files declared in `engines/<engine>/upstream.json`, never
  commits in vendor history.
- Organize each model/hardware/topology/engine deployment as a flattened directory under
  `routes/<route-id>/` with an explicit engine suffix (`*-strata`, `*-llamacpp`), containing
  `route.json` (with `"engine"`), `serve.sh`, `profiles/*.json`, `config.env.example`, `README.md`,
  and `README.zh-CN.md`, managed by root `launcher.sh`. Only add a per-route `upstream.json`
  override when a route genuinely requires a different upstream revision or patch set.
- Preserve per-route config precedence (built-in defaults -> optional `routes/<route>/config.env`
  -> caller env / CLI flags) and explicit `CONFIG_FILE` isolation for experiments and tests. Keep
  ignored per-route configs, runtime state, weights, packs, caches, logs, and benchmark evidence
  out of Git.
- Build and patch helpers (`build.sh`, `tools/apply_patches.py`, `tools/record_patch.py`) must
  reject unexpected revisions or conflicts without resetting, cleaning, or staging unrelated vendor
  edits. Refresh stale generated CMake paths automatically after checkout moves, and keep build
  trees separated per engine under `build/<engine>/`.
- Worktree experiments select `UPSTREAM_MANIFEST` and `STRATA_SOURCE_DIR` / `LLAMA_CPP_SOURCE_DIR`
  plus a separate `BUILD_DIR` explicitly; never switch a live vendor checkout underneath a running
  server.
- Use Conventional Commits and the configured signing policy for authorized commits. Do not commit
  or push without explicit user authorization.
- `README.md` and `README.zh-CN.md` (at repo root and inside each route) are synchronized
  deployment-first public guides; developer workflow lives in `docs/DEVELOPMENT.md`. Keep personal
  paths, hosts, and private network setup in ignored `config.env`, not public examples.
- Do not run servers as root (`sudo`). Pre-start GPU occupancy checks (`tools/gpu_preflight.py`,
  `GPU_PREFLIGHT=auto`) guard all routes against launching onto heavily occupied GPUs.

## Strata engine contracts

- CPU placement defaults to automatic only for a verified single-socket Linux EPYC/four-node
  topology and matching NPS4 build. Keep native-PID `numad` leases before exec, cgroup-bounded
  eligibility, and identity-checked exit cleanup together. Do not exclude API/vision processes or
  change daemon-wide policy. `CPU_NUMA_POLICY=off` disables automation.
- Persistent prefixes use the native version-2 session codec covering every TP2 rank or layer-split
  stage's KV, recurrent/indexer state (with canonical moving spare rows), and DFlash2 ring lineage.
  Verify native reused/read counts across fresh processes, preserve request opt-out and
  build/layout isolation, and finalize snapshots only after native `DONE`.
- Keep vision-reader placement explicit and separate from text cache sizing. A shared GPU reader
  must load and warm up before auto-sizing the expert cache. Automatic disk snapshots remain
  text-only until image identity and encoder compatibility are qualified for restart reuse.
- Do not promote an experimental arithmetic path solely on speed. Separate operator/logit checks,
  functional checks, and full-window execution from configured capacity or health-ready.
- Fused `q8_1` producers must preserve the actual consumer's division/rounding contract (dense and
  routed-expert quantizers are not universally byte-equivalent). Native hyper-connection reads must
  use the checkpoint's own block values and FP32 activations.
- NVLink TP2 (`--tp 2`) profiles target symmetric NVLink-connected 22 GiB SM75 pairs; keep
  layer-split fallback profiles available for non-NVLink or asymmetric pairs.

## llama.cpp engine contracts

- Preserve approximately 8-bit target weights and target KV, full configured context, GPU vision,
  and shared-head DFlash2 for qualified TP2 deployments unless an explicit fallback profile is
  selected. Keep non-TP layer-split profiles as documented fallbacks, not primary TP2 replacements.
- Automatic persistent prefix reuse keeps active attention GPU-resident; storage I/O occurs only at
  safe snapshot/restore boundaries, preserving target/draft state, recurrent checkpoints (where
  present), and media identity together with byte quotas, atomic commits, checksums, and corruption
  recovery. Use one writer process per `KV_CACHE_DIR`.
- Health-ready and configured context do not establish capacity: changed deployment candidates
  require actual image and full-context qualification and verified fresh-process prefix reuse.
