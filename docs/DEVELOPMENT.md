# Development

How `local-llm-airified` manages multiple pinned upstream engines under `engines/`, organizes
deployment routes under `routes/`, and runs isolated worktree experiments without disturbing a
deployment. Deployment instructions live in [README.md](../README.md).

## Repository model

- **Engines (`engines/<engine>/`):** Each supported upstream engine (`strata`, `llama-cpp`) owns
  its own pinned manifest (`engines/<engine>/upstream.json`), ordered patch series
  (`engines/<engine>/patches/`), reusable JSON presets (`engines/<engine>/presets/`), CMake build
  driver (`engines/<engine>/build.sh`), config renderer (`engines/<engine>/render_config.py`), and
  shared runner (`engines/<engine>/serve_route.sh`).
- **Pinned vendor trees (`vendor/`):** Ignored Git checkouts (`vendor/strata/`, `vendor/llama.cpp/`)
  prepared by `tools/setup_sources.py` — no `.gitmodules` required. Users can clone only the engine
  they need, or link existing local clones as detached worktrees:

  ```bash
  python3 tools/setup_sources.py --engine all --strata-from ../strata --llama-cpp-from ../llama.cpp
  python3 tools/setup_sources.py --engine llama-cpp --llama-cpp-from ../llama.cpp
  ```

  Setup never fetches into local clones or mutates existing checkouts.
- **Patch verification & build provenance:** `tools/apply_patches.py --engine strata|llama-cpp|all`
  verifies exact upstream revisions and applies declared patch series in an isolated temporary Git
  index without staging or resetting user edits. `build.sh` dispatches by `--route <id>` or
  `--engine strata|llama-cpp|all` into engine-isolated build trees (`build/strata/...`,
  `build/llama-cpp/...`), each writing `BUILD.json` with source, patch, and binary SHA-256 hashes.
- **Routes (`routes/<route-id>/`):** Flattened route directories named with an explicit engine
  suffix (`*-strata`, `*-llamacpp`), managed by root `launcher.sh` (`tools/launcher.py` +
  `tools/route_registry.py`).

## Adding or modifying a route

Each directory under `routes/<model>-<hardware>-<topology>-<engine>/` contains:

- `route.json`: launcher metadata (`id` matching folder name, `engine` in `strata|llama-cpp`,
  `title`, `model`, `hardware`, `gpus`, optional `min_gpus`/`gpu_step`, `concurrency`,
  `default_gpu_devices`, `default_profile`, `summary`, optional `geometry`, `max_context`, `order`).
- `profiles/*.json`: portable profile definitions inheriting engine presets via
  `"extends": "engines/<engine>/presets/<file>.json"`.
- `serve.sh`: standalone entrypoint sourcing `../../engines/<engine>/serve_route.sh`.
- `config.env.example`, `README.md`, and `README.zh-CN.md`: default-matching config template and
  synchronized bilingual guides.
- Optional `upstream.json`: if a specific route requires a different upstream commit or patch set
  (for example, pinning an older `llama.cpp` revision while a newer model advances the default
  `engines/llama-cpp/upstream.json`), placing `upstream.json` inside the route directory overrides
  `UPSTREAM_MANIFEST` automatically for both `build.sh --route <id>` and `serve.sh`.

## Changing an engine

Make focused edits inside the vendor checkout (or an experiment worktree), then export them:

```bash
python3 tools/record_patch.py --engine strata NAME.patch PATH...
python3 tools/record_patch.py --engine llama-cpp NAME.patch PATH...
python3 tools/apply_patches.py --engine all --check
```

Both `record_patch.py` and `apply_patches.py` accept explicit `--manifest`, `--source`, and
`--patch-dir` overrides so experiments never touch default manifests.

Keep arithmetic-changing paths behind explicit opt-ins until qualified, and document them in
`engines/<engine>/patches/README.md`. Do not commit weights, packs, caches, logs, or raw evidence.

## Worktree experiments

Keep clean upstream clones as bases for linked experiment worktrees; leave deployment checkouts
pinned while experiments run:

```bash
# Strata experiment
UPSTREAM_MANIFEST=/path/to/experiment/upstream.json \
STRATA_SOURCE_DIR=/path/to/strata-worktree \
BUILD_DIR=/path/to/experiment/build \
bash build.sh --engine strata --geometry q4_lite

# llama.cpp experiment
UPSTREAM_MANIFEST=/path/to/experiment/upstream.json \
LLAMA_CPP_SOURCE_DIR=/path/to/llama-worktree \
BUILD_DIR=/path/to/experiment/build \
bash build.sh --engine llama-cpp
```

Never reuse another worktree's CMake build directory, and never switch a live vendor checkout
underneath a running server. To serve an experiment or switch model variants, pass
`CONFIG_FILE=config.<variant>.env` (resolved inside the route directory and ignored by Git via
`routes/*/config.*.env`) or `CONFIG_FILE=/path/to/experiment.env` with isolated `SERVER_BIN`,
`RUNTIME_DIR`, `PORT`, and cache directories. Caller env vars always win over `CONFIG_FILE` and
`config.env`, and CLI flags are intentionally restricted to core model-free overrides
(`--profile`, `--gpu`, `--port`, `--host`, `--vision`, `--print-config`).

## Tests

```bash
.venv/bin/python -m unittest discover -s tests
```

The test suite covers route discovery across both engines, `launcher.sh` CLI/TUI command building,
per-route config and `CONFIG_FILE` precedence, default-template parity, `tools/gguf_preflight.py`
header/architecture/shard validation, `MAX_CONTEXT` bounds, `gpu_preflight` 3-tier policy and
busy-GPU abort across both engines, `engines/llama-cpp/build.sh` CMake relocation recovery,
multi-engine patch workflow, Strata profile rendering, persistence/streaming, vision config, and
EPYC/NPS4 NUMA lifecycle. Tests do not load model weights.

## Strata diagnostics

- `STRATA_VERIFY_HOST_PROFILE=1`: host-only NVTX ranges around the decode window.
- `STRATA_GRAPH_SUBMIT_TIMING=1`: times the CUDA graph launch call without GPU stamps.
- `STRATA_VERIFY_LAUNCH_WORKER=1`: off-host persistent graph-submission thread (profiling only).
- `STRATA_POOL_SUMMARY=1`: request-level CPU expert-row phase times and logical bytes.
