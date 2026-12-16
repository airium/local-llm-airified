# Development

How this wrapper changes the pinned engine, organizes deployment routes under `routes/`, and runs
engine experiments without disturbing a deployment. Deployment itself is in the [README](../README.md).

## Repository model

- `vendor/strata/` is an ignored Git checkout pinned by `upstream.json` (Strata `0.1.78` vendors
  its own ggml runtime under `engine/third_party/strata-ggml` and its own vision tower under
  `terminal/tools/vision/own`, so no external `llama.cpp` checkout is needed).
  `python3 tools/setup_sources.py` creates a shallow detached clone. To share Git objects with an
  existing local clone, create a detached worktree instead:

  ```bash
  python3 tools/setup_sources.py --strata-from ../strata
  ```

  The local clone must already contain its pin. Setup does not fetch into local clones or switch
  existing checkouts.
- Upstream separates C++/CUDA engine sources under `vendor/strata/engine/` and the Python server,
  packing tools and vision reader under `vendor/strata/terminal/`; `tools/source_config.py`
  resolves both via `--engine` and `--terminal`.
- Local engine changes are shared patch files in `patches/`, applied in the order `upstream.json`
  lists, on top of its exact `revision`. [patches/README.md](../patches/README.md) describes each one.
- `build.sh` verifies the revision and applies only the declared series. Conflicting or undeclared
  edits are preserved and reported, never reset. Pass `--geometry flash_next` (default,
  `build/sm75`), `--geometry q4_lite` (`build/sm75-q4lite`), or `--geometry all` to build both.
  Each build directory records source, patch, and payload hashes in `BUILD.json`.
- Deployment recipes live one level deep under `routes/<route-id>/`, managed by
  root `launcher.sh` (`tools/launcher.py` + `tools/route_registry.py`). Shared SM75 profile
  defaults live in `presets/` (for example `presets/q4km-sm75-base.json` and
  `presets/qwen4-q8-sm75-base.json`) and are inherited via `"extends"`.
- Upstream's own agent instructions remain in `vendor/strata/AGENTS.md`.

## Adding or modifying a route

Each route folder under `routes/<route-id>/` contains:

- `route.json`: launcher metadata (`id` matching the folder name, `title`, `model`, `hardware`,
  `gpus`, optional `min_gpus` / `gpu_step` for variable-GPU DP routes, `concurrency`,
  `default_gpu_devices`, `default_profile`, `summary`, optional `order`).
- `profiles/*.json`: portable profile definitions for that route. Profiles may declare
  `"extends": "presets/<file>.json"` (relative to the repository root) to inherit shared SM75
  engine/environment flags, and multi-replica DP profiles may set `"replicas": "auto"` to derive
  `replicas = len(gpu_devices) // tp` dynamically from `--gpu` / `GPU_DEVICES`.
- `serve.sh`: standalone entrypoint. Single-instance routes can source `../../tools/serve_route.sh`;
  multi-worker or custom-routed topologies can implement their own launcher inside `serve.sh`.
- `config.env.example`, `README.md`, and `README.zh-CN.md`: default-matching route config template
  and guides.
- Optional `upstream.json`: if a future route needs a different Strata revision or patch list,
  placing `upstream.json` in the route directory overrides `UPSTREAM_MANIFEST` automatically when
  not already overridden by the caller.

Each route is self-contained: it starts from built-in defaults (auto-detecting repo-local
`.venv/bin/python` and `runtime/` paths), optionally loads its own gitignored
`routes/<route>/config.env`, and lets caller environment variables and CLI flags (`--profile`,
`--gpu`, `--port`, `--host`, `--vision`) win.

## Changing the engine

Make focused edits in the vendor checkout (or an experiment worktree, below), then export them:

```bash
python3 tools/record_patch.py NAME.patch PATH...      # relative to the current series; does not stage
python3 tools/apply_patches.py --check                # the declared series matches the source tree
```

`record_patch.py` appends the new file to the manifest it was given. Both helpers accept
`--manifest` and `--source`; `record_patch.py --patch-dir` writes elsewhere without touching the
default manifest.

Keep arithmetic-changing paths behind explicit environment opt-ins until they are qualified, and
document their activation in `patches/README.md`. Do not commit weights, packs, caches, logs or
benchmark evidence.

## Worktree experiments

Keep a clean upstream clone as the base for linked experiment worktrees; leave the deployment
checkout pinned while they run. Reuse the guarded build recipe with explicit inputs:

```bash
UPSTREAM_MANIFEST=/path/to/experiment/upstream.json \
STRATA_SOURCE_DIR=/path/to/strata-worktree \
BUILD_DIR=/path/to/experiment/build \
bash build.sh
```

Extra engine CMake options (for example a build-time flag such as `-DSTRATA_KEEP_SYMBOLS=ON`) go in
`CMAKE_EXTRA_ARGS`, whitespace-separated, together with a separate `BUILD_DIR`.

The manifest must declare that exact revision and patch series. Manifest paths are relative to this
wrapper; private experiment manifests may use absolute paths. Never reuse another worktree's CMake
build directory, and never build an experiment by switching the live vendor checkout underneath a
running server.

To serve an experiment, put the same source/manifest overrides, a matching `SERVER_BIN` and
`ENGINE_LIBRARY_PATH`, and a separate `RUNTIME_DIR`, port and `PERSISTENT_CACHE_DIR` in an experiment
config, then run:

```bash
CONFIG_FILE=/path/to/experiment.env bash routes/qwen3.8fn-sm75-2gpu-tp2/serve.sh
```

Explicit `CONFIG_FILE` loads only that file (ignoring `routes/<route>/config.env`). The source
override selects both the build inputs and the Python server, not just the native binary. Pass
`--geometry flash_next` or `--geometry q4_lite` to `build.sh` to match the target model geometry.

## Tests

```bash
.venv/bin/python -m unittest discover -s tests
```

The wrapper tests cover route discovery, `launcher.sh` CLI/menu command building, per-route config
precedence, default-template parity, profile rendering, patch workflow, source launch,
persistent-prefix and streaming behaviour, vision configuration and the NUMA lifecycle. They do not
load a model.

## Diagnostics

- `STRATA_VERIFY_HOST_PROFILE=1`: host-only NVTX ranges around the decode window.
- `STRATA_GRAPH_SUBMIT_TIMING=1`: times the CUDA graph launch call without GPU stamps.
- `STRATA_VERIFY_LAUNCH_WORKER=1`: an off-host persistent graph-submission thread. Useful when Nsight
  node tracing delays submission; off for normal serving (a faster trace is not a production speedup).
- `STRATA_POOL_SUMMARY=1`: request-level CPU expert-row phase times and logical bytes (not DRAM bandwidth).

Profile with the deployed settings and compare against unprofiled runs; `STRATA_VERIFY_PROFILE` and
similar stamp modes change dispatch and are not production-representative.
