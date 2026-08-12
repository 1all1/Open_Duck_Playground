# Open Duck V1 — Training Golden Image

Two-layer image strategy so training-code edits never rebuild the heavy CUDA/JAX
stack.

## Images

| Image | Contents | Rebuild when |
|-------|----------|--------------|
| `open-duck-train-deps:cuda12.4-jax0.6.2-v1` | CUDA 12.4.1 + cuDNN + Python 3.11 + JAX(cuda12) 0.6.2 + MuJoCo 3.11 + Brax 0.14.2 + TensorFlow + ONNX + COS SDK | base deps change |
| `open-duck-train-golden:local` | Open Duck source (`playground/`) + `platform/trainer/*` + entrypoint, `FROM` the deps image | training code changes |

## Layout (repo root)

```
docker/train/
  Dockerfile.deps        # stable dependency image (BuildKit cache mounts)
  Dockerfile             # training golden image (ARG DEPS_IMAGE)
  requirements-golden.txt# full pinned lock (spec section five)
  entrypoint.sh          # env-driven entrypoint (CPU_SMOKE_ONLY / training)
  dependency-report.txt  # locked versions + compatibility rationale
  patches/
    fix_dist_metadata.py # relax impossible METADATA bounds -> pip check green
platform/trainer/
  collision.py           # geoms_colliding shim (dynamic site-packages lookup)
  adaptive_train.py      # GPU detect + NUM_ENVS table + PPO orchestration
  reporter.py            # best-effort status callback (no token in logs)
  artifact_manifest.py   # manifest.json (sizes + SHA-256) + failure.json
  sim2sim_eval.py       # headless replay metrics + video
  smoke_test.py          # 14-item local CPU acceptance gate
scripts/
  build-deps.ps1  build-train.ps1  test-cpu.ps1  push-tcr.ps1
```

## Build (PowerShell, from repo root)

```powershell
.\scripts\build-deps.ps1        # build stable deps image (buildx duck-builder)
.\scripts\build-train.ps1       # build golden image (FROM deps)
.\scripts\test-cpu.ps1          # local CPU smoke (14 items)
.\scripts\push-tcr.ps1          # discover TCR + push deps + golden
```

`build-train.ps1 -UseRemoteCache` adds `--cache-from/--cache-to` against the TCR
registry cache (set `$Env:TCR_REGISTRY_CACHE`).

## Runtime env (entrypoint.sh)

`TASK_ID`(auto) `TASK`(flat_terrain_backlash) `NUM_TIMESTEPS`(10000)
`NUM_EVALS`(10) `NUM_ENVS`(auto) `MAX_NUM_ENVS` `OUTPUT_DIR` `/opt/training_output`
`RESTORE_CHECKPOINT_PATH` `REPORT_URL` `REPORT_TOKEN` `REPORT_INTERVAL_SECONDS`(10)
`SIM2SIM_ENABLED`(1) `SIM2SIM_DURATION_SECONDS`(20) `JAX_COMPILATION_CACHE_DIR`
`CPU_SMOKE_ONLY`(0). `AUTO_SHUTDOWN` is obsolete — the container never shuts down
the host; GPU release is the platform backend's job.

## NUM_ENVS table (runtime, adaptive_train.py)

| GPU | NUM_ENVS |
|-----|----------|
| T4 16GB | 2048 |
| V100 16GB | 2048 |
| V100 32GB | 4096 |

Overridable by `NUM_ENVS`, capped by `MAX_NUM_ENVS`. Formal training with no GPU
FAILS (never falsely reports success).
