# =============================================================================
# test-cpu.ps1 — local CPU acceptance smoke test (spec section fourteen)
# -----------------------------------------------------------------------------
# Runs the golden image with NO GPU. The image's entrypoint sees CPU_SMOKE_ONLY=1
# and executes platform/trainer/smoke_test.py (14-item gate). Exits with the
# smoke test's exit code so CI can gate on it.
#
# Run from the repo root:  .\scripts\test-cpu.ps1
# =============================================================================
$ErrorActionPreference = 'Stop'
$Env:PATH = "C:\Users\Administrator\AppData\Local\Programs\DockerDesktop\resources\bin;$Env:PATH"
$docker = 'docker'

$goldenTag = 'open-duck-train-golden:local'

Write-Host "==> running CPU smoke test in $goldenTag"
& $docker run --rm `
    -e CPU_SMOKE_ONLY=1 `
    -e JAX_PLATFORMS=cpu `
    -e MUJOCO_GL=osmesa `
    -e OUTPUT_DIR=/opt/training_output `
    $goldenTag
exit $LASTEXITCODE
