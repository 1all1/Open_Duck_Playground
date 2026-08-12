# =============================================================================
# build-deps.ps1 — build the STABLE dependency image (open-duck-train-deps)
# -----------------------------------------------------------------------------
# Uses a persistent BuildKit builder `duck-builder` (docker-container driver).
# BuildKit cache mounts keep apt + pip downloads on disk, so rebuilding the
# training image never re-fetches the heavy JAX/TF stack.
#
# Run from the repo root:  .\scripts\build-deps.ps1
# =============================================================================
$ErrorActionPreference = 'Stop'

# Make docker CLI reachable (Docker Desktop install dir is not on PATH by default).
$Env:PATH = "C:\Users\Administrator\AppData\Local\Programs\DockerDesktop\resources\bin;$Env:PATH"
$docker = 'docker'

$builder = 'duck-builder'
$tag     = 'open-duck-train-deps:cuda12.4-jax0.6.2-v1'

Write-Host "==> ensuring buildx builder: $builder"
$inspect = & $docker buildx inspect $builder 2>&1
if ($LASTEXITCODE -ne 0) {
    Write-Host "==> creating builder $builder (docker-container driver)"
    & $docker buildx create --name $builder --driver docker-container --use
    if ($LASTEXITCODE -ne 0) { throw "buildx create failed" }
} else {
    & $docker buildx use $builder
}
& $docker buildx inspect --bootstrap | Out-Null

Write-Host "==> building dependency image: $tag"
$sw = [System.Diagnostics.Stopwatch]::StartNew()
& $docker buildx build --builder $builder --load `
    --progress=plain `
    -f docker/train/Dockerfile.deps `
    -t $tag .
if ($LASTEXITCODE -ne 0) { throw "deps build failed" }
$sw.Stop()
Write-Host "==> deps build OK in $([math]::Round($sw.Elapsed.TotalSeconds,1))s -> $tag"
