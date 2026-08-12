# =============================================================================
# build-train.ps1 — build the training GOLDEN image (open-duck-train-golden)
# -----------------------------------------------------------------------------
# FROM the stable deps image. Uses the persistent `duck-builder`. If a TCR
# registry cache ref is provided (env TCR_REGISTRY_CACHE), it is used as
# --cache-from/--cache-to so cross-machine/layer reuse is maximized. Without it
# (not yet logged in to TCR), the Docker Desktop local cache is used.
#
# Run from the repo root:  .\scripts\build-train.ps1 [-UseRemoteCache]
# =============================================================================
[CmdletBinding()]
param(
    [switch]$UseRemoteCache
)

$ErrorActionPreference = 'Stop'
$Env:PATH = "C:\Users\Administrator\AppData\Local\Programs\DockerDesktop\resources\bin;$Env:PATH"
$docker = 'docker'

$builder = 'duck-builder'
$depsTag = 'open-duck-train-deps:cuda12.4-jax0.6.2-v1'
$goldenTag = 'open-duck-train-golden:local'

# Short commit for tagging.
$commit = (& git rev-parse --short HEAD 2>$null)
if (-not $commit) { $commit = 'unknown' }

Write-Host "==> ensuring builder: $builder"
& $docker buildx use $builder 2>$null
& $docker buildx inspect --bootstrap | Out-Null

# Optional remote cache ref (TCR). Example: duckrltcr.tencentcloudcr.com/duck-rl/open-duck-train-golden:buildcache
$cacheRef = $Env:TCR_REGISTRY_CACHE
if (-not $cacheRef -and $UseRemoteCache) {
    Write-Warning "UseRemoteCache set but TCR_REGISTRY_CACHE not provided; using local cache only."
}

$args = @(
    'buildx', 'build', '--builder', $builder, '--load', '--progress=plain',
    '--build-arg', "DEPS_IMAGE=$depsTag",
    '-f', 'docker/train/Dockerfile',
    '-t', $goldenTag,
    '-t', "open-duck-train-golden:1.0.0-$commit"
)
if ($UseRemoteCache -and $cacheRef) {
    $args += '--cache-from', "type=registry,ref=$cacheRef"
    $args += '--cache-to',   "type=registry,ref=$cacheRef,mode=max"
}
$args += '.'

Write-Host "==> building golden image: $goldenTag (commit $commit)"
$sw = [System.Diagnostics.Stopwatch]::StartNew()
& $docker @args
if ($LASTEXITCODE -ne 0) { throw "golden build failed" }
$sw.Stop()
Write-Host "==> golden build OK in $([math]::Round($sw.Elapsed.TotalSeconds,1))s -> $goldenTag"
