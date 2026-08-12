# =============================================================================
# push-tcr.ps1 — discover TCR instances and push deps + golden images
# -----------------------------------------------------------------------------
# 1. Discovers TCR instances/namespaces via `tccli` (if installed & configured).
#    Falls back to the project-known instance when tccli is unavailable.
# 2. Logs in to the registry (credentials from env TCR_USERNAME / TCR_PASSWORD,
#    or interactive). NEVER bakes secrets into the image.
# 3. Tags and pushes:
#      open-duck-train-deps:cuda12.4-jax0.6.2-v1
#      open-duck-train-golden:1.0.0-<shortcommit>
#      open-duck-train-golden:1.0.0
#    (latest is pushed too but deployments must pin a versioned tag.)
#
# Run from the repo root:  .\scripts\push-tcr.ps1
# Requires: TCR registry reachable from the Docker daemon + valid credentials.
# =============================================================================
[CmdletBinding()]
param(
    [string]$Registry = '',     # e.g. duckrltcr.tencentcloudcr.com
    [string]$Namespace = '',    # e.g. duck-rl
    [string]$Username  = '',    # TCR temp login user (env TCR_USERNAME)
    [string]$Password  = ''     # TCR temp login token (env TCR_PASSWORD)
)

$ErrorActionPreference = 'Stop'
$Env:PATH = "C:\Users\Administrator\AppData\Local\Programs\DockerDesktop\resources\bin;$Env:PATH"
$docker = 'docker'

$depsTag  = 'open-duck-train-deps:cuda12.4-jax0.6.2-v1'
$goldenTag = 'open-duck-train-golden:local'
$commit = (& git rev-parse --short HEAD 2>$null)
if (-not $commit) { $commit = 'unknown' }

# ---- 1. discover ----
if (-not $Registry -or -not $Namespace) {
    Write-Host "==> attempting TCR discovery via tccli ..."
    $tccli = Get-Command tccli -ErrorAction SilentlyContinue
    if ($tccli) {
        try {
            $inst = (& tccli tcr DescribeInstances 2>$null) | ConvertFrom-Json
            $inst.Response.InstanceList | ForEach-Object {
                Write-Host ("    instance={0} registry={1} region={2}" -f $_.RegistryId, $_.RegistryName, $_.Region)
            }
            $ns = (& tccli tcr DescribeNamespaces --RegistryId $inst.Response.InstanceList[0].RegistryId 2>$null) | ConvertFrom-Json
            $ns.Response.NamespaceList | ForEach-Object { Write-Host ("    namespace={0}" -f $_.NamespaceName) }
        } catch {
            Write-Warning "tccli discovery failed: $_"
        }
    } else {
        Write-Host "    tccli not found; using project-known values from memory."
    }
    # Project-known (from prior validated context). Override via -Registry/-Namespace if different.
    if (-not $Registry)  { $Registry  = 'duckrltcr.tencentcloudcr.com' }
    if (-not $Namespace) { $Namespace = 'duck-rl' }
}
Write-Host "==> target registry=$Registry namespace=$Namespace"

# ---- 2. login ----
if (-not $Username) { $Username = $Env:TCR_USERNAME }
if (-not $Password) { $Password = $Env:TCR_PASSWORD }
if (-not $Username -or -not $Password) {
    Write-Warning "TCR credentials missing (set TCR_USERNAME/TCR_PASSWORD or pass -Username/-Password). " +
                  "Attempting docker login interactively / from stored credentials."
}
$secure = if ($Password) { ConvertTo-SecureString $Password -AsPlainText -Force } else { $null }
$cred = if ($Username -and $secure) { New-Object System.Management.Automation.PSCredential($Username, $secure) } else { $null }
if ($cred) {
    $Password | & $docker login $Registry --username $Username --password-stdin
} else {
    & $docker login $Registry
}
if ($LASTEXITCODE -ne 0) { throw "docker login to $Registry failed" }

# ---- 3. tag + push ----
$depsRemote  = "$Registry/$Namespace/open-duck-train-deps:cuda12.4-jax0.6.2-v1"
$goldenRemoteV = "$Registry/$Namespace/open-duck-train-golden:1.0.0-$commit"
$goldenRemote1 = "$Registry/$Namespace/open-duck-train-golden:1.0.0"
$goldenRemoteLatest = "$Registry/$Namespace/open-duck-train-golden:latest"

& $docker tag $depsTag $depsRemote
& $docker tag $goldenTag $goldenRemoteV
& $docker tag $goldenTag $goldenRemote1
& $docker tag $goldenTag $goldenRemoteLatest

foreach ($t in @($depsRemote, $goldenRemoteV, $goldenRemote1, $goldenRemoteLatest)) {
    Write-Host "==> pushing $t"
    & $docker push $t
    if ($LASTEXITCODE -ne 0) { throw "push failed: $t" }
}
Write-Host "==> push complete."
Write-Host "    deps : $depsRemote"
Write-Host "    golden: $goldenRemoteV"
Write-Host "    golden: $goldenRemote1"
Write-Host "    golden: $goldenRemoteLatest  (deploy with a versioned tag, not latest)"
