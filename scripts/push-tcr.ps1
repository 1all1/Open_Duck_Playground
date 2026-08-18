[CmdletBinding()]
param(
    [Parameter(Mandatory)][string]$Registry,
    [Parameter(Mandatory)][string]$Namespace,
    [Parameter(Mandatory)][string]$Repository,
    [Parameter(Mandatory)][ValidatePattern('^[0-9a-f]{40}$')][string]$SourceCommit,
    [Parameter(Mandatory)][string]$Image,
    [Parameter(Mandatory)][string]$EvidenceDir,
    [Parameter(Mandatory)][string]$Username,
    [Parameter(ValueFromPipeline = $true)][string]$PasswordInput
)

$ErrorActionPreference = 'Stop'
$docker = 'docker'

function Invoke-Docker {
    param([Parameter(Mandatory)][string[]]$Arguments)
    & $docker @Arguments
    if ($LASTEXITCODE -ne 0) {
        throw "docker command failed with exit code ${LASTEXITCODE}: $($Arguments -join ' ')"
    }
}

function Resolve-SafeFilesystemPath {
    param(
        [Parameter(Mandatory)][string]$Path,
        [Parameter(Mandatory)][string]$Label
    )

    try {
        $fullPath = [IO.Path]::TrimEndingDirectorySeparator([IO.Path]::GetFullPath($Path))
        if ([string]::IsNullOrWhiteSpace($fullPath)) {
            throw 'the normalized path was empty'
        }

        # A path through a Windows junction or symlink cannot be compared safely
        # by spelling alone. Reject it rather than following an ambiguous target.
        $existingPath = $fullPath
        while (-not (Test-Path -LiteralPath $existingPath -ErrorAction Stop)) {
            $parent = Split-Path -Parent $existingPath
            if ([string]::IsNullOrWhiteSpace($parent) -or $parent -ceq $existingPath) {
                throw 'no existing filesystem ancestor was found'
            }
            $existingPath = $parent
        }

        $currentPath = $existingPath
        while ($true) {
            $item = Get-Item -LiteralPath $currentPath -Force -ErrorAction Stop
            if ($item.PSProvider.Name -ne 'FileSystem' -or -not $item.PSIsContainer) {
                throw 'path was not a filesystem directory'
            }
            if (([int]$item.Attributes -band [int][IO.FileAttributes]::ReparsePoint) -ne 0) {
                throw 'path contains a Windows reparse point'
            }
            $parent = Split-Path -Parent $currentPath
            if ([string]::IsNullOrWhiteSpace($parent) -or $parent -ceq $currentPath) {
                break
            }
            $currentPath = $parent
        }

        return $fullPath
    } catch {
        throw "$Label cannot be resolved safely: $($_.Exception.Message)"
    }
}

function Test-PathEqualOrDescendant {
    param(
        [Parameter(Mandatory)][string]$Candidate,
        [Parameter(Mandatory)][string]$Parent
    )

    if ($Candidate.Equals($Parent, [StringComparison]::OrdinalIgnoreCase)) {
        return $true
    }
    return $Candidate.StartsWith(
        $Parent + [IO.Path]::DirectorySeparatorChar,
        [StringComparison]::OrdinalIgnoreCase
    )
}

$sourceRoot = Split-Path -Parent $PSScriptRoot
$currentCommit = ((& git -C $sourceRoot rev-parse HEAD 2>$null) | Out-String).Trim()
if ($LASTEXITCODE -ne 0 -or $currentCommit -notmatch '^[0-9a-f]{40}$') {
    throw "unable to resolve source Git HEAD"
}
$dirty = ((& git -C $sourceRoot status --porcelain=v1 2>$null) | Out-String).Trim()
if ($LASTEXITCODE -ne 0 -or $dirty) {
    throw "source worktree must be clean before publishing"
}
if ($currentCommit -cne $SourceCommit) {
    throw "SourceCommit does not match source worktree HEAD"
}
$sourceRootFull = Resolve-SafeFilesystemPath -Path $sourceRoot -Label 'source Git worktree'
$evidenceDirFull = Resolve-SafeFilesystemPath -Path $EvidenceDir -Label 'EvidenceDir'
if (Test-PathEqualOrDescendant -Candidate $evidenceDirFull -Parent $sourceRootFull) {
    throw 'EvidenceDir must be outside the source Git worktree'
}

if (-not (Test-Path -LiteralPath $evidenceDirFull)) {
    New-Item -ItemType Directory -Path $evidenceDirFull -Force | Out-Null
}

$runId = [guid]::NewGuid().ToString('N')
$target = Join-Path $evidenceDirFull 'tcr-training-release.json'
$previous = Join-Path $evidenceDirFull "tcr-training-release.previous-$runId.json"
if (Test-Path -LiteralPath $target) {
    Move-Item -LiteralPath $target -Destination $previous -Force
}

# output reference: $Registry/$Namespace/$Repository:$SourceCommit
$immutableRef = "${Registry}/${Namespace}/${Repository}:$SourceCommit"
$password = $PasswordInput.TrimEnd("`r", "`n")
if ([string]::IsNullOrEmpty($password)) {
    $password = (@($input) -join "`n").TrimEnd("`r", "`n")
}
if ([string]::IsNullOrEmpty($password)) {
    $password = [Console]::In.ReadToEnd().TrimEnd("`r", "`n")
}
if ([string]::IsNullOrEmpty($password)) {
    throw "TCR password must be supplied on standard input"
}

$password | & $docker login $Registry --username $Username --password-stdin
if ($LASTEXITCODE -ne 0) {
    throw "docker login failed for registry $Registry"
}

Invoke-Docker @('tag', $Image, $immutableRef)
Invoke-Docker @('push', $immutableRef)

# docker buildx imagetools inspect verifies the registry manifest before acceptance.
$inspectText = & $docker buildx imagetools inspect $immutableRef --format '{{json .Manifest.Digest}}'
if ($LASTEXITCODE -ne 0) {
    throw "docker buildx imagetools inspect failed for $immutableRef"
}
$registryDigest = $null
try {
    $machineDigest = (($inspectText -join "`n") | ConvertFrom-Json)
    if ($machineDigest -is [string]) {
        $registryDigest = $machineDigest
    }
} catch {
    throw "registry manifest digest was not valid JSON"
}
if ($registryDigest -notmatch '^sha256:[0-9a-f]{64}$') {
    throw "registry manifest did not contain one valid sha256 digest"
}
$digestRef = "$Registry/$Namespace/$Repository@$registryDigest"
$digestReferencePattern = '^[a-z0-9.:-]+/[a-z0-9._/-]+@sha256:[0-9a-f]{64}$'
if ($digestRef -notmatch $digestReferencePattern) {
    throw "deployment digest reference has invalid form: $digestRef"
}

Invoke-Docker @('pull', $digestRef)
# docker pull <digest-reference> is mandatory before deployment.
$inspectJson = & $docker image inspect $digestRef --format '{{json .}}'
if ($LASTEXITCODE -ne 0) {
    throw "docker image inspect failed for $digestRef"
}
$localImage = ($inspectJson -join "`n") | ConvertFrom-Json
if (-not ($localImage.RepoDigests -contains $digestRef)) {
    throw "pulled image RepoDigests did not contain $digestRef"
}

$record = [ordered]@{
    source_commit = $SourceCommit
    immutable_tag = $immutableRef
    registry_digest = $registryDigest
    digest_reference = $digestRef
    local_image_id = [string]$localImage.Id
    verified_at_utc = [DateTime]::UtcNow.ToString('o')
}
$temporary = "$target.$([guid]::NewGuid().ToString('N')).tmp"
try {
    $record | ConvertTo-Json -Depth 3 | Set-Content -LiteralPath $temporary -Encoding utf8NoBOM
    Move-Item -LiteralPath $temporary -Destination $target -Force
} finally {
    if (Test-Path -LiteralPath $temporary) {
        Remove-Item -LiteralPath $temporary -Force
    }
}
Write-Output $digestRef
