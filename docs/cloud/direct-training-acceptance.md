# Cloud direct Training acceptance

This runbook publishes one Training image by an immutable source commit and
verifies the resulting registry digest before it is used on a GPU CVM. It does
not create cloud resources or contain credentials.

## Preconditions

- Ubuntu 22.04 x86_64 GPU CVM with a CUDA 12-capable NVIDIA GPU.
- Docker and NVIDIA Container Toolkit installed; `nvidia-smi` succeeds on the
  host and `docker run --rm --gpus all <training-digest> nvidia-smi` succeeds.
- TCR repository, namespace, and a short-lived login token are available.
- The working tree commit is a full 40-character lowercase Git SHA.

## Publish and freeze the image

Run from this repository. The token is supplied through standard input and is
never put in the command line, shell history, image, or evidence directory.

```powershell
$EvidenceRoot = $env:OPEN_DUCK_EVIDENCE_ROOT
if ([string]::IsNullOrWhiteSpace($EvidenceRoot)) {
  throw 'Set OPEN_DUCK_EVIDENCE_ROOT to a directory outside this Git worktree.'
}
function Resolve-SafeFilesystemPath {
  param([Parameter(Mandatory)][string]$Path)
  try {
    $fullPath = [IO.Path]::TrimEndingDirectorySeparator([IO.Path]::GetFullPath($Path))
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
      if ([string]::IsNullOrWhiteSpace($parent) -or $parent -ceq $currentPath) { break }
      $currentPath = $parent
    }
    return $fullPath
  } catch {
    throw "OPEN_DUCK_EVIDENCE_ROOT cannot be resolved safely: $($_.Exception.Message)"
  }
}
function Test-PathEqualOrDescendant {
  param([Parameter(Mandatory)][string]$Candidate, [Parameter(Mandatory)][string]$Parent)
  if ($Candidate.Equals($Parent, [StringComparison]::OrdinalIgnoreCase)) { return $true }
  return $Candidate.StartsWith($Parent + [IO.Path]::DirectorySeparatorChar,
    [StringComparison]::OrdinalIgnoreCase)
}
$RepoRoot = (git rev-parse --show-toplevel).Trim()
$EvidenceRootFull = Resolve-SafeFilesystemPath $EvidenceRoot
$RepoRootFull = Resolve-SafeFilesystemPath $RepoRoot
if (Test-PathEqualOrDescendant -Candidate $EvidenceRootFull -Parent $RepoRootFull) {
  throw 'OPEN_DUCK_EVIDENCE_ROOT must be outside the source Git worktree.'
}
$EvidenceDir = Join-Path $EvidenceRootFull 'training'
$token | .\scripts\push-tcr.ps1 `
  -Registry '<registry-host>' `
  -Namespace '<namespace>' `
  -Repository 'open-duck-train-golden' `
  -SourceCommit '<40-lowercase-git-sha>' `
  -Image 'open-duck-train-golden:local' `
  -EvidenceDir $EvidenceDir `
  -Username '<short-lived-user>'
```

The script tags and pushes only the commit tag, resolves the registry manifest
with `docker buildx imagetools inspect`, pulls the digest reference, and checks
`RepoDigests` with `docker image inspect`. Success is recorded atomically in
`$EvidenceRootFull/training/tcr-training-release.json`. Reusing this external
evidence directory for a later publish keeps generated evidence out of Git and
does not invalidate the source clean-worktree gate. Do not replace the digest
with a mutable tag in a deployment command.

## GPU run gate

Run the short acceptance first with a named Docker volume and an evidence bind
mount. The short run must reach checkpoint, finalizer, and ONNX export without
OOM or a non-zero exit. Only after it passes may the formal run use:

```text
NUM_TIMESTEPS=22937600
NUM_EVALS=15
NUM_ENVS=2048
SIM2SIM_DURATION_SECONDS=30
```

The formal evidence must include the source commit, image digest, final model
SHA-256, checkpoint/final ONNX hashes, parity result, 30-second sim2sim result,
exit code, `OOMKilled` flag, and the exact environment variables. Copy the
evidence out of the named volume before stopping or releasing the CVM.

## Cleanup

After evidence is copied and independently checked, stop the CVM and remove
only the temporary resources created for this acceptance run. Retain the
immutable release JSON and model hashes for later COS upload and robot
deployment.
