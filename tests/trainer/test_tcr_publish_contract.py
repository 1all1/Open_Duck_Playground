import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

SCRIPT = Path(__file__).parents[2] / "scripts" / "push-tcr.ps1"
RUNBOOK = Path(__file__).parents[2] / "docs" / "cloud" / "direct-training-acceptance.md"


def test_publish_script_forbids_latest_and_requires_digest_verification():
    text = SCRIPT.read_text(encoding="utf-8")
    assert '"latest"' not in text
    assert ":latest" not in text
    assert "--password-stdin" in text
    assert "docker buildx imagetools inspect" in text
    assert "docker pull" in text
    assert "RepoDigests" in text
    assert "tcr-training-release.json" in text


def test_runbook_uses_external_evidence_root():
    text = RUNBOOK.read_text(encoding="utf-8")
    assert "OPEN_DUCK_EVIDENCE_ROOT" in text
    assert "-EvidenceDir '.\\artifacts\\tcr-training'" not in text


def test_runbook_rejects_equal_or_nested_repository_evidence_roots():
    text = RUNBOOK.read_text(encoding="utf-8")
    assert "Test-PathEqualOrDescendant" in text
    assert "Resolve-SafeFilesystemPath" in text
    assert "ReparsePoint" in text


def test_publish_script_requires_immutable_source_arguments_and_digest_reference():
    text = SCRIPT.read_text(encoding="utf-8")
    for name in (
        "Registry",
        "Namespace",
        "Repository",
        "SourceCommit",
        "Image",
        "EvidenceDir",
        "Username",
    ):
        assert re.search(rf"\[Parameter\(Mandatory\)\].*\[string\]\${name}", text)
    assert "ValidatePattern('^[0-9a-f]{40}$')" in text
    assert "$Registry/$Namespace/$Repository:$SourceCommit" in text
    assert re.search(r"\^\[a-z0-9\.:-\]\+/\[a-z0-9\._/-\]\+@sha256", text)


def _isolated_source(tmp_path: Path) -> tuple[Path, str, Path]:
    source = tmp_path / "source"
    (source / "scripts").mkdir(parents=True)
    shutil.copy2(SCRIPT, source / "scripts" / "push-tcr.ps1")
    run = subprocess.run(["git", "init", "-q"], cwd=source, check=True, capture_output=True)
    assert run.returncode == 0
    subprocess.run(["git", "config", "user.email", "test@example.com"], cwd=source, check=True)
    subprocess.run(["git", "config", "user.name", "test"], cwd=source, check=True)
    subprocess.run(["git", "add", "."], cwd=source, check=True)
    subprocess.run(["git", "commit", "-qm", "fixture"], cwd=source, check=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=source, text=True).strip()
    docker_dir = tmp_path / "bin"
    docker_dir.mkdir()
    (docker_dir / "docker.cmd").write_text(
        """@echo off
setlocal EnableDelayedExpansion
if "%1"=="login" (
  set /p PASSWORD=
  >>"%FAKE_DOCKER_LOG%" echo login-password=!PASSWORD!
  >>"%FAKE_DOCKER_LOG%" echo login-username=%4
  exit /b 0
)
if "%1"=="tag" (
  >>"%FAKE_DOCKER_LOG%" echo tag %2 %3
  exit /b 0
)
if "%1"=="push" (
  if "%FAKE_DOCKER_FAIL%"=="push" exit /b 9
  exit /b 0
)
if "%1"=="buildx" (
  if "%FAKE_DOCKER_FAIL%"=="inspect" exit /b 9
  echo "sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"
  exit /b 0
)
if "%1"=="pull" (
  if "%FAKE_DOCKER_FAIL%"=="pull" exit /b 9
  exit /b 0
)
if "%1"=="image" (
  if "%FAKE_DOCKER_FAIL%"=="image" exit /b 9
  echo {"Id":"sha256:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa","RepoDigests":["registry.example.com/ns/repo@sha256:0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"]}
  exit /b 0
)
exit /b 0
""",
        encoding="utf-8",
    )
    return source, commit, docker_dir


def _run_publish(
    source: Path,
    commit: str,
    docker_dir: Path,
    evidence: Path,
    token: str,
    log: Path,
    fail: str = "",
    source_commit_arg: str | None = None,
):
    env = os.environ.copy()
    env["PATH"] = str(docker_dir) + os.pathsep + env["PATH"]
    env["FAKE_DOCKER_LOG"] = str(log)
    env["FAKE_DOCKER_FAIL"] = fail
    args = [
        "pwsh",
        "-NoProfile",
        "-File",
        str(source / "scripts" / "push-tcr.ps1"),
        "-Registry",
        "registry.example.com",
        "-Namespace",
        "ns",
        "-Repository",
        "repo",
        "-SourceCommit",
        source_commit_arg or commit,
        "-Image",
        "local:image",
        "-EvidenceDir",
        str(evidence),
        "-Username",
        "temporary-user",
    ]
    return subprocess.run(
        args,
        cwd=source,
        input=token,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        env=env,
        check=False,
    )


def test_publish_pipeline_reads_password_and_executes_commit_tag(tmp_path: Path):
    source, commit, docker_dir = _isolated_source(tmp_path)
    evidence = tmp_path / "evidence"
    log = tmp_path / "docker.log"
    result = _run_publish(source, commit, docker_dir, evidence, "one-time-secret\n", log)
    assert result.returncode == 0, result.stderr
    assert "login-password=one-time-secret" in log.read_text(encoding="utf-8")
    assert "login-username=temporary-user" in log.read_text(encoding="utf-8")
    assert f"tag local:image registry.example.com/ns/repo:{commit}" in log.read_text(encoding="utf-8")
    record = json.loads((evidence / "tcr-training-release.json").read_text(encoding="utf-8"))
    assert record["source_commit"] == commit
    assert record["digest_reference"].endswith("@sha256:" + "0123456789abcdef" * 4)
    assert record["local_image_id"].startswith("sha256:")


def test_publisher_rejects_evidence_directory_equal_to_source_before_mutation(tmp_path: Path):
    source, commit, docker_dir = _isolated_source(tmp_path)
    result = _run_publish(source, commit, docker_dir, source, "one-time-secret\n", tmp_path / "docker.log")
    assert result.returncode != 0
    assert "outside" in (result.stderr + result.stdout).lower()
    assert subprocess.check_output(["git", "status", "--porcelain=v1"], cwd=source, text=True) == ""


def test_publisher_rejects_evidence_directory_nested_in_source_before_mutation(tmp_path: Path):
    source, commit, docker_dir = _isolated_source(tmp_path)
    evidence = source / "training"
    result = _run_publish(source, commit, docker_dir, evidence, "one-time-secret\n", tmp_path / "docker.log")
    assert result.returncode != 0
    assert "outside" in (result.stderr + result.stdout).lower()
    assert not evidence.exists()
    assert subprocess.check_output(["git", "status", "--porcelain=v1"], cwd=source, text=True) == ""


def test_publisher_accepts_external_evidence_directory(tmp_path: Path):
    source, commit, docker_dir = _isolated_source(tmp_path)
    evidence = tmp_path / "external-evidence"
    result = _run_publish(source, commit, docker_dir, evidence, "one-time-secret\n", tmp_path / "docker.log")
    assert result.returncode == 0, result.stderr
    assert (evidence / "tcr-training-release.json").exists()


def test_publisher_rejects_evidence_path_with_reparse_component(tmp_path: Path):
    source, commit, docker_dir = _isolated_source(tmp_path)
    target = tmp_path / "external-target"
    target.mkdir()
    reparse = tmp_path / "external-link"
    if os.name == "nt":
        created = subprocess.run(
            ["cmd", "/d", "/c", "mklink", "/J", str(reparse), str(target)],
            capture_output=True,
            text=True,
            check=False,
        )
        if created.returncode != 0:
            pytest.skip(f"test host cannot create a directory junction: {created.stderr}")
    else:
        try:
            reparse.symlink_to(target, target_is_directory=True)
        except OSError as error:
            pytest.skip(f"test host cannot create a directory symlink: {error}")

    try:
        evidence = reparse / "training"
        result = _run_publish(source, commit, docker_dir, evidence, "one-time-secret\n", tmp_path / "docker.log")
        assert result.returncode != 0
        assert "reparse" in (result.stderr + result.stdout).lower()
        assert not (target / "training").exists()
    finally:
        reparse.rmdir()


def test_failed_rerun_removes_success_name_and_preserves_previous_as_non_success(tmp_path: Path):
    source, commit, docker_dir = _isolated_source(tmp_path)
    evidence = tmp_path / "evidence"
    log = tmp_path / "docker.log"
    assert _run_publish(source, commit, docker_dir, evidence, "secret\n", log).returncode == 0
    failed = _run_publish(source, commit, docker_dir, evidence, "secret\n", log, fail="inspect")
    assert failed.returncode != 0
    assert not (evidence / "tcr-training-release.json").exists()
    previous = list(evidence.glob("tcr-training-release.previous-*.json"))
    assert len(previous) == 1
    assert json.loads(previous[0].read_text(encoding="utf-8"))["source_commit"] == commit


def test_external_evidence_can_be_reused_without_dirtying_source(tmp_path: Path):
    source, commit, docker_dir = _isolated_source(tmp_path)
    evidence = tmp_path / "external-evidence"
    log = tmp_path / "docker.log"
    assert _run_publish(source, commit, docker_dir, evidence, "secret\n", log).returncode == 0
    assert _run_publish(source, commit, docker_dir, evidence, "secret\n", log).returncode == 0
    failed = _run_publish(source, commit, docker_dir, evidence, "secret\n", log, fail="inspect")
    assert failed.returncode != 0
    status = subprocess.check_output(["git", "status", "--porcelain=v1"], cwd=source, text=True)
    assert status == ""


def test_dirty_or_unrelated_source_commit_is_rejected(tmp_path: Path):
    source, commit, docker_dir = _isolated_source(tmp_path)
    (source / "dirty.txt").write_text("dirty", encoding="utf-8")
    result = _run_publish(source, commit, docker_dir, tmp_path / "evidence", "secret\n", tmp_path / "docker.log")
    assert result.returncode != 0
    assert "clean" in (result.stderr + result.stdout).lower()

    (source / "dirty.txt").unlink()
    unrelated = _run_publish(
        source,
        commit,
        docker_dir,
        tmp_path / "other-evidence",
        "secret\n",
        tmp_path / "docker.log",
        source_commit_arg="0" * 40,
    )
    assert unrelated.returncode != 0
    assert "does not match" in (unrelated.stderr + unrelated.stdout)
