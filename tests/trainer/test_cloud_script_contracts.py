from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]
CLOUD = ROOT / "scripts" / "cloud"
COMMON = CLOUD / "common.sh"
PREFLIGHT = CLOUD / "gpu_preflight.sh"
RUNNER = CLOUD / "run_direct_acceptance.sh"


def _bash() -> str:
    command = shutil.which("bash")
    if not command:
        pytest.fail("bash is required for cloud shell contract tests")
    return command


def run_script(values: dict[str, str], *args: str) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    env.update(values)
    return subprocess.run(
        [_bash(), str(RUNNER), *args],
        cwd=ROOT,
        env=env,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        check=False,
    )


FAKE_DOCKER = r'''#!/usr/bin/env python3
import json
import os
import sys
from pathlib import Path

state = Path(os.environ["FAKE_DOCKER_STATE"])
state.mkdir(parents=True, exist_ok=True)
log_path = state / "argv.jsonl"
args = sys.argv[1:]
with log_path.open("a", encoding="utf-8") as stream:
    stream.write(json.dumps(args) + "\n")

image = os.environ["TRAINING_IMAGE"]
mode = os.environ.get("FAKE_DOCKER_MODE", "ok")
volumes_path = state / "volumes.json"
containers_path = state / "containers.json"
volumes = json.loads(volumes_path.read_text()) if volumes_path.exists() else {}
containers = json.loads(containers_path.read_text()) if containers_path.exists() else {}

def save():
    volumes_path.write_text(json.dumps(volumes), encoding="utf-8")
    containers_path.write_text(json.dumps(containers), encoding="utf-8")

def labels(argv):
    result = {}
    for index, value in enumerate(argv[:-1]):
        if value == "--label":
            key, label_value = argv[index + 1].split("=", 1)
            result[key] = label_value
    return result

def value_after(argv, option, default=None):
    try:
        return argv[argv.index(option) + 1]
    except (ValueError, IndexError):
        return default

def inspect_record(name):
    record = containers[name]
    actual_image = record["image"]
    if mode == "inspect-mismatch" and name.startswith("open-duck-direct-"):
        actual_image = "registry/repo@sha256:" + "0" * 64
    oom = mode == "inspect-oom" and name.startswith("open-duck-direct-")
    exit_code = 0
    if mode == "training-fail" and name.startswith("open-duck-direct-"):
        exit_code = 1
    container_labels = dict(record["labels"])
    if mode == "inspect-task-label" and name.startswith("open-duck-direct-"):
        container_labels["open-duck.task"] = "wrong-task"
    if mode == "inspect-run-label" and name.startswith("open-duck-direct-"):
        container_labels.pop("open-duck.run_id", None)
    mount_destination = "/wrong" if mode == "inspect-mount-destination" and name.startswith("open-duck-direct-") else "/opt/training_output"
    mount_name = "wrong-volume" if mode == "inspect-mount-source" and name.startswith("open-duck-direct-") else record["volume"]
    host = {"NetworkMode": "none", "ReadonlyRootfs": True, "CapDrop": ["ALL"], "SecurityOpt": ["no-new-privileges"], "PidsLimit": 4096, "ShmSize": 17179869184, "DeviceRequests": [{"Count": -1, "Capabilities": [["gpu"]]}]}
    if mode == "inspect-network" and name.startswith("open-duck-direct-"):
        host["NetworkMode"] = "bridge"
    if mode == "inspect-readonly" and name.startswith("open-duck-direct-"):
        host["ReadonlyRootfs"] = False
    if mode == "inspect-capdrop" and name.startswith("open-duck-direct-"):
        host["CapDrop"] = []
    if mode == "inspect-no-new-privileges" and name.startswith("open-duck-direct-"):
        host["SecurityOpt"] = []
    if mode == "inspect-pids" and name.startswith("open-duck-direct-"):
        host["PidsLimit"] = 0
    if mode == "inspect-shm" and name.startswith("open-duck-direct-"):
        host["ShmSize"] = 1024
    if mode == "inspect-gpu" and name.startswith("open-duck-direct-"):
        host["DeviceRequests"] = []
    return [{
        "Id": "id-" + name,
        "Image": actual_image,
        "Config": {"Image": actual_image, "Labels": container_labels},
        "State": {"ExitCode": exit_code, "OOMKilled": oom},
        "Mounts": [{"Type": "volume", "Name": mount_name, "Source": "/fake/" + record["volume"], "Destination": mount_destination}],
        "HostConfig": host,
    }]

if not args:
    raise SystemExit(2)
command = args[0]
if command == "pull":
    raise SystemExit(0)
if command == "image" and len(args) > 1 and args[1] == "inspect":
    print(json.dumps([image]))
    raise SystemExit(0)
if command == "volume":
    action = args[1]
    name = args[2]
    if action == "inspect":
        if name not in volumes:
            raise SystemExit(1)
        print(json.dumps(volumes[name]))
        raise SystemExit(0)
    if action == "create":
        name = args[-1]
        volumes[name] = labels(args)
        save()
        print(name)
        raise SystemExit(0)
    if action == "rm":
        volumes.pop(name, None)
        save()
        print(name)
        raise SystemExit(0)
if command == "run":
    name = value_after(args, "--name", "anonymous")
    volume_spec = value_after(args, "--volume", "open-duck-test-volume:/opt/training_output")
    volume_name = volume_spec.split(":", 1)[0]
    containers[name] = {"image": image, "volume": volume_name, "labels": labels(args)}
    save()
    if "--user" in args and value_after(args, "--user") == "0:0":
        explicit_entrypoint = value_after(args, "--entrypoint")
        image_position = args.index(image)
        command_args = args[image_position + 1:]
        if explicit_entrypoint == "/bin/sh" and "chown -R 1000:1000 /opt/training_output" in command_args:
            (state / "chown-executed").write_text("/bin/sh\n", encoding="utf-8")
        else:
            # The Training image's Dockerfile entrypoint would win over CMD.
            (state / "adaptive-entrypoint-executed").write_text("/opt/open_duck/entrypoint.sh\n", encoding="utf-8")
    if "--detach" in args:
        print("id-" + name)
    if mode == "init-fail" and "--user" in args and value_after(args, "--user") == "0:0":
        raise SystemExit(1)
    raise SystemExit(0)
if command == "wait":
    name = args[1]
    if mode == "training-fail" and name.startswith("open-duck-direct-"):
        print("1")
    else:
        print("0")
    raise SystemExit(0)
if command == "logs":
    raise SystemExit(0)
if command == "inspect":
    name = args[1]
    if mode == "inspect-fail" and name.startswith("open-duck-direct-"):
        raise SystemExit(1)
    if "--format" in args:
        print(json.dumps(containers[name]["labels"]))
    else:
        print(json.dumps(inspect_record(name)))
    raise SystemExit(0)
if command == "rm":
    containers.pop(args[1], None)
    save()
    raise SystemExit(0)
raise SystemExit(0)
'''


def _fake_docker(tmp_path: Path, mode: str = "ok") -> tuple[Path, dict[str, str]]:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    docker = bin_dir / "docker"
    docker.write_text(FAKE_DOCKER, encoding="utf-8")
    docker.chmod(0o755)
    state = tmp_path / "docker-state"
    env = os.environ.copy()
    env.update(
        {
            "PATH": f"{bin_dir}{os.pathsep}{env['PATH']}",
            "FAKE_DOCKER_STATE": str(state),
            "FAKE_DOCKER_MODE": mode,
            "TRAINING_IMAGE": "registry/repo@sha256:" + "a" * 64,
        }
    )
    return docker, env


def _run_fake(
    tmp_path: Path,
    mode: str = "ok",
    base_name: str = "evidence",
    run_mode: str = "short",
    volume_name: str = "open-duck-test-volume",
) -> tuple[subprocess.CompletedProcess[str], Path, dict[str, str]]:
    _, env = _fake_docker(tmp_path, mode)
    base = tmp_path / base_name
    result = subprocess.run(
        [
            _bash(),
            str(RUNNER),
            "--mode",
            run_mode,
            "--training-image",
            env["TRAINING_IMAGE"],
            "--evidence-dir",
            str(base),
            "--output-volume",
            volume_name,
        ],
        cwd=ROOT,
        env=env,
        text=True,
        encoding="utf-8",
        errors="replace",
        capture_output=True,
        check=False,
    )
    directories = sorted(path for path in base.glob("*") if path.is_dir()) if base.exists() else []
    return result, directories[-1] if directories else base, env


def test_formal_configuration_is_exact():
    text = RUNNER.read_text(encoding="utf-8")
    for item in (
        "NUM_TIMESTEPS=22937600",
        "NUM_EVALS=15",
        "NUM_ENVS=2048",
        "SIM2SIM_DURATION_SECONDS=30",
        "--network none",
        "--gpus all",
        "--read-only",
    ):
        assert item in text


def test_short_configuration_is_exact():
    text = RUNNER.read_text(encoding="utf-8")
    for item in (
        "NUM_TIMESTEPS=1638400",
        "NUM_EVALS=2",
        "NUM_ENVS=512",
        "SIM2SIM_ENABLED=0",
    ):
        assert item in text


@pytest.mark.skipif(os.name == "nt", reason="Windows bash cannot execute a non-ASCII worktree path; run on Ubuntu CI")
def test_runner_rejects_mutable_image_reference(tmp_path: Path):
    result = run_script(
        {"TRAINING_IMAGE": "registry/repo:latest", "MODE": "short"},
        "--mode",
        "short",
        "--training-image",
        "registry/repo:latest",
        "--evidence-dir",
        str(tmp_path),
        "--output-volume",
        "open-duck-test-volume",
    )
    assert result.returncode != 0
    assert "sha256" in (result.stdout + result.stderr).lower()


def test_runner_requires_digest_and_has_auditable_labels():
    text = RUNNER.read_text(encoding="utf-8")
    assert 'require_digest_ref "$TRAINING_IMAGE"' in text
    assert "open-duck.task=cloud-training-direct" in text
    assert "open-duck.run_id=$RUN_ID" in text
    assert 'RUN_ID="$(date -u +%Y%m%dT%H%M%SZ)"' in text
    assert 'docker volume create' in text
    assert 'TASK_LABEL=open-duck.task=cloud-training-direct' in text
    assert 'RUN_LABEL="open-duck.run_id=$RUN_ID"' in text


def test_runner_has_failure_semantics_and_exact_cleanup():
    text = RUNNER.read_text(encoding="utf-8")
    assert "set -Eeuo pipefail" in text
    assert 'success.json' in text
    assert "wait_result == 0" in text
    assert "fail_run training" in text
    assert "safe_cleanup_resource" in text
    assert 'TASK_LABEL=open-duck.task=cloud-training-direct' in text
    assert 'RUN_LABEL="open-duck.run_id=$RUN_ID"' in text
    assert "docker inspect" in text
    assert "OOMKilled" in text
    assert "ExitCode" in text
    assert "trainer.finalize_acceptance" in text


def test_runner_enforces_container_hardening_and_mounts():
    text = RUNNER.read_text(encoding="utf-8")
    for item in (
        "--gpus all",
        "--network none",
        "--read-only",
        "--cap-drop ALL",
        "--security-opt no-new-privileges",
        "--pids-limit 4096",
        "--shm-size 16g",
        "--volume \"${OUTPUT_VOLUME}:/opt/training_output\"",
    ):
        assert item in text


def test_preflight_records_required_probes_and_stop_thresholds():
    text = PREFLIGHT.read_text(encoding="utf-8")
    for item in (
        "uname -a",
        "/etc/os-release",
        "nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader",
        "docker version",
        "docker info",
        "docker system info",
        "df -h",
        "free -h",
        "jax.devices()",
        "CudaDevice",
        "RepoDigests",
        "80 GiB",
        "24 GiB",
    ):
        assert item in text
    assert "require_digest_ref \"$TRAINING_IMAGE\"" in text
    assert "probe cuda_base" not in text


def test_common_helpers_are_auditable_and_secret_safe():
    text = COMMON.read_text(encoding="utf-8")
    for item in (
        "require_command()",
        "require_digest_ref()",
        "run_and_record()",
        "sha256_file()",
        "safe_cleanup_resource()",
        "sha256sum",
        "date -u",
        "argv",
        "cwd",
        "exit",
    ):
        assert item in text
    assert "SECRET_VALUE" not in text


def test_scripts_are_unprivileged_and_fail_closed():
    for script in (COMMON, PREFLIGHT, RUNNER):
        text = script.read_text(encoding="utf-8")
        assert "set -Eeuo pipefail" in text
        assert "eval " not in text
    assert "rm -rf /" not in RUNNER.read_text(encoding="utf-8")


@pytest.mark.skipif(os.name == "nt", reason="fake Docker behavior tests require Linux bash path semantics")
def test_common_helper_redacts_real_jsonl_arguments(tmp_path: Path):
    evidence_log = tmp_path / "commands.jsonl"
    command = (
        f"source '{COMMON}'; EVIDENCE_LOG='{evidence_log}'; "
        "run_and_record secret-test /bin/echo --key actual-secret --TOKEN actual-secret "
        "--api-key=actual-secret DB_PASSWORD=actual-secret >/dev/null 2>&1"
    )
    result = subprocess.run([_bash(), "-c", command], text=True, capture_output=True, check=False)
    assert result.returncode == 0
    content = evidence_log.read_text(encoding="utf-8")
    assert "actual-secret" not in content
    assert content.count("<redacted>") == 4
    record = json.loads(content)
    assert record["argv"][1:] == ["--key", "<redacted>", "--TOKEN", "<redacted>", "--api-key=<redacted>", "DB_PASSWORD=<redacted>"]


@pytest.mark.skipif(os.name == "nt", reason="fake Docker behavior tests require Linux bash path semantics")
def test_runner_initializes_new_volume_ownership_and_labels_auxiliary_containers(tmp_path: Path):
    result, evidence, env = _run_fake(tmp_path)
    assert result.returncode == 0, result.stderr + result.stdout
    commands = [json.loads(line) for line in (Path(env["FAKE_DOCKER_STATE"]) / "argv.jsonl").read_text().splitlines()]
    init = next(command for command in commands if "chown -R 1000:1000 /opt/training_output" in command)
    assert "--user" in init and init[init.index("--user") + 1] == "0:0"
    init_index = commands.index(init)
    assert next(index for index, command in enumerate(commands) if command[:2] == ["pull", env["TRAINING_IMAGE"]]) < init_index
    assert next(index for index, command in enumerate(commands) if command[:2] == ["image", "inspect"]) < init_index
    assert (Path(env["FAKE_DOCKER_STATE"]) / "chown-executed").is_file()
    assert not (Path(env["FAKE_DOCKER_STATE"]) / "adaptive-entrypoint-executed").exists()
    main = next(command for command in commands if "--user" in command and "1000:1000" in command)
    assert "--label" in main and "open-duck.task=cloud-training-direct" in main
    assert any(any("open-duck-short-validation-" in value for value in command) for command in commands if "--name" in command)
    assert (evidence / "success.json").is_file()
    assert json.loads((evidence / "container-result.json").read_text())["GPURequested"] is True
    assert json.loads(next(evidence.glob("open-duck-short-validation-*-result.json")).read_text())["Labels"]["open-duck.task"] == "cloud-training-direct"
    formal_result, formal_evidence, formal_env = _run_fake(tmp_path, base_name="formal-evidence", run_mode="formal", volume_name="open-duck-formal-volume")
    assert formal_result.returncode == 0, formal_result.stderr + formal_result.stdout
    formal_commands = [json.loads(line) for line in (Path(formal_env["FAKE_DOCKER_STATE"]) / "argv.jsonl").read_text().splitlines()]
    assert any(any("open-duck-finalizer-" in value for value in command) for command in formal_commands if "--name" in command)
    assert json.loads(next(formal_evidence.glob("open-duck-finalizer-*-result.json")).read_text())["Labels"]["open-duck.run_id"]


@pytest.mark.skipif(os.name == "nt", reason="fake Docker behavior tests require Linux bash path semantics")
def test_runner_uses_fresh_evidence_directory_on_success_then_failure(tmp_path: Path):
    first, first_evidence, _ = _run_fake(tmp_path, base_name="reused-evidence")
    assert first.returncode == 0
    assert (first_evidence / "success.json").is_file()
    second, second_evidence, _ = _run_fake(tmp_path, mode="training-fail", base_name="reused-evidence")
    assert second.returncode != 0
    assert second_evidence != first_evidence
    assert (second_evidence / "failure.json").is_file()
    assert not (second_evidence / "success.json").exists()


@pytest.mark.skipif(os.name == "nt", reason="fake Docker behavior tests require Linux bash path semantics")
@pytest.mark.parametrize(
    "mode",
    [
        "inspect-fail",
        "inspect-mismatch",
        "inspect-oom",
        "inspect-mount-destination",
        "inspect-mount-source",
        "inspect-task-label",
        "inspect-run-label",
        "inspect-network",
        "inspect-readonly",
        "inspect-capdrop",
        "inspect-no-new-privileges",
        "inspect-pids",
        "inspect-shm",
        "inspect-gpu",
    ],
)
def test_runner_rejects_inspect_failure_or_mismatch(tmp_path: Path, mode: str):
    result, evidence, _ = _run_fake(tmp_path, mode=mode)
    assert result.returncode != 0
    assert (evidence / "failure.json").is_file()
    assert not (evidence / "success.json").exists()
