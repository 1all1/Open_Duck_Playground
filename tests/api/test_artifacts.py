import json
from pathlib import Path

import pytest

from open_duck_api.artifacts import parse_latest_progress, read_failure, select_onnx


def test_parse_latest_structured_step_line():
    logs = b"noise\nSTEP: 2048 reward: 3.5 reward_std: 0.2\nSTEP: 4096 reward: 7.25 reward_std: 0.3\n"
    assert parse_latest_progress(logs) == (4096, 7.25)


def test_parse_progress_ignores_malformed_lines():
    assert parse_latest_progress(b"STEP: broken reward: nope\n") is None


def test_select_onnx_returns_newest_file(tmp_path: Path):
    onnx = tmp_path / "onnx"
    onnx.mkdir()
    first = onnx / "first.onnx"
    second = onnx / "second.onnx"
    first.write_bytes(b"1")
    second.write_bytes(b"2")
    first.touch(1)
    second.touch(2)
    assert select_onnx(tmp_path) == second.resolve()


def test_read_failure_is_bounded_and_human_readable(tmp_path: Path):
    (tmp_path / "failure.json").write_text(
        json.dumps({"error": "CUDA unavailable", "detail": {"traceback": "secret-noise"}}),
        encoding="utf-8",
    )
    assert read_failure(tmp_path) == "CUDA unavailable"