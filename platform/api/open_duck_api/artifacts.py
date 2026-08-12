from __future__ import annotations

import json
import math
import re
from pathlib import Path


MAX_FAILURE_BYTES = 64 * 1024
MAX_ERROR_CHARS = 2000

STEP_PATTERN = re.compile(
    rb"^STEP:\s*(\d+)\s+"
    rb"reward:\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)\s+"
    rb"reward_std:\s*([-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)\s*$",
    re.MULTILINE,
)


def parse_latest_progress(logs: bytes) -> tuple[int, float] | None:
    """
    从容器日志中提取最后一条合法的训练进度。

    示例：
        STEP: 4096 reward: 7.25 reward_std: 0.3

    返回：
        (4096, 7.25)

    没有合法记录时返回 None。
    """
    if not isinstance(logs, bytes):
        return None

    matches = list(STEP_PATTERN.finditer(logs))

    for match in reversed(matches):
        try:
            step = int(match.group(1))
            reward = float(match.group(2))
        except (TypeError, ValueError, OverflowError):
            continue

        if step < 0 or not math.isfinite(reward):
            continue

        return step, reward

    return None


def select_onnx(task_dir: Path) -> Path | None:
    """
    从任务目录的 onnx 子目录中选择最新的有效 ONNX 文件。

    仅接受：
    - 扩展名为 .onnx
    - 文件大小大于 0
    - 文件真实路径没有逃出任务目录
    """
    root = Path(task_dir).resolve()
    onnx_dir = root / "onnx"

    if not onnx_dir.is_dir():
        return None

    candidates: list[tuple[int, str, Path]] = []

    for candidate in onnx_dir.rglob("*.onnx"):
        try:
            resolved = candidate.resolve(strict=True)
            resolved.relative_to(root)

            if not resolved.is_file():
                continue

            stat = resolved.stat()
        except (OSError, RuntimeError, ValueError):
            continue

        if stat.st_size <= 0:
            continue

        # 文件名作为第二排序条件，避免文件时间完全相同时结果不稳定。
        candidates.append(
            (
                stat.st_mtime_ns,
                resolved.name,
                resolved,
            )
        )

    if not candidates:
        return None

    return max(candidates)[2]


def read_failure(task_dir: Path) -> str | None:
    """
    读取任务目录中的 failure.json，并返回顶层 error 字段。

    最多读取 64 KiB，返回内容最多 2000 个字符。
    文件不存在、JSON 无效或没有 error 字段时返回 None。
    """
    root = Path(task_dir).resolve()
    failure_file = root / "failure.json"

    try:
        resolved = failure_file.resolve(strict=True)
        resolved.relative_to(root)

        with resolved.open("rb") as file:
            raw = file.read(MAX_FAILURE_BYTES + 1)
    except (OSError, RuntimeError, ValueError):
        return None

    # 超出限制的文件不继续解析。
    if len(raw) > MAX_FAILURE_BYTES:
        return None

    try:
        payload = json.loads(raw.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return None

    if not isinstance(payload, dict):
        return None

    error = payload.get("error")

    if not isinstance(error, str):
        return None

    error = error.strip()

    if not error:
        return None

    return error[:MAX_ERROR_CHARS]