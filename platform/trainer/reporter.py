# =============================================================================
# reporter.py — platform backend status reporter (best-effort callback)
# -----------------------------------------------------------------------------
# The training image is NOT a long-lived HTTP server. It proactively calls back
# to the platform API (REPORT_URL) with lifecycle events + progress.
#
# Guarantees (spec section eleven):
#   * REPORT_URL empty  -> training runs fully standalone (all sends are no-ops).
#   * A failed callback  -> NEVER aborts training.
#   * Callback uses timeout + limited retries + exponential backoff.
#   * The REPORT_TOKEN is NEVER printed to logs (redacted as ***).
#   * On hard failure the image writes failure.json (handled by adaptive_train).
# =============================================================================
from __future__ import annotations

import json
import math
import numbers
import os
import time
from datetime import datetime, timezone
from typing import Any, Dict, Optional

try:
    import requests  # installed in deps image
except Exception:  # pragma: no cover
    requests = None


def _now_iso() -> str:
    return datetime.now(timezone.utc).astimezone().isoformat()


def _require_finite(value: Any, path: str = "metrics") -> None:
    if isinstance(value, numbers.Real) and not isinstance(value, bool):
        if not math.isfinite(float(value)):
            raise ValueError(f"{path} must contain only finite metrics")
    elif isinstance(value, dict):
        for key, nested in value.items():
            _require_finite(nested, f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for index, nested in enumerate(value):
            _require_finite(nested, f"{path}[{index}]")


class StatusReporter:
    def __init__(
        self,
        report_url: str = "",
        report_token: str = "",
        task_id: str = "",
        num_timesteps: int = 0,
        interval_seconds: float = 10.0,
    ):
        self.url = (report_url or "").rstrip("/")
        self.token = report_token or ""
        self.task_id = task_id or os.environ.get("TASK_ID", "unknown")
        self.num_timesteps = int(num_timesteps or 0)
        self.interval = float(interval_seconds or 10.0)
        self.enabled = bool(self.url) and requests is not None
        self._last_sent = 0.0
        if not self.enabled:
            print(
                "[reporter] REPORT_URL not set (or requests missing): "
                "running standalone, status callbacks disabled.",
                flush=True,
            )

    # ---- low level POST with timeout + exp backoff (never raises) ----
    def _post(self, payload: Dict[str, Any]) -> bool:
        if not self.enabled:
            return True
        max_retries = 5
        base_delay = 2.0
        for attempt in range(1, max_retries + 1):
            try:
                resp = requests.post(
                    self.url,
                    data=json.dumps(payload, ensure_ascii=False),
                    headers={
                        "Authorization": f"Bearer {self.token}",
                        "Content-Type": "application/json",
                    },
                    timeout=10.0,
                )
                if resp.status_code < 500:
                    # 2xx/3xx delivered; 4xx is a permanent validation error -> drop.
                    return True
                # 5xx transient: retry with backoff.
                print(
                    f"[reporter] attempt {attempt} got HTTP {resp.status_code}; retrying",
                    flush=True,
                )
            except Exception as e:  # network error / timeout
                print(
                    f"[reporter] attempt {attempt} error: {type(e).__name__}; retrying",
                    flush=True,
                )
            if attempt < max_retries:
                time.sleep(base_delay * (2 ** (attempt - 1)))
        print("[reporter] giving up after retries (event dropped, training continues)", flush=True)
        return False

    # ---- progress payload builder ----
    def _progress(
        self,
        status: str,
        step: int = 0,
        metrics: Optional[Dict[str, Any]] = None,
        gpu: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        _require_finite(metrics or {})
        total = self.num_timesteps
        percent = (step / total * 100.0) if total else 0.0
        return {
            "task_id": self.task_id,
            "status": status,
            "step": int(step),
            "total_steps": int(total),
            "progress_percent": round(percent, 2),
            "metrics": metrics or {},
            "gpu": gpu or {},
            "timestamp": _now_iso(),
        }

    # ---- throttled periodic progress (used by the training loop) ----
    def progress(self, step: int, metrics: Optional[Dict[str, Any]] = None,
                 gpu: Optional[Dict[str, Any]] = None) -> None:
        now = time.time()
        if now - self._last_sent < self.interval:
            return
        self._last_sent = now
        self._post(self._progress("RUNNING", step=step, metrics=metrics, gpu=gpu))

    # ---- lifecycle events ----
    def _event(self, status: str, **extra: Any) -> None:
        p = self._progress(status, step=extra.pop("step", 0),
                           metrics=extra.pop("metrics", None), gpu=extra.pop("gpu", None))
        p.update(extra)
        self._post(p)

    def starting(self, **kw: Any) -> None:
        self._event("COMPILING", **kw)

    def environment_ready(self, **kw: Any) -> None:
        self._event("COMPILING", **kw)

    def compiling(self, **kw: Any) -> None:
        self._event("COMPILING", **kw)

    def running(self, step: int = 0, metrics: Optional[Dict[str, Any]] = None,
                gpu: Optional[Dict[str, Any]] = None) -> None:
        self._event("RUNNING", step=step, metrics=metrics, gpu=gpu)

    def checkpoint_saved(self, path: str = "", **kw: Any) -> None:
        self._event("SAVING", path=path, **kw)

    def sim2sim_started(self, **kw: Any) -> None:
        self._event("SAVING", **kw)

    def sim2sim_completed(self, metrics: Optional[Dict[str, Any]] = None, **kw: Any) -> None:
        self._event("SAVING", metrics=metrics, **kw)

    def exporting_onnx(self, **kw: Any) -> None:
        self._event("SAVING", **kw)

    def completed(self, metrics: Optional[Dict[str, Any]] = None, **kw: Any) -> None:
        self._event("COMPLETED", metrics=metrics, **kw)

    def failed(self, error: str = "", **kw: Any) -> None:
        self._event("FAILED", error=str(error), **kw)

    def cancelled(self, **kw: Any) -> None:
        self._event("CANCELLED", **kw)
