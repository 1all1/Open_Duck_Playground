import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

from trainer import sim2sim_eval
from trainer.reporter import StatusReporter
from trainer.sim2sim_eval import (
    ACCEPTANCE_DURATION_SECONDS,
    Sim2SimAcceptanceError,
    build_acceptance_evidence,
    run_eval,
)


class _CaptureHandler(BaseHTTPRequestHandler):
    payloads: list[dict] = []
    authorizations: list[str] = []

    def do_POST(self) -> None:  # noqa: N802
        body = self.rfile.read(int(self.headers["Content-Length"]))
        type(self).payloads.append(json.loads(body))
        type(self).authorizations.append(self.headers.get("Authorization", ""))
        self.send_response(204)
        self.end_headers()

    def log_message(self, _format: str, *_args: object) -> None:
        return


@pytest.fixture
def callback_server(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")
    _CaptureHandler.payloads = []
    _CaptureHandler.authorizations = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _CaptureHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}/status", _CaptureHandler
    finally:
        server.shutdown()
        thread.join(timeout=5)
        server.server_close()


def test_reporter_only_emits_fixed_lifecycle_states(callback_server) -> None:
    url, capture = callback_server
    reporter = StatusReporter(
        report_url=url,
        report_token="real-secret-token",
        task_id="task-3",
        num_timesteps=10,
        interval_seconds=0.001,
    )

    reporter.starting()
    reporter.environment_ready()
    reporter.compiling()
    reporter.running(step=1, metrics={"reward": 1.25})
    reporter.checkpoint_saved(path="checkpoints/step-1")
    reporter.exporting_onnx()
    reporter.sim2sim_started()
    reporter.sim2sim_completed(metrics={"tracking_error": 0.02})
    reporter.completed(metrics={"reward": 1.5})

    statuses = {payload["status"] for payload in capture.payloads}
    assert statuses == {"COMPILING", "RUNNING", "SAVING", "COMPLETED"}
    assert capture.authorizations
    assert set(capture.authorizations) == {"Bearer real-secret-token"}


@pytest.mark.parametrize(
    "metrics",
    [
        {"reward": float("nan")},
        {"nested": {"loss": float("inf")}},
        {"series": [0.0, float("-inf")]},
    ],
)
def test_reporter_rejects_non_finite_metrics_before_network_send(
    callback_server, metrics: dict
) -> None:
    url, capture = callback_server
    reporter = StatusReporter(report_url=url, task_id="task-3")

    with pytest.raises(ValueError, match="finite"):
        reporter.running(step=1, metrics=metrics)

    assert capture.payloads == []


def test_sim2sim_acceptance_is_fixed_at_thirty_seconds_with_finite_metrics() -> None:
    metrics = {
        "survival_time": 30.0,
        "vx_error": 0.03,
        "vy_error": 0.04,
        "wz_error": 0.01,
        "mean_reward": 1.5,
        "nan_inf_detected": False,
    }

    evidence = build_acceptance_evidence(
        metrics, duration_seconds=ACCEPTANCE_DURATION_SECONDS, episodes=1
    )

    assert ACCEPTANCE_DURATION_SECONDS == 30.0
    assert evidence == {"passed": True, "episodes": 1, "tracking_error": 0.04}


@pytest.mark.parametrize(
    ("duration", "mutation", "message"),
    [
        (29.9, {}, "30"),
        (30.0, {"survival_time": 29.9}, "survival"),
        (30.0, {"mean_reward": float("nan")}, "finite"),
        (30.0, {"nan_inf_detected": True}, "NaN/Inf"),
    ],
)
def test_sim2sim_rejects_short_or_non_finite_acceptance(
    duration: float, mutation: dict, message: str
) -> None:
    metrics = {
        "survival_time": 30.0,
        "vx_error": 0.03,
        "vy_error": 0.04,
        "wz_error": 0.01,
        "mean_reward": 1.5,
        "nan_inf_detected": False,
        **mutation,
    }

    with pytest.raises(Sim2SimAcceptanceError, match=message):
        build_acceptance_evidence(metrics, duration_seconds=duration, episodes=1)


def test_sim2sim_rollout_reuses_one_compiled_step_callable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class State:
        def __init__(self, step: int) -> None:
            self.obs = {"state": np.array([step, step + 1], dtype=np.float32)}
            self.reward = np.float32(step)

    class Environment:
        last_instance = None

        def __init__(self, *, task: str) -> None:
            assert task == "flat_terrain_backlash"
            self.observation_size = {"state": (2,)}
            self.action_size = 1
            self.step_calls = 0
            self.render_calls = 0
            type(self).last_instance = self

        def reset(self, _rng) -> State:
            return State(0)

        def step(self, state: State, action: np.ndarray) -> State:
            assert action.shape == (1,)
            self.step_calls += 1
            return State(self.step_calls)

        def render(self, _state: State) -> np.ndarray:
            self.render_calls += 1
            return np.zeros((2, 2, 3), dtype=np.uint8)

    class Session:
        def run(self, _outputs, inputs):
            assert inputs["observation"].shape == (1, 2)
            return [np.array([[0.5]], dtype=np.float32)]

    fake_package = ModuleType("playground.open_duck_mini_v2")
    fake_package.joystick = SimpleNamespace(Joystick=Environment)
    fake_package.standing = SimpleNamespace(Standing=Environment)
    monkeypatch.setitem(sys.modules, "playground.open_duck_mini_v2", fake_package)
    monkeypatch.setattr(sim2sim_eval, "prepare_mjx_runtime", lambda: None)
    monkeypatch.setattr(
        sim2sim_eval,
        "_load_onnx",
        lambda _path: (Session(), "observation", "action"),
    )

    import jax

    compiled_functions = []
    compiled_invocations = []

    def compile_step(step_function):
        compiled_functions.append(step_function)

        def compiled(state, action):
            compiled_invocations.append((state, action.copy()))
            return step_function(state, action)

        return compiled

    monkeypatch.setattr(jax, "jit", compile_step)

    video_writes = []

    def write_video(path: str, frames, *, fps: int) -> None:
        materialized = list(frames)
        Path(path).write_bytes(b"diagnostic-video")
        video_writes.append((path, len(materialized), fps))

    monkeypatch.setitem(
        sys.modules, "mediapy", SimpleNamespace(write_video=write_video)
    )

    policy_path = tmp_path / "policy.onnx"
    policy_path.write_bytes(b"test-policy")
    metrics = run_eval(
        onnx_path=str(policy_path),
        output_dir=str(tmp_path),
        duration_seconds=0.12,
        backend="cpu",
    )

    environment = Environment.last_instance
    assert len(compiled_functions) == 1
    assert len(compiled_invocations) == 6
    assert environment.step_calls == 6
    assert environment.render_calls == 2
    assert metrics["survival_time"] == 0.12
    assert metrics["step_count"] == 6
    assert metrics["control_dt"] == 0.02
    assert metrics["rendered_frame_count"] == 2
    assert metrics["mean_reward"] == 3.5
    assert video_writes == [(str(tmp_path / "sim2sim" / "evaluation.mp4"), 2, 30)]
    persisted_metrics = json.loads(
        (tmp_path / "sim2sim" / "metrics.json").read_text(encoding="utf-8")
    )
    assert persisted_metrics == metrics
    assert (tmp_path / "sim2sim" / "evaluation.log").is_file()
