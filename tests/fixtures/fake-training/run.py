import os
import signal
import sys
import time
from pathlib import Path


output = Path(os.environ["OUTPUT_DIR"])
output.mkdir(parents=True, exist_ok=True)

mode = os.environ.get("FAKE_MODE", "success")

if mode == "fail":
    (output / "failure.json").write_text(
        '{"error": "intentional failure"}',
        encoding="utf-8",
    )
    raise SystemExit(7)

if mode == "slow":
    def _handle_sigterm(signum, frame):
        raise SystemExit(0)

    signal.signal(signal.SIGTERM, _handle_sigterm)

    print("STEP: 1000 reward: 1.0 reward_std: 0.1", flush=True)

    while True:
        time.sleep(1)

for step, reward in [(1000, 1.0), (2000, 2.5)]:
    print(f"STEP: {step} reward: {reward} reward_std: 0.1", flush=True)
    time.sleep(0.25)

onnx_dir = output / "onnx"
onnx_dir.mkdir(exist_ok=True)
(onnx_dir / "model.onnx").write_bytes(b"fake-onnx")
