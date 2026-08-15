# syntax=docker/dockerfile:1.7
# =============================================================================
# open-duck-train-golden — Open Duck V1 RL TRAINING GOLDEN IMAGE
# -----------------------------------------------------------------------------
# Depends ONLY on the stable deps image (open-duck-train-deps:...). Editing the
# Open Duck training code (playground/) or platform/trainer/ rebuilds just those
# light layers — the CUDA/JAX/MuJoCo/Brax layers are reused from the deps image.
#
# Layer order (spec section eight):
#   1. deps base image
#   2. Open Duck project metadata / dependency declaration
#   3. Open Duck training source
#   4. platform/trainer small entry + collision patch
#   5. entrypoint
# =============================================================================
ARG DEPS_IMAGE=open-duck-train-deps:cuda12.4-jax0.6.2-v1
FROM ${DEPS_IMAGE}

# Fixed Open Duck Playground source commit (audit trail).
ARG OPEN_DUCK_COMMIT=b9be205ac64488c23504ca42e5ec790337adeec3
LABEL open_duck.commit=${OPEN_DUCK_COMMIT}
LABEL open_duck.image_role="golden-training"

ENV PYTHONPATH=/opt/open_duck:/opt/open_duck/platform
ENV OUTPUT_DIR=/opt/training_output

# ---- Layer 2: project metadata / dependency declaration ----
COPY docker/train/requirements-golden.txt /opt/open_duck/requirements-golden.txt
COPY docker/train/README.md /opt/open_duck/docker-train-README.md

# ---- Layer 3: Open Duck training source ----
# Importable directly via PYTHONPATH=/opt/open_duck (no editable pip install,
# so code edits only re-COPY this cheap layer — never re-run pip).
COPY playground /opt/open_duck/playground

# ---- Layer 4: platform/trainer entry + patches ----
COPY platform/trainer /opt/open_duck/platform/trainer

# The training runtime has no cloud control-plane responsibility or cloud SDK.
# Uninstall defensively so an older locally cached deps image cannot leak it in.
RUN python3.11 -m pip uninstall -y cos-python-sdk-v5 && \
    python3.11 -c "import importlib.util,sys; sys.exit(1 if importlib.util.find_spec('qcloud_cos') else 0)"

# Apply the collision.py shim to the installed mujoco_playground (dynamic lookup).
# Build FAILS if the patch cannot be applied/verified.
RUN PYTHONPATH=/opt/open_duck:/opt/open_duck/platform python3.11 -c \
    "import trainer.collision as c; import sys; sys.exit(0 if c.apply() else 1)"

# ---- Layer 5: entrypoint ----
COPY docker/train/entrypoint.sh /opt/open_duck/entrypoint.sh
RUN sed -i 's/\r$//' /opt/open_duck/entrypoint.sh && \
    chmod +x /opt/open_duck/entrypoint.sh

# Final metadata: confirm clean dependency graph + record versions.
RUN python3.11 -m pip check && \
    mkdir -p /image-metadata && \
    python3.11 -m pip freeze > /image-metadata/pip-freeze-golden.txt 2>&1 && \
    python3.11 -c "import importlib.metadata as m; print('mujoco_playground', m.version('playground')); print('jax', __import__('jax').__version__); print('brax', __import__('brax').__version__)" \
    > /image-metadata/versions-golden.txt 2>&1

# ---- non-root runtime user; output dir must stay writable ----
RUN useradd -m -u 1000 duck && \
    mkdir -p /opt/open_duck/.tmp \
             /opt/training_output/checkpoints /opt/training_output/tensorboard \
             /opt/training_output/metrics /opt/training_output/logs \
             /opt/training_output/onnx /opt/training_output/sim2sim \
             /opt/training_output/jax_cache && \
    chown -R duck:duck /opt/training_output /opt/open_duck/platform /opt/open_duck/.tmp

USER duck
WORKDIR /opt/open_duck
ENTRYPOINT ["/opt/open_duck/entrypoint.sh"]
