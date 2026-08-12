FROM python:3.11-slim

RUN groupadd --gid 1000 train \
    && useradd --uid 1000 --gid 1000 --home-dir /tmp --shell /usr/sbin/nologin train

WORKDIR /app
COPY run.py .

ENV OUTPUT_DIR=/opt/training_output

USER train

CMD ["python", "run.py"]
