#!/usr/bin/env bash
set -euo pipefail

# Open Duck MVP Training API - Ubuntu 22.04 installer
# Run from the repository root on the GPU CVM.
# This script does NOT generate an API key. It prints the
# shared group ID and the exact command to run next.

echo "=== Open Duck MVP API Installer ==="

# 1. Install system dependencies
echo "[1/7] Installing system packages..."
sudo apt-get update
sudo apt-get install -y python3-venv rsync

# 2. Create system group and user
echo "[2/7] Creating system group and user..."
getent group open-duck >/dev/null || sudo groupadd --system open-duck
id open-duck-api >/dev/null 2>&1 || sudo useradd --system --gid open-duck --home /nonexistent --shell /usr/sbin/nologin open-duck-api
sudo usermod -aG docker open-duck-api

# 3. Capture the shared group ID
OPEN_DUCK_GID="$(getent group open-duck | cut -d: -f3)"
echo "    Shared group ID: ${OPEN_DUCK_GID}"

# 4. Create data directories with shared group permissions
echo "[3/7] Creating data directories..."
sudo install -d -o open-duck-api -g open-duck -m 2770 /srv/open-duck /srv/open-duck/tasks

# 5. Create application directories
echo "[4/7] Creating application directories..."
sudo install -d -o root -g root -m 0755 /opt/open-duck /etc/open-duck
sudo install -d -o root -g root -m 0755 /opt/open-duck/platform/api

# 6. Copy application code
echo "[5/7] Copying application code..."
sudo rsync -a --delete platform/api/ /opt/open-duck/platform/api/

# 7. Create virtual environment and install dependencies
echo "[6/7] Creating virtual environment..."
sudo python3 -m venv /opt/open-duck/.venv
sudo /opt/open-duck/.venv/bin/pip install --requirement /opt/open-duck/platform/api/requirements.txt

# 8. Install systemd unit
echo "[7/7] Installing systemd unit..."
sudo install -o root -g root -m 0644 platform/api/systemd/open-duck-api.service /etc/systemd/system/open-duck-api.service
sudo systemctl daemon-reload

echo ""
echo "=== Installation complete ==="
echo ""
echo "Next steps:"
echo "  1. Generate an API key:"
echo "       API_KEY=\"\$(openssl rand -hex 32)\""
echo ""
echo "  2. Write the environment file (replace <API_KEY> with the generated key):"
echo "       sudo install -o root -g root -m 0600 /dev/null /etc/open-duck/api.env"
echo "       sudo sh -c \"printf '%s\\n' \\"
echo "         'OPEN_DUCK_API_KEY=<API_KEY>' \\"
echo "         'OPEN_DUCK_IMAGE=duckrltcr.tencentcloudcr.com/open-duck/open-duck-train-golden_v1.0@sha256:9bbcdd5ef63a91fa429fe813fa28eece3a8c8bc1805c893f6e322eb045ed9e1d' \\"
echo "         'OPEN_DUCK_DATA_DIR=/srv/open-duck' \\"
echo "         'OPEN_DUCK_DATABASE=/srv/open-duck/open-duck.db' \\"
echo "         'OPEN_DUCK_POLL_SECONDS=2' \\"
echo "         'OPEN_DUCK_SHARED_GID=${OPEN_DUCK_GID}' > /etc/open-duck/api.env\""
echo ""
echo "  3. Pull the training image from TCR (see docs/TCR_PUSH_RUNBOOK.md)."
echo ""
echo "  4. Enable and start the service:"
echo "       sudo systemctl enable --now open-duck-api"
echo "       sudo systemctl status --no-pager open-duck-api"
echo ""
echo "  5. Verify the API is listening on loopback:"
echo "       curl --fail --silent http://127.0.0.1:8000/openapi.json | head -5"
