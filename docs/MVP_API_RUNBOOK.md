# Open Duck MVP Training API — Runbook

> **Scope:** Deploy, verify, and operate the MVP Training API on a single Tencent Cloud GPU CVM (Ubuntu 22.04, GN10X, V100).

## 1. Prerequisites

| Item | Requirement |
|------|-------------|
| CVM | Ubuntu 22.04 LTS, GPU compute (GN10X.2XLARGE40), 8 vCPU, 40 GiB RAM |
| GPU | NVIDIA V100, driver and NVIDIA Container Toolkit installed |
| Docker | Docker Engine 24+ with NVIDIA runtime |
| Network | Security group: TCP 22 (SSH) only; port 8000 stays closed |
| TCR | Access to `duckrltcr.tencentcloudcr.com` for image pull |
| Local | Repository checkout on the CVM with `platform/api/` present |

## 2. Install the API

From the repository root on the CVM:

```bash
bash platform/api/install-ubuntu.sh
```

The script creates the `open-duck-api` system user, the `open-duck` shared group, data directories, a virtual environment, and installs the systemd unit. It does **not** generate an API key.

## 3. Configure the Environment File

Generate a key and write the environment file:

```bash
API_KEY="$(openssl rand -hex 32)"
OPEN_DUCK_GID="$(getent group open-duck | cut -d: -f3)"

sudo install -o root -g root -m 0600 /dev/null /etc/open-duck/api.env
sudo sh -c "printf '%s\n' \
  'OPEN_DUCK_API_KEY=${API_KEY}' \
  'OPEN_DUCK_IMAGE=duckrltcr.tencentcloudcr.com/open-duck/open-duck-train-golden_v1.0@sha256:9bbcdd5ef63a91fa429fe813fa28eece3a8c8bc1805c893f6e322eb045ed9e1d' \
  'OPEN_DUCK_DATA_DIR=/srv/open-duck' \
  'OPEN_DUCK_DATABASE=/srv/open-duck/open-duck.db' \
  'OPEN_DUCK_POLL_SECONDS=2' \
  'OPEN_DUCK_SHARED_GID=${OPEN_DUCK_GID}' > /etc/open-duck/api.env"
```

## 4. Pull the Training Image

Follow `docs/TCR_PUSH_RUNBOOK.md` for TCR login, then:

```bash
docker pull duckrltcr.tencentcloudcr.com/open-duck/open-duck-train-golden_v1.0@sha256:9bbcdd5ef63a91fa429fe813fa28eece3a8c8bc1805c893f6e322eb045ed9e1d
```

Verify the image:

```bash
docker image inspect "$(grep '^OPEN_DUCK_IMAGE=' /etc/open-duck/api.env | cut -d= -f2-)" --format '{{.Id}} {{.Os}}/{{.Architecture}}'
```

Expected: `linux/amd64`.

## 5. Start the Service

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now open-duck-api
sudo systemctl status --no-pager open-duck-api
```

Verify the API is listening on loopback only:

```bash
curl --fail --silent http://127.0.0.1:8000/openapi.json | head -5
ss -tlnp | grep 8000
```

The `ss` output must show `127.0.0.1:8000` only (loopback), never a wildcard bind.

## 6. Establish the SSH Tunnel (Windows Client)

On the Windows machine, open PowerShell:

```powershell
$GpuCvmIp = Read-Host 'GPU CVM public IPv4'
ssh -L 8000:127.0.0.1:8000 "ubuntu@$GpuCvmIp"
```

Keep this session open. All API requests go to `http://127.0.0.1:8000/api/v1`.

## 7. Verify the GPU Runtime

On the CVM:

```bash
nvidia-smi
docker ps --filter label=open-duck.managed=true
df -h /srv/open-duck
```

## 8. Submit a Short Training Task

Using Postman or curl through the SSH tunnel:

```bash
curl -X POST http://127.0.0.1:8000/api/v1/tasks \
  -H "X-API-Key: ${API_KEY}" \
  -H "Content-Type: application/json" \
  -d '{"num_timesteps": 10000, "task": "flat_terrain_backlash", "num_envs": 4096, "sim2sim_enabled": true}'
```

Expected: `202 Accepted` with a JSON body containing the `id` and `status`.

## 9. Monitor the Task

```bash
# Check task status
curl -s http://127.0.0.1:8000/api/v1/tasks \
  -H "X-API-Key: ${API_KEY}" | python3 -m json.tool

# Watch the managed container
docker ps --filter label=open-duck.managed=true

# View API logs
sudo journalctl -u open-duck-api --since '-15 minutes' --no-pager

# Inspect task artifacts
find /srv/open-duck/tasks -maxdepth 3 -type f -printf '%p %s bytes\n'
```

## 10. Download the Model

After the task reaches `succeeded`:

```bash
# Verify ONNX exists
find /srv/open-duck/tasks -path '*/onnx/*.onnx' -type f -size +0c -print
find /srv/open-duck/tasks -name manifest.json -type f -size +0c -print

# Download via API
curl -OJ http://127.0.0.1:8000/api/v1/tasks/<task_id>/model \
  -H "X-API-Key: ${API_KEY}"
```

## 11. Verify Rejection and Stop Behavior

```bash
# Unknown task name -> 422, no container created
curl -s -o /dev/null -w '%{http_code}' -X POST http://127.0.0.1:8000/api/v1/tasks \
  -H "X-API-Key: ${API_KEY}" -H "Content-Type: application/json" \
  -d '{"num_timesteps": 10000, "task": "unknown"}'

# Second active task -> 409
curl -s -o /dev/null -w '%{http_code}' -X POST http://127.0.0.1:8000/api/v1/tasks \
  -H "X-API-Key: ${API_KEY}" -H "Content-Type: application/json" \
  -d '{"num_timesteps": 10000}'

# Stop the active task -> 200, cancelled
curl -s -X POST http://127.0.0.1:8000/api/v1/tasks/<task_id>/stop \
  -H "X-API-Key: ${API_KEY}"
```

## 12. Backup SQLite

```bash
sudo cp /srv/open-duck/open-duck.db /srv/open-duck/open-duck.db.bak.$(date +%Y%m%d)
```

## 13. Service Rollback

```bash
sudo systemctl stop open-duck-api
sudo rsync -a --delete /opt/open-duck/platform/api/ /opt/open-duck/platform/api.bak/
# Restore previous code, then:
sudo systemctl start open-duck-api
```

## 14. Shutdown the GPU CVM

After all artifacts are copied and the acceptance is complete:

```bash
sudo systemctl stop open-duck-api
sudo shutdown -h now
```

Or use the Tencent Cloud Console to stop/destroy the instance to avoid continued billing.

## 15. Security Checklist

- [ ] API binds to `127.0.0.1:8000` only (not `0.0.0.0`)
- [ ] Security group does not allow inbound TCP 8000
- [ ] `/etc/open-duck/api.env` has mode `0600`, owned by `root:root`
- [ ] API key is at least 32 hex characters
- [ ] No API key, database, checkpoint, or ONNX is committed to Git
- [ ] SSH key-based authentication is preferred over passwords
