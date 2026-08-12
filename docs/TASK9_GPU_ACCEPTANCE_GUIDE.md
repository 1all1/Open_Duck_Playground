# Task 9：腾讯云 GPU CVM 真实验收操作指南

> **前提条件**：Task 2–8 已全部完成（41 个测试通过，8 个提交已入库）。
> 本指南覆盖从 CVM 开机到关机的完整验收流程，所有步骤需在真实腾讯云 GPU CVM 上执行。

---

## 阶段一：CVM 环境准备

### 步骤 1：确认 CVM 实例状态

1. 登录 [腾讯云控制台](https://console.cloud.tencent.com/cvm/instance) → 云服务器 → 实例
2. 找到广州六区的 GPU 实例（`GN10X.2XLARGE40`），确认状态为「运行中」
3. 如果实例已关机，点击「开机」并等待状态变为运行中
4. 记录公网 IP 地址（后续用 `<CVM_IP>` 代替）

### 步骤 2：SSH 登录 CVM

```bash
# 在本地 Windows 终端执行
ssh ubuntu@<CVM_IP>
```

> 如果使用密码登录，输入创建实例时设置的密码。推荐使用 SSH 密钥。

### 步骤 3：验证 GPU 和 Docker 环境

```bash
# 1. 确认 V100 GPU 可见
nvidia-smi

# 预期输出：至少一块 Tesla V100，显存 16GB 或 32GB，驱动版本正常显示

# 2. 确认 Docker 已安装
docker --version

# 预期：Docker version 24.x 或更高

# 3. 确认 NVIDIA Container Toolkit 已配置
docker run --rm --gpus all nvidia/cuda:11.8-base-ubuntu22.04 nvidia-smi

# 预期：容器内能看到 GPU 信息

# 4. 确认磁盘空间
df -h /srv 2>/dev/null || df -h /

# 预期：根分区或 /srv 至少有 20GB 可用空间
```

### 步骤 4：安装缺失的系统依赖（如有需要）

```bash
# 如果 Docker 未安装
sudo apt-get update
sudo apt-get install -y docker.io

# 如果 NVIDIA Container Toolkit 未安装
# 参考: https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/install-guide.html
distribution=$(. /etc/os-release;echo $ID$VERSION_ID)
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
  sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | \
  sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```

---

## 阶段二：部署 API 代码

### 步骤 5：将代码同步到 CVM

**方式 A：从本地 Git 推送（推荐）**

```bash
# 在本地 Windows 终端执行
cd "C:\Users\wx151\Documents\云平台\Open_Duck_Playground"

# 确认当前分支和提交
git log --oneline -5

# 用 rsync over SSH 同步（排除不需要的文件）
rsync -avz --exclude='.git' --exclude='.venv-api' --exclude='.local-data' \
  --exclude='__pycache__' --exclude='*.pyc' --exclude='.pytest_cache' \
  -e ssh ./ "ubuntu@<CVM_IP>:~/Open_Duck_Playground/"
```

**方式 B：用 scp 打包上传**

```bash
# 在本地 Windows 终端执行
cd "C:\Users\wx151\Documents\云平台\Open_Duck_Playground"

# 打包（排除不必要文件）
tar czf /tmp/odp.tar.gz --exclude='.git' --exclude='.venv-api' \
  --exclude='.local-data' --exclude='__pycache__' --exclude='*.pyc' \
  --exclude='.pytest_cache' .

# 上传
scp /tmp/odp.tar.gz "ubuntu@<CVM_IP>:~/"

# SSH 登录后解压
ssh "ubuntu@<CVM_IP>"
mkdir -p ~/Open_Duck_Playground && cd ~/Open_Duck_Playground
tar xzf ~/odp.tar.gz
```

### 步骤 6：运行安装脚本

```bash
# 在 CVM 上执行
cd ~/Open_Duck_Playground
bash platform/api/install-ubuntu.sh
```

**预期输出**：
```
=== Open Duck MVP API Installer ===
[1/7] Installing system packages...
[2/7] Creating system group and user...
    Shared group ID: <GID>
[3/7] Creating data directories...
[4/7] Creating application directories...
[5/7] Copying application code...
[6/7] Creating virtual environment...
[7/7] Installing systemd unit...

=== Installation complete ===
```

> 记录输出中的 `Shared group ID`，下一步配置需要用到。

### 步骤 7：验证安装结果

```bash
# 确认目录结构
ls -la /srv/open-duck/
ls -la /srv/open-duck/tasks/
ls -la /opt/open-duck/platform/api/open_duck_api/

# 确认虚拟环境
/opt/open-duck/.venv/bin/python -c "import open_duck_api; print('OK')"

# 确认 systemd unit 已注册
systemctl list-unit-files | grep open-duck-api
```

---

## 阶段三：配置与启动服务

### 步骤 8：生成 API Key 并写入环境文件

```bash
# 生成 64 字符的 hex API Key
API_KEY="$(openssl rand -hex 32)"
echo "Your API Key (save it!): ${API_KEY}"

# 获取共享组 ID
OPEN_DUCK_GID="$(getent group open-duck | cut -d: -f3)"

# 写入环境文件
sudo install -o root -g root -m 0600 /dev/null /etc/open-duck/api.env
sudo sh -c "printf '%s\n' \
  'OPEN_DUCK_API_KEY=${API_KEY}' \
  'OPEN_DUCK_IMAGE=duckrltcr.tencentcloudcr.com/open-duck/open-duck-train-golden_v1.0@sha256:9bbcdd5ef63a91fa429fe813fa28eece3a8c8bc1805c893f6e322eb045ed9e1d' \
  'OPEN_DUCK_DATA_DIR=/srv/open-duck' \
  'OPEN_DUCK_DATABASE=/srv/open-duck/open-duck.db' \
  'OPEN_DUCK_POLL_SECONDS=2' \
  'OPEN_DUCK_SHARED_GID=${OPEN_DUCK_GID}' > /etc/open-duck/api.env"

# 验证文件权限
ls -la /etc/open-duck/api.env
# 预期: -rw------- root root

# 验证内容（不显示 Key 值）
sudo grep -c '^OPEN_DUCK_' /etc/open-duck/api.env
# 预期: 6
```

> ⚠️ **将 API Key 保存到安全位置**，后续所有 API 请求都需要使用它。

### 步骤 9：拉取训练镜像

```bash
# 登录 TCR（用户名为主账号 UIN，密码用控制台「登录指令」中的临时令牌）
docker login duckrltcr.tencentcloudcr.com --username 100051294576 --password <你的令牌>

# 拉取固定 digest 镜像
docker pull duckrltcr.tencentcloudcr.com/open-duck/open-duck-train-golden_v1.0@sha256:9bbcdd5ef63a91fa429fe813fa28eece3a8c8bc1805c893f6e322eb045ed9e1d

# 验证镜像
docker image inspect "$(grep '^OPEN_DUCK_IMAGE=' /etc/open-duck/api.env | cut -d= -f2-)" --format '{{.Id}} {{.Os}}/{{.Architecture}}'
# 预期: sha256:9bbcdd5... linux/amd64
```

> TCR 临时令牌有效期 1 小时，过期请在 [TCR 控制台](https://console.cloud.tencent.com/tcr/repository) → 访问凭证 重新生成。

### 步骤 10：启动 API 服务

```bash
# 重载 systemd 并启动
sudo systemctl daemon-reload
sudo systemctl enable --now open-duck-api

# 检查服务状态
sudo systemctl status --no-pager open-duck-api
# 预期: active (running)
```

### 步骤 11：验证服务监听

```bash
# 确认 API 只监听回环地址
curl --fail --silent http://127.0.0.1:8000/openapi.json | head -5
ss -tlnp | grep 8000
# 预期: 127.0.0.1:8000  （不是 0.0.0.0:8000）

# 如果失败，查看日志
sudo journalctl -u open-duck-api --since '-5 minutes' --no-pager
```

---

## 阶段四：建立 SSH 隧道（Windows 客户端）

### 步骤 12：在 Windows 上建立 SSH 隧道

```powershell
# 在本地 Windows PowerShell 中执行（新开一个终端窗口）
$GpuCvmIp = Read-Host 'GPU CVM public IPv4'
ssh -L 8000:127.0.0.1:8000 "ubuntu@$GpuCvmIp"
```

> **保持此窗口打开**。所有 API 请求通过此隧道发送到 `http://127.0.0.1:8000`。

### 步骤 13：验证隧道连通性

```powershell
# 在另一个 Windows PowerShell 窗口中执行
curl http://127.0.0.1:8000/openapi.json
# 预期: 返回 OpenAPI JSON 文档
```

---

## 阶段五：GPU 短训练验收

### 步骤 14：提交短训练任务

```bash
# 在 Windows 上通过 SSH 隧道执行（替换 <API_KEY>）
curl -X POST http://127.0.0.1:8000/api/v1/tasks \
  -H "X-API-Key: <API_KEY>" \
  -H "Content-Type: application/json" \
  -d '{"num_timesteps": 10000, "task": "flat_terrain_backlash", "num_envs": 4096, "sim2sim_enabled": true}'
```

**预期响应**（`202 Accepted`）：
```json
{
  "id": "<task_id>",
  "status": "queued",
  "task": "flat_terrain_backlash",
  "num_timesteps": 10000,
  "num_envs": 4096,
  "sim2sim_enabled": true,
  "created_at": "2026-08-12T...",
  "updated_at": "2026-08-12T...",
  "latest_step": 0,
  "latest_loss": null
}
```

> **记录返回的 `task_id`**，后续步骤需要使用。

### 步骤 15：监控训练任务

```bash
# 1. 查看任务状态（通过隧道）
curl -s http://127.0.0.1:8000/api/v1/tasks \
  -H "X-API-Key: <API_KEY>" | python3 -m json.tool

# 2. 查看单个任务详情（替换 <task_id>）
curl -s http://127.0.0.1:8000/api/v1/tasks/<task_id> \
  -H "X-API-Key: <API_KEY>" | python3 -m json.tool

# 3. 在 CVM 上查看受管容器
docker ps --filter label=open-duck.managed=true
# 预期: 一个正在运行的容器，标签 open-duck.managed=true, open-duck.task-id=<task_id>

# 4. 查看 API 日志
sudo journalctl -u open-duck-api --since '-15 minutes' --no-pager

# 5. 查看任务产物文件
find /srv/open-duck/tasks -maxdepth 3 -type f -printf '%p %s bytes\n'
```

### 步骤 16：等待训练完成并验证产物

```bash
# 轮询任务状态直到变为 succeeded 或 failed
while true; do
  STATUS=$(curl -s http://127.0.0.1:8000/api/v1/tasks/<task_id> \
    -H "X-API-Key: <API_KEY>" | python3 -c "import sys,json; print(json.load(sys.stdin)['status'])")
  echo "$(date '+%H:%M:%S') - Status: $STATUS"
  if [ "$STATUS" = "succeeded" ] || [ "$STATUS" = "failed" ]; then
    break
  fi
  sleep 10
done

# 训练成功后检查 ONNX 模型
find /srv/open-duck/tasks -path '*/onnx/*.onnx' -type f -size +0c -print
# 预期: 列出非空 .onnx 文件

# 检查 manifest.json
find /srv/open-duck/tasks -name manifest.json -type f -size +0c -print
# 预期: 列出非空 manifest.json

# 查看 manifest 内容
cat /srv/open-duck/tasks/<task_id>/manifest.json | python3 -m json.tool
```

### 步骤 17：通过 API 下载 ONNX 模型

```bash
# 通过 API 下载模型（替换 <task_id>）
curl -OJ http://127.0.0.1:8000/api/v1/tasks/<task_id>/model \
  -H "X-API-Key: <API_KEY>"

# 验证下载的文件
ls -la *.onnx
# 预期: 非空 ONNX 文件
```

---

## 阶段六：行为验证

### 步骤 18：验证未知任务名被拒绝（422）

```bash
# 提交未知任务名
curl -s -o /dev/null -w '%{http_code}' -X POST http://127.0.0.1:8000/api/v1/tasks \
  -H "X-API-Key: <API_KEY>" -H "Content-Type: application/json" \
  -d '{"num_timesteps": 10000, "task": "unknown"}'
# 预期: 422

# 确认没有创建新容器
docker ps --filter label=open-duck.managed=true --format '{{.Names}} {{.Status}}'
```

### 步骤 19：验证并发任务被拒绝（409）

> 前提：当前有一个 queued 或 running 状态的任务

```bash
# 如果上一个任务已完成，先提交一个新的短任务
curl -s -X POST http://127.0.0.1:8000/api/v1/tasks \
  -H "X-API-Key: <API_KEY>" -H "Content-Type: application/json" \
  -d '{"num_timesteps": 10000, "task": "flat_terrain_backlash"}' | python3 -m json.tool
# 记录新的 task_id

# 在该任务还在运行时，提交第二个任务
curl -s -o /dev/null -w '%{http_code}' -X POST http://127.0.0.1:8000/api/v1/tasks \
  -H "X-API-Key: <API_KEY>" -H "Content-Type: application/json" \
  -d '{"num_timesteps": 10000}'
# 预期: 409

# 确认只有一个受管容器
docker ps --filter label=open-duck.managed=true --format '{{.Names}} {{.Status}}'
```

### 步骤 20：验证停止任务（200 → cancelled）

```bash
# 停止活动任务（替换 <task_id>）
curl -s -X POST http://127.0.0.1:8000/api/v1/tasks/<task_id>/stop \
  -H "X-API-Key: <API_KEY>" | python3 -m json.tool
# 预期: 200, status 变为 "cancelled"

# 确认容器在 60 秒内停止
docker ps --filter label=open-duck.managed=true
# 预期: 无输出（容器已停止）

# 等待几秒后确认状态
sleep 5
curl -s http://127.0.0.1:8000/api/v1/tasks/<task_id> \
  -H "X-API-Key: <API_KEY>" | python3 -c "import sys,json; print(json.load(sys.stdin)['status'])"
# 预期: cancelled
```

### 步骤 21：验证错误处理（不泄露 traceback）

```bash
# 临时使用一个不存在的镜像，测试失败路径
# 先备份正确的环境文件
sudo cp /etc/open-duck/api.env /etc/open-duck/api.env.bak

# 修改为不存在的镜像
sudo sed -i 's|OPEN_DUCK_IMAGE=.*|OPEN_DUCK_IMAGE=duckrltcr.tencentcloudcr.com/open-duck/nonexistent:latest|' /etc/open-duck/api.env
sudo systemctl restart open-duck-api
sleep 3

# 提交任务
RESPONSE=$(curl -s -X POST http://127.0.0.1:8000/api/v1/tasks \
  -H "X-API-Key: <API_KEY>" -H "Content-Type: application/json" \
  -d '{"num_timesteps": 10000, "task": "flat_terrain_backlash"}')
echo "$RESPONSE"
# 预期: 任务创建成功（202），但随后会进入 failed 状态

# 等待任务失败
sleep 30
TASK_ID=$(echo "$RESPONSE" | python3 -c "import sys,json; print(json.load(sys.stdin)['id'])")
curl -s http://127.0.0.1:8000/api/v1/tasks/$TASK_ID \
  -H "X-API-Key: <API_KEY>" | python3 -m json.tool
# 预期: status 为 "failed"，error_message 简洁，不含 traceback 或密钥

# 恢复正确的环境文件
sudo cp /etc/open-duck/api.env.bak /etc/open-duck/api.env
sudo rm /etc/open-duck/api.env.bak
sudo systemctl restart open-duck-api
sleep 3

# 确认服务恢复正常
curl --fail --silent http://127.0.0.1:8000/openapi.json >/dev/null && echo "API restored"
```

---

## 阶段七：收集验收证据

### 步骤 22：保存所有验收证据

```bash
# 在 CVM 上创建证据目录
mkdir -p ~/acceptance-evidence

# 1. GPU 信息
nvidia-smi > ~/acceptance-evidence/gpu_info.txt

# 2. 镜像信息
docker image inspect "$(grep '^OPEN_DUCK_IMAGE=' /etc/open-duck/api.env | cut -d= -f2-)" \
  --format '{{.Id}} {{.Os}}/{{.Architecture}}' > ~/acceptance-evidence/image_info.txt

# 3. 服务状态
sudo systemctl status --no-pager open-duck-api > ~/acceptance-evidence/service_status.txt

# 4. 监听端口
ss -tlnp | grep 8000 > ~/acceptance-evidence/port_binding.txt

# 5. API 日志
sudo journalctl -u open-duck-api --since '-1 hour' --no-pager > ~/acceptance-evidence/api_logs.txt

# 6. 任务列表
curl -s http://127.0.0.1:8000/api/v1/tasks \
  -H "X-API-Key: <API_KEY>" | python3 -m json.tool > ~/acceptance-evidence/task_list.json

# 7. 任务产物文件清单
find /srv/open-duck/tasks -maxdepth 3 -type f -printf '%p %s bytes\n' > ~/acceptance-evidence/artifacts_list.txt

# 8. ONNX 文件确认
find /srv/open-duck/tasks -path '*/onnx/*.onnx' -type f -size +0c -print > ~/acceptance-evidence/onnx_files.txt

# 9. manifest 确认
find /srv/open-duck/tasks -name manifest.json -type f -size +0c -print > ~/acceptance-evidence/manifest_files.txt

# 10. Docker 容器清理确认
docker ps -a --filter label=open-duck.managed=true > ~/acceptance-evidence/containers_final.txt

# 打包证据
tar czf ~/acceptance-evidence.tar.gz -C ~/acceptance-evidence .
```

### 步骤 23：将证据下载到本地

```bash
# 在本地 Windows 终端执行
scp "ubuntu@<CVM_IP>:~/acceptance-evidence.tar.gz" "C:\Users\wx151\Documents\云平台\Open_Duck_Playground\docs\"
```

---

## 阶段八：安全检查与清理

### 步骤 24：安全清单逐项确认

```bash
# 1. API 绑定地址
ss -tlnp | grep 8000
# ✅ 确认: 127.0.0.1:8000，不是 0.0.0.0:8000

# 2. 安全组规则（在腾讯云控制台检查）
# ✅ 确认: 入站规则只有 TCP 22 (SSH)，没有 TCP 8000

# 3. 环境文件权限
ls -la /etc/open-duck/api.env
# ✅ 确认: -rw------- root root (0600)

# 4. API Key 强度
sudo grep '^OPEN_DUCK_API_KEY=' /etc/open-duck/api.env | cut -d= -f2 | wc -c
# ✅ 确认: 65 (64 字符 + 换行符)

# 5. 无遗留训练容器
docker ps -a --filter label=open-duck.managed=true
# ✅ 确认: 无输出或所有容器已退出

# 6. 无敏感文件被提交到 Git（在本地检查）
# git log --all --diff-filter=A -- '*.env' '*.key' '*.db' '*.onnx'
```

### 步骤 25：确认无遗留容器

```bash
# 清理可能遗留的受管容器（如有）
docker ps -a --filter label=open-duck.managed=true --format '{{.ID}}' | while read id; do
  echo "Removing leftover container: $id"
  docker rm -f "$id"
done

# 确认清理完成
docker ps -a --filter label=open-duck.managed=true
# 预期: 无输出
```

### 步骤 26：备份 SQLite 数据库

```bash
sudo cp /srv/open-duck/open-duck.db /srv/open-duck/open-duck.db.bak.$(date +%Y%m%d)
ls -la /srv/open-duck/open-duck.db*
```

### 步骤 27：停止服务并关机

```bash
# 停止 API 服务
sudo systemctl stop open-duck-api

# 确认服务已停止
sudo systemctl is-active open-duck-api
# 预期: inactive

# 关机
sudo shutdown -h now
```

> 或者在 [腾讯云控制台](https://console.cloud.tencent.com/cvm/instance) 点击「关机」或「销毁」以避免持续计费。

---

## 验收检查清单

| # | 检查项 | 预期结果 | 实际结果 |
|---|--------|---------|---------|
| 1 | V100 GPU 可见 | `nvidia-smi` 正常输出 | ☐ |
| 2 | Docker + NVIDIA Runtime | 容器内可见 GPU | ☐ |
| 3 | 安装脚本执行成功 | 7 步全部完成 | ☐ |
| 4 | 环境文件权限 | `0600 root:root` | ☐ |
| 5 | 镜像拉取成功 | `linux/amd64` | ☐ |
| 6 | 服务启动成功 | `active (running)` | ☐ |
| 7 | API 监听地址 | `127.0.0.1:8000` | ☐ |
| 8 | SSH 隧道连通 | 本地 `curl` 返回 OpenAPI JSON | ☐ |
| 9 | 短训练任务创建 | `202 Accepted` | ☐ |
| 10 | 训练任务完成 | `succeeded` 状态 | ☐ |
| 11 | ONNX 产物存在 | 非空 `.onnx` 文件 | ☐ |
| 12 | manifest.json 存在 | 非空 JSON 文件 | ☐ |
| 13 | API 下载模型 | 成功下载 ONNX | ☐ |
| 14 | 未知任务名拒绝 | `422` | ☐ |
| 15 | 并发任务拒绝 | `409` | ☐ |
| 16 | 停止任务成功 | `200` → `cancelled` | ☐ |
| 17 | 容器 60 秒内停止 | 无遗留容器 | ☐ |
| 18 | 失败不泄露 traceback | 简洁错误信息 | ☐ |
| 19 | 无遗留训练容器 | `docker ps` 无输出 | ☐ |
| 20 | 证据已保存 | `acceptance-evidence.tar.gz` | ☐ |
| 21 | 安全清单全部通过 | 见步骤 24 | ☐ |
| 22 | 服务已停止 | `inactive` | ☐ |
| 23 | CVM 已关机 | 控制台确认 | ☐ |

---

## 故障排查

### 服务无法启动

```bash
# 查看详细日志
sudo journalctl -u open-duck-api --no-pager -n 50

# 常见原因:
# 1. 环境文件格式错误 → 检查 /etc/open-duck/api.env
# 2. 虚拟环境依赖缺失 → /opt/open-duck/.venv/bin/pip install -r /opt/open-duck/platform/api/requirements.txt
# 3. 数据目录权限不对 → sudo chown -R open-duck-api:open-duck /srv/open-duck
```

### 容器启动失败

```bash
# 查看容器日志
docker logs $(docker ps -a --filter label=open-duck.managed=true --format '{{.ID}}' | head -1)

# 常见原因:
# 1. 镜像未拉取 → docker pull <IMAGE>
# 2. GPU 不可用 → nvidia-smi, docker run --rm --gpus all ...
# 3. 输出目录权限 → sudo chmod 2770 /srv/open-duck/tasks
```

### SSH 隧道断开

```bash
# 重新建立隧道
ssh -L 8000:127.0.0.1:8000 "ubuntu@<CVM_IP>"

# 如果端口被占用
# Windows: netstat -ano | findstr :8000
# 然后 taskkill /PID <PID> /F
```
