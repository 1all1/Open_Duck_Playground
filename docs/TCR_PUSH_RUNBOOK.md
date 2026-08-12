# Open Duck Golden 镜像 → TCR 企业版 推送操作手册

## 0. 现状（2026-08-12 确诊）

本开发机（WorkBuddy 沙箱主机）**出网为白名单制**，仅放行少数腾讯云主机：
- 可达：`tcr.tencentcloudapi.com`（TCR 控制面）、`cos.ap-guangzhou.myqcloud.com`、COS 广州 bucket、`pypi.org`、`ccr.ccs.tencentyun.com`（个人版 registry）
- **不可达**：`duckrltcr.tencentcloudcr.com`（企业版 registry 数据面，IP `81.71.249.132:443`）、TKE 集群 API Server（`43.140.151.238:443`）

因此：
- 从本机 `docker push` 企业版实例 → 失败（`context deadline exceeded`，数据面被防火墙隔离）
- 从本机 `kubectl` 调度 Pod 代推 → 失败（API Server 也不可达）
- TCR 无「从 COS 导入」公开 API（官方 SDK `tencentcloud-sdk-python-tcr` 3.1.112 不含 `CreateImageImportJob`；控制台导入读 TCR 自身后端桶，非任意用户桶）

**结论**：镜像必须从「能访问企业版 registry 数据面」的机器推送（你的笔记本/有公网出口的 CVM/TKE 节点）。

## 1. 镜像产物（已在本机就绪）

- 本地镜像：`open-duck-train-golden:local`（digest `sha256:9bbcdd5…`，OCI 格式）
- 离线 tar：`F:/docker_save/golden.tar`（约 6.7 GB，已校验为合法 `docker save` OCI tar）
- COS 中转（本机已上传，需等待完成）：
  `cos://duck-rl-gz-1258349332/open-duck-train-golden_v1.0/golden.tar`

## 2. 方案 A：你在本机（有公网出口）直接推送

适用于：你的笔记本/台式机可以正常访问 `duckrltcr.tencentcloudcr.com`。

```bash
# 1) 取镜像（二选一）
#  a) 若镜像已在本机 docker：
#     IMAGE=open-duck-train-golden:local
#  b) 若从 COS 中转拉取（在能访问 COS 且能访问 registry 的机器上）：
#     coscli cp cos://duck-rl-gz-1258349332/open-duck-train-golden_v1.0/golden.tar ./golden.tar
#     docker load -i golden.tar
#     IMAGE=open-duck-train-golden:local

# 2) 打 tag
docker tag $IMAGE duckrltcr.tencentcloudcr.com/open-duck/open-duck-train-golden_v1.0:latest

# 3) 登录（用户名固定为腾讯云主账号 UIN；密码用控制台“登录指令”里的临时/长期令牌）
docker login duckrltcr.tencentcloudcr.com --username 100051294576 --password <你的令牌>

# 4) 推送
docker push duckrltcr.tencentcloudcr.com/open-duck/open-duck-train-golden_v1.0:latest
```

> 临时令牌有效期 1 小时，过期请在 TCR 控制台「访问凭证」重新生成，或用「长期访问凭证」。

## 3. 方案 B：在广州开一台 CVM 做中转推送（推荐，最快）

CVM 在 `ap-guangzhou`，与企业版 registry 同地域，公网可直连 registry；CVM 也能直连 COS 拉取 tar。

1. 广州地域开一台按量 CVM（2C4G 即可，系统盘 50G+，绑公网 IP）。
2. 安装 docker + coscli（或 coscmd）：
   ```bash
   # docker
   sudo apt-get update && sudo apt-get install -y docker.io
   # coscli（腾讯云 COS 命令行）
   # 见 https://cloud.tencent.com/document/product/436/71356
   ```
3. 拉取 tar 并推送：
   ```bash
   coscli cp cos://duck-rl-gz-1258349332/open-duck-train-golden_v1.0/golden.tar ./golden.tar
   docker load -i golden.tar
   docker tag open-duck-train-golden:local duckrltcr.tencentcloudcr.com/open-duck/open-duck-train-golden_v1.0:latest
   docker login duckrltcr.tencentcloudcr.com --username 100051294576 --password <令牌>
   docker push duckrltcr.tencentcloudcr.com/open-duck/open-duck-train-golden_v1.0:latest
   ```
4. 推送完成后销毁 CVM（按量，避免闲置计费）。

## 4. 方案 C：TKE 集群内 Pod 代推（需集群 API 可达）

若本机未来能访问 TKE API Server，可在集群内起一个带 `skopeo` 的 Pod：
- Pod 从 COS 下载 `golden.tar`
- `skopeo copy docker-archive:golden.tar docker://duckrltcr.tencentcloudcr.com/open-duck/open-duck-train-golden_v1.0:latest`
- 用 `docker-archive` 免去 Pod 内 docker daemon

（当前本机无法 `kubectl` 连 API Server，故暂不可用。）

## 5. 推送后校验（本机可跑，控制面可达）

```bash
PYTHONPATH=/path/to/tcrsdk python - <<'PY'
from tencentcloud.common import credential
from tencentcloud.tcr.v20190924 import tcr_client, models
cred = credential.Credential("SECRET_ID", "SECRET_KEY")
cli = tcr_client.TcrClient(cred, "ap-guangzhou")
req = models.DescribeImagesRequest()
req.RegistryId = "tcr-faior21j"
req.NamespaceName = "open-duck"
req.RepositoryName = "open-duck-train-golden_v1.0"
resp = cli.DescribeImages(req)
print([(i.ImageVersion, i.Size) for i in resp.ImageInfos])
PY
```

## 6. 安全提示

- 企业版实例公网端点已开启（`ManageExternalEndpoint` Create），`EnableAnonymous=true`。**不推送时建议关闭公网端点并关闭匿名拉取**，仅保留内网/VPC 访问。
- 临时登录令牌 1 小时有效，勿外泄。
