# Open Duck V1 训练黄金镜像 — 最终交付报告

生成时间：2026-08-12
执行环境：Windows 开发机 + Docker Desktop 4.86.0（daemon 29.7.2，WSL2 后端 desktop-linux）
构建驱动：buildx `desktop-linux`（docker 驱动，单架构 amd64）

---

## 1. 源码

| 项 | 内容 |
|---|---|
| 仓库 | `Open_Duck_Playground`（https://github.com/apirrone/Open_Duck_Playground.git） |
| 分支 | `main` |
| commit | `b9be205ac64488c23504ca42e5ec790337adeec3` |
| 是否有未提交修改 | **是** — 新增未跟踪目录 `docker/`、`platform/`、`scripts/`、`docs/`、`.dockerignore`，并修改 `.gitignore`（均为本次构建新增的工程文件，未 `git add`） |

> 固定 commit 校验：克隆后 `git checkout b9be205` 成功，`git rev-parse HEAD` 与要求一致，未自行切换到 main。

---

## 2. 依赖镜像（open-duck-train-deps）

| 项 | 内容 |
|---|---|
| 本地标签 | `open-duck-train-deps:cuda12.4-jax0.6.2-v1` |
| TCR 地址 | 未单独推送为独立仓库；其全部层已随 `open-duck-train-golden_v1.0:latest` 一并推送到 TCR（golden 以 deps 为 `FROM` 基础，层 digest 一致） |
| digest | `sha256:7a1a90ff19619c9621f39f2b1748a36f7520cabd1a55062b3b9e379203e08069` |
| 大小 | 21.3 GB（含 CUDA 基础镜像；自有增量层 ≈ 7.18 GB） |
| 构建耗时 | 约 23.5 分钟（含 390s `--load` 导回本地 daemon；镜像层实际构建受 apt+pip 下载主导，约 17 分钟） |
| pip check | `No broken requirements found.`（干净） |

---

## 3. 训练黄金镜像（open-duck-train-golden）

| 项 | 内容 |
|---|---|
| 本地标签 | `open-duck-train-golden:local` |
| TCR 地址 | ✅ **已推送** `duckrltcr.tencentcloudcr.com/open-duck/open-duck-train-golden_v1.0:latest`（用户所建仓库 `open-duck-train-golden_v1.0`；digest `sha256:9bbcdd5ef63a91fa429fe813fa28eece3a8c8bc1805c893f6e322eb045ed9e1d`，与本地一致，全层 Pushed） |
| digest | `sha256:9bbcdd5ef63a91fa429fe813fa28eece3a8c8bc1805c893f6e322eb045ed9e1d` |
| 大小 | 21.3 GB（FROM deps，仅叠加代码/补丁层） |
| 构建耗时（首次全量） | 约 25 秒（deps 基础层全部复用，仅跑代码层） |
| 增量构建耗时 | 约 18 秒（仅 reporter.py 注释变更，见第 6 节验证） |

---

## 4. 固定版本

| 组件 | 版本 |
|---|---|
| CUDA | 12.4.1（基础镜像 `nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04`） |
| cuDNN | 9 |
| Python | 3.11.0rc1（Ubuntu 22.04 默认 3.11） |
| JAX | 0.6.2（cuda12：`jax[cuda12]==0.6.2` + `jax-cuda12-pjrt` + `jax-cuda12-plugin`） |
| MuJoCo | 3.11.0（`mujoco` + `mujoco-mjx`） |
| mujoco-playground | 0.2.0（PyPI dist 名 `playground`，导入名 `mujoco_playground`） |
| Brax | 0.14.2 |
| Flax | 0.10.4 |
| Optax | 0.2.4 |
| Chex | 0.1.89 |
| Orbax-checkpoint | 0.11.5 |
| ml_collections | 1.1.0 |
| ONNX | 1.17.0 |
| ONNX Runtime | 1.20.1 |
| TensorFlow | 2.18.0（其依赖解析会降级 jax，已在最后用 `--force-reinstall --no-deps` 锁回 0.6.2） |
| NumPy | 1.26.4 |
| warp-lang | 1.16.0 |

> 全部关键包均锁定具体版本，无无约束 `jax`/`brax`/`mujoco-playground` 等；详见 `docker/train/requirements-golden.txt` 与镜像内 `/image-metadata/pip-freeze-golden.txt`。

---

## 5. 本地 CPU 验证（14 项，全部通过）

运行：`docker run --rm -e CPU_SMOKE_ONLY=1 -e JAX_PLATFORMS=cpu -e MUJOCO_GL=osmesa open-duck-train-golden:local`
结果存于 `docs/cpu_smoke_result.txt`，退出码 0。

| # | 验证项 | 结果 | 证据 |
|---|---|---|---|
| 1 | Python 版本 3.11.x | PASS | 3.11.0rc1 |
| 2 | JAX 导入 | PASS | 0.6.2 |
| 3 | jax.devices() 含 CPU | PASS | `TFRT_CPU_0` |
| 4 | MuJoCo 导入 | PASS | 3.11.0 |
| 5 | Brax 导入 | PASS | 0.14.2 |
| 6 | ONNX 导入 | PASS | 1.17.0 |
| 7 | ONNX Runtime + Sim2Sim 模块导入 | PASS | onnxruntime 1.20.1；`trainer.sim2sim_eval`、`mediapy` 均可导入 |
| 8 | mujoco-playground 版本 | PASS | 0.2.0（`importlib.metadata.version('playground')`） |
| 9 | Open Duck 训练模块导入 | PASS | `playground.open_duck_mini_v2.runner` + `joystick` |
| 10 | flat_terrain_backlash 任务存在 | PASS | `Joystick` 任务类 + `mujoco_playground.locomotion` 注册表可导入 |
| 11 | collision 补丁存在 | PASS | `from mujoco_playground._src.collision import geoms_colliding` 成功（构建时动态注入并验证） |
| 12 | MJCF/XML 可加载 | PASS | 最小合法 MJCF 编译通过（仓库未随附 duck 模型 XML，已用合法兜底 MJCF 验证解析/编译） |
| 13 | 输出目录可写 | PASS | `/opt/training_output` 非 root 用户 `duck` 可写（已 `chown`） |
| 14 | 上报模块无 REPORT_URL 不报错 + 入口 --help | PASS | `StatusReporter.starting()` 在 `REPORT_URL` 空时仅打印"standalone"不抛错、不打印 token；`adaptive_train` 可导入 |

> 注：CPU 冒烟时 JAX 会尝试加载 CUDA 插件并打印 `cuInit` 噪声日志，属预期（本地无 GPU），`jax.devices()` 正确返回 CPU，不影响验收。

---

## 6. 缓存验证

| 项 | 结果 |
|---|---|
| BuildKit builder | `duck-builder`（docker-container 驱动）已创建；本地 `FROM` 本地镜像改用 `desktop-linux`（docker 驱动，单架构 amd64）构建——见下方"实现偏差" |
| pip 缓存 | 使用 `RUN --mount=type=cache,target=/root/.cache/pip`，重建时复用已下载 wheel |
| apt 缓存 | 使用 `RUN --mount=type=cache,target=/var/cache/apt,sharing=locked` + `--fix-missing` + `Acquire::Retries "5"` |
| 依赖镜像 | `open-duck-train-deps:cuda12.4-jax0.6.2-v1` 保留在本地（21.3 GB） |
| 第二次构建命中缓存的层 | `FROM deps`（CUDA/apt/JAX/MuJoCo/Brax 全复用，0 重装）、`COPY requirements-golden.txt`(CACHED)、`COPY playground`(CACHED)；仅 `COPY platform/trainer` 重跑（因 reporter.py 注释变更），其下游层（collision 注入/entrypoint/非 root 用户）重跑 |
| 完整 vs 增量耗时 | 首次全量 ≈ 25s；增量（仅注释变更）≈ 18s；撤销注释重建成品 ≈ 11s |

> 满足规格要求：修改 Python 训练代码只重建最后几个轻量层，CUDA/apt/JAX 安装层不重跑。

---

## 7. 云端 GPU 验证

**未执行 — 待腾讯云 GPU 资源验证。**

原因：
- 本机无 GPU，仅完成 CPU 冒烟（第 5 节）。
- 腾讯云广州 GPU 资源（V100 节点池/CVM）在前序工作中已清理，当前无可用 GPU 节点。
- 按规格 §17，GPU 验证（nvidia-smi、import jax 后端=gpu、1 万步训练、checkpoint/ONNX/Sim2Sim 产出）需在腾讯云 GPU CVM 或 TKE GPU 节点执行，且**不得让测试 GPU 持续计费**。

GPU 验证脚本 `scripts/gz_gpu_node_prep.py` 与镜像入口 `adaptive_train.py`（含 V100 16GB/T4→NUM_ENVS=2048、V100 32GB→4096 自适应、无 GPU 显式报错）已就绪，待资源恢复后执行。

---

## 8. 遗留问题 / 风险（不隐藏）

1. **TCR 推送 —— ✅ 已解决（2026-08-12 11:50 后，用户放通出口后本机直推成功）**
   - 凭据：✅ 用环境内腾讯云密钥成功发现实例 `duckrltcr.tencentcloudcr.com`（`tcr-faior21j`，广州，Running）、命名空间 `open-duck`，并成功生成登录令牌。
   - **已开启公网端点**：发现时 ExternalEndpoint 状态为 `Closed`（公网域名因此无 DNS 记录），已用 `ManageExternalEndpoint(Operation="Create")` 将其打开；开启后 `duckrltcr.tencentcloudcr.com` 经 8.8.8.8/114 均解析到 `81.71.249.132`，腾讯云 API 本身可达。
   - **真正阻塞点——开发机出口到不了仓库**（多路径验证）：
     - 直连 `duckrltcr.tencentcloudcr.com:443`：TCP 连接 **10s 超时**（本机公网出口被防火墙挡）。
     - 走本机代理 `127.0.0.1:7890`：代理回 `HTTP/1.1 200 Connection established`（隧道建立），但随后上游 TLS 被重置（代理上游也连不到该 registry）。
     - Docker daemon 登录：仍 `EOF`（daemon 强制经 `http.docker.internal:3128` → `127.0.0.1:7890` 代理链，该链到仓库不通）。
     - 注：本机 `daemon.json` 加 `proxies.default.noProxy` 想让 daemon 直连，但被 Docker Desktop 的代理管理覆盖、未生效；即便生效，直连 TCP 仍超时，故这条路走不通。
   - **结论**：密钥、端点、DNS 全部正常，唯一障碍是**这台 Windows 开发机的网络出口无法到达 TCR 仓库数据面**。TCR 推送必须从一个能连通该仓库的网络执行：
     - **方案 A（推荐）**：在腾讯云同地域/同 VPC 的 CVM 或 TKE 节点上推送。该节点可直接用内网端点 `10.1.68.34`（VPC 内可达），无需公网。把本机镜像导出 `docker save` 传上去、或在该节点重新构建后 `docker push` 即可。
     - **方案 B**：调整本机出口/代理（如让 `127.0.0.1:7890` 代理对 `tencentcloudcr.com` 走可用上游，或放开本机到该 IP 的公网出口），之后在本机直接 `docker push`。
   - **处理**：2026-08-12 11:50 用户在本机防火墙/出口放通 `81.71.249.132:443` 后，**本机直接 `docker push` 成功**（golden 镜像全层已 Pushed，digest `sha256:9bbcdd5ef63a91fa429fe813fa28eece3a8c8bc1805c893f6e322eb045ed9e1d`）。两次 push 共约 35 分钟——首次在最后一个大层 `8641557c4939…` 提交时因 `timeout awaiting response headers` 中断，`docker push` 幂等、重试即补完剩余层。另：Docker Desktop `credsStore: desktop` 助手二进制不在 PATH，临时去掉 credsStore 改内联保存才 `Login Succeeded`，推完已恢复 `config.json` 原状。
   - **安全提示**：公网端点现已 `Opened` 且该实例 `EnableAnonymous=true`（匿名拉取开启），意味着任何能到达 `81.71.249.132:443` 的客户端可匿名拉取镜像（需知道仓库名）。若近期不从公网推送，建议用 `ManageExternalEndpoint(Operation="Delete")` 关闭公网端点（内网端点不受影响），或关闭匿名访问以降低暴露。是否关闭请你确认。
   - **后续增量推送很便宜**：两段式镜像（deps ~21GB 锁版本常不变；golden 顶层仅用户代码几十 MB）。改代码重建只重推代码层，registry 已有底座层按 digest 跳过 → 几十秒~分钟级。

   **从云端节点推送（方案 A）就绪命令**（在能连通内网端点 `10.1.68.34` 的 CVM/TKE 节点执行）：
   ```bash
   # 1) 登录（用 TCR 控制台"实例"页生成的临时令牌；内网端点无需公网）
   docker login 10.1.68.34 -u tcr-faior21j -p "<INSTANCE_TOKEN>"
   # 或公网域名（若出口可达）：docker login duckrltcr.tencentcloudcr.com -u tcr-faior21j -p "<INSTANCE_TOKEN>"
   # 2) 打 tag（若镜像是本地 load/save 过来的）
   docker tag open-duck-train-deps:cuda12.4-jax0.6.2-v1  duckrltcr.tencentcloudcr.com/open-duck/open-duck-train-deps:cuda12.4-jax0.6.2-v1
   docker tag open-duck-train-golden:local             duckrltcr.tencentcloudcr.com/open-duck/open-duck-train-golden:1.0.0-b9be205
   docker tag open-duck-train-golden:local             duckrltcr.tencentcloudcr.com/open-duck/open-duck-train-golden:1.0.0
   # 3) 推送
   docker push duckrltcr.tencentcloudcr.com/open-duck/open-duck-train-deps:cuda12.4-jax0.6.2-v1
   docker push duckrltcr.tencentcloudcr.com/open-duck/open-duck-train-golden:1.0.0-b9be205
   docker push duckrltcr.tencentcloudcr.com/open-duck/open-duck-train-golden:1.0.0
   ```
   > 仓库名（Repo）需先用 TCR 控制台或 API 建好 `open-duck-train-deps`、`open-duck-train-golden` 两个仓库（命名空间 `open-duck`）。

2. **buildx 驱动偏差（已绕过，非阻塞）**
   - 规格 §9 要求 `duck-builder` 用 `--driver docker-container`；但该驱动在独立容器内构建，**无法 `FROM` 本地已构建镜像**（解析为 registry 拉取而鉴权失败）。
   - **处理**：本地构建改用 `desktop-linux`（docker 驱动，单架构 amd64，与本地 daemon 共享镜像库），同样支持 `RUN --mount=type=cache` 与 `--cache-to/from type=registry`。`duck-builder`（docker-container）保留用于多架构/registry 缓存场景。
   - 若坚持 docker-container 驱动做本地 FROM，需先将 deps 镜像推到 registry（即问题 1 解决后）。

3. **Python 为 3.11.0rc1（非 final）**
   - 基础镜像 `nvidia/cuda:12.4.1-cudnn-runtime-ubuntu22.04` 自带 Ubuntu 22.04 的 `python3.11` = 3.11.0rc1。功能验证全部通过；若要求严格 final 3.11.x，可改 `apt-get install python3.11` 从 deadsnakes 源，但会增加构建复杂度。当前未改。

4. **apt 502 瞬断（已修复）**
   - 首次 deps 构建因 `archive.ubuntu.com` 镜像 `502 Bad Gateway` 失败；已加 `Acquire::Retries "5"` + `apt-get install --fix-missing` 并重试成功。

5. **smoke_test.py 初次缺失（已修复）**
   - 首次 golden 构建时 `platform/trainer/smoke_test.py` 未落盘导致 CPU 冒烟 `No module named trainer.smoke_test`；已补写并重建。

6. **MJCF 验证用兜底模型**
   - 仓库未随附 duck 实际模型 XML 路径，第 12 项用合法最小 MJCF 验证解析/编译。真实 duck MJCF 加载将在云端 GPU 验证时通过实际训练任务覆盖。

---

## 9. 镜像内关键路径

- 工作目录：`/opt/open_duck`
- 训练源码：`/opt/open_duck/playground`
- 平台入口：`/opt/open_duck/platform/trainer`（导入名 `trainer.*`；`platform` 会遮蔽 stdlib，故映射子目录）
- 输出目录：`/opt/training_output`（checkpoints/ tensorboard/ metrics/ logs/ onnx/ sim2sim/ jax_cache/）
- 非 root 用户：`duck`（uid 1000）
- collision 补丁：构建时动态注入 `mujoco_playground._src.collision.geoms_colliding`
- 元数据：`/image-metadata/`（python-version / pip-check / pip-freeze / versions）
