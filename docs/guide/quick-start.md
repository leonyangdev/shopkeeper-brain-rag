# 快速启动

两条路，任选其一：

- **一键启动** —— 日常开发用，一条命令拉起全部服务
- **手动逐项启动** —— 只想跑某一环、或某一步报错需要单独排查时用

无论走哪条路，下面的「前置准备」都要先做一遍。

## 前置准备

### 1. 安装依赖

```bash
uv sync                              # 后端依赖（含 uv.lock 锁定的版本）
```

文档站的依赖装在容器里，走一键启动时不需要本地 `pnpm install`。只有想在宿主机直接跑 `pnpm run docs:dev` 时才需要装一次：

```bash
cd docs && pnpm install && cd ..
```

### 2. 准备配置

```bash
cp .env.example .env
```

`.env` 里必须确认两项：

| 变量 | 说明 |
|---|---|
| `HF_HOME` | 指向本地 HuggingFace 缓存目录，BGE 模型从这里加载 |
| `LLM_API_KEY` | 模型服务密钥，阶段 6 生成答案时才用到 |

### 3. 校验本地模型

```bash
uv run python scripts/check_models.py
```

确认三件事：BGE-M3 能同时输出 1024 维稠密向量与稀疏权重、重排序模型能区分相关与无关段落、模型加载全程不联网。

这一步失败说明 `HF_HOME` 指错了，后面所有检索都会跟着失败，先修它。

## 方式一：一键启动

### VS Code

按 `Cmd+Shift+B`，或 `Cmd+Shift+P` → `Tasks: Run Task` → **「▶ 一键启动全栈（开发）」**。

各服务的输出分在独立终端面板里，互不干扰。要停止按 `Cmd+Shift+P` → **「■ 停止全部服务」**。

> **当前阶段说明**：阶段 0 已完成，仓库里还没有 `api/` 与 `frontend/`，一键启动拉起的是**全部容器**（Milvus、etcd、minio、Attu、文档站）。后端在阶段 4、前端在阶段 8 完成后，把它们加进该任务的 `dependsOn` 即可。

### 命令行

```bash
docker compose -f docker-compose.infra.yml up -d    # 全部服务，含文档站
```

等价于 `make infra-up`。启动后打开 <http://localhost:5173> 就是本站。

## 方式二：手动逐项启动

分四个终端，需要哪个开哪个。

### 终端 1 · 基础设施

```bash
docker compose -f docker-compose.infra.yml up -d
```

首次启动 Milvus 要初始化元数据，健康检查报红约 90 秒属正常。等待就绪：

```bash
docker compose -f docker-compose.infra.yml ps
```

`etcd`、`minio`、`milvus` 三个显示 `healthy`、`attu` 显示 `Up` 即可继续（Attu 无健康检查）。

单个服务出问题时看它的日志：

```bash
docker compose -f docker-compose.infra.yml logs -f milvus
```

### 终端 2 · 后端 API

> 阶段 4 完成后可用，当前仓库还没有 `api/` 目录。

```bash
uv run uvicorn shopkeeper_brain.api.app:app --reload --host 0.0.0.0 --port 8000
```

启动成功后访问 <http://localhost:8000/docs> 查看 Swagger。

### 终端 3 · 前端

> 阶段 8 完成后可用，当前仓库还没有 `frontend/` 目录。

```bash
cd frontend && npm run dev
```

### 终端 4 · 文档站

一键启动已把文档站放进容器，通常不需要这一步。只有在宿主机直接跑、想用热更新调试 `.vitepress/config.mts` 时才需要：

```bash
docker compose -f docker-compose.infra.yml stop docs   # 先让出 5173 端口
make docs-dev                                          # 前台运行，Ctrl+C 停止
```

容器与本地两种方式都占 5173，忘记停容器会报 `EADDRINUSE`。

## 端口占用

同时开全部服务时用到的端口，冲突时按这张表排查：

| 端口 | 服务 | 说明 |
|---:|---|---|
| 19530 | Milvus | gRPC（pymilvus）与 REST（Attu）共用 |
| 9091 | Milvus | 健康检查与指标 |
| 9001 | MinIO | 对象存储控制台 |
| 8001 | Attu | Milvus Web 管理界面 |
| 8000 | 后端 API | 阶段 4 起 |
| 3000 | 前端 | 阶段 8 起 |
| 5173 | 文档站 | VitePress |

## Attu 管理界面

<http://localhost:8001> 可以直接看 collection 结构、执行检索、核对入库结果，不用写代码。

**Milvus 连接已预置**，不需要手填地址。Attu 启动时读取 `MILVUS_ADDRESS` 并写入一条名为 `local-milvus` 的默认连接，日志中会打印：

```text
[seed] Default connection created: local-milvus → milvus:19530/default
```

首次访问只需创建 Attu 自身的管理员账号并登录。这个账号与 Milvus 鉴权无关 —— 本地 Milvus 未开启鉴权，所以不需要填 Milvus 用户名密码。账号请自己记牢。

## 验证环境是否正常

```bash
uv run pytest -q                    # 单元测试（日志默认实时输出）
uv run python scripts/check_milvus.py      # Milvus 连通性与稀疏向量支持
uv run python scripts/verify_eval_doc_ids.py   # 文档 ID 与评测集是否对齐
```

三个都通过，说明本地环境与阶段 0 的验收结果一致，可以进入阶段 1。

## 下一步

- 想理解设计取舍：[架构总览](/architecture/overview)
- 想读代码：[推荐阅读顺序](/source/reading-path)