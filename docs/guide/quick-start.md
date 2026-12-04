# 快速启动

从零到跑通，按顺序执行即可。

## 1. 安装依赖

```bash
uv sync
```

## 2. 准备配置

```bash
cp .env.example .env
```

检查 `.env` 中两项：

- `HF_HOME` 指向你本地的 HuggingFace 缓存目录
- `LLM_API_KEY` 填入你的模型服务密钥

## 3. 启动基础设施

```bash
docker compose -f docker-compose.infra.yml up -d
```

首次启动 Milvus 需要初始化元数据，健康检查会报红约 90 秒，属正常现象。等待就绪：

```bash
docker compose -f docker-compose.infra.yml ps
```

三个服务都显示 `healthy`、Attu 显示 `Up` 即可继续（Attu 无健康检查）。

### Attu 管理界面

浏览器打开 <http://localhost:8001> 可直接查看 collection、执行检索、核对入库结果。

**Milvus 连接已预置**，不需要手填地址。Attu 启动时读取 `MILVUS_ADDRESS` 并写入一条名为 `local-milvus` 的默认连接，日志中会打印：

```text
[seed] Default connection created: local-milvus → milvus:19530/default
```

首次访问只需创建 Attu 自身的管理员账号并登录。这个账号与 Milvus 鉴权无关 —— 本地 Milvus 未开启鉴权，所以不需要填 Milvus 用户名密码。账号请自己记牢。

## 4. 校验本地模型

```bash
uv run python scripts/check_models.py
```

这个脚本会确认 BGE-M3 能同时输出稠密与稀疏向量，并且重排序模型能正确区分相关与无关段落。

## 5. 跑测试

```bash
uv run pytest -q
```

## 6. 打开文档站

```bash
cd docs && pnpm install && pnpm run docs:dev
```

## VS Code 一键运行

按 `Cmd+Shift+P` → `Tasks: Run Task` → 选择「▶ 一键启动全栈（开发）」，
会并行拉起基础设施、后端与前端。

调试按 `F5`，可选配置包括后端服务、建库脚本、问答脚本与评测脚本。

## 下一步

- 想理解设计取舍：[架构总览](/architecture/overview)
- 想读代码：[推荐阅读顺序](/source/reading-path)