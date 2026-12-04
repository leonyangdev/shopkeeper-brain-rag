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

三个服务都显示 `healthy` 即可继续。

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