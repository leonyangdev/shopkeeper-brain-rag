# 常用开发命令。
# 之所以用 Makefile 收口：命令写在这里可以被 .vscode/tasks.json 直接复用，
# 也避免 README 与脚本里各写一份导致不一致。

.DEFAULT_GOAL := help
.PHONY: help install infra-up infra-down infra-logs models verify-ids test test-all lint format check ingest query eval-retrieval api frontend-install frontend frontend-check docs-dev docs-build clean

help: ## 列出可用命令
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-16s\033[0m %s\n", $$1, $$2}'

install: ## 安装依赖
	uv sync

infra-up: ## 启动全部容器（Milvus + etcd + minio + Attu + 文档站）
	docker compose -f docker-compose.infra.yml up -d

infra-down: ## 停止全部容器
	docker compose -f docker-compose.infra.yml down

infra-logs: ## 跟踪基础设施日志
	docker compose -f docker-compose.infra.yml logs -f --tail=100

models: ## 校验本地 BGE 模型
	uv run python scripts/check_models.py

verify-ids: ## 校验文档 ID 算法与评测集一致
	uv run python scripts/verify_eval_doc_ids.py

test: ## 运行测试（不含需要外部服务的集成测试）
	uv run pytest -q -m "not integration"

test-all: ## 运行全部测试
	uv run pytest -q

lint: ## 代码检查
	uv run ruff check src tests scripts

format: ## 代码格式化
	uv run ruff format src tests scripts

check: format lint test ## 提交前自检（格式化 + 检查 + 测试）

ingest: ## 索引语料（阶段 1 提供）
	uv run python scripts/ingest.py

query: ## 命令行问答（阶段 2 提供）
	uv run python scripts/query.py

eval-retrieval: ## 检索指标评测（阶段 2 提供）
	uv run python scripts/eval_retrieval.py

api: ## 启动后端 API（阶段 4 提供，Swagger 在 /docs）
	uv run uvicorn shopkeeper_brain.api.app:app --reload --host 0.0.0.0 --port 8000

frontend-install: ## 安装前端依赖（阶段 4 提供）
	cd frontend && npm install

frontend: ## 启动前端开发服务器（阶段 4 提供）
	cd frontend && npm run dev

frontend-check: ## 前端类型检查与生产构建
	cd frontend && npm run typecheck && npm run build

docs-dev: ## 本地启动文档站（需先停掉容器里的 docs）
	cd docs && pnpm run docs:dev

docs-build: ## 构建文档站
	cd docs && pnpm run docs:build

clean: ## 清理缓存
	rm -rf .pytest_cache .ruff_cache
	find . -type d -name __pycache__ -not -path "./.venv/*" -exec rm -rf {} +