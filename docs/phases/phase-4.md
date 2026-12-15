# 阶段 4 · API 服务与前端联调

阶段 4 把阶段 2~3 的检索与生成能力暴露成可被浏览器消费的 HTTP 服务，并交付一个真实可用的前端。它不新增检索算法，重点是三条工程边界：

1. **HTTP 契约**：统一的成功/错误响应结构、Swagger 文档、请求追踪。
2. **流式协议**：后端直接输出 AI SDK UI Message Stream Protocol（SSE），前端 `useChat` 零适配消费。
3. **文档生命周期**：上传 → 异步索引 → 状态轮询 → 删除，前端可完整操作知识库。

## 1. 交付物

### 后端 `src/shopkeeper_brain/api/`

| 文件 | 职责 |
|---|---|
| `app.py` | FastAPI 工厂、CORS、中间件、路由挂载、OpenAPI 分组 |
| `deps.py` | 组合根与进程级单例，按请求构造 `RAGPipeline` |
| `errors.py` | 统一错误体 `{code, message, trace_id}` 与异常映射 |
| `middleware.py` | 纯 ASGI 请求日志与 `trace_id` 注入 |
| `schemas.py` | 请求/响应 Pydantic 模型（Swagger 契约） |
| `document_service.py` | 上传落盘、去重、后台索引任务、列表/删除 |
| `routers/health.py` | 健康检查（不加载模型） |
| `routers/documents.py` | 上传、分页列表、详情、删除 |
| `routers/chat.py` | SSE 流式问答 |
| `routers/retrieve.py` | 调试题库、检索明细和按阶段返回的事件流 |
| `stream/protocol.py` | AI SDK 帧编码 |
| `stream/adapter.py` | 事件流 → 帧序列、阻塞调用线程泵 |

### 前端 `frontend/`

| 路由 | 页面 | 关键能力 |
|---|---|---|
| `/` | 对话 | 流式答案、检索过程、结构化引用、停止生成 |
| `/documents` | 文档管理 | 上传 PDF、轮询索引进度、搜索、删除、重复提示 |
| `/debug` | 检索调试 | 80 题分类选择、16 个消融开关、分路召回、最终上下文、耗时与指纹 |
| `/metrics` | 指标报告 | 80 题消融趋势、分维度 Recall、证据完整率与延迟 |

## 2. 接口一览

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/health` | 依赖状态、开关快照、配置指纹 |
| `POST` | `/api/v1/documents/upload` | 上传 PDF，返回 `doc_id` 与 `job_id` |
| `GET` | `/api/v1/documents` | 分页列表，支持文件名/型号/doc_id 搜索 |
| `GET` | `/api/v1/documents/{doc_id}` | 文档详情（前端轮询索引状态） |
| `DELETE` | `/api/v1/documents/{doc_id}` | 物理删除文档及全部切片 |
| `POST` | `/api/v1/chat` | SSE 流式问答 |
| `GET` | `/api/v1/retrieve/questions` | 题号、题面、题型和开发集或测试集标记 |
| `POST` | `/api/v1/retrieve` | 检索调试，支持请求级消融覆盖 |
| `POST` | `/api/v1/retrieve/stream` | 调试页按阶段展示召回、精排、上下文与可选的生成结果 |
| `GET` | `/api/v1/metrics` | 聚合 `data/eval/reports/` 下的消融报告，供 `/metrics` 页面使用 |

Swagger：`http://localhost:8000/docs`，ReDoc：`http://localhost:8000/redoc`。

### 统一响应结构

成功：

```json
{
  "code": "OK",
  "message": "success",
  "data": {},
  "trace_id": "a1b2c3d4"
}
```

失败：

```json
{
  "code": "DUPLICATE_DOCUMENT",
  "message": "该文档已存在（doc_id=...，2592 个切片）。如需重新索引，请先删除原文档。",
  "trace_id": "a1b2c3d4"
}
```

`trace_id` 同时写入响应头 `X-Trace-Id`，前端出错时展示它，服务端日志可按它检索。

## 3. AI SDK 流式协议

### 帧顺序

```text
start
reasoning-start / reasoning-delta / reasoning-end
data-retrieval-trace
text-start
text-delta × N
text-end
data-answer
data-citations
finish
[DONE]
```

| 帧 | 作用 |
|---|---|
| `start` | 声明助手消息 ID |
| `reasoning-*` | 展示「检索了多少条、送进生成多少条」 |
| `data-retrieval-trace` | 结构化检索轨迹（分路条数、上下文） |
| `text-*` | 逐段答案 |
| `data-answer` | 完整答案、拒答状态、引用列表 |
| `data-citations` | 前端 `Sources` 组件直接消费的引用 |
| `finish` | 结束原因 |
| `[DONE]` | SSE 终止 |

### 为什么需要线程泵

BGE-M3 编码、Milvus 查询、litellm 流式读取都是同步阻塞调用。若在 async 生成器里直接 `for` 循环，会卡住整个事件循环，其他请求全部排队。

`api/stream/adapter.py` 用「生产者线程 + asyncio 队列」把阻塞逻辑隔离出去：

- 生产者线程消费 `RAGPipeline.stream_answer` 的同步事件；
- 事件循环只负责从队列取出事件并编码成 SSE 帧；
- 客户端点击停止时，`finally` 设置 stop 事件，生产者在下一次循环退出，避免继续消耗 token。

### 与前端 `useChat` 的对接

前端使用 `DefaultChatTransport` 直接指向 `/api/v1/chat`：

```ts
const transport = new DefaultChatTransport({
  api: `${API_BASE}/api/v1/chat`,
});
const { messages, sendMessage, status, stop } = useChat({ transport });
```

无需手写 SSE 解析。后端返回的 `data-citations` 会出现在 `message.parts` 中，前端按 `part.type` 分支渲染。

## 4. 文档上传与异步索引

上传接口只做三件事：落盘、去重判断、入队。索引在后台单线程串行执行。

```text
POST /api/v1/documents/upload
  → 校验 PDF 头与大小
  → 计算 file_hash，落盘到 data/uploads/{file_hash}/
  → parser.inspect 计算 doc_id
  → 向量库已存在同 doc_id？→ 409 DUPLICATE_DOCUMENT
  → 创建 job，提交后台索引
  ← 200 {doc_id, job_id, status: "queued"}
```

前端轮询 `GET /api/v1/documents/{doc_id}`，状态依次为：

```text
queued → indexing → active
                 ↘ failed
```

设计取舍：

- **不阻塞到索引完成**：MinerU + OCR + 图片描述可能需要数分钟，HTTP 连接等不起。
- **索引任务单线程**：BGE-M3 与视觉模型都是重资源，并发只会互相抢内存。
- **任务状态是进程内内存**：阶段 4 是单实例演示，重启后队列丢失可接受。任务持久化属于容器化与多副本阶段。
- **去重用 doc_id 而不是文件名**：同一份手册可能以多个型号名发布，文件名不同但内容相同，应提示重复而不是静默合并。

## 5. 检索调试页

打开 [`/debug`](http://localhost:3000/debug) 后，既可以直接输入问题，也可以点「从题库选择」。默认题库共 80 题，选中前可看到每题的题号、题型、所属题集和完整题面。题型按钮会显示当前题集和搜索条件下的命中数。

| 题型 | 单跳事实 | 多跳推理 | 型号 / 故障码 | 表格与图片 | 超出范围 |
|---|---:|---:|---:|---:|---:|
| 题数 | 32 | 16 | 12 | 8 | 12 |

选题后点击「执行检索」，页面通过 `POST /api/v1/retrieve/stream` 逐步点亮节点。主线始终从左向右，只有并行召回共享一列。图谱召回参与候选竞争，后面的图谱增强为已选上下文补充关系链。点开节点可以检查中间结果，具体示例见[调试页怎样追踪图谱候选](/source/api-stream#_4-5-调试页怎样追踪图谱候选)。

脚本只需要一次性读取结果时，可使用 `POST /api/v1/retrieve`。返回内容包括

- `recall`：每一路召回的原始结果（含 rank 与 score）；
- `ranked_chunk_ids`：融合/精排后的完整候选顺序；
- `contexts`：真正送进 Prompt 的上下文；
- `ablation` 与 `config_fingerprint`：本次运行的开关快照；
- `elapsed_ms`：检索耗时。

页面从 `/health` 读取服务端开关，再应用当前浏览器保存的偏好。右上角「消融开关」可调整检索策略与自修正参数。关闭「生成答案」只跳过最终生成，查询改写、HyDE 和自修正仍可能调用 LLM。

前端开发时，在 `frontend/` 下用 Node.js 22.6 及以上版本运行 `npm test`。测试覆盖 128 种布局组合、桌面与窄屏视口和重试进度，不依赖后端或模型。

### 5.1 指标报告页

`/metrics` 读取 `GET /api/v1/metrics`，不重新跑评测，只聚合 `data/eval/reports/` 下已经落盘的报告。页面展示：

- A~I 的 Recall@1/3/5、MRR、HitRate 与 P95 趋势；
- 分维度 Recall@5 热力图；
- 当前聚焦步骤的完整开关快照与 `config_fingerprint`；
- 阶段 5.1 新增的「证据完整率@5」卡片。

新增报告只要放进 `data/eval/reports/` 并在 `evaluation/dashboard.py` 的 `_STEPS` 里登记，前端无需改动。阶段 5.1 的 H/I 两步就是这样接入的，详见[阶段 5.1](/phases/phase-5-evidence)。

## 6. 启动方式

```bash
# 1. 基础设施
make infra-up

# 2. 后端（Swagger: http://localhost:8000/docs）
make api

# 3. 前端（http://localhost:3000）
make frontend-install   # 首次
make frontend
```

VS Code 中使用「▶ 一键启动全栈（开发）」可并行启动三者；「■ 停止全部服务」依次停止。

## 7. 验收结果

| 验收项 | 结果 |
|---|---|
| Swagger `/docs`、ReDoc 可访问 | 通过 |
| 上传 → 索引 → 提问 → 流式 → 引用完整闭环 | 通过（真实 Milvus + 本地模型 + LLM） |
| SSE 可中途停止 | 通过 |
| `useChat` 直接消费后端流 | 通过 |
| 引用展示文件名 + 页码 | 通过 |
| 重复上传明确提示 | 通过（409 + `trace_id`） |
| 统一错误结构 | 通过（4xx/5xx 全部为 `{code, message, trace_id}`） |
| 前端 `npm run typecheck` | 通过 |
| 前端 `npm run build` | 通过 |
| 后端 `uv run ruff check src tests` | 通过 |
| 后端 `uv run pytest -q` | 301 passed（含集成测试） |
| 检索指标无回归 | D 配置（稀疏 + 精排）Recall@5 **68.38%**（68 题口径），与阶段 3 一致 |

## 8. 本地排障

### Milvus 连接失败但容器是健康的

如果终端配置了 `http_proxy` / `all_proxy` 而代理进程没有启动，gRPC 会把
`localhost:19530` 也交给代理，报：

```text
Fail connecting to server on localhost:19530, illegal connection params or server unavailable
```

两种处理方式：

```bash
# 临时取消代理（只对当前命令生效）
env -u http_proxy -u https_proxy -u all_proxy uv run pytest tests/integration -q

# 或让 gRPC 对本地地址直连
no_grpc_proxy=localhost,127.0.0.1,::1 make api
```

### 问答流返回 `LLM 流式调用失败 ... Connection refused`

与上一条同源：httpx 会把 `https://api.deepseek.com/v1` 的请求也交给未启动的
本机代理。`LLM_BYPASS_PROXY=true`（默认）会把 LLM 域名加入进程级
`NO_PROXY`，让模型请求直连；如果你的网络必须经代理访问模型服务，
把它设为 `false`。

### SSE 在 nginx 后变成整段返回

确认反代关闭了缓冲：

```nginx
proxy_buffering off;
proxy_cache off;
```

后端已经发送 `X-Accel-Buffering: no`，但部分自建网关不识别该头。

## 9. 已知限制

- **索引进度不持久**：进程重启后正在索引的任务丢失，需要重新上传。
- **上传接口一次性读入内存**：当前限制 100 MB，对说明书场景足够；超大文件应改为分片上传。
- **列表聚合在客户端完成**：Milvus 没有文档表，`list_documents` 拉取全部切片后按 `doc_id` 分组。数万条以内可接受，百万级需要独立文档表。
- **SSE 错误只能以帧表达**：流开始后的失败无法再改 HTTP 状态码，通过 `type: "error"` 帧 + `errorText` 告知前端。
- **多轮对话暂不记忆**：后端只取最后一条用户消息，历史消息不参与检索与生成。会话记忆与追问改写属于阶段 6 的自修正闭环。
- **单实例假设**：任务队列、trace 上下文都在进程内，水平扩容前需要引入外部队列与共享状态。
