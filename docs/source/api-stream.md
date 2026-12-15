# API 与流式协议

阶段 4 把能力层包装成 HTTP 服务。本章按「一次请求怎么穿过 api/」的顺序读，重点看三处边界：组合根、错误归一、SSE 协议适配。

## 1. 模块地图

```text
api/
├── app.py                   # 应用工厂：CORS、中间件、路由、OpenAPI
├── deps.py                  # 组合根：装配 pipeline，管理进程级单例
├── errors.py                # 统一错误体与异常映射
├── middleware.py            # 纯 ASGI 请求日志与 trace_id
├── schemas.py               # Swagger 契约
├── serializers.py           # 领域对象 → 响应字典
├── document_service.py      # 上传、去重、后台索引、列表、删除
├── routers/
│   ├── health.py
│   ├── documents.py
│   ├── chat.py
│   └── retrieve.py
└── stream/
    ├── protocol.py          # 帧编码
    └── adapter.py           # 事件顺序 + 线程泵
```

推荐阅读顺序：

```text
app.py → deps.py → errors.py → routers/chat.py → stream/adapter.py → stream/protocol.py → document_service.py
```

## 2. 组合根为什么在 `deps.py`

分层规则要求「`api/` 只依赖抽象」，但运行时必须有人决定「用 BGE-M3 还是别的嵌入模型」「用 Milvus 还是别的存储」。这个决定权收拢在 `api/deps.py` 一处，地位等同于 `scripts/` 下的入口：

- 路由与服务模块只依赖 `ApiContainer` 暴露的方法；
- 具体实现的 import 全部集中在 `deps.py`；
- 测试可用 `FakeContainer` 替换，不加载任何模型。

`ApiContainer` 是惰性的：构造它不会连接 Milvus、不会加载模型、不会创建线程池。这样 Milvus 暂时不可用时 `/docs` 仍能打开，健康检查能如实报告依赖状态。

`RAGPipeline` 反而是每个请求新建的。它只持有组件引用，构造成本可以忽略；而 `AblationConfig` 是一次运行的不可变快照，检索调试页需要按请求覆盖开关，因此不能把 pipeline 做成全局单例。

## 3. 错误为什么必须归一

所有失败都返回同一结构：

```json
{"code": "DUPLICATE_DOCUMENT", "message": "该文档已存在……", "trace_id": "a1b2c3d4"}
```

实现分三层：

1. **能力层抛业务异常**：`ConfigError`、`StorageError`、`RetrievalError` 等，不关心 HTTP。
2. **`errors.py` 统一映射**：异常类型 → `(HTTP 状态码, 错误码)`，路由里不写 `try/except`。
3. **未知异常兜底**：返回 500 + `INTERNAL_ERROR`，堆栈只写日志，不返回客户端。

`trace_id` 由 `middleware.py` 在请求入口生成（或沿用上游 `X-Trace-Id` / `X-Request-Id`），写入日志上下文与响应头。用户报错时只需提供这个 ID。

## 4. SSE 协议适配

### 4.1 为什么用线程泵

检索与生成都是同步阻塞调用：

- BGE-M3 编码；
- Milvus 查询；
- litellm 流式读取。

如果在 async 生成器里直接 `for` 循环，会卡住整个事件循环。`stream/adapter.py` 的做法是：

```text
生产者线程：for event in pipeline.stream_answer(...) → 放入 asyncio 队列
事件循环：await queue.get() → 编码成 SSE 帧 → yield 给 Starlette
```

停止生成时，前端 `useChat` 的 `stop()` 会 abort fetch，Starlette 取消异步生成器，`finally` 设置 stop 事件，生产者线程在下一次循环退出。

### 4.2 帧顺序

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

字段名是 AI SDK 的外部契约，写错一个字段前端只会表现为「收不到消息」。因此这些细节全部隔离在 `protocol.py`，升级 AI SDK 时只改这一处。

### 4.3 为什么引用只能在最后发

拒答标记 `INSUFFICIENT_EVIDENCE` 可能被模型拆成多个 token，引用编号也可能被切成两段。因此：

- 文本增量只负责展示，不做拒答判断；
- 流结束后由 `AnswerFinished` 给出完整 `Answer`（含 `citations` 与 `status`）；
- API 层据此发 `data-answer` 与 `data-citations`。

前端不能用已经收到的片段自行拼接「最终答案」，否则会与服务端的引用编号不一致。

### 4.4 题库与检索请求如何隔离

调试页的「从题库选择」通过 `GET /api/v1/retrieve/questions` 读取 `EVAL_SET_PATH` 指向的 JSONL。接口复用 `load_eval_set`，按文件顺序将每题投影为四个字段。下面是开发集中的一条记录。

```json
{
  "id": "q001",
  "question": "在 CB304n 的管理页面，怎么把现在的配置另存成文件？",
  "dimension": "single_hop",
  "split": "dev"
}
```

`QuestionPicker` 在浏览器内按 `dimension`、`split`、题号和题面筛选。选中后仅把 `question` 交给输入框。参考答案、黄金文档与切片 ID 留在服务端，选题不会触发检索、调用生成模型或更新评测报告。题库文件缺失返回 404，内容无法解析返回 503，手工输入仍可使用。

### 4.5 调试页怎样追踪图谱候选

点击「执行检索」后，`POST /api/v1/retrieve/stream` 按阶段发送事件。在 `/debug` 的图谱召回或精排节点里可以查看同一段原文的名次。

`frontend/components/debug/flow-graph.ts` 用阶段分组同时计算进度和节点位置。串行阶段共用一条水平线，稠密、稀疏、图谱召回在同一列上下展开。自修正回边从最下方的分支外绕过。`flow-canvas.tsx` 仅在画布或布局尺寸变化时调整视口，避免一次耗时更新打断用户正在查看的局部细节。

普通接口和流式接口都接受 `budget_mode`。默认 `uniform` 对三路统一应用 `top_k`。选择 `evaluation` 时，服务端与检索评测脚本共用 `RetrievalBudget.for_evaluation`，稀疏和图谱按服务配置取值。关闭精排仍保留评测的上下文长度。这个参数只决定候选预算，不会自行调整消融开关、调用评测集或读取黄金标注。

普通响应中的 `retrieval_budget` 和流式 `start` 帧里的同名字段记录七个基础上限。调试页点击「问题」即可查看。修改消融开关或预算后，画布仍对应已发送的请求，重新执行才会应用新配置。选用另一道题或改写题面会清空旧轨迹，避免把上一题的名次当成新结果。复现时要同时核对预算与指纹，使用相同开关并不能保证候选池一致。

`api/stream/trace.py` 的 `rerank` 帧携带三个有序字段。

| 字段 | 含义 |
|---|---|
| `input_chunk_ids` | 实际送入整题精排的候选顺序，包含证据补全带来的变化 |
| `semantic_chunk_ids` | 整题模型的原始榜单，未打分或打分失败时为 `null` |
| `chunks` | 经过按跳选择和图谱覆盖后截断的最终榜 |

前端的 `RankTrail` 将这些 ID 与本轮 `recall`、`fusion` 和 `context` 帧关联。图路可能和向量路命中同一段，
因此只检查最终 `source` 会漏掉图谱命中。按 `attempt` 隔离重试轮次，避免把上一轮的精排名次贴到本轮召回上。
示例见[六个位置](/architecture/graph-ranking#先认清六个位置)。

## 5. 文档上传与后台索引

上传接口只做三件事：落盘、去重、入队。

```text
POST /api/v1/documents/upload
  → 校验 %PDF 头与大小
  → file_hash 落盘到 data/uploads/{file_hash}/
  → parser.inspect 计算 doc_id
  → 向量库已存在同 doc_id？→ 409
  → 提交后台索引任务
```

为什么异步：MinerU + OCR + 图片描述可能需要数分钟，HTTP 连接等不起。

为什么单线程：BGE-M3 与视觉模型都是重资源，并发索引只会互相抢内存。

为什么去重用 doc_id 而不是文件名：同一份手册可能以多个型号名发布，文件名不同但内容相同，应提示重复而不是静默合并。

## 6. 动手练习

- 把 `adapter.py` 的文本增量改成一次性发送，观察前端流式光标与停止按钮行为。
- 关掉 `errors.py` 对 `StorageError` 的映射，看前端是否还能展示可读错误。
- 把 `RequestLogMiddleware` 换成 `BaseHTTPMiddleware`，用 curl 观察 SSE 是否出现整段缓冲。
- 给 `/api/v1/retrieve` 增加一个只返回前 10 条的参数，思考应该改路由、服务还是 pipeline。
- 重复上传同一份 PDF，确认返回 409，并从 `trace_id` 在日志中找到这次请求。
