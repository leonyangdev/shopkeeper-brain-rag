"""全局配置。

职责：从环境变量与 `.env` 读取全部配置，提供类型安全的访问入口。

在分层中的位置：基础层 config/。被所有层引用，但自己不引用任何业务模块。

设计要点：
- **所有可调项都在这里**，代码里禁止硬编码路径、模型名、阈值。
  硬编码会导致「换个语料目录就要改代码」，也让评测报告的配置快照不完整。
- **消融开关也在这里**，通过 `to_ablation_config()` 导出为不可变的
  `AblationConfig` 交给编排层。这样配置是「可变的启动参数」，
  而编排层拿到的是「本次运行固定的快照」，两者职责分明。
- **为什么 `HF_HUB_OFFLINE` 要显式应用**：
  transformers 默认会联网校验模型版本。本地已有完整权重时，这个校验既慢
  又会在断网时直接失败。启动时把它写进进程环境变量，
  模型加载就会完全走本地缓存。
"""

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal
from urllib.parse import urlparse

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from shopkeeper_brain.config.constants import DEFAULT_RRF_K
from shopkeeper_brain.core.ablation import AblationConfig
from shopkeeper_brain.core.agentic import AgenticConfig
from shopkeeper_brain.core.evidence import EvidenceBudget


class Settings(BaseSettings):
    """应用配置。

    字段分组与环境变量名一一对应，见 `.env.example`。
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        # 允许 .env 里出现暂未使用的变量（如为后续阶段预留的配置），
        # 不因此报错。否则加一个预留项就要同步改代码才能启动。
        extra="ignore",
        case_sensitive=False,
    )

    # ── 应用 ──
    app_env: str = "dev"
    log_level: str = "INFO"
    log_json: bool = False

    # ── LLM（云端 API） ──
    llm_provider: str = "deepseek"
    llm_model: str = "deepseek-chat"
    llm_api_key: str = ""
    llm_base_url: str = "https://api.deepseek.com/v1"
    # 国内 DeepSeek/Qwen 通常可直连，而开发者本机常配了全局代理。代理进程
    # 未启动时，httpx 仍会把请求发给 127.0.0.1:7890 并报 Connection refused。
    # 默认让 LLM 域名绕过代理；若你的网络必须经代理访问模型，设为 false。
    llm_bypass_proxy: bool = True
    llm_temperature: float = Field(default=0.1, ge=0.0, le=2.0)
    # 输出上限与超时都做成配置：答案长度和网络环境因部署位置而异，
    # 硬编码会让「换个模型就超时」变成改代码才能解决的事。
    llm_max_tokens: int = Field(default=1024, gt=0)
    llm_timeout_seconds: float = Field(default=60.0, gt=0.0)
    # 是否允许模型进入思考（推理）模式。推理 token 计入 max_tokens，且会
    # 显著拖慢单次调用：实测硅基流动 Xing4.1-Preview 单窗口图谱抽取从
    # 63 秒降到 24 秒、completion tokens 从 2321 降到 845。抽取和问答都
    # 不需要长链推理时置 false；默认 true 保持旧行为不变。
    llm_enable_thinking: bool = True

    # ── 本地模型 ──
    embedding_model: str = "BAAI/bge-m3"
    reranker_model: str = "BAAI/bge-reranker-v2-m3"
    hf_home: Path = Path.home() / ".cache" / "huggingface"
    # 默认开启离线模式：模型已下载完毕，联网校验只会拖慢启动并在断网时失败。
    hf_hub_offline: bool = True
    embedding_device: str = "auto"
    # 精排设备与嵌入设备分开：评测时可以把查询嵌入固定到 CPU 以获得
    # 可复现的向量，同时让 cross-encoder 继续用 MPS，避免精排慢十倍。
    rerank_device: str = "auto"
    embedding_batch_size: int = Field(default=8, gt=0)
    # 单条文本的最大 token 数。chunk_size=500 汉字，1024 足够覆盖且不会像
    # 8192 那样让 batch 显存/内存暴涨。换更长的块时必须同步调大。
    embedding_max_length: int = Field(default=1024, gt=0)

    # ── Milvus ──
    milvus_uri: str = "http://localhost:19530"
    milvus_collection: str = "shopkeeper_brain_chunks"

    # ── 对话记录（PostgreSQL） ──
    # 用 SQLAlchemy 的 URL 形式而不是裸 libpq 连接串：ORM 引擎、连接池、
    # 方言都由它解析，换驱动（psycopg → asyncpg）只改这一行。
    postgres_dsn: str = (
        "postgresql+psycopg://shopkeeper:shopkeeper@localhost:5432/shopkeeper"
    )
    # 打开后会把每条 SQL 打到日志里，排查 ORM 行为时很有用，平时关闭避免噪声。
    postgres_echo: bool = False

    # ── 语料与解析 ──
    raw_docs_dir: Path = Path("data/raw")
    parsed_dir: Path = Path("data/parsed")
    # 调试用：把分组、解析、元数据、切片、实体抽取、向量化等中间产物写成
    # JSON。默认关闭，避免正常索引时产生大量重复文本；命令行 --dump-intermediates
    # 可临时开启。
    intermediate_dump_enabled: bool = False
    intermediate_dump_dir: Path = Path("data/intermediates")
    # 解析策略：
    # - auto：按文字层自动路由（v2.0 默认，行为不变）
    # - text_layer：强制 PyMuPDF
    # - ocr：强制 OCR 引擎
    # - mineru：全量走 MinerU（v2.1 新增，适合 MinerU 还原表格/版面更好的场景）
    parser_strategy: str = "auto"
    # 默认 RapidOCR：随依赖安装、开箱可用。MinerU 表格还原更强，但需单独安装，
    # 安装后把这里改成 mineru 即可，工厂会自动切换。
    ocr_engine: str = "rapidocr"
    # MinerU 的 CLI 名、超时与解析档位。`mineru-kit` 是无状态批处理入口，
    # 默认解析全部页面；`mineru` 是文档库入口，默认只解析前 10 页。
    # 档位必须与本地已下载的模型匹配，空字符串表示交给 CLI 自动选择。
    mineru_command: str = "mineru-kit"
    mineru_timeout_seconds: int = Field(default=1800, gt=0)
    mineru_tier: str = "standard"
    # 关闭后扫描件会被跳过而不是失败，用于「只重建文字层部分」的快速迭代。
    ocr_enabled: bool = True
    # 200 DPI 是扫描件 OCR 的常用折中：小字识别率够用，耗时可控。
    ocr_dpi: int = Field(default=200, ge=72, le=600)
    # 置信度低于该值的文本框直接丢弃，减少 OCR 噪声进入检索语料。
    ocr_min_confidence: float = Field(default=0.5, ge=0.0, le=1.0)

    # ── 图片增强（v2.1） ──
    # 图片不进向量库、不单独成 chunk：解析后由视觉模型生成标题与描述，
    # 上传 MinIO，再把地址写回 Markdown，随正文切片一起检索与展示。
    image_staging_dir: Path = Path("data/images")
    # 默认关闭：不装视觉模型的环境仍按 v2.0 行为运行，图片保留原始引用。
    image_vision_enabled: bool = False
    image_vision_model: str = "mlx-community/Qwen2.5-VL-7B-Instruct-4bit"
    image_vision_max_tokens: int = Field(default=512, gt=0)
    # 小于该尺寸的图片多为图标/装饰线，描述它们只会制造检索噪声。
    image_min_width: int = Field(default=80, ge=0)
    image_min_height: int = Field(default=80, ge=0)
    # 上传前统一压到该宽度以内，控制 MinIO 体积与前端加载时间。
    image_max_width: int = Field(default=1600, gt=0)
    image_jpeg_quality: int = Field(default=88, ge=1, le=100)

    # ── MinIO 对象存储（图片） ──
    # 复用 Milvus 编排里的 MinIO 实例，新增 shopkeeper-images 桶并设为公开只读，
    # 前端才能直接用 URL 展示图片，而不必每次请求后端签发临时地址。
    minio_endpoint: str = "localhost:9000"
    minio_access_key: str = "minioadmin"
    minio_secret_key: str = "minioadmin"
    minio_bucket: str = "shopkeeper-images"
    minio_secure: bool = False
    minio_public_base_url: str = "http://localhost:9000"

    # ── 多租户（预留，阶段 1 恒为 default） ──
    default_tenant_id: str = "default"

    # ── 切片 ──
    # 默认策略 recursive 的参数，默认值与 v2.0 一致。
    chunk_size: int = Field(default=500, gt=0)
    chunk_overlap: int = Field(default=80, ge=0)
    # 切片策略名，必须已在 chunking 注册表中注册。
    # 内置：recursive（默认）、best_practice（v2.1 新增）。
    chunk_strategy: str = "recursive"
    # best_practice 策略的独立参数，默认值来自参考脚本的实验结论。
    # 与默认策略分开配置：切换策略不应改动原有调参值，两套规则的上限
    # 也不该互相绑死。
    best_practice_chunk_size: int = Field(default=300, gt=0)
    best_practice_chunk_overlap: int = Field(default=30, ge=0)
    best_practice_min_chunk_size: int = Field(default=80, ge=0)

    # ── 检索参数 ──
    dense_top_k: int = Field(default=30, gt=0)
    sparse_top_k: int = Field(default=30, gt=0)
    # HNSW 检索的 ef。Milvus AUTOINDEX 默认 ef 较小，2592 条切片的集合
    # 上会因近似误差出现「同一份数据两次检索命中不同」的指标抖动。
    # 数据量很小，把 ef 提到 512 换稳定与更高召回，延迟增加可以忽略。
    dense_search_ef: int = Field(default=512, gt=0)
    graph_top_k: int = Field(default=20, gt=0)
    rrf_k: int = Field(default=DEFAULT_RRF_K, gt=0)
    # 每路在 RRF 中的权重。默认等权：阶段 3 已验证「两路都有用」，
    # 先调权会让融合效果与权重调参混在一起，无法归因。
    rrf_weight_dense: float = Field(default=1.0, ge=0.0)
    rrf_weight_sparse: float = Field(default=1.0, ge=0.0)
    rrf_weight_graph: float = Field(default=1.0, ge=0.0)
    # 融合后保留的候选数。需要大于评测深度（20）与精排候选数，
    # 否则后面的精排没有足够候选可挑。
    fusion_top_k: int = Field(default=50, gt=0)
    rerank_top_k: int = Field(default=5, gt=0)
    # 精排的输入与输出深度。cross-encoder 逐对打分较慢，先取融合后的
    # 前 50 条；输出 20 条是为了让评测能看到 Recall@10/MRR@10，
    # 真正送进 Prompt 的仍然是 rerank_top_k（默认 5）条。
    rerank_candidate_top_k: int = Field(default=50, gt=0)
    rerank_output_top_k: int = Field(default=20, gt=0)
    # 查询改写与 HyDE 的输出上限。DeepSeek 的 flash 系列会先输出推理内容，
    # 上限给小了会把 token 全花在推理上、正文为空，表现为「模型返回空文本」。
    query_rewrite_max_tokens: int = Field(default=512, gt=0)
    hypothetical_document_max_tokens: int = Field(default=512, gt=0)
    # 精排关闭时直接送进 Prompt 的切片数。阶段 2 没有精排，只能靠召回顺序，
    # 取 5 会把排在第 9、12 位的正确段落挡在上下文外；取 25 覆盖大部分黄金
    # chunk，代价是 Prompt 变长。阶段 3 精排上线后，开启精排时改用
    # rerank_top_k（5）；此值只在精排关闭时生效。
    generation_context_top_k: int = Field(default=25, gt=0)

    # ── 消融开关（单一变量实验用） ──
    # 字段默认 True 是历史兼容；阶段 3 实测改写无收益，`.env.example` 与
    # 生产配置建议显式设为 False，复现 E 组时再打开。
    enable_query_rewrite: bool = True
    enable_hypothetical_document: bool = False
    enable_dense_recall: bool = True
    enable_sparse_recall: bool = True
    enable_graph_recall: bool = False
    enable_fusion: bool = True
    enable_rerank: bool = True
    enable_self_correction: bool = False
    # 承担本地精排延迟的默认组合。其它三项保留给独立消融和缺证据场景。
    enable_hop_aware_reranking: bool = True
    enable_graph_score_fusion: bool = False
    enable_dynamic_top_k: bool = False
    enable_iterative_retrieval: bool = False
    enable_evidence_completion: bool = True
    # 型号限定与打分文本增强分别消融，才能区分选对手册和读懂章节的收益。
    enable_product_scope: bool = True
    enable_contextual_reranking: bool = True
    enable_graph_coverage: bool = True

    # ── 知识图谱（阶段 5 启用） ──
    neo4j_enabled: bool = False
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: str = ""
    # Neo4j 5 支持多库，社区版也保留了 `neo4j` 默认库。显式配置而不是
    # 在驱动里写死，换库时不用改代码。
    neo4j_database: str = "neo4j"
    # 建连超时。默认 30 秒会让 Neo4j 宕机时的每次问答都先卡 30 秒再降级，
    # 用户感知是「服务卡死」。3 秒足够本机/同机房建立连接，也能快速失败。
    neo4j_connection_timeout_seconds: float = Field(default=3.0, gt=0)
    graph_recall_weight: float = 1.0
    graph_max_hops: int = Field(default=2, gt=0)
    graph_retrieval_strategy: Literal["provenance", "confidence"] = "provenance"
    # 增量预算限制在检索候选阶段，最终上下文仍由 rerank_top_k 决定。
    graph_extra_candidates_per_hop: int = Field(default=8, ge=0)
    graph_hop_candidate_top_k: int = Field(default=16, gt=0)
    graph_iteration_top_k: int = Field(default=6, gt=0)
    graph_iteration_max_queries: int = Field(default=2, ge=1, le=5)
    graph_completion_seed_top_k: int = Field(default=8, gt=0)
    graph_source_chunk_limit: int = Field(default=384, gt=0)
    graph_min_evidence_chars: int = Field(default=6, gt=0)
    graph_extract_strategy: Literal["rules", "llm"] = "rules"
    graph_score_fusion_weight: float = Field(default=0.10, ge=0, le=1)
    # 允许出现在图谱里的实体类型。用逗号分隔的字符串而不是 list：
    # pydantic-settings 解析复杂类型环境变量时要求 JSON 语法，
    # 而 `.env` 里写 `["Product", ...]` 的体验远不如逗号分隔。
    graph_entity_types: str = "Product,Component,Feature,Fault,Cause,Solution"

    # 抽取参数。抽取窗口按 heading_path 聚合连续 chunk，1500 字是
    # 「一次 LLM 调用能覆盖完整小节」与「上下文不超限」的折中值：
    # 太小会切断跨块关系，太大则证据定位变难、单次失败影响面变大。
    graph_extract_window_chars: int = Field(default=1500, gt=0)
    # 抽取模型默认复用 llm_model，单独配置是为了能做「小模型抽取、
    # 大模型生成」的成本实验，不必改生成链路。
    graph_extract_model: str = ""
    # 单窗口输出上限。思考型模型（DeepSeek V4、Qwen3 等）的 reasoning
    # token 也计入 max_tokens：1500 字窗口的抽取实测约消耗 3000+ token，
    # 2048 会被思考过程占满，表现为 content 为空且 finish_reason=length。
    # 8192 给思考与 JSON 留出足够空间，避免整批抽取被静默清零。
    graph_extract_max_tokens: int = Field(default=8192, gt=0)
    # 并发窗口数。DeepSeek 等云 API 对并发有限制，默认 4 是保守值；
    # 本地模型可调高，但过高会让显存/内存成为瓶颈。
    graph_extract_concurrency: int = Field(default=4, gt=0)
    # 抽取缓存目录。缓存 key 包含窗口文本哈希、schema 版本与模型名，
    # 重复索引同一批文档时可直接命中，避免重复付费。
    graph_extract_cache_dir: Path = Path("data/graph_cache")

    # ── 自修正（阶段 6 启用） ──
    # 重试次数与质量阈值共同决定「环」的成本：每多一次重试就多一次改写调用
    # 与一轮检索。默认 2 次是「够修正一次查询偏差」与「不会让延迟翻几倍」
    # 的折中；调大前先看报告里的平均 LLM 调用次数与 P95 延迟。
    max_retry: int = Field(default=2, ge=0)
    context_quality_threshold: float = Field(default=0.6, ge=0.0, le=1.0)
    # 精排首条分数与查询词项覆盖率各自的下限。综合分够但其中一项塌掉，
    # 说明「要么没有一段真正相关，要么问的型号根本没出现」，都应该重试。
    context_quality_min_strength: float = Field(default=0.35, ge=0.0, le=1.0)
    context_quality_min_coverage: float = Field(default=0.3, ge=0.0, le=1.0)
    # 答案与上下文的词项重合度下限。低于它只记告警、不重答 ——
    # 答案已经流式输出，退回去重答会让用户看到两套矛盾的文本。
    grounding_min_overlap: float = Field(default=0.3, ge=0.0, le=1.0)
    # 多轮记忆保留的轮数（一轮 = 一问一答）。追问只需要最近几轮，
    # 更早的内容对改写没有帮助，却会撑长 Prompt 并抬高成本。
    agent_history_turns: int = Field(default=3, ge=0)

    # ── 评测 ──
    eval_set_path: Path = Path("data/eval/retrieval_set.jsonl")
    eval_report_dir: Path = Path("data/eval/reports")
    # RAGAS 裁判模型。留空表示复用生成模型；能单独配置是为了换更便宜的模型
    # 或让另一个厂商来评，避免「自己评自己」的系统性偏袒。
    ragas_judge_model: str = ""
    # 裁判温度固定为 0：同一个样本重复评两次必须得到同一个分数，
    # 否则「调优前后对比」的差异可能只是裁判抖动。
    ragas_judge_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    ragas_judge_max_tokens: int = Field(default=2048, gt=0)
    # 并发评分的样本数。每道题要拆成若干次裁判调用，并发太高会触发
    # 云 API 限流，表现为大量 429 与空结果；4 是保守值。
    ragas_concurrency: int = Field(default=4, gt=0)
    # 写进报告作为复现意图声明。部分厂商不支持 seed，此时它只是元数据，
    # 真正保证可复现的是「温度 0 + 固定题集 + 配置快照」。
    ragas_seed: int = 2026
    # 裁判响应的磁盘缓存。重复跑同一配置时命中缓存，既省钱又能减少
    # 模型侧波动；缓存 key 由 ragas 按 Prompt 内容生成。
    ragas_cache_dir: Path = Path("data/ragas_cache")

    # ── 前端 ──
    next_public_api_base_url: str = "http://localhost:8000"

    # ── API 服务（阶段 4） ──
    api_title: str = "掌柜智库 API"
    api_version: str = "0.1.0"
    # 开发期前端跑在 3000 端口，需要跨域直连后端。用逗号分隔多个来源，
    # 生产环境由 nginx 同源反代后应改为空字符串（不开放跨域）。
    cors_origins: str = "http://localhost:3000,http://127.0.0.1:3000"
    # 私有网段的正则放行：开发时前端常从局域网 IP 打开（手机、另一台电脑），
    # 这些来源不可能提前写进上面的固定列表。只放行私有地址，公网域名仍需
    # 显式配置到 CORS_ORIGINS，避免把接口意外暴露给任意站点。
    cors_origin_regex: str = (
        r"^https?://("
        r"localhost|127\.0\.0\.1|"
        r"10\.\d{1,3}\.\d{1,3}\.\d{1,3}|"
        r"192\.168\.\d{1,3}\.\d{1,3}|"
        r"172\.(1[6-9]|2\d|3[01])\.\d{1,3}\.\d{1,3}"
        r")(:\d+)?$"
    )
    # 上传文件的落盘目录。必须与 data/raw 分开：data/raw 是人工维护的语料，
    # 上传目录是运行时数据，混在一起会让「重建索引」意外把用户上传的文件一起扫进去。
    upload_dir: Path = Path("data/uploads")
    # 评测产物目录（reports/ 与 generation/）。指标看板只读这里，
    # 不重新跑评测 —— 页面刷新不应该触发一次几分钟的检索。
    eval_dir: Path = Path("data/eval")
    max_upload_mb: int = Field(default=100, gt=0)

    @property
    def graph_entity_type_list(self) -> list[str]:
        """把逗号分隔的实体类型解析成列表。"""
        return [
            item.strip() for item in self.graph_entity_types.split(",") if item.strip()
        ]

    @property
    def evidence_budget(self) -> EvidenceBudget:
        """集中传递多跳排序预算，避免服务和评测各自选择不同参数。"""
        return EvidenceBudget(
            extra_per_hop=self.graph_extra_candidates_per_hop,
            hop_candidates=self.graph_hop_candidate_top_k,
            iteration_candidates=self.graph_iteration_top_k,
            iteration_queries=self.graph_iteration_max_queries,
            completion_seeds=self.graph_completion_seed_top_k,
            graph_weight=self.graph_score_fusion_weight,
        )

    @property
    def cors_origin_list(self) -> list[str]:
        """把逗号分隔的 CORS 来源解析成列表。"""
        return [
            origin.strip() for origin in self.cors_origins.split(",") if origin.strip()
        ]

    def to_ablation_config(self) -> AblationConfig:
        """导出本次运行使用的消融配置快照。

        返回不可变对象，保证一次运行内开关不会被中途改动 ——
        否则评测报告记录的「配置」与实际执行的可能不一致。
        """
        return AblationConfig(
            enable_query_rewrite=self.enable_query_rewrite,
            enable_hypothetical_document=self.enable_hypothetical_document,
            enable_dense_recall=self.enable_dense_recall,
            enable_sparse_recall=self.enable_sparse_recall,
            enable_graph_recall=self.enable_graph_recall,
            enable_fusion=self.enable_fusion,
            enable_rerank=self.enable_rerank,
            enable_self_correction=self.enable_self_correction,
            enable_hop_aware_reranking=self.enable_hop_aware_reranking,
            enable_graph_score_fusion=self.enable_graph_score_fusion,
            enable_dynamic_top_k=self.enable_dynamic_top_k,
            enable_iterative_retrieval=self.enable_iterative_retrieval,
            enable_evidence_completion=self.enable_evidence_completion,
            enable_product_scope=self.enable_product_scope,
            enable_graph_coverage=self.enable_graph_coverage,
            enable_contextual_reranking=self.enable_contextual_reranking,
        )

    def to_agentic_config(self) -> AgenticConfig:
        """导出自修正参数的默认快照。

        与 `to_ablation_config` 成对使用：请求级覆盖只覆盖其中一部分字段，
        缺失的字段仍以服务端配置为基线。把它独立成方法而不是在容器里
        逐字段赋值，是为了让「参数从哪来」只有一处答案。
        """
        return AgenticConfig(
            max_retry=self.max_retry,
            context_quality_threshold=self.context_quality_threshold,
            context_quality_min_strength=self.context_quality_min_strength,
            context_quality_min_coverage=self.context_quality_min_coverage,
            grounding_min_overlap=self.grounding_min_overlap,
            history_turns=self.agent_history_turns,
        )

    def apply_huggingface_env(self) -> None:
        """把模型相关的配置写入进程环境变量。

        必须在 import transformers / FlagEmbedding **之前**调用，
        因为这些库在导入时就会读取环境变量决定是否联网。

        为什么不用 settings 直接传给模型加载函数：`HF_HUB_OFFLINE` 只被
        `huggingface_hub` 内部读取，没有函数参数可以覆盖它。
        """
        os.environ["HF_HOME"] = str(self.hf_home)
        if self.hf_hub_offline:
            os.environ["HF_HUB_OFFLINE"] = "1"
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
        else:
            os.environ.pop("HF_HUB_OFFLINE", None)
            os.environ.pop("TRANSFORMERS_OFFLINE", None)

        # httpx / requests 读取 NO_PROXY 与 no_proxy。把 LLM 域名加入直连列表，
        # 避免本机代理未启动时把云端模型请求也发往失效的代理端口。
        # 只影响当前进程，不修改用户的全局环境。
        if self.llm_bypass_proxy:
            host = urlparse(self.llm_base_url).hostname
            if host:
                for key in ("NO_PROXY", "no_proxy"):
                    entries = [
                        item.strip()
                        for item in os.environ.get(key, "").split(",")
                        if item.strip()
                    ]
                    if host not in entries:
                        entries.append(host)
                    os.environ[key] = ",".join(entries)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """获取配置单例。

    用 `lru_cache` 而非模块级全局变量：延迟到首次调用才读 `.env`，
    使测试可以在导入后修改环境变量再取配置。缓存保证全进程只解析一次。

    Returns:
        配置实例。
    """
    return Settings()


def reset_settings_cache() -> None:
    """清除配置缓存。

    仅供测试使用：修改环境变量后需要重新读取配置时调用。
    """
    get_settings.cache_clear()
