# 环境准备

## 必需

| 工具 | 版本 | 说明 |
|---|---|---|
| Python | 3.12 | 项目固定 3.12，其他版本会有类型语法差异 |
| uv | 最新 | 包管理与虚拟环境，禁止用 pip 直接安装 |
| Docker + Compose v2 | 最新 | 跑 Milvus 及其依赖 |
| Node.js | 20+ | 文档站与后续前端 |
| pnpm | 10+ | 文档站包管理；pnpm 12 起默认拦截依赖构建脚本，已在本项目放行 esbuild |

## 本地模型

两个模型必须提前下载到本地，且不依赖联网：

| 模型 | 用途 | 关键文件 |
|---|---|---|
| `BAAI/bge-m3` | 稠密 + 稀疏向量 | `pytorch_model.bin`、`sparse_linear.pt` |
| `BAAI/bge-reranker-v2-m3` | 精排 | `model.safetensors` |

用 `scripts/check_models.py` 校验完整性。缺少 `sparse_linear.pt` 时，
稀疏向量无法生成，索引会因为缺少一路召回而效果骤降，但不会报错 ——
这正是需要脚本校验的原因。

## 语料

45 份 PDF 放在 `data/raw/`。语料不入库（体积大且含第三方版权内容），
需要自行准备。

## 内存

全栈约需 12 GB：Milvus 4 GB、Neo4j 2 GB（阶段 5）、后端含模型 6 GB。
16 GB 机器可跑，24 GB 更从容。