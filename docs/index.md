---
layout: home

hero:
  name: 掌柜智库
  text: 面向企业 IT 设备说明书的 RAG 知识库
  tagline: 带页码引用的问答，无依据时明确拒答
  actions:
    - theme: brand
      text: 快速启动
      link: /guide/quick-start
    - theme: alt
      text: 看懂架构
      link: /architecture/overview

features:
  - title: 两条流水线
    details: Indexing Pipeline 负责把 PDF 变成可检索向量；Retrieval & Generation Pipeline 负责召回、融合、精排与生成。
  - title: 每项技术都可关闭
    details: 八个独立消融开关，每组实验只比上一组多开一项技术，指标差异才能直接归因。
  - title: 预留而不重构
    details: 知识图谱的接口、字段与配置从阶段 1 就位，阶段 5 接入 Neo4j 时业务代码零修改。
  - title: 引用可校验
    details: 引用是结构化对象而非正文里的 [1]，程序可断言每个编号都能映射到真实切片。
---