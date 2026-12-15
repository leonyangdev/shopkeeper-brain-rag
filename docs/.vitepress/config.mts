import { defineConfig } from 'vitepress'

/**
 * 文档站配置。
 *
 * 设计要点：
 * - 侧边栏按「读者目的」分组，而不是按代码目录：新人想跑起来看快速启动，
 *   想改代码看源码阅读。按目录分组会让读者自己去猜该看哪个。
 * - 不用 VitePress 的本地搜索插件之外的依赖：本地搜索基于构建产物索引，
 *   无需额外服务，对个人项目的部署成本最低。
 * - `base` 由 CI 注入：GitHub Pages 项目站点部署在
 *   `https://<user>.github.io/<repo>/`，资源与路由必须带仓库名前缀；
 *   本地开发与 Docker 容器仍用根路径，避免本地链接全部 404。
 */
export default defineConfig({
  lang: 'zh-CN',
  title: '掌柜智库',
  description: '面向企业 IT 设备说明书的 RAG 知识库',
  base: process.env.DOCS_BASE ?? '/',
  cleanUrls: true,
  lastUpdated: true,

  // 文档里会写本地服务地址（Attu 8001、后端 8000 等）给读者点。
  // VitePress 默认把这类 http://localhost 链接当内部链接做可达性检查，
  // 构建时必然连不上，因此按前缀放行。
  ignoreDeadLinks: [/^https?:\/\/localhost/],

  themeConfig: {
    nav: [
      { text: '快速启动', link: '/guide/quick-start' },
      { text: '架构', link: '/architecture/overview' },
      { text: 'GraphRAG 实测', link: '/phases/phase-5-graph-ranking' },
      { text: '阶段', link: '/phases/phase-2.1' },
      { text: '源码阅读', link: '/source/reading-path' }
    ],

    sidebar: {
      '/guide/': [
        {
          text: '开始使用',
          items: [
            { text: '快速启动', link: '/guide/quick-start' },
            { text: '环境准备', link: '/guide/prerequisites' }
          ]
        }
      ],
      '/architecture/': [
        {
          text: '架构说明',
          items: [
            { text: '总览', link: '/architecture/overview' },
            { text: 'Indexing Pipeline', link: '/architecture/indexing' },
            { text: '切片策略（v2.1）', link: '/architecture/chunking-strategy' },
            { text: '元数据设计', link: '/architecture/metadata' },
            { text: '知识图谱', link: '/architecture/knowledge-graph' },
            { text: '图谱证据怎样进入前五', link: '/architecture/graph-ranking' }
          ]
        }
      ],
      '/phases/': [
        {
          text: '阶段记录',
          items: [
            { text: '阶段 1 · 索引流水线', link: '/phases/phase-1' },
            { text: '阶段 2 · 问答闭环与基线', link: '/phases/phase-2' },
            { text: '阶段 2.1 · MinerU 与切片升级', link: '/phases/phase-2.1' }
          ]
        },
        {
          text: '阶段 3 · 检索增强与消融',
          items: [
            { text: '总览与趋势数据', link: '/phases/phase-3' },
            { text: '3.1 稀疏召回', link: '/phases/phase-3-sparse-recall' },
            { text: '3.2 RRF 融合', link: '/phases/phase-3-reciprocal-rank-fusion' },
            { text: '3.3 精排', link: '/phases/phase-3-rerank' },
            { text: '3.4 查询改写', link: '/phases/phase-3-query-rewrite' },
            { text: '3.5 HyDE', link: '/phases/phase-3-hypothetical-document' }
          ]
        },
        {
          text: '阶段 4 · API 与前端',
          items: [
            { text: '总览与验收', link: '/phases/phase-4' }
          ]
        },
        {
          text: '阶段 5 · 知识图谱',
          items: [
            { text: '总览与验收数据', link: '/phases/phase-5' },
            { text: '5.1 多跳证据排序', link: '/phases/phase-5-evidence' },
            { text: '5.2 图谱证据留存与消融', link: '/phases/phase-5-graph-ranking' }
          ]
        },
        {
          text: '阶段 6 · Agentic RAG',
          items: [
            { text: '自修正闭环与代价', link: '/phases/phase-6' }
          ]
        },
        {
          text: '阶段 7 · RAGAS 评测',
          items: [
            { text: '生成质量与调优记录', link: '/phases/phase-7' }
          ]
        }
      ],
      '/source/': [
        {
          text: '源码阅读指引',
          items: [
            { text: '推荐阅读顺序', link: '/source/reading-path' },
            { text: '领域模型', link: '/source/core' },
            { text: 'API 与流式协议', link: '/source/api-stream' }
          ]
        }
      ]
    },

    search: {
      provider: 'local'
    },

    outline: { label: '本页目录', level: [2, 3] },
    docFooter: { prev: '上一篇', next: '下一篇' },
    returnToTopLabel: '回到顶部',
    darkModeSwitchLabel: '主题',
    sidebarMenuLabel: '目录',

    footer: {
      message: '学习型项目，用于理解 RAG 全链路',
      copyright: '仅供学习交流'
    }
  }
})
