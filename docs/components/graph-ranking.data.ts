/**
 * 证据留存图的数据源。VitePress 在构建时读取归档，浏览器只拿到汇总数字。
 * 报告中的题号、切片 ID 和流水线配置不需要随文档页面一起下载。
 */
import { readFileSync } from 'node:fs'
import { basename } from 'node:path'
import { defineLoader } from 'vitepress'

interface Retention {
  questions_scored: number
  gold_chunks: number
  graph_hits: number
  graph_only_hits: number | null
  fused_hits: number
  rerank_input_hits: number
  semantic_top_5_hits: number | null
  recovered_after_semantic_at_5: number | null
  lost_after_semantic_at_5: number | null
  top_5_hits: number | null
  context_hits: number | null
}

interface Snapshot {
  label: string
  overall: Retention
  multi_hop: Retention
}

const sources = [
  ['K_all.json', 'K 全量', 'all', 80],
  ['K_all.test.json', 'K 测试集', 'test', 60],
  ['K_all.dev.json', 'K 开发集', 'dev', 20],
  ['I_replay_dev.json', 'I 开发集复跑', 'dev', 20]
] as const

// 显式列出可展示的归档。临时调参生成的 JSON 不应改变公开文档中的结论。
export default defineLoader({
  watch: sources.map(([name]) => '../../data/eval/reports/graph_ranking/' + name),
  load(files): Snapshot[] {
    const byName = new Map(files.map((file) => [basename(file), file]))
    return sources.flatMap(([name, label, split, total]) => {
      const path = byName.get(name)
      if (!path) return []
      const report = JSON.parse(readFileSync(path, 'utf8'))
      // 归档名称不能证明题集完整。限定版本和题数，避免把开发集成绩当全量发布。
      if (report.split !== split || report.questions_total !== total) {
        throw new Error(name + ' 的划分或题数与阶段 5.2 不一致，请检查报告来源。')
      }
      const counts = report.graph_gold_retention
      return [{ label, overall: counts.overall, multi_hop: counts.multi_hop }]
    })
  }
})

export declare const data: Snapshot[]
