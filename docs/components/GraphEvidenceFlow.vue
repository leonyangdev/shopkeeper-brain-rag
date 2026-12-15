<script setup lang="ts">
/**
 * 按题集和题型观察同一批图谱黄金证据。精排后的数量可能回升，
 * 因此所有横条共用图路命中数作分母，不能逐层累乘留存率。
 */
import { computed, ref } from 'vue'
import { data } from './graph-ranking.data'

const selected = ref(0)
const multiHop = ref(false)
const stats = computed(() => data[selected.value]?.[multiHop.value ? 'multi_hop' : 'overall'])
const stages = computed(() => {
  const counts = stats.value
  if (!counts) return []
  return [
    ['图谱召回', counts.graph_hits],
    ['融合后', counts.fused_hits],
    ['实际送评', counts.rerank_input_hits],
    ['整题精排前五', counts.semantic_top_5_hits],
    ['最终前五', counts.top_5_hits],
    ['实际上下文', counts.context_hits]
  ] as const
})
</script>

<template>
  <section v-if="stats" class="flow" aria-label="图谱黄金证据的去向">
    <div class="controls">
      <label>
        <span>归档</span>
        <select v-model="selected" aria-label="选择归档">
          <option v-for="(report, index) in data" :key="report.label" :value="index">
            {{ report.label }}
          </option>
        </select>
      </label>
      <label class="toggle"><input v-model="multiHop" type="checkbox"> 只看多跳题</label>
    </div>
    <div aria-live="polite">
      <p>
        {{ stats.questions_scored }} 道计分题共 {{ stats.gold_chunks }} 条黄金证据，
        图路命中 <strong>{{ stats.graph_hits }}</strong> 条<span
          v-if="stats.graph_only_hits != null"
        >，其中 {{ stats.graph_only_hits }} 条由图路独自召回</span>。
      </p>
      <div v-for="[label, count] in stages" :key="label" class="stage">
        <span>{{ label }}</span>
        <progress v-if="count != null" :aria-label="label" :max="stats.graph_hits || 1" :value="count" />
        <span v-else>未记录</span>
        <strong>{{ count ?? '—' }}</strong>
      </div>
      <p v-if="stats.recovered_after_semantic_at_5 != null" class="delta">
        从整题精排到最终前五，救回 <strong>{{ stats.recovered_after_semantic_at_5 }}</strong> 条，
        挤出 <strong>{{ stats.lost_after_semantic_at_5 }}</strong> 条。
      </p>
    </div>
  </section>
  <p v-else>本地未找到证据留存报告。可在下方查看评测步骤与字段说明。</p>
</template>

<style scoped>
.flow {
  margin: 1.5rem 0;
  padding: 1.15rem;
  border: 1px solid var(--vp-c-divider);
  border-radius: 12px;
  font-size: 14px;
  font-variant-numeric: tabular-nums;
}
.controls, .controls label { display: flex; align-items: center; gap: .6rem; }
.controls { justify-content: space-between; flex-wrap: wrap; }
.controls select {
  appearance: auto;
  color: var(--vp-c-text-1);
  background-color: var(--vp-c-bg-soft);
  border: 1px solid var(--vp-c-divider);
  padding: .35rem .5rem;
  border-radius: 6px;
}
.controls :focus-visible { outline: 2px solid var(--vp-c-brand-1); outline-offset: 3px; }
.toggle, .controls select { cursor: pointer; }
.toggle input { appearance: auto; accent-color: var(--vp-c-brand-1); }
.stage {
  display: grid;
  grid-template-columns: 6.2em 1fr 2.1em;
  align-items: center;
  gap: .65rem;
  padding: .22rem 0;
}
.stage strong { text-align: right; }
.stage progress {
  width: 100%;
  height: .85rem;
  accent-color: var(--vp-c-brand-1);
}
.flow .delta {
  padding-top: .8rem;
  margin-bottom: 0;
  color: var(--vp-c-text-2);
  border-top: 1px solid var(--vp-c-divider);
}
</style>
