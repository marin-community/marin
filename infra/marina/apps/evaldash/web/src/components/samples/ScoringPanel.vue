<script setup lang="ts">
/**
 * The evidence behind a sample's score: the answer beside its reference, every recorded metric, the
 * grader's own output, and for a Harbor trial what its verifier printed.
 */
import { computed } from 'vue'
import type { SampleRow } from '@/types/api'
import { sampleAnswer, sampleTarget } from '@/utils/samples'
import JsonTree from '@/components/samples/JsonTree.vue'
import SampleSection from '@/components/samples/SampleSection.vue'
import VerifierOutput from '@/components/samples/VerifierOutput.vue'

const props = defineProps<{ sample: SampleRow; runId: string; primaryMetric: string | null }>()

const answer = computed(() => sampleAnswer(props.sample))
const target = computed(() => sampleTarget(props.sample))
const metrics = computed(() => Object.entries(props.sample.metrics))

// The grader's raw output; `{}` carries nothing, and unparseable detail is shown as written.
const detail = computed<unknown>(() => {
  const raw = props.sample.grading?.detail?.trim()
  if (!raw || raw === '{}') return null
  try {
    return JSON.parse(raw)
  } catch {
    return raw
  }
})

const answerClass = computed(() => {
  if (props.sample.correct === null) return 'border-surface-border bg-surface-sunken'
  return props.sample.correct
    ? 'border-status-success-border bg-status-success-bg'
    : 'border-status-danger-border bg-status-danger-bg'
})
</script>

<template>
  <div class="space-y-4">
    <div v-if="answer !== null || target !== null" class="flex flex-wrap gap-4 [&>*]:min-w-[16rem] [&>*]:flex-1">
      <SampleSection v-if="answer !== null" title="Answer">
        <p class="rounded border px-2 py-1.5 text-sm font-mono whitespace-pre-wrap [overflow-wrap:anywhere]" :class="answerClass">{{ answer || '—' }}</p>
      </SampleSection>
      <SampleSection v-if="target !== null" title="Target">
        <p class="rounded border border-surface-border bg-surface-sunken px-2 py-1.5 text-sm font-mono whitespace-pre-wrap [overflow-wrap:anywhere]">{{ target || '—' }}</p>
      </SampleSection>
    </div>

    <SampleSection v-if="metrics.length" title="Metrics">
      <div
        v-for="[name, value] in metrics"
        :key="name"
        class="grid grid-cols-[minmax(6rem,14rem)_minmax(0,1fr)] gap-3 py-0.5 text-xs font-mono"
      >
        <span :class="name === primaryMetric ? 'font-semibold text-accent' : 'text-text-secondary'">
          {{ name }}<span v-if="name === primaryMetric" class="ml-2 font-sans font-normal text-text-muted">primary</span>
        </span>
        <span class="tabular-nums">{{ value ?? '—' }}</span>
      </div>
    </SampleSection>

    <SampleSection v-if="detail !== null" title="Grader output"><JsonTree :value="detail" /></SampleSection>

    <VerifierOutput v-if="sample.verifier_uris" :run-id="runId" :uris="sample.verifier_uris" />

    <p
      v-if="answer === null && target === null && !metrics.length && detail === null && !sample.verifier_uris"
      class="text-sm text-text-muted"
    >No scoring detail recorded for this sample.</p>
  </div>
</template>
