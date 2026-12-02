<script setup lang="ts">
/**
 * The evidence behind a sample's score: the answer beside its reference, every recorded metric, the
 * grader's own output, and for a Harbor trial what its verifier printed.
 */
import { computed } from 'vue'
import type { SampleRow } from '@/types/api'
import { sampleAnswer, sampleTarget } from '@/utils/samples'
import JsonTree from '@/components/samples/JsonTree.vue'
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
const hasVerifier = computed(() => Object.keys(props.sample.verifier_uris ?? {}).length > 0)
</script>

<template>
  <div class="space-y-5">
    <section v-if="answer !== null || target !== null" class="grid gap-3 sm:grid-cols-2">
      <div v-if="answer !== null" class="rounded border p-3" :class="answerClass">
        <h4 class="text-[10px] font-semibold uppercase tracking-wider text-text-muted mb-1">Answer</h4>
        <p class="text-sm font-mono whitespace-pre-wrap [overflow-wrap:anywhere]">{{ answer || '—' }}</p>
      </div>
      <div class="rounded border border-surface-border bg-surface-sunken p-3">
        <h4 class="text-[10px] font-semibold uppercase tracking-wider text-text-muted mb-1">Target</h4>
        <p class="text-sm font-mono whitespace-pre-wrap [overflow-wrap:anywhere]">{{ target || '—' }}</p>
      </div>
    </section>

    <section v-if="metrics.length">
      <h3 class="text-xs font-semibold uppercase tracking-wider text-text-secondary mb-1">Metrics</h3>
      <table class="w-full border-collapse rounded border border-surface-border text-xs">
        <tbody>
          <tr v-for="[name, value] in metrics" :key="name" class="border-b border-surface-border-subtle">
            <td class="px-2 py-1 font-mono" :class="name === primaryMetric ? 'font-semibold text-accent' : 'text-text-secondary'">
              {{ name }}<span v-if="name === primaryMetric" class="ml-2 font-sans font-normal text-text-muted">primary</span>
            </td>
            <td class="px-2 py-1 text-right font-mono tabular-nums">{{ value ?? '—' }}</td>
          </tr>
        </tbody>
      </table>
    </section>

    <section v-if="detail !== null">
      <h3 class="text-xs font-semibold uppercase tracking-wider text-text-secondary mb-1">Grader output</h3>
      <div class="rounded border border-surface-border bg-surface p-3"><JsonTree :value="detail" /></div>
    </section>

    <VerifierOutput v-if="hasVerifier" :run-id="runId" :uris="sample.verifier_uris" />

    <p
      v-if="answer === null && target === null && !metrics.length && detail === null && !hasVerifier"
      class="text-sm text-text-muted"
    >No scoring detail recorded for this sample.</p>
  </div>
</template>
