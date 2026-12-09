<script setup lang="ts">
/**
 * The one-line scoring summary shown above every sample: the grader method, the headline metric and
 * its extraction filter, the score, and a pass/fail chip. The Scoring tab holds the evidence.
 */
import type { SampleGrading } from '@/types/api'

defineProps<{ grading: SampleGrading | null }>()
</script>

<template>
  <div v-if="grading" class="flex flex-wrap items-center gap-2 text-xs">
    <span class="rounded border border-surface-border bg-surface-sunken px-1.5 py-0.5 font-mono text-text-secondary">
      {{ grading.method }}
    </span>
    <span
      v-if="grading.metric"
      class="rounded border border-surface-border px-1.5 py-0.5 font-mono text-text-secondary"
    >{{ grading.metric }}</span>
    <span
      v-if="grading.filter"
      class="rounded border border-surface-border px-1.5 py-0.5 font-mono text-text-muted"
      title="extraction filter"
    >filter: {{ grading.filter }}</span>
    <span v-if="grading.score !== null" class="font-mono text-text-secondary tabular-nums">
      score {{ grading.score }}
    </span>
    <span
      v-if="grading.passed !== null"
      class="inline-block rounded px-1.5 py-0.5 border font-medium"
      :class="grading.passed
        ? 'bg-status-success-bg text-status-success border-status-success-border'
        : 'bg-status-danger-bg text-status-danger border-status-danger-border'"
    >{{ grading.passed ? 'pass' : 'fail' }}</span>
  </div>
</template>
