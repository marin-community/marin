<script setup lang="ts">
/**
 * The answer a grader extracted beside the reference it was compared with. Each box appears only
 * when the sample recorded it: a judged sample has no extracted answer, and may have no reference.
 */
import { computed } from 'vue'
import type { SampleRow } from '@/types/api'
import { gsm8kGradedReference } from '@/utils/samples'

const props = defineProps<{ sample: SampleRow }>()

const extractedClass = computed(() =>
  props.sample.correct
    ? 'border-status-success-border bg-status-success-bg'
    : 'border-status-danger-border bg-status-danger-bg',
)
const targetClass = computed(() =>
  props.sample.correct ? 'border-status-success-border bg-status-success-bg' : 'border-surface-border bg-surface-sunken',
)

const gradedReference = computed(() => gsm8kGradedReference(props.sample))
const target = computed(() => gradedReference.value ?? props.sample.target_text)
</script>

<template>
  <div v-if="sample.extracted || target" class="grid gap-3 sm:grid-cols-2">
    <div v-if="sample.extracted" class="rounded border p-3" :class="extractedClass">
      <h4 class="text-[10px] font-semibold uppercase tracking-wider text-text-muted mb-1">Extracted</h4>
      <p class="text-sm font-mono whitespace-pre-wrap">{{ sample.extracted }}</p>
    </div>
    <div v-if="target" class="rounded border p-3" :class="targetClass">
      <h4 class="text-[10px] font-semibold uppercase tracking-wider text-text-muted mb-1">
        {{ gradedReference === null ? 'Target' : 'Graded reference' }}
      </h4>
      <p class="text-sm font-mono whitespace-pre-wrap">{{ target }}</p>
    </div>
  </div>

  <div v-if="gradedReference !== null">
    <h3 class="text-xs font-semibold uppercase tracking-wider text-text-secondary mb-1">Reference rationale</h3>
    <div class="rounded border border-surface-border bg-surface-sunken p-3 text-[13px] font-mono whitespace-pre-wrap">{{ sample.target_text }}</div>
  </div>
</template>
