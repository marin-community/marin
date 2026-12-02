<script setup lang="ts">
/** A sample's identity and artifact references, then its source dataset row as key/value fields. */
import { computed } from 'vue'
import type { SampleRow } from '@/types/api'
import JsonTree from '@/components/samples/JsonTree.vue'

const props = defineProps<{ sample: SampleRow; runId: string }>()

const identity = computed(() => ({
  run: props.runId,
  task: props.sample.task,
  doc_id: props.sample.doc_id,
  ...(props.sample.trial_id ? { trial_id: props.sample.trial_id } : {}),
  kind: props.sample.kind,
  ...(props.sample.grading ? { grader: props.sample.grading.method } : {}),
  ...(props.sample.trajectory_uri ? { trajectory: props.sample.trajectory_uri } : {}),
}))

const doc = computed<unknown>(() => {
  try {
    return JSON.parse(props.sample.doc)
  } catch {
    return props.sample.doc
  }
})
const hasDoc = computed(() => typeof doc.value !== 'object' || doc.value === null || Object.keys(doc.value).length > 0)
</script>

<template>
  <div class="space-y-5">
    <section>
      <h3 class="text-xs font-semibold uppercase tracking-wider text-text-secondary mb-1">Sample</h3>
      <div class="rounded border border-surface-border bg-surface p-3"><JsonTree :value="identity" /></div>
    </section>
    <section>
      <h3 class="text-xs font-semibold uppercase tracking-wider text-text-secondary mb-1">Dataset row</h3>
      <div v-if="hasDoc" class="rounded border border-surface-border bg-surface p-3"><JsonTree :value="doc" /></div>
      <p v-else class="text-sm text-text-muted">No dataset row recorded for this sample.</p>
    </section>
  </div>
</template>
