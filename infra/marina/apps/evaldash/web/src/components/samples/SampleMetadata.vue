<script setup lang="ts">
/** A sample's identity and artifact references, then its source dataset row as key/value fields. */
import { computed } from 'vue'
import type { SampleRow } from '@/types/api'
import JsonTree from '@/components/samples/JsonTree.vue'
import SampleSection from '@/components/samples/SampleSection.vue'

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
  <div class="space-y-4">
    <SampleSection title="Sample"><JsonTree :value="identity" /></SampleSection>
    <SampleSection title="Dataset row">
      <JsonTree v-if="hasDoc" :value="doc" />
      <p v-else class="text-sm text-text-muted">No dataset row recorded for this sample.</p>
    </SampleSection>
  </div>
</template>
