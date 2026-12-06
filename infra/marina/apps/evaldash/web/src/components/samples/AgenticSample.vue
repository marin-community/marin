<script setup lang="ts">
import { ref, watch } from 'vue'
import { fetchSampleArtifact } from '@/composables/sampleArtifact'
import type { SampleRow } from '@/types/api'
import type { Trajectory } from '@/types/trajectory'
import { isSotopiaSummary, type SotopiaSummary as SotopiaSummaryData } from '@/utils/sotopia'
import { skyrlTurnsToTrajectory } from '@/utils/skyrlTrajectory'
import EmptyState from '@/components/shared/EmptyState.vue'
import SotopiaSummary from '@/components/samples/SotopiaSummary.vue'
import TranscriptView from '@/components/samples/TranscriptView.vue'

const props = defineProps<{ sample: SampleRow; runId: string; step: number | null }>()
defineEmits<{ 'update:step': [step: number] }>()

const loading = ref(false)
const error = ref<string | null>(null)
const unavailableReason = ref<string | null>(null)
const trajectory = ref<Trajectory | null>(null)
const sotopiaSummary = ref<SotopiaSummaryData | null>(null)
let generation = 0

async function load(runId: string, uri: string | null, docId: string) {
  const currentGeneration = ++generation
  trajectory.value = null
  sotopiaSummary.value = null
  error.value = null
  unavailableReason.value = null
  if (!uri) {
    loading.value = false
    return
  }
  loading.value = true
  try {
    const artifact = await fetchSampleArtifact(runId, uri)
    if (currentGeneration !== generation) return
    if (!artifact.available || artifact.text === null) {
      unavailableReason.value = artifact.reason ?? 'Sample artifact is unavailable.'
      return
    }
    const parsed: unknown = JSON.parse(artifact.text)
    if (isSotopiaSummary(parsed)) sotopiaSummary.value = parsed
    else if (typeof parsed === 'object' && parsed !== null && 'steps' in parsed && Array.isArray(parsed.steps)) {
      trajectory.value = parsed as Trajectory
    } else {
      const selectedTrajectory = skyrlTurnsToTrajectory(parsed, docId)
      if (selectedTrajectory === null) throw new Error('Unsupported sample artifact format.')
      trajectory.value = selectedTrajectory
    }
  } catch (e) {
    if (currentGeneration !== generation) return
    error.value = e instanceof Error ? e.message : String(e)
  } finally {
    if (currentGeneration === generation) loading.value = false
  }
}

watch(
  () => [props.runId, props.sample.summary_uri ?? props.sample.trajectory_uri, props.sample.doc_id] as const,
  ([runId, uri, docId]) => load(runId, uri, docId),
  { immediate: true },
)
</script>

<template>
  <section class="space-y-2">
    <h3 v-if="sotopiaSummary" class="text-xs font-semibold uppercase tracking-wider text-text-secondary">
      SOTOPIA episode
    </h3>

    <EmptyState v-if="!sample.summary_uri && !sample.trajectory_uri" message="No episode artifact recorded for this sample." icon="○" />
    <p v-else-if="loading" class="text-sm text-text-muted py-6 text-center">Loading episode…</p>
    <template v-else-if="error || unavailableReason">
      <div
        v-if="error"
        class="rounded border border-status-danger-border bg-status-danger-bg text-status-danger text-sm px-3 py-2"
      >{{ error }}</div>
      <p
        v-else
        class="rounded border border-status-warning-border bg-status-warning-bg text-status-warning text-sm px-3 py-2"
      >Episode unavailable — {{ unavailableReason }}</p>
      <slot name="fallback" />
    </template>
    <SotopiaSummary v-else-if="sotopiaSummary" :summary="sotopiaSummary" />
    <slot v-else-if="trajectory && !trajectory.steps.length && $slots.fallback" name="fallback" />
    <template v-else-if="trajectory">
      <TranscriptView :trajectory="trajectory" :step="step" @update:step="$emit('update:step', $event)" />
      <slot name="after" />
    </template>
  </section>
</template>
