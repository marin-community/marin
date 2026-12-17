<script setup lang="ts">
/**
 * Full-screen, one-sample-at-a-time viewer for a run's per-sample exports. Replaces the old
 * slide-over with a dedicated route so a sample is directly linkable: task, filter, and the
 * 0-based row index all live in the URL query (?task=&filter=&i=) and stay in sync via
 * router.replace as the viewer state changes. Each sample has four tabs (?tab=): the transcript
 * (a ranked choice list, a prompt/output pair, or an agent's steps, where ?step= links one step),
 * the scoring evidence, the sample's metadata, and its raw JSON.
 */
import { computed, onMounted, onUnmounted, ref, watch } from 'vue'
import { RouterLink, useRoute, useRouter } from 'vue-router'
import { useApi } from '@/composables/useApi'
import { useSamplePager, type SampleFilter } from '@/composables/useSamplePager'
import type { SampleRow, SampleTasksResponse } from '@/types/api'
import { sampleFilters, sampleHint, sampleOutcome, outcomeChipClass } from '@/utils/samples'
import McqSample from '@/components/samples/McqSample.vue'
import GenerativeSample from '@/components/samples/GenerativeSample.vue'
import AgenticSample from '@/components/samples/AgenticSample.vue'
import AnswerStrip from '@/components/samples/AnswerStrip.vue'
import GradingPanel from '@/components/samples/GradingPanel.vue'
import ScoringPanel from '@/components/samples/ScoringPanel.vue'
import SampleMetadata from '@/components/samples/SampleMetadata.vue'
import EmptyState from '@/components/shared/EmptyState.vue'

const props = defineProps<{ runId: string }>()
const route = useRoute()
const router = useRouter()
const sampleList = computed(() => ({ name: 'run', params: { runId: props.runId }, query: { section: 'samples' } }))

function queryTask(): string {
  return typeof route.query.task === 'string' ? route.query.task : ''
}
function queryFilter(): SampleFilter {
  const f = route.query.filter
  return f === 'correct' || f === 'incorrect' || f === 'ungraded' ? f : 'all'
}
function queryIndex(): number {
  const i = Number(route.query.i)
  return Number.isFinite(i) && i >= 0 ? Math.floor(i) : 0
}
const TABS = ['transcript', 'scoring', 'metadata', 'json'] as const
type SampleTab = (typeof TABS)[number]

function queryTab(): SampleTab {
  return TABS.find((name) => name === route.query.tab) ?? 'transcript'
}
function queryStep(): number | null {
  const step = Number(route.query.step)
  return typeof route.query.step === 'string' && Number.isInteger(step) ? step : null
}
function queryExtraction(): string | null {
  return typeof route.query.extraction === 'string' && route.query.extraction ? route.query.extraction : null
}

const task = ref(queryTask())
const filter = ref<SampleFilter>(queryFilter())
const index = ref(queryIndex())
const tab = ref<SampleTab>(queryTab())
// The transcript step a link points at; it belongs to one sample, so moving to another clears it.
const step = ref<number | null>(queryStep())
// Null means "whichever filter the server ranks first"; the resolved name comes back with the page.
const extractionFilter = ref<string | null>(queryExtraction())

const { data: tasksData, error: tasksError, refresh: refreshTasks } = useApi<SampleTasksResponse>(
  () => `api/runs/${props.runId}/samples/tasks`,
)
onMounted(refreshTasks)

// Default to the first discovered task when the URL didn't pin one.
watch(tasksData, (tasks) => {
  if (!task.value && tasks?.tasks.length) task.value = tasks.tasks[0].task
})

const {
  total,
  counts,
  primaryMetric,
  extractionFilters,
  resolvedExtractionFilter,
  loading,
  error,
  sample: sampleAt,
  ensure,
} = useSamplePager(props.runId, task, filter, extractionFilter)

const FILTERS = computed(() => sampleFilters(counts.value))

// A task scored under one filter needs no control; only offer the selector when there is a choice.
const showExtractionFilters = computed(() => extractionFilters.value.length > 1)

// Until the reader pins one, the control shows the filter the server actually served.
const selectedExtractionFilter = computed<string | null>({
  get: () => extractionFilter.value ?? resolvedExtractionFilter.value,
  set: (value) => {
    extractionFilter.value = value
  },
})

// Switching task can land on a task that never had the previously selected filter, so fall back to
// the server's ranked default rather than showing an empty page.
watch(task, () => {
  extractionFilter.value = null
})

watch([task, filter, extractionFilter], () => {
  index.value = 0
})
watch(index, () => {
  step.value = null
})

// Fetch (and keep the URL pointed at) whichever row is current; runs once immediately for deep
// links, then again on every task/filter/index/tab/step change. The selected extraction filter is a
// dependency as well as the resolved one: picking a filter while on row 0 changes neither the index
// nor the filter the last response reported, so nothing else here would notice.
watch(
  [task, filter, index, extractionFilter, resolvedExtractionFilter, tab, step],
  () => {
    ensure(index.value)
    if (!task.value) return
    const query: Record<string, string> = {
      task: task.value,
      filter: filter.value,
      i: String(index.value),
    }
    // Pin the resolved name so a shared link reopens the same rows even if the ranking changes.
    if (resolvedExtractionFilter.value) query.extraction = resolvedExtractionFilter.value
    if (tab.value !== 'transcript') query.tab = tab.value
    if (step.value !== null) query.step = String(step.value)
    router.replace({ query })
  },
  { immediate: true },
)

const row = computed<SampleRow | null>(() => sampleAt(index.value))

const positionLabel = computed(() => (total.value === 0 ? '0 of 0' : `${index.value + 1} of ${total.value}`))

function prev() {
  if (index.value > 0) index.value -= 1
}
function next() {
  if (index.value + 1 < total.value) index.value += 1
}
function random() {
  if (total.value > 1) index.value = Math.floor(Math.random() * total.value)
}

function isTypingTarget(target: EventTarget | null): boolean {
  return target instanceof HTMLElement && ['INPUT', 'SELECT', 'TEXTAREA'].includes(target.tagName)
}

function onKeydown(e: KeyboardEvent) {
  if (isTypingTarget(e.target)) return
  if (e.key === 'ArrowLeft') prev()
  else if (e.key === 'ArrowRight') next()
  else if (e.key === 'r') random()
  else if (e.key === 'Escape') router.push(sampleList.value)
}

onMounted(() => window.addEventListener('keydown', onKeydown))
onUnmounted(() => window.removeEventListener('keydown', onKeydown))

</script>

<template>
  <div class="sample-page mx-auto min-w-0">
    <div class="sticky top-0 z-10 border-b border-surface-border bg-surface px-4 py-2 flex items-center gap-3 flex-wrap text-sm">
      <RouterLink :to="sampleList" class="text-accent hover:text-accent-hover hover:underline whitespace-nowrap">← Samples</RouterLink>
      <span class="font-mono text-xs text-text-muted [overflow-wrap:anywhere]">{{ runId }}</span>

      <select v-model="task" class="rounded border border-surface-border bg-surface px-2 py-1 text-sm min-w-[10rem]">
        <option v-for="t in tasksData?.tasks ?? []" :key="t.task" :value="t.task">{{ t.task }}</option>
      </select>

      <label v-if="showExtractionFilters" class="flex items-center gap-1.5 whitespace-nowrap">
        <span class="text-xs text-text-muted">filter</span>
        <select
          v-model="selectedExtractionFilter"
          class="rounded border border-surface-border bg-surface px-2 py-1 text-sm"
          title="Extraction filter this task was scored under"
        >
          <option v-for="name in extractionFilters" :key="name" :value="name">{{ name }}</option>
        </select>
      </label>

      <div class="flex gap-1">
        <button
          v-for="f in FILTERS"
          :key="f"
          class="px-2 py-1 text-xs rounded border capitalize"
          :class="f === filter
            ? 'border-accent-border bg-accent-subtle text-accent'
            : 'border-surface-border text-text-muted hover:bg-surface-raised'"
          @click="filter = f"
        >{{ f }}<span v-if="counts" class="ml-1 tabular-nums">({{ counts[f] }})</span></button>
      </div>

      <span class="text-xs text-text-secondary tabular-nums whitespace-nowrap">{{ positionLabel }}</span>

      <div class="flex gap-1">
        <button class="px-2 py-1 text-xs rounded border border-surface-border hover:bg-surface-raised disabled:opacity-40" :disabled="index === 0" @click="prev">Prev</button>
        <button class="px-2 py-1 text-xs rounded border border-surface-border hover:bg-surface-raised disabled:opacity-40" :disabled="total <= 1" @click="random">Random</button>
        <button class="px-2 py-1 text-xs rounded border border-surface-border hover:bg-surface-raised disabled:opacity-40" :disabled="index + 1 >= total" @click="next">Next</button>
      </div>

      <span class="text-xs text-text-muted ml-auto whitespace-nowrap">← → navigate · r random · esc back</span>
    </div>

    <div class="py-5">
      <p v-if="tasksError" class="text-sm text-status-danger">{{ tasksError }}</p>
      <p v-else-if="error" class="rounded border border-status-danger-border bg-status-danger-bg text-status-danger text-sm px-3 py-2">{{ error }}</p>
      <p v-else-if="loading && !row" class="text-sm text-text-muted py-12 text-center">Loading samples…</p>
      <EmptyState v-else-if="!task" message="No task selected." icon="○" />
      <EmptyState v-else-if="total === 0" message="No samples for this task and filter." icon="○" />
      <template v-else-if="row">
        <div class="space-y-4">
          <header class="rounded border border-surface-border bg-surface p-3 space-y-2">
            <div class="flex items-baseline gap-2 flex-wrap">
              <span class="font-mono text-sm font-semibold">doc {{ row.doc_id }}</span>
              <span
                class="inline-block rounded px-1.5 py-0.5 text-xs border font-medium capitalize"
                :class="outcomeChipClass(sampleOutcome(row))"
              >{{ sampleOutcome(row) }}</span>
              <span
                v-if="sampleOutcome(row) !== 'scored'"
                class="text-sm text-text-secondary font-mono [overflow-wrap:anywhere]"
              >{{ sampleHint(row) }}</span>
            </div>
            <GradingPanel :grading="row.grading" />
          </header>

          <div role="tablist" class="sample-tabs">
            <button
              v-for="name in TABS"
              :key="name"
              role="tab"
              :aria-selected="name === tab"
              @click="tab = name"
            >{{ name === 'json' ? 'JSON' : name[0].toUpperCase() + name.slice(1) }}</button>
          </div>

          <template v-if="tab === 'transcript'">
            <McqSample v-if="row.kind === 'multiple_choice'" :sample="row" />
            <AgenticSample
              v-else-if="row.kind === 'agentic' || row.trajectory_uri"
              v-model:step="step"
              :sample="row"
              :run-id="runId"
            >
              <!-- A generation row whose attempt recorded no conversation still has its prompt and output. -->
              <template v-if="row.kind === 'generation'" #fallback><GenerativeSample :sample="row" /></template>
              <template v-if="row.kind === 'generation'" #after><AnswerStrip class="mt-4" :sample="row" /></template>
            </AgenticSample>
            <GenerativeSample v-else :sample="row" />
          </template>
          <ScoringPanel v-else-if="tab === 'scoring'" :sample="row" :run-id="runId" :primary-metric="primaryMetric" />
          <SampleMetadata v-else-if="tab === 'metadata'" :sample="row" :run-id="runId" />
          <pre
            v-else
            class="rounded border border-surface-border bg-surface-sunken p-3 text-[12px] font-mono whitespace-pre-wrap [overflow-wrap:anywhere]"
          >{{ JSON.stringify(row, null, 2) }}</pre>
        </div>
      </template>
    </div>
  </div>
</template>
