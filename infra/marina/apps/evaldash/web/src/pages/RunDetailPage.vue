<script setup lang="ts">
import { computed, onMounted, ref, watch } from 'vue'
import { RouterLink, useRoute } from 'vue-router'
import { useApi } from '@/composables/useApi'
import { onViewRefresh } from '@/composables/useRefresh'
import { RL_PROGRESS_APPLET_ID } from '@/constants'
import {
  formatDuration,
  formatInterval,
  formatScore,
  formatTimestamp,
  githubCommitUrl,
  objectStoreUrl,
  shortSha,
} from '@/utils/formatting'
import { UNVERSIONED_COHORT, isPartialCoverage, scoredItemsLabel } from '@/utils/panel'
import { metricView, type MetricRow } from '@/utils/runMetrics'
import { FLAG_NOTES, INTERVAL_KIND, RUN_STATUS, type EvalRecord } from '@/types/api'
import StatusChip from '@/components/shared/StatusChip.vue'
import JobsPanel from '@/components/runs/JobsPanel.vue'
import LogsPanel from '@/components/runs/LogsPanel.vue'
import MetricTable from '@/components/runs/MetricTable.vue'
import SamplesPanel from '@/components/runs/SamplesPanel.vue'
import RolloutsPanel from '@/components/runs/RolloutsPanel.vue'
import GroupLinks from '@/components/runs/GroupLinks.vue'

const route = useRoute()
const props = defineProps<{ runId: string }>()

const { data, loading, error, refresh } = useApi<EvalRecord>(() => `api/runs/${props.runId}`)
const sections = computed(() => data.value?.rl_attempt?.export_root
  ? ['Results', 'Samples', 'Rollouts', 'Configuration', 'Diagnostics'] as const
  : ['Results', 'Samples', 'Configuration', 'Diagnostics'] as const)
const activeSection = computed(() => sections.value.find(label => label.toLowerCase() === route.query.section) ?? 'Results')
const rlAttemptUrl = computed(() => {
  const attempt = data.value?.rl_attempt
  return attempt ? `/a/${RL_PROGRESS_APPLET_ID}/#${new URLSearchParams({ run: attempt.run_id, attempt: attempt.attempt_id })}` : null
})

onMounted(refresh)
watch(() => props.runId, refresh)
onViewRefresh(refresh)

const metrics = computed(() => (data.value ? metricView(data.value) : { rows: [], raw: [], hasDeclared: false }))
const metricRows = computed<MetricRow[]>(() => metrics.value.rows)
const rawRows = computed<MetricRow[]>(() => metrics.value.raw)
const showRawMetrics = computed(() => metrics.value.hasDeclared && rawRows.value.length > 0)

const jobRoles = computed(() => Object.keys(data.value?.jobs ?? {}))

// What the grade's interval rests on: the share of attempted items this run actually graded, or a
// statement that the mechanism reported no attempted count -- in which case completeness is unknown
// and the interval covers sampling error alone.
const gradedNote = computed<{ label: string; warn: boolean }>(() => {
  const headline = data.value?.headline
  if (!headline) return { label: '', warn: false }
  if (headline.repeat_aggregation?.coverage_basis === 'source') {
    return { label: 'source coverage retained; item count uncertain', warn: true }
  }
  if (headline.interval_kind !== INTERVAL_KIND.IDENTIFIED) {
    return { label: 'attempted count unreported', warn: false }
  }
  const attempted = `${headline.n_attempted ?? 'unknown'}${headline.n_benchmark === null ? '' : ` of ${headline.n_benchmark}`}`
  const gradedCount = headline.repeat_aggregation?.coverage_basis === 'item_lower_bound'
    ? `at least ${headline.n_scored}`
    : `${headline.n_scored}`
  const graded = `${gradedCount}${headline.n_attempted === null ? '' : ` of ${headline.n_attempted}`}`
  return {
    label: `attempted ${attempted} · graded ${graded}`,
    warn: isPartialCoverage(headline) || (headline.benchmark_rate !== null && headline.benchmark_rate < 1),
  }
})

// Properties the statistics engine flagged on this grade, spelled out. A flagged run is still a real
// measurement, so this explains what was observed and leaves the judgement to the reader.
const flagNotes = computed<string[]>(() =>
  (data.value?.headline?.flags ?? []).filter((flag) => flag in FLAG_NOTES).map((flag) => FLAG_NOTES[flag]),
)

// Per-error-type counts for the items this run attempted and never graded: an admitted batch keeps
// its error breakdown, so a reader can tell the model's score apart from the infrastructure's.
const attritionRows = computed<{ error: string; count: number }[]>(() => {
  const errors = data.value?.headline?.errors ?? {}
  return Object.entries(errors)
    .map(([error, count]) => ({ error, count }))
    .sort((a, b) => b.count - a.count)
})

// The eval's wall-clock duration, when the record captured a timing window. Null (rendered as "—")
// for records without timing.
const durationLabel = computed<string | null>(() => {
  const timing = data.value?.timing
  if (!timing) return null
  const start = new Date(timing.started_at).getTime()
  const end = timing.finished_at ? new Date(timing.finished_at).getTime() : null
  return formatDuration(start, end)
})

// When the run finished: the timing window's end, falling back to the record's created_at.
const finishedAt = computed(() => data.value?.timing?.finished_at ?? data.value?.created_at ?? null)

// Serving params as label/value pairs: the typed fields that were set, then the free-form extras.
// Empty when the run captured no serving params (older launches), which hides the section.
const servingRows = computed<{ label: string; value: string }[]>(() => {
  const s = data.value?.serving
  if (!s) return []
  const rows: { label: string; value: string }[] = []
  if (s.tensor_parallel_size != null) rows.push({ label: 'tensor parallel', value: String(s.tensor_parallel_size) })
  if (s.data_parallel_size != null) rows.push({ label: 'data parallel', value: String(s.data_parallel_size) })
  if (s.max_model_len != null) rows.push({ label: 'max model len', value: String(s.max_model_len) })
  if (s.max_gen_tokens != null) rows.push({ label: 'max gen tokens', value: String(s.max_gen_tokens) })
  for (const [key, value] of Object.entries(s.extra ?? {})) rows.push({ label: key, value })
  return rows
})

const copied = ref(false)
async function copyPath() {
  const record = data.value
  if (!record?.results_path) return
  try {
    await navigator.clipboard.writeText(record.results_path)
    copied.value = true
    setTimeout(() => (copied.value = false), 1500)
  } catch {
    // Clipboard denied (insecure context); the field is selectable regardless.
  }
}
</script>

<template>
  <section>
    <RouterLink :to="{ name: 'runs', query: { view: 'runs' } }" class="text-xs text-accent hover:text-accent-hover hover:underline">← All runs</RouterLink>

    <div v-if="error" class="rounded border border-status-danger-border bg-status-danger-bg text-status-danger text-sm px-3 py-2 my-4">
      {{ error }}
    </div>

    <div v-if="loading && !data" class="text-sm text-text-muted py-12 text-center">Loading…</div>

    <div v-else-if="data" class="mt-3 space-y-5">
      <div class="space-y-1.5">
        <div class="flex items-center gap-3 flex-wrap">
          <h1 class="text-2xl font-semibold tracking-tight break-all">{{ data.run_id }}</h1>
          <span class="text-xs text-text-muted">Eval</span><StatusChip :status="data.status" />
          <template v-if="data.step_status">
            <span class="text-xs text-text-muted">Step</span>
            <StatusChip :status="data.step_status === 'SUCCESS' ? RUN_STATUS.SUCCEEDED : data.step_status.toLowerCase()" />
          </template>
          <span
            v-if="data.version"
            class="rounded bg-surface-sunken px-1.5 py-0.5 text-xs font-mono text-text-secondary"
            :title="`version ${data.version}`"
          >{{ data.version }}</span>
        </div>
        <div class="flex flex-wrap items-center gap-x-2.5 gap-y-1 text-sm text-text-secondary">
          <RouterLink
            :to="{ path: `/models/${encodeURIComponent(data.comparison_model)}`, query: { cohort: data.version ?? UNVERSIONED_COHORT } }"
            class="font-mono text-accent hover:underline"
          >{{ data.model.name }}</RouterLink>
          <span class="text-text-muted">·</span>
          <span>{{ data.eval.name }} <span class="text-text-muted">({{ data.eval.mechanism }})</span></span>
          <span class="text-text-muted">·</span>
          <span class="font-mono">{{ data.hardware.accelerator }}</span>
          <span class="text-text-muted">·</span>
          <span>{{ data.user }}</span>
        </div>
        <p v-if="data.description" class="text-sm text-text-secondary">{{ data.description }}</p>
        <p v-if="data.rl_attempt && rlAttemptUrl" class="text-sm text-text-secondary">
          <a :href="rlAttemptUrl" class="text-accent hover:underline">RL attempt {{ data.rl_attempt.attempt_id }}</a>
        </p>
      </div>

      <div v-if="data.error" class="rounded border border-status-danger-border bg-status-danger-bg text-status-danger text-sm px-3 py-2">
        <span class="font-semibold">Error:</span> {{ data.error }}
      </div>

      <div v-if="data.policy_violations.length" class="rounded border border-status-warning-border bg-status-warning-bg text-status-warning text-sm px-3 py-2">
        Excluded from cohort comparisons: {{ data.policy_violations.join('; ') }}
      </div>

      <nav aria-label="Run sections" class="run-sections">
        <RouterLink v-for="section in sections" :key="section"
          :to="{ query: { ...route.query, section: section === 'Results' ? undefined : section.toLowerCase() } }"
          :aria-current="activeSection === section ? 'page' : undefined"
          :class="{ selected: activeSection === section }">{{ section }}</RouterLink>
      </nav>
      <template v-if="activeSection === 'Results'">
        <div class="flex flex-wrap items-center gap-x-10 gap-y-3 rounded-lg border border-surface-border bg-surface px-5 py-4">
          <div>
            <div class="text-[11px] font-semibold uppercase tracking-wider text-text-muted">Grade</div>
            <template v-if="data.headline">
              <div class="text-3xl font-semibold tabular-nums leading-none mt-1">
                {{ formatScore(data.headline) }}
              </div>
              <div class="text-xs font-mono text-text-muted mt-1">
                95% {{ formatInterval(data.headline) }}
              </div>
              <div class="text-xs font-mono text-text-muted truncate max-w-[16rem]" :title="data.headline.metric">
                {{ data.headline.metric }} · {{ scoredItemsLabel(data.headline) }}
              </div>
              <div v-if="data.headline.repeat_aggregation" class="text-xs text-text-muted mt-0.5">
                <template v-if="data.headline.repeat_aggregation.n_scored_trials === null">
                  {{ data.headline.repeat_aggregation.n_trials }} planned trials
                </template>
                <template v-else>
                  {{ data.headline.repeat_aggregation.n_scored_trials }} of {{ data.headline.repeat_aggregation.n_trials }} trials scored
                </template>
                · item-based standard error
              </div>
              <div class="text-xs font-mono mt-0.5" :class="gradedNote.warn ? 'text-status-warning' : 'text-text-muted'">
                {{ gradedNote.label }}
              </div>
            </template>
            <div v-else class="text-3xl font-semibold text-text-muted leading-none mt-1">—</div>
          </div>
          <div>
            <div class="text-[11px] font-semibold uppercase tracking-wider text-text-muted">Duration</div>
            <div class="text-lg font-semibold tabular-nums leading-none mt-1.5">{{ durationLabel ?? '—' }}</div>
          </div>
          <div>
            <div class="text-[11px] font-semibold uppercase tracking-wider text-text-muted">Finished</div>
            <div class="text-sm font-medium mt-1.5">{{ formatTimestamp(finishedAt) }}</div>
          </div>
        </div>

        <!-- What the engine noticed about this grade: stated as the observation, not as a verdict -->
        <div v-if="flagNotes.length" class="rounded-lg border border-status-warning-border bg-status-warning-bg p-3">
          <h3 class="text-xs font-semibold uppercase tracking-wider text-status-warning mb-1">Worth checking</h3>
          <ul class="text-sm leading-relaxed list-disc pl-5">
            <li v-for="note in flagNotes" :key="note">{{ note }}</li>
          </ul>
        </div>

        <div v-if="attritionRows.length">
          <h3 class="text-xs font-semibold uppercase tracking-wider text-text-secondary mb-2">
            Ungraded items
            <span class="font-normal normal-case text-text-muted"
              >— attempted but never scored; the grade's interval widens to cover them</span
            >
          </h3>
          <div class="overflow-x-auto rounded-lg border border-surface-border">
            <table class="w-full border-collapse text-sm">
              <thead>
                <tr
                  class="border-b border-surface-border bg-surface-raised text-xs font-semibold uppercase tracking-wider text-text-secondary"
                >
                  <th class="px-3 py-2 text-left">Cause</th>
                  <th class="px-3 py-2 text-right">Items</th>
                </tr>
              </thead>
              <tbody>
                <tr v-for="row in attritionRows" :key="row.error" class="border-b border-surface-border-subtle">
                  <td class="px-3 py-2 font-mono text-[13px]">{{ row.error }}</td>
                  <td class="px-3 py-2 text-right tabular-nums">{{ row.count }}</td>
                </tr>
              </tbody>
            </table>
          </div>
        </div>

        <div>
          <h3 class="text-xs font-semibold uppercase tracking-wider text-text-secondary mb-2">Metrics</h3>
          <div v-if="metricRows.length" class="overflow-x-auto rounded-lg border border-surface-border">
            <MetricTable :rows="metricRows" />
          </div>
          <p v-else class="text-sm text-text-muted">No metrics recorded.</p>
          <details v-if="showRawMetrics" class="mt-2">
            <summary class="cursor-pointer text-xs font-semibold uppercase tracking-wider text-text-secondary">
              All raw metrics ({{ rawRows.length }})
            </summary>
            <div class="mt-2 overflow-x-auto rounded-lg border border-surface-border">
              <MetricTable :rows="rawRows" key-prefix="raw:" />
            </div>
          </details>
        </div>

      </template>

      <!-- Per-question samples, when the run exported any. Rendered for every status: a failed eval
           can still have graded some questions, and the panel degrades gracefully when none exist. -->
      <SamplesPanel v-if="activeSection === 'Samples'" :key="props.runId" :run-id="data.run_id" />
      <RolloutsPanel v-if="activeSection === 'Rollouts'" :key="props.runId" :run-id="data.run_id" />

      <template v-if="activeSection === 'Configuration'">
        <GroupLinks :run-id="data.run_id" />

        <div class="rounded-lg border border-surface-border bg-surface p-4">
          <div class="grid grid-cols-1 md:grid-cols-3 gap-x-6 gap-y-4">
            <div>
              <h3 class="text-xs font-semibold uppercase tracking-wider text-text-secondary mb-1.5">Model</h3>
              <dl class="text-sm space-y-1">
                <div class="flex gap-2"><dt class="text-text-muted w-24">name</dt><dd class="font-mono break-all">{{ data.model.name }}</dd></div>
                <div class="flex gap-2">
                  <dt class="text-text-muted w-24">location</dt>
                  <dd class="font-mono break-all">
                    <a
                      v-if="objectStoreUrl(data.model.location)"
                      :href="objectStoreUrl(data.model.location)!"
                      target="_blank"
                      rel="noopener"
                      class="text-accent hover:text-accent-hover hover:underline"
                    >{{ data.model.location }} ↗</a>
                    <span v-else>{{ data.model.location }}</span>
                  </dd>
                </div>
                <div class="flex gap-2"><dt class="text-text-muted w-24">backend</dt><dd>{{ data.model.backend }}</dd></div>
              </dl>
            </div>
            <div>
              <h3 class="text-xs font-semibold uppercase tracking-wider text-text-secondary mb-1.5">Eval</h3>
              <dl class="text-sm space-y-1">
                <div class="flex gap-2"><dt class="text-text-muted w-24">name</dt><dd>{{ data.eval.name }}</dd></div>
                <div class="flex gap-2"><dt class="text-text-muted w-24">mechanism</dt><dd>{{ data.eval.mechanism }}</dd></div>
                <div class="flex gap-2">
                  <dt class="text-text-muted w-24">tasks</dt>
                  <dd>
                    <span v-for="t in data.eval.tasks" :key="t.name" class="inline-block mr-2 font-mono text-[13px]">
                      {{ t.name }}<span v-if="t.num_fewshot != null" class="text-text-muted">/{{ t.num_fewshot }}shot</span>
                    </span>
                  </dd>
                </div>
              </dl>
            </div>
            <div>
              <h3 class="text-xs font-semibold uppercase tracking-wider text-text-secondary mb-1.5">Hardware</h3>
              <dl class="text-sm space-y-1">
                <div class="flex gap-2"><dt class="text-text-muted w-24">platform</dt><dd>{{ data.hardware.platform }}</dd></div>
                <div class="flex gap-2"><dt class="text-text-muted w-24">accelerator</dt><dd class="font-mono">{{ data.hardware.accelerator }}</dd></div>
                <div class="flex gap-2"><dt class="text-text-muted w-24">region</dt><dd>{{ data.hardware.region_or_cluster }}</dd></div>
                <div class="flex gap-2"><dt class="text-text-muted w-24">user</dt><dd>{{ data.user }}</dd></div>
              </dl>
            </div>
          </div>
          <div v-if="servingRows.length" class="mt-4 pt-4 border-t border-surface-border-subtle">
            <h3 class="text-xs font-semibold uppercase tracking-wider text-text-secondary mb-2">Serving</h3>
            <dl class="grid grid-cols-2 sm:grid-cols-4 gap-x-6 gap-y-1 text-sm">
              <div v-for="serving in servingRows" :key="serving.label" class="flex gap-2 min-w-0">
                <dt class="text-text-muted whitespace-nowrap">{{ serving.label }}</dt>
                <dd class="font-mono truncate" :title="serving.value">{{ serving.value }}</dd>
              </div>
            </dl>
          </div>

          <div class="mt-4 pt-4 border-t border-surface-border-subtle">
            <h3 class="text-xs font-semibold uppercase tracking-wider text-text-secondary mb-2">Provenance</h3>
            <dl class="text-sm grid grid-cols-1 md:grid-cols-3 gap-2">
              <div class="flex gap-2">
                <dt class="text-text-muted w-28">git sha</dt>
                <dd class="font-mono" :title="data.provenance.git_sha">
                  <a
                    :href="githubCommitUrl(data.provenance.git_sha)!"
                    target="_blank"
                    rel="noopener"
                    class="text-accent hover:text-accent-hover hover:underline"
                  >{{ shortSha(data.provenance.git_sha) }} ↗</a>
                </dd>
              </div>
              <div v-if="data.provenance.eval_runtime" class="flex gap-2"><dt class="text-text-muted w-28">eval runtime</dt><dd class="font-mono break-all">{{ data.provenance.eval_runtime }}</dd></div>
              <div class="flex gap-2"><dt class="text-text-muted w-28">launch host</dt><dd class="font-mono break-all">{{ data.provenance.launch_host }}</dd></div>
            </dl>
          </div>

          <div class="mt-4 pt-4 border-t border-surface-border-subtle">
            <h3 class="text-xs font-semibold uppercase tracking-wider text-text-secondary mb-2">Results path</h3>
            <div class="flex items-center gap-2">
              <code class="flex-1 rounded border border-surface-border bg-surface-sunken px-3 py-2 text-[13px] font-mono break-all select-all">{{ data.results_path }}</code>
              <a
                v-if="objectStoreUrl(data.results_path)"
                :href="objectStoreUrl(data.results_path)!"
                target="_blank"
                rel="noopener"
                class="text-xs px-2 py-2 rounded border border-surface-border hover:bg-surface-raised whitespace-nowrap text-accent"
              >Open ↗</a>
              <button
                class="text-xs px-2 py-2 rounded border border-surface-border hover:bg-surface-raised whitespace-nowrap"
                @click="copyPath"
              >
                {{ copied ? 'Copied' : 'Copy' }}
              </button>
            </div>
          </div>
        </div>

      </template>

      <template v-if="activeSection === 'Diagnostics'">
        <JobsPanel :key="props.runId" :run-id="data.run_id" />

        <LogsPanel :key="props.runId" :run-id="data.run_id" :roles="jobRoles" :log-tails="data.log_tails ?? {}" />
      </template>
    </div>
  </section>
</template>

<style scoped>
.run-sections { display: flex; gap: 1.25rem; border-bottom: 1px solid var(--c-surface-border); overflow-x: auto; }
.run-sections a { padding: .6rem 0; font-size: .9rem; color: var(--c-text-secondary); }
.run-sections .selected { color: var(--c-accent); box-shadow: inset 0 -2px currentColor; font-weight: 600; }
</style>
