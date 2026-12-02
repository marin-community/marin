<script setup lang="ts">
import { computed, ref, watch } from 'vue'
import { useApi } from '@/composables/useApi'

type RolloutSummary = {
  rollout_id: string
  task_id: string
  phase: string
  policy_step: number | null
  repetition_index: number
  retry_index: number
  stop_reason: string
}

type RolloutPage = { rollouts: RolloutSummary[]; next_offset: number | null }
type Grade = {
  stage: string
  outcome: string
  score: number | null
  reason: string | null
  exit_code: number | null
  stdout: string | null
  stderr: string | null
  stdout_truncated: boolean | null
  stderr_truncated: boolean | null
}
type Rollout = RolloutSummary & {
  task_config_json: string | null
  grades: Grade[]
  failure: { exception_type: string; operation: string | null; diagnostics_json: string | null } | null
  conversations: { messages_json: string | null; turns: { grades: Grade[] }[] }[]
}

const props = defineProps<{ runId: string }>()
const offsets = ref([0])
const offset = computed(() => offsets.value[offsets.value.length - 1] ?? 0)
const chosen = ref<string | null>(null)
const { data: page, loading, error, refresh } = useApi<RolloutPage>(
  () => `api/runs/${props.runId}/rollouts?offset=${offset.value}`,
)
const { data: rollout, loading: loadingRollout, error: rolloutError, refresh: refreshRollout } = useApi<Rollout>(
  () => `api/runs/${props.runId}/rollouts?${new URLSearchParams({ rollout_id: chosen.value ?? '' })}`,
)
watch(offset, refresh, { immediate: true })
watch(chosen, (value) => { if (value !== null) void refreshRollout() })

function nextPage() {
  const nextOffset = page.value?.next_offset
  if (nextOffset != null) offsets.value.push(nextOffset)
}

function formatJson(text: string) {
  return JSON.stringify(JSON.parse(text), null, 2)
}
</script>

<template>
  <section class="space-y-4">
    <p v-if="loading" class="text-sm text-text-muted">Loading rollouts…</p>
    <p v-else-if="error" class="text-sm text-text-secondary">{{ error }}</p>
    <p v-else-if="!page?.rollouts.length" class="text-sm text-text-muted">No rollouts recorded for this attempt.</p>
    <template v-else>
      <ul class="divide-y divide-surface-border rounded border border-surface-border">
        <li v-for="row in page.rollouts" :key="row.rollout_id">
          <button
            class="w-full px-3 py-2 text-left text-sm hover:underline"
            :aria-pressed="chosen === row.rollout_id"
            @click="chosen = row.rollout_id"
          >
            {{ row.task_id }} · {{ row.phase }}<template v-if="row.policy_step !== null"> {{ row.policy_step }}</template>
            · sample {{ row.repetition_index + 1 }} · retry {{ row.retry_index }} · {{ row.stop_reason }}
          </button>
        </li>
      </ul>
      <div class="flex gap-4 text-sm">
        <button v-if="offset" class="text-accent hover:underline" @click="offsets.pop()">Previous</button>
        <button v-if="page.next_offset !== null" class="text-accent hover:underline" @click="nextPage">
          Next
        </button>
      </div>
    </template>
    <p v-if="loadingRollout" class="text-sm text-text-muted">Loading rollout…</p>
    <p v-else-if="rolloutError" class="text-sm text-text-secondary">{{ rolloutError }}</p>
    <div v-else-if="rollout && rollout.rollout_id === chosen" class="space-y-3 rounded border border-surface-border p-4">
      <h3 class="font-semibold">{{ rollout.task_id }}</h3>
      <p class="break-all font-mono text-xs text-text-muted">{{ rollout.rollout_id }}</p>
      <details v-if="rollout.failure">
        <summary class="cursor-pointer text-sm">
          {{ rollout.failure.exception_type }}<template v-if="rollout.failure.operation"> during {{ rollout.failure.operation }}</template>
        </summary>
        <pre v-if="rollout.failure.diagnostics_json" class="mt-2 max-h-96 overflow-auto whitespace-pre-wrap text-xs">{{ formatJson(rollout.failure.diagnostics_json) }}</pre>
      </details>
      <details v-if="rollout.task_config_json">
        <summary class="cursor-pointer text-sm">Task configuration</summary>
        <pre class="mt-2 max-h-96 overflow-auto whitespace-pre-wrap text-xs">{{ formatJson(rollout.task_config_json) }}</pre>
      </details>
      <details v-for="(conversation, index) in rollout.conversations" :key="index">
        <summary class="cursor-pointer text-sm">Conversation {{ index + 1 }}</summary>
        <pre v-if="conversation.messages_json" class="mt-2 max-h-96 overflow-auto whitespace-pre-wrap text-xs">{{ formatJson(conversation.messages_json) }}</pre>
      </details>
      <div v-for="(grade, index) in [...rollout.grades, ...rollout.conversations.flatMap(c => c.turns.flatMap(t => t.grades))]" :key="index" class="space-y-2 border-t border-surface-border pt-3 text-sm">
        <p><span class="font-semibold">{{ grade.stage }}</span> · {{ grade.outcome }}<template v-if="grade.score !== null"> · {{ grade.score }}</template></p>
        <p v-if="grade.reason">{{ grade.reason }}</p>
        <p v-if="grade.exit_code !== null">Exit code {{ grade.exit_code }}</p>
        <details v-if="grade.stdout !== null">
          <summary class="cursor-pointer">stdout{{ grade.stdout_truncated ? ' (truncated)' : '' }}</summary>
          <pre class="mt-2 max-h-96 overflow-auto whitespace-pre-wrap text-xs">{{ grade.stdout }}</pre>
        </details>
        <details v-if="grade.stderr !== null">
          <summary class="cursor-pointer">stderr{{ grade.stderr_truncated ? ' (truncated)' : '' }}</summary>
          <pre class="mt-2 max-h-96 overflow-auto whitespace-pre-wrap text-xs">{{ grade.stderr }}</pre>
        </details>
      </div>
    </div>
  </section>
</template>
