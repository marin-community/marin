<script setup lang="ts">
/**
 * An agent trajectory as a transcript: the agent and run totals, a step outline to jump from,
 * search across messages, tool calls and outputs, and one card per step. `step` is the linked step.
 */
import { computed, nextTick, onMounted, ref, watch } from 'vue'
import type { Trajectory } from '@/types/trajectory'
import { stepMatches, stepSummary, transcriptFromTrajectory } from '@/utils/transcript'
import TranscriptStepCard from '@/components/samples/TranscriptStepCard.vue'

const props = defineProps<{ trajectory: Trajectory; step: number | null }>()
const emit = defineEmits<{ 'update:step': [step: number] }>()

const query = ref('')
const open = ref(false)

const transcript = computed(() => transcriptFromTrajectory(props.trajectory))
const shown = computed(() => transcript.value.steps.filter((step) => stepMatches(step, query.value)))

async function scrollToStep() {
  if (props.step === null) return
  await nextTick()
  document.getElementById(`step-${props.step}`)?.scrollIntoView({ block: 'start' })
}
onMounted(scrollToStep)
watch(() => props.step, scrollToStep)
</script>

<template>
  <div class="space-y-3">
    <div class="flex flex-wrap items-center gap-2 text-xs text-text-secondary">
      <span v-if="transcript.agent" class="font-mono">
        {{ transcript.agent }}<span v-if="transcript.agentVersion" class="text-text-muted"> v{{ transcript.agentVersion }}</span>
      </span>
      <span v-if="transcript.model" class="font-mono text-text-muted">{{ transcript.model }}</span>
      <span class="tabular-nums text-text-muted">{{ transcript.steps.length }} steps</span>
      <span
        v-for="[name, value] in transcript.totals"
        :key="name"
        class="rounded border border-surface-border px-1.5 py-0.5 font-mono tabular-nums text-text-muted"
      >{{ name }} {{ value }}</span>
    </div>

    <div class="flex flex-wrap items-center gap-2">
      <input
        v-model="query"
        type="search"
        aria-label="Search transcript"
        placeholder="Search messages, tool calls and output"
        class="min-w-[16rem] flex-1 rounded border border-surface-border bg-surface px-2 py-1 text-sm"
      />
      <span v-if="query.trim()" class="text-xs tabular-nums text-text-muted">
        {{ shown.length }} of {{ transcript.steps.length }} steps
      </span>
      <button
        class="rounded border border-surface-border px-2 py-1 text-xs hover:bg-surface-raised"
        @click="open = !open"
      >{{ open ? 'Collapse all' : 'Expand all' }}</button>
    </div>

    <div class="grid gap-4 lg:grid-cols-[15rem_minmax(0,1fr)]">
      <nav
        aria-label="Steps"
        class="hidden lg:block sticky top-16 self-start max-h-[calc(100vh-5rem)] overflow-auto rounded border border-surface-border bg-surface text-xs"
      >
        <a
          v-for="item in shown"
          :key="item.id"
          :href="`#step-${item.id}`"
          class="flex items-baseline gap-2 border-b border-surface-border-subtle px-2 py-1 hover:bg-surface-raised"
          :class="item.id === step ? 'bg-accent-subtle text-accent' : 'text-text-secondary'"
          @click.prevent="emit('update:step', item.id)"
        >
          <span class="w-6 shrink-0 text-right font-mono tabular-nums text-text-muted">{{ item.id }}</span>
          <span class="w-10 shrink-0 text-[10px] uppercase tracking-wider text-text-muted">{{ item.source }}</span>
          <span v-if="item.notRun" class="shrink-0 font-semibold text-status-danger" title="The harness ran nothing from this reply">✗</span>
          <span class="truncate" :class="[item.calls.length ? 'font-mono' : '', item.notRun ? 'text-status-danger' : '']">{{ stepSummary(item) }}</span>
        </a>
      </nav>

      <div class="min-w-0 space-y-2">
        <p v-if="shown.length === 0" class="py-6 text-center text-sm text-text-muted">No steps match the search.</p>
        <TranscriptStepCard
          v-for="item in shown"
          :key="item.id"
          :step="item"
          :open="open"
          :focused="item.id === step"
          @focus="emit('update:step', item.id)"
        />
      </div>
    </div>
  </div>
</template>
