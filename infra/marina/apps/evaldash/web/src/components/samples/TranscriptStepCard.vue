<script setup lang="ts">
/**
 * One step of an agent transcript: who spoke, when and at what token cost; the model's reasoning
 * (collapsed); its message; and each tool call with its arguments and the output it produced.
 */
import { computed, ref, watch } from 'vue'
import Prose from '@marina/Prose.vue'
import ExpandableText from '@/components/samples/ExpandableText.vue'
import JsonTree from '@/components/samples/JsonTree.vue'
import TextOutput from '@/components/samples/TextOutput.vue'
import {
  escapesWrittenOut,
  formatElapsed,
  toolArguments,
  writtenAsData,
  type TranscriptStep,
} from '@/utils/transcript'

const props = defineProps<{ step: TranscriptStep; open: boolean; focused: boolean }>()
defineEmits<{ focus: [] }>()

const MESSAGE_PREVIEW_CHARS = 3000

// Prose rendering reads markdown out of a message, which can hide what was written; raw shows the exact text.
const raw = ref(false)
const messageOpen = ref(props.open)
// A turn that is all reasoning, with no reply and no tool call, has nothing else to show.
const onlyReasoning = computed(() => !props.step.message && !props.step.calls.length)
const reasoningOpen = ref(props.open || onlyReasoning.value)
watch(() => props.open, (open) => {
  messageOpen.value = open
  reasoningOpen.value = open || onlyReasoning.value
})

const longMessage = computed(() => props.step.message.length > MESSAGE_PREVIEW_CHARS)

// A left-border accent per turn source, matching the chat transcript palette.
const SOURCE_BORDER: Record<string, string> = {
  user: 'border-l-accent',
  agent: 'border-l-status-success',
  system: 'border-l-text-muted',
}
const borderClass = computed(() =>
  props.step.notRun ? 'border-l-status-danger' : (SOURCE_BORDER[props.step.source] ?? 'border-l-surface-border'),
)
</script>

<template>
  <article
    :id="`step-${step.id}`"
    class="scroll-mt-16 rounded border border-surface-border bg-surface border-l-4 p-3 space-y-2"
    :class="[borderClass, focused ? 'shadow-[0_0_0_2px_var(--c-accent)]' : '']"
  >
    <header class="flex flex-wrap items-center gap-2 text-[10px] uppercase tracking-wider text-text-muted">
      <a
        :href="`#step-${step.id}`"
        class="font-semibold hover:text-accent hover:underline"
        title="Link to this step"
        @click.prevent="$emit('focus')"
      >Step {{ step.id }}</a>
      <span class="rounded bg-surface-sunken px-1 py-0.5 font-medium">{{ step.source }}</span>
      <span
        v-for="[name, value] in step.annotations"
        :key="name"
        class="rounded bg-surface-sunken px-1 py-0.5 font-medium normal-case"
      >{{ name }}: {{ value }}</span>
      <span v-if="step.model" class="font-mono normal-case text-text-secondary">{{ step.model }}</span>
      <span v-if="step.elapsed !== null" class="font-mono normal-case tabular-nums">{{ formatElapsed(step.elapsed) }}</span>
      <span
        v-for="[name, value] in step.usage"
        :key="name"
        class="font-mono normal-case tabular-nums"
      >{{ name }} {{ value }}</span>
      <button
        v-if="step.raw"
        class="ml-auto normal-case text-accent hover:text-accent-hover hover:underline"
        :aria-pressed="raw"
        title="Show the message exactly as recorded"
        @click="raw = !raw"
      >{{ raw ? 'Rendered' : 'Raw' }}</button>
    </header>

    <p
      v-if="step.notRun"
      role="alert"
      class="rounded border border-status-danger-border bg-status-danger-bg px-3 py-2 text-sm text-status-danger"
    ><strong>Not run:</strong> {{ step.notRun }}. Nothing in it was executed.</p>

    <details v-if="step.reasoning" :open="reasoningOpen" @toggle="reasoningOpen = ($event.target as HTMLDetailsElement).open">
      <summary class="cursor-pointer text-xs text-text-muted hover:text-text-secondary">
        Reasoning · {{ step.reasoning.length }} chars<span v-if="onlyReasoning"> · no reply text</span>
      </summary>
      <div class="mt-1 border-l-2 border-surface-border pl-3 text-[13px] text-text-secondary whitespace-pre-wrap [overflow-wrap:anywhere]">{{ step.reasoning }}</div>
    </details>

    <ExpandableText v-if="raw" :text="step.raw" :open="open" />
    <div v-else-if="step.message && writtenAsData(step.message)">
      <p class="mb-1 text-[11px] text-text-muted">Shown with string escapes written out for reading. Raw has the exact text.</p>
      <ExpandableText :text="escapesWrittenOut(step.message)" :open="open" />
    </div>
    <div v-else-if="step.message">
      <div :class="longMessage && !messageOpen ? 'max-h-72 overflow-hidden' : ''" class="text-sm">
        <Prose :text="step.message" />
      </div>
      <button
        v-if="longMessage"
        class="mt-1 text-xs text-accent hover:text-accent-hover hover:underline"
        @click="messageOpen = !messageOpen"
      >{{ messageOpen ? 'Collapse' : `Show full message (${step.message.length} chars)` }}</button>
    </div>

    <section
      v-for="(call, i) in step.calls"
      :key="call.id ?? i"
      :aria-label="`Tool call ${call.name}`"
      class="rounded border border-surface-border bg-surface-raised p-2 space-y-1.5"
    >
      <div class="flex flex-wrap items-baseline gap-x-3 gap-y-1 text-[11px] font-mono">
        <span class="font-semibold text-accent">{{ call.name }}</span>
        <template v-for="argument in toolArguments(call.arguments)" :key="argument.name">
          <span v-if="!argument.block" class="text-text-secondary">
            <span class="text-text-muted">{{ argument.name }}=</span>{{ argument.text }}
          </span>
        </template>
        <span v-if="call.id" class="ml-auto text-text-muted">{{ call.id }}</span>
      </div>
      <template v-for="argument in toolArguments(call.arguments)" :key="argument.name">
        <div v-if="argument.block">
          <div class="mb-0.5 text-[10px] uppercase tracking-wider text-text-muted">{{ argument.name }}</div>
          <JsonTree v-if="argument.structure" :value="argument.structure" :open="open" />
          <ExpandableText v-else :text="argument.text" :tone="argument.tone" :open="open" />
        </div>
      </template>
      <div v-if="call.result !== null">
        <div class="mb-0.5 text-[10px] uppercase tracking-wider text-text-muted">Output</div>
        <TextOutput :text="call.result" :open="open" />
      </div>
      <p v-else-if="!step.outputs.length" class="text-[11px] text-text-muted">No output recorded.</p>
    </section>

    <div v-for="(output, i) in step.outputs" :key="i">
      <div class="mb-0.5 text-[10px] uppercase tracking-wider text-text-muted">Observation</div>
      <TextOutput :text="output" :open="open" />
    </div>
  </article>
</template>
