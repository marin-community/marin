<script setup lang="ts">
/**
 * Monospace text that shows its first lines until expanded: tool output, long arguments, verifier
 * logs. `open` expands it from outside, for the transcript's expand-all control.
 */
import { computed, ref, watch } from 'vue'

const props = withDefaults(
  defineProps<{ text: string; open?: boolean; tone?: 'removed' | 'added' | null }>(),
  { open: false, tone: null },
)

const PREVIEW_LINES = 20
const PREVIEW_CHARS = 2000

const expanded = ref(props.open)
watch(() => props.open, (open) => {
  expanded.value = open
})

const lineCount = computed(() => props.text.split('\n').length)
const preview = computed(() => props.text.split('\n').slice(0, PREVIEW_LINES).join('\n').slice(0, PREVIEW_CHARS))
const long = computed(() => preview.value.length < props.text.length)

const TONE_CLASS = {
  removed: 'border-status-danger-border bg-status-danger-bg',
  added: 'border-status-success-border bg-status-success-bg',
}
const toneClass = computed(() => (props.tone ? TONE_CLASS[props.tone] : 'border-surface-border bg-surface-sunken'))
</script>

<template>
  <div>
    <pre
      class="rounded border p-2 text-[12px] font-mono whitespace-pre-wrap [overflow-wrap:anywhere]"
      :class="toneClass"
    >{{ expanded || !long ? text : `${preview}…` }}</pre>
    <button
      v-if="long"
      class="mt-1 text-xs text-accent hover:text-accent-hover hover:underline"
      @click="expanded = !expanded"
    >{{ expanded ? 'Collapse' : `Show all ${lineCount} lines (${text.length} chars)` }}</button>
  </div>
</template>
