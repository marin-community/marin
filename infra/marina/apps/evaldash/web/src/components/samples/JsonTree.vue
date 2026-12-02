<script setup lang="ts">
/**
 * A JSON value as nested key/value rows: scalars inline, long or multi-line strings as expandable
 * text under their key, and objects and arrays as collapsible groups that start expanded when they have few entries.
 */
import { computed } from 'vue'
import ExpandableText from '@/components/samples/ExpandableText.vue'
import { startsExpanded } from '@/utils/jsonTree'

const props = defineProps<{ value: unknown; open?: boolean }>()

const entries = computed<[string, unknown][] | null>(() => {
  const value = props.value
  if (!nested(value)) return null
  return Array.isArray(value) ? value.map((item, index) => [String(index), item]) : Object.entries(value)
})

function nested(value: unknown): value is object {
  return typeof value === 'object' && value !== null && Object.keys(value).length > 0
}

function summary(value: unknown): string {
  return Array.isArray(value) ? `${value.length} items` : `${Object.keys(value as object).length} fields`
}

const INLINE_STRING_CHARS = 120

function longText(value: unknown): value is string {
  return typeof value === 'string' && (value.includes('\n') || value.length > INLINE_STRING_CHARS)
}

function scalar(value: unknown): string {
  if (typeof value === 'string') return value
  return JSON.stringify(value)
}
</script>

<template>
  <div v-if="entries" class="space-y-1">
    <template v-for="[key, item] in entries" :key="key">
      <details v-if="nested(item)" :open="open || startsExpanded(item)">
        <summary class="cursor-pointer text-xs font-mono text-text-secondary">
          {{ key }} <span class="text-text-muted">· {{ summary(item) }}</span>
        </summary>
        <div class="ml-3 mt-1 border-l border-surface-border pl-3"><JsonTree :value="item" :open="open" /></div>
      </details>
      <div v-else-if="longText(item)">
        <div class="mb-0.5 text-xs font-mono text-text-secondary">{{ key }}</div>
        <ExpandableText :text="item" :open="open" />
      </div>
      <div v-else class="grid grid-cols-[minmax(6rem,14rem)_minmax(0,1fr)] gap-3 text-xs">
        <span class="font-mono text-text-secondary [overflow-wrap:anywhere]">{{ key }}</span>
        <span class="font-mono whitespace-pre-wrap [overflow-wrap:anywhere]">{{ scalar(item) }}</span>
      </div>
    </template>
  </div>
  <span v-else class="text-xs font-mono whitespace-pre-wrap [overflow-wrap:anywhere]">{{ scalar(value) }}</span>
</template>
