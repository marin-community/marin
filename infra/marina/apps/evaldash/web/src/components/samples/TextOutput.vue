<script setup lang="ts">
/**
 * What a tool or the environment returned. Output a tool wrapped in a JSON object is shown field by
 * field, so its text reads as lines; anything else is shown as written.
 */
import { computed } from 'vue'
import ExpandableText from '@/components/samples/ExpandableText.vue'
import JsonTree from '@/components/samples/JsonTree.vue'
import { wrappedOutput } from '@/utils/transcript'

const props = defineProps<{ text: string; open?: boolean }>()
const fields = computed(() => wrappedOutput(props.text))
</script>

<template>
  <JsonTree v-if="fields" :value="fields" :open="open" />
  <ExpandableText v-else :text="text" :open="open" />
</template>
