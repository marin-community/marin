<script setup lang="ts">
/**
 * Renders a free-form generative sample that recorded no conversation: the prompt (as a chat
 * transcript when the row carries `prompt_messages`, else a collapsed text block), the generated
 * output with code fences split out, and the extracted answer beside its reference.
 */
import type { SampleRow } from '@/types/api'
import AnswerStrip from '@/components/samples/AnswerStrip.vue'
import PromptBlock from '@/components/samples/PromptBlock.vue'
import ChatTranscript from '@/components/samples/ChatTranscript.vue'
import FencedText from '@/components/samples/FencedText.vue'

defineProps<{ sample: SampleRow }>()
</script>

<template>
  <div class="space-y-4">
    <div>
      <h3 class="text-xs font-semibold uppercase tracking-wider text-text-secondary mb-1">Prompt</h3>
      <ChatTranscript v-if="sample.prompt_messages" :messages="sample.prompt_messages" />
      <PromptBlock v-else :text="sample.prompt_text ?? ''" />
    </div>

    <div>
      <h3 class="text-xs font-semibold uppercase tracking-wider text-text-secondary mb-1">Model output</h3>
      <div class="rounded border border-surface-border bg-surface p-3">
        <FencedText :text="sample.output ?? ''" />
      </div>
    </div>

    <AnswerStrip :sample="sample" />
  </div>
</template>
