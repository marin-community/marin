<script setup lang="ts">
/**
 * What a Harbor trial's verifier printed while grading: the per-test outcomes pytest reported, then
 * each output stream. Streams load when the Scoring tab opens.
 */
import { computed, ref, watch } from 'vue'
import { fetchSampleArtifact } from '@/composables/sampleArtifact'
import { verifierTests } from '@/utils/samples'
import ExpandableText from '@/components/samples/ExpandableText.vue'

const props = defineProps<{ runId: string; uris: { stdout: string; stderr: string } }>()

interface Stream {
  name: string
  text: string | null
  reason: string | null
}

const streams = ref<Stream[]>([])
const loading = ref(false)
let generation = 0

async function load() {
  const current = ++generation
  streams.value = []
  loading.value = true
  const loaded = await Promise.all(
    Object.entries(props.uris).map(async ([name, uri]): Promise<Stream> => {
      try {
        const artifact = await fetchSampleArtifact(props.runId, uri)
        return { name, text: artifact.text, reason: artifact.reason }
      } catch (e) {
        return { name, text: null, reason: e instanceof Error ? e.message : String(e) }
      }
    }),
  )
  if (current !== generation) return
  streams.value = loaded
  loading.value = false
}
watch(() => [props.runId, props.uris] as const, load, { immediate: true })

const tests = computed(() => verifierTests(streams.value.map((stream) => stream.text ?? '').join('\n')))

function outcomeClass(outcome: string): string {
  if (outcome === 'PASSED' || outcome === 'XFAIL') return 'bg-status-success-bg text-status-success border-status-success-border'
  if (outcome === 'SKIPPED') return 'bg-surface-sunken text-text-muted border-surface-border'
  return 'bg-status-danger-bg text-status-danger border-status-danger-border'
}
</script>

<template>
  <section>
    <h3 class="text-xs font-semibold uppercase tracking-wider text-text-secondary mb-1">Verifier output</h3>
    <p v-if="loading" class="text-sm text-text-muted">Loading verifier output…</p>
    <div v-else class="space-y-3">
      <ul v-if="tests.length" class="rounded border border-surface-border bg-surface divide-y divide-surface-border-subtle">
        <li v-for="test in tests" :key="test.name" class="flex items-baseline gap-2 px-2 py-1 text-xs">
          <span class="rounded border px-1 py-0.5 text-[10px] font-medium" :class="outcomeClass(test.outcome)">{{ test.outcome }}</span>
          <span class="font-mono [overflow-wrap:anywhere]">{{ test.name }}</span>
        </li>
      </ul>
      <div v-for="stream in streams" :key="stream.name">
        <div class="mb-0.5 text-[10px] uppercase tracking-wider text-text-muted">{{ stream.name }}</div>
        <ExpandableText v-if="stream.text" :text="stream.text" />
        <p v-else class="text-xs text-text-muted">{{ stream.text === '' ? 'Empty.' : `Unavailable — ${stream.reason}` }}</p>
      </div>
    </div>
  </section>
</template>
