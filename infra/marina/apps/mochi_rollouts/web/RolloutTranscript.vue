<script setup lang="ts">
// Copyright The Marin Authors
// SPDX-License-Identifier: Apache-2.0

import { computed, ref, watch } from "vue";
import TranscriptStepCard from "@/components/samples/TranscriptStepCard.vue";
import { skyrlTurnsToTrajectory } from "@/utils/skyrlTrajectory";
import { stepMatches, transcriptFromTrajectory } from "@/utils/transcript";

const props = defineProps<{ text: string }>();
const query = ref("");
const expanded = ref(false);
const focused = ref<number | null>(null);

const record = computed(() => {
  try {
    return JSON.parse(props.text);
  } catch {
    // Show line-delimited or unrecognized data in the raw record panel.
    return null;
  }
});
const transcript = computed(() => {
  if (!record.value || Array.isArray(record.value)) return null;
  const trajectory = skyrlTurnsToTrajectory(record.value);
  if (!trajectory) return null;
  const result = transcriptFromTrajectory(trajectory);
  const shownThinking = new Set<string>();
  for (const step of result.steps) {
    if (step.source !== "agent") continue;
    const pattern = /<\|start_think\|>(.*?)(?:<\|end_think\|>|$)/gs;
    const tagged = [...step.message.matchAll(pattern)].map((match) => match[1]);
    const thinking = [step.reasoning, ...tagged].map((part) => part.trim()).filter(Boolean);
    step.reasoning = thinking.filter((part) => {
      if (shownThinking.has(part)) return false;
      shownThinking.add(part);
      return true;
    }).join("\n\n");
    step.message = step.message.replace(pattern, "").trim();
  }
  return result;
});
const shown = computed(() => transcript.value?.steps.filter((step) => stepMatches(step, query.value)) ?? []);
const instance = computed(() => record.value?.trajectory?.instance_id ?? record.value?.uid);
const facts = computed(() => {
  const row = record.value;
  const step = row?.global_step ?? row?.step ?? row?.ordinal;
  const reward = row?.reward?.outcome ?? row?.reward;
  const status = row?.verification_result?.status ?? row?.verification?.status;
  return [
    ["Training step", step],
    ["Reward", reward],
    ["Verification", status],
    ["Stop reason", row?.response?.stop_reason ?? row?.stop_reason],
  ].filter(([, value]) => typeof value === "number" || (typeof value === "string" && value.length));
});

watch(() => props.text, () => {
  query.value = "";
  expanded.value = false;
  focused.value = null;
});
</script>

<template>
  <div v-if="transcript" class="transcript">
    <div class="transcript-heading">
      <div>
        <h2>Conversation</h2>
        <p v-if="instance" class="instance" :title="instance">{{ instance }}</p>
      </div>
      <dl class="rollout-facts">
        <div v-for="[label, value] in facts" :key="label">
          <dt>{{ label }}</dt>
          <dd>{{ value }}</dd>
        </div>
      </dl>
    </div>
    <div class="transcript-controls">
      <input v-model="query" type="search" aria-label="Search transcript" placeholder="Search transcript" />
      <button type="button" @click="expanded = !expanded">{{ expanded ? "Collapse all" : "Expand all" }}</button>
    </div>
    <p v-if="!shown.length" class="empty">No matching turns.</p>
    <TranscriptStepCard
      v-for="step in shown"
      :key="step.id"
      :step="step"
      :open="expanded"
      :focused="step.id === focused"
      @focus="focused = step.id"
    />
  </div>
  <details class="raw" :open="!transcript">
    <summary>Raw record</summary>
    <pre>{{ record ? JSON.stringify(record, null, 2) : text }}</pre>
  </details>
</template>
