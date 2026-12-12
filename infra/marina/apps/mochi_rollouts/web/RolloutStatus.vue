<script setup lang="ts">
// Copyright The Marin Authors
// SPDX-License-Identifier: Apache-2.0

import type { RolloutSummary } from "./archives";

defineProps<{ summary: RolloutSummary | null | undefined; selected: boolean }>();

const outcomes = {
  pass: { symbol: "✓", label: "Pass" },
  partial: { symbol: "◐", label: "Partial" },
  fail: { symbol: "✗", label: "Fail" },
  no_response: { symbol: "∅", label: "No response" },
  verifier_error: { symbol: "!", label: "Verifier error" },
  unscored: { symbol: "–", label: "Unscored" },
};

const stopLabels = new Map([
  ["stop", "Finished"],
  ["length", "Length limit"],
  ["max_tokens", "Token limit"],
  ["tool_calls", "Tool call"],
]);

const rewardFormat = new Intl.NumberFormat(undefined, { maximumFractionDigits: 3 });
</script>

<template>
  <span v-if="summary" class="rollout-status" :title="summary.member_count > 1 && !selected ? 'Status of the first conversation' : undefined">
    <span class="outcome" :data-outcome="summary.outcome">
      <span aria-hidden="true">{{ outcomes[summary.outcome].symbol }}</span>
      {{ outcomes[summary.outcome].label }}
    </span>
    <span v-if="summary.stop_reason" class="ending" :title="`Stop reason: ${summary.stop_reason}`">
      {{ stopLabels.get(summary.stop_reason) ?? summary.stop_reason.replace(/_/g, " ") }}
    </span>
    <span v-if="summary.reward !== null" class="rollout-reward" :title="`Reward: ${summary.reward}`">
      Reward {{ rewardFormat.format(summary.reward) }}
    </span>
    <span v-if="summary.member_count > 1" class="conversation-count" :title="`${summary.member_count} stored records in this rollout`">
      +{{ summary.member_count - 1 }}
    </span>
  </span>
  <span v-else-if="summary === null" class="rollout-status muted-status">Status unavailable</span>
  <span v-else class="rollout-status muted-status">Loading status…</span>
</template>
