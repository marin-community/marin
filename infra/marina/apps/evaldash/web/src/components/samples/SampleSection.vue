<script setup lang="ts">
/** A titled panel on a sample tab, so every tab's sections share one frame. */
defineProps<{ title: string }>()
</script>

<template>
  <section class="rounded border border-surface-border bg-surface">
    <h3 class="border-b border-surface-border px-3 py-2 text-xs font-semibold uppercase tracking-wider text-text-secondary">
      {{ title }}
    </h3>
    <div class="p-3"><slot /></div>
  </section>
</template>
