<script setup lang="ts">
import type { Conversation } from '../lib/types'

defineProps<{
  conversations: Conversation[]
  activeId: string
  /** Whether the chat history sidebar is expanded (drawer on mobile, docked column on desktop). */
  open: boolean
}>()

const emit = defineEmits<{
  select: [id: string]
  new: []
  remove: [id: string]
  clear: []
  close: []
}>()

function timeAgo(timestamp: number): string {
  const seconds = Math.max(0, Math.floor((Date.now() - timestamp) / 1000))
  if (seconds < 60) return 'just now'
  if (seconds < 3600) return `${Math.floor(seconds / 60)}m ago`
  if (seconds < 86400) return `${Math.floor(seconds / 3600)}h ago`
  return `${Math.floor(seconds / 86400)}d ago`
}

function confirmClear() {
  if (window.confirm('Delete all saved conversations?')) emit('clear')
}
</script>

<template>
  <div
    v-if="open"
    class="fixed inset-0 z-10 bg-black/30 md:hidden"
    aria-hidden="true"
    @click="emit('close')"
  ></div>
  <aside
    data-testid="history-sidebar"
    class="w-64 shrink-0 flex-col border-r border-surface-border bg-surface-raised"
    :class="open ? 'absolute inset-y-0 left-0 z-20 flex shadow-xl md:static md:z-auto md:shadow-none' : 'hidden'"
  >
    <div class="flex items-center gap-2 p-3">
      <button
        class="flex-1 rounded-lg bg-accent px-3 py-2 text-sm font-semibold text-surface transition-colors hover:bg-accent-hover"
        @click="emit('new')"
      >
        New chat
      </button>
      <button
        type="button"
        class="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-surface-border text-text-muted transition-colors hover:text-text"
        title="Collapse chat history"
        aria-label="Collapse chat history"
        @click="emit('close')"
      >
        <svg class="h-4 w-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
          <path d="M15 18l-6-6 6-6" />
        </svg>
      </button>
    </div>
    <div class="flex-1 space-y-0.5 overflow-y-auto px-2 pb-2">
      <div
        v-for="conversation in conversations"
        :key="conversation.id"
        class="group flex cursor-pointer items-center gap-1 rounded-lg px-2.5 py-2 text-sm"
        :class="
          conversation.id === activeId ? 'bg-accent-subtle text-text' : 'text-text-secondary hover:bg-surface-sunken'
        "
        @click="emit('select', conversation.id)"
      >
        <div class="min-w-0 flex-1">
          <div class="truncate">{{ conversation.title || 'Untitled' }}</div>
          <div class="text-xs text-text-muted">{{ timeAgo(conversation.updatedAt) }}</div>
        </div>
        <button
          class="px-1 text-text-muted opacity-0 transition-opacity hover:text-status-danger group-hover:opacity-100"
          title="Delete conversation"
          @click.stop="emit('remove', conversation.id)"
        >
          ×
        </button>
      </div>
      <div v-if="!conversations.length" class="px-2.5 py-2 text-xs leading-relaxed text-text-muted">
        No saved chats yet. Conversations are stored in this browser.
      </div>
    </div>
    <div v-if="conversations.length" class="border-t border-surface-border p-3">
      <button class="text-xs text-text-muted transition-colors hover:text-status-danger" @click="confirmClear">
        Clear history
      </button>
    </div>
  </aside>
</template>
