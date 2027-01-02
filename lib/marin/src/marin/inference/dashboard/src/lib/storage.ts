import { DEFAULT_THINKING_MODE, ThinkingMode } from './chat_template'
import { DEFAULT_MAX_TOKENS, defaultMaxTokensForContext } from './voice_config'
import type { Conversation, SamplingParams } from './types'

export { DEFAULT_MAX_TOKENS, defaultMaxTokensForContext }

const CONVERSATIONS_KEY = 'marin-serve:conversations:v1'
const PARAMS_KEY = 'marin-serve:params:v4'
const LEGACY_PARAMS_KEYS = ['marin-serve:params:v3', 'marin-serve:params:v2', 'marin-serve:params:v1'] as const
const SIDEBAR_OPEN_KEY = 'marin-serve:sidebar-open:v1'
const MAX_CONVERSATIONS = 100

const LEGACY_DEFAULT_MAX_TOKENS = new Set([1024, 4096, 16384])

export const DEFAULT_PARAMS: SamplingParams = {
  temperature: 0.7,
  maxTokens: DEFAULT_MAX_TOKENS,
  topP: 1.0,
  maxToolRounds: 0,
}

export function loadSidebarOpen(defaultOpen: boolean): boolean {
  try {
    const raw = localStorage.getItem(SIDEBAR_OPEN_KEY)
    if (raw === 'true') return true
    if (raw === 'false') return false
    return defaultOpen
  } catch {
    return defaultOpen
  }
}

export function saveSidebarOpen(open: boolean): void {
  try {
    localStorage.setItem(SIDEBAR_OPEN_KEY, String(open))
  } catch {
    // Ignore storage errors.
  }
}

export function hasCustomMaxTokens(): boolean {
  try {
    const raw = localStorage.getItem(PARAMS_KEY)
    if (!raw) return false
    const parsed = JSON.parse(raw)
    return typeof parsed?.maxTokens === 'number' && parsed.maxTokens !== DEFAULT_MAX_TOKENS
  } catch {
    return false
  }
}

export function newId(): string {
  return crypto.randomUUID ? crypto.randomUUID() : `${Date.now()}-${Math.random().toString(36).slice(2)}`
}

export function newConversation(model: string, defaultSystem = ''): Conversation {
  const now = Date.now()
  return {
    id: newId(),
    title: '',
    model,
    system: defaultSystem,
    pythonTools: '',
    shellWorkspace: null,
    webSearch: false,
    thinkingMode: DEFAULT_THINKING_MODE,
    customInstructions: '',
    createdAt: now,
    updatedAt: now,
    messages: [],
  }
}

export function loadConversations(): Conversation[] {
  try {
    const raw = localStorage.getItem(CONVERSATIONS_KEY)
    if (!raw) return []
    const parsed = JSON.parse(raw)
    if (!Array.isArray(parsed)) return []
    return parsed.map((conversation) => ({
      ...conversation,
      pythonTools: conversation.pythonTools ?? '',
      shellWorkspace: conversation.shellWorkspace
        ? { repositoryUrl: '', commits: [], ...conversation.shellWorkspace }
        : null,
      webSearch: conversation.webSearch ?? false,
      thinkingMode: conversation.thinkingMode ?? DEFAULT_THINKING_MODE,
      customInstructions: conversation.customInstructions ?? '',
    }))
  } catch {
    return []
  }
}

export function saveConversations(conversations: Conversation[]): void {
  const kept = [...conversations].sort((a, b) => b.updatedAt - a.updatedAt).slice(0, MAX_CONVERSATIONS)
  try {
    localStorage.setItem(CONVERSATIONS_KEY, JSON.stringify(kept))
  } catch (error) {
    // Quota exhaustion must not break the chat itself; history just stops persisting.
    console.warn('failed to persist conversations', error)
  }
}

export function loadParams(): SamplingParams {
  try {
    const raw = localStorage.getItem(PARAMS_KEY)
    if (raw) return { ...DEFAULT_PARAMS, ...JSON.parse(raw) }
    for (const key of LEGACY_PARAMS_KEYS) {
      const legacy = localStorage.getItem(key)
      if (!legacy) continue
      const parsed = JSON.parse(legacy)
      const upgradedMaxTokens =
        typeof parsed?.maxTokens === 'number' && !LEGACY_DEFAULT_MAX_TOKENS.has(parsed.maxTokens)
          ? parsed.maxTokens
          : DEFAULT_MAX_TOKENS
      return { ...DEFAULT_PARAMS, ...parsed, maxTokens: upgradedMaxTokens }
    }
    return { ...DEFAULT_PARAMS }
  } catch {
    return { ...DEFAULT_PARAMS }
  }
}

export function saveParams(params: SamplingParams): void {
  try {
    localStorage.setItem(PARAMS_KEY, JSON.stringify(params))
  } catch (error) {
    console.warn('failed to persist params', error)
  }
}
