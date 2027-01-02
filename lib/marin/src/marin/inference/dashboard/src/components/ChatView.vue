<script setup lang="ts">
import { computed, nextTick, onUnmounted, reactive, ref, watch } from 'vue'
import {
  fetchToolDefinitions,
  invokeShell,
  invokeTool,
  invokeWebSearch,
  isAbortError,
  requestCompletion,
} from '../lib/api'
import { chatTemplateRequestFields, ThinkingMode } from '../lib/chat_template'
import { COMPOSER_HINT, isSendKey } from '../lib/composer_keys'
import { CHAT_EXAMPLES } from '../lib/examples'
import type { ChatExample } from '../lib/examples'
import { modelMessages } from '../lib/python_tools'
import type { ModelMessage, ToolDefinition } from '../lib/python_tools'
import { plainTextChat } from '../lib/plain_text_chat'
import {
  BASH_TOOL_DEFINITION,
  BASH_TOOL_NAME,
  bashCommand,
  parseWorkspaceFiles,
} from '../lib/shell_workspace'
import { SentenceStreamSplitter } from '../lib/speech_stream'
import { splitThinking } from '../lib/thinking'
import { WEB_SEARCH_TOOL_DEFINITION, WEB_SEARCH_TOOL_NAME } from '../lib/web_search'
import { requestDebugData, vllmDebugStreamOptions } from '../lib/vllm_debug'
import type { VllmRequestDebug } from '../lib/vllm_debug'
import {
  BROWSER_KOKORO_VOICES,
  defaultVoiceSelection,
  HandsFreeListener,
  hasSavedVoiceSettings,
  hasWebGpu,
  isLikelyMobileDevice,
  loadVoiceSettings,
  MicRecorder,
  recordAutoSubmitTelemetry,
  saveVoiceSettings,
  shouldAutoUseHostedStt,
  transcribeAudio,
  VAD_SILENCE_OPTIONS_MS,
  VoicePlaybackQueue,
  type RecordedAudio,
} from '../lib/voice_engine'
import {
  appendToolCallDelta,
  createToolCallAccumulator,
  finalizeToolCalls,
  inlineToolCalls,
  runToolRounds,
} from '../lib/tool_calls'
import { newId } from '../lib/storage'
import type {
  AssistantMessage,
  ChatTemplateProtocol,
  Conversation,
  SamplingParams,
  ServingAudioInfo,
  ToolCall,
  ToolMessage,
} from '../lib/types'
import MessageBubble from './MessageBubble.vue'
import ShellWorkspacePanel from './ShellWorkspacePanel.vue'

const props = defineProps<{
  conversation: Conversation
  params: SamplingParams
  model: string
  displayName?: string | null
  hasChatTemplate: boolean
  chatTemplateProtocol: ChatTemplateProtocol | null
  streaming: boolean
  maxModelLen?: number | null
  baseUrl?: string
  composerMode?: 'embedded' | 'external'
  webSearchAvailable?: boolean
  audioInfo?: ServingAudioInfo | null
}>()

const emit = defineEmits<{ persist: [] }>()

const draft = ref('')
const busy = ref(false)
const showTools = ref(false)
const showWorkspace = ref(false)
const showRawChat = ref(false)
const showVllmDebug = ref(false)
const showMobileControls = ref(false)
const rawChat = computed(() => plainTextChat(props.conversation))
const scroller = ref<HTMLElement | null>(null)
const composer = ref<HTMLTextAreaElement | null>(null)
let abort: AbortController | null = null

const hadSavedVoiceSettings = hasSavedVoiceSettings()
const voiceSettings = reactive(loadVoiceSettings())
watch(voiceSettings, () => saveVoiceSettings(voiceSettings))
const speaking = ref(false)
const audioReconnecting = ref(false)
const recording = ref(false)
const transcribing = ref(false)
const handsFreeActive = ref(false)
const handsFreeHearing = ref(false)
const micLevel = ref(0)
const voiceStatus = ref('')
const voiceError = ref('')
const micRecorder = new MicRecorder()
const handsFreeListener = new HandsFreeListener({
  silenceMs: voiceSettings.vadSilenceMs,
  pauseWhileSpeaking: voiceSettings.vadPauseWhileSpeaking,
})
let sttAbort: AbortController | null = null
const voiceQueue = new VoicePlaybackQueue({
  onSpeakingChange: (active) => {
    speaking.value = active
  },
  onStatusChange: (status) => {
    if (!transcribing.value && !handsFreeActive.value) voiceStatus.value = status
  },
  onFallback: (reason) => {
    voiceStatus.value = reason
  },
  onReconnectingChange: (reconnecting) => {
    audioReconnecting.value = reconnecting
  },
})

watch(
  () => [voiceSettings.vadSilenceMs, voiceSettings.vadPauseWhileSpeaking] as const,
  ([silenceMs, pauseWhileSpeaking]) => {
    handsFreeListener.configure({ silenceMs, pauseWhileSpeaking })
  },
)

const effectiveVoiceId = computed({
  get(): string {
    const current = voiceSettings.voiceId
    if (current.startsWith('hosted:')) {
      const id = current.slice('hosted:'.length)
      if (props.audioInfo?.tts && props.audioInfo.voices.some((v) => v.id === id)) return current
    } else if (current.startsWith('kokoro:')) {
      const id = current.slice('kokoro:'.length)
      if (BROWSER_KOKORO_VOICES.some((v) => v.id === id)) return current
    }
    return defaultVoiceSelection(props.audioInfo)
  },
  set(value: string) {
    voiceSettings.voiceId = value
  },
})

watch(
  () => props.audioInfo,
  (audio) => {
    if (!audio) return
    // When a hosted TTS voice appears and the user has not explicitly picked a voice, prefer hosted.
    if (audio.tts && !voiceSettings.voiceId) {
      voiceSettings.voiceId = defaultVoiceSelection(audio)
    }
    if (audio.tts && !hadSavedVoiceSettings) {
      voiceSettings.speakReplies = true
    }
    if (!audio.stt && voiceSettings.sttMode === 'hosted') {
      voiceSettings.sttMode = 'browser'
    } else if (!hadSavedVoiceSettings && shouldAutoUseHostedStt(audio, hasWebGpu(), isLikelyMobileDevice())) {
      voiceSettings.sttMode = 'hosted'
    }
  },
  { immediate: true },
)

watch(
  () => voiceSettings.speakReplies,
  (enabled) => {
    if (!enabled) voiceQueue.stop()
  },
)

watch(
  () => props.conversation.id,
  () => {
    stopStreaming()
    stopVoiceActivity()
    draft.value = ''
    showTools.value = Boolean(props.conversation.pythonTools)
    showWorkspace.value = Boolean(props.conversation.shellWorkspace)
  },
)
onUnmounted(() => {
  stopStreaming()
  stopVoiceActivity()
})
defineExpose({ send, stopStreaming, busy })

function stopVoiceActivity() {
  voiceQueue.stop()
  sttAbort?.abort()
  sttAbort = null
  if (handsFreeActive.value) {
    handsFreeListener.stop()
    handsFreeActive.value = false
    handsFreeHearing.value = false
  }
  if (recording.value) {
    micRecorder.cancel()
    recording.value = false
    micLevel.value = 0
  }
  transcribing.value = false
  voiceStatus.value = ''
}

function stopSpeaking() {
  voiceQueue.stop()
}

async function waitForNotBusy(timeoutMs = 2000): Promise<void> {
  const deadline = Date.now() + timeoutMs
  while (busy.value && Date.now() < deadline) {
    await new Promise((resolve) => window.setTimeout(resolve, 25))
  }
}

async function transcribeAndSubmit(
  recorded: RecordedAudio,
  options: { forceAutoSend?: boolean } = {},
): Promise<void> {
  const { forceAutoSend = false } = options
  // If an earlier transcription is still running, abort it so the newest utterance wins.
  sttAbort?.abort()
  transcribing.value = true
  const localAbort = new AbortController()
  sttAbort = localAbort
  const signal = localAbort.signal
  try {
    const autoHosted = shouldAutoUseHostedStt(props.audioInfo, hasWebGpu(), isLikelyMobileDevice())
    const sttMode =
      props.audioInfo?.stt && (voiceSettings.sttMode === 'hosted' || (autoHosted && !hadSavedVoiceSettings))
        ? 'hosted'
        : 'browser'
    const transcript = await transcribeAudio(recorded, sttMode, signal, {
      baseUrl: props.baseUrl,
      hostedFallback: Boolean(props.audioInfo?.stt),
      onStatus: (msg) => {
        voiceStatus.value = msg
      },
    })
    if (signal.aborted) return
    if (!transcript) {
      voiceStatus.value = handsFreeActive.value ? 'Hands-free listening…' : ''
      return
    }
    voiceStatus.value = ''
    if (forceAutoSend || voiceSettings.autoSendVoice) {
      if (busy.value) {
        stopStreaming()
        await waitForNotBusy(2000)
      }
      if (!busy.value) {
        recordAutoSubmitTelemetry()
        await send(transcript)
      } else {
        draft.value = draft.value ? `${draft.value.trimEnd()} ${transcript}` : transcript
        await nextTick()
        resizeComposer()
      }
    } else {
      draft.value = draft.value ? `${draft.value.trimEnd()} ${transcript}` : transcript
      await nextTick()
      resizeComposer()
      composer.value?.focus()
    }
  } catch (error) {
    if (!isAbortError(error)) {
      voiceError.value = error instanceof Error ? error.message : String(error)
    }
  } finally {
    if (sttAbort === localAbort) {
      transcribing.value = false
      sttAbort = null
      voiceStatus.value = handsFreeActive.value ? 'Hands-free listening…' : ''
    }
  }
}

async function toggleHandsFree(): Promise<void> {
  voiceError.value = ''
  // Unlock playback synchronously inside the user tap for iOS Safari / Android Chrome.
  voiceQueue.unlock()
  if (handsFreeActive.value) {
    handsFreeListener.stop()
    handsFreeActive.value = false
    handsFreeHearing.value = false
    micLevel.value = 0
    voiceStatus.value = ''
    return
  }
  if (recording.value) {
    micRecorder.cancel()
    recording.value = false
  }
  try {
    await handsFreeListener.start({
      isTtsSpeaking: () => speaking.value,
      onLevel: (rms) => {
        micLevel.value = Math.min(1, rms * 8)
      },
      onSpeechStart: (bargeIn) => {
        handsFreeHearing.value = true
        if (bargeIn || speaking.value) {
          voiceQueue.stop()
        }
        if (busy.value) {
          // Interrupt in-flight generation too so barge-in never blocks auto-submit.
          stopStreaming()
        }
        voiceStatus.value = bargeIn ? 'Interrupted — hearing you…' : 'Hearing you…'
      },
      onUtterance: (recorded) => {
        handsFreeHearing.value = false
        void transcribeAndSubmit(recorded, { forceAutoSend: true })
      },
      onError: (message) => {
        voiceError.value = message
      },
    })
    handsFreeActive.value = true
    voiceSettings.speakReplies = true
    voiceStatus.value = 'Hands-free listening…'
  } catch (error) {
    handsFreeActive.value = false
    voiceError.value = error instanceof Error ? error.message : 'Could not start hands-free voice mode.'
  }
}

const HOLD_TO_TALK_MS = 350
let micPointerDownAt = 0
let micStartedOnPointerDown = false
let micStarting = false

async function startMicRecording(): Promise<void> {
  if (recording.value || micStarting) return
  if (handsFreeActive.value) {
    handsFreeListener.stop()
    handsFreeActive.value = false
    handsFreeHearing.value = false
  }
  micStarting = true
  try {
    await micRecorder.start((rms) => {
      micLevel.value = Math.min(1, rms * 6)
    })
    recording.value = true
    voiceStatus.value = 'Listening… tap mic or release to send'
  } catch (error) {
    voiceError.value = error instanceof Error ? error.message : 'Could not access microphone.'
  } finally {
    micStarting = false
  }
}

async function finishMicRecording(): Promise<void> {
  if (!recording.value) return
  recording.value = false
  micLevel.value = 0
  const recorded = await micRecorder.stop()
  await transcribeAndSubmit(recorded)
}

/** Supports both tap-to-talk (tap to start, tap again to stop) and press-and-hold (hold >= 350ms, release to send). */
function onMicPointerDown(event: PointerEvent) {
  if (event.button !== 0 && event.pointerType === 'mouse') return
  voiceError.value = ''
  // Unlock WebAudio synchronously inside the user gesture for iOS Safari / Android Chrome.
  voiceQueue.unlock()
  // Barge-in: starting to talk immediately halts any in-progress TTS playback.
  voiceQueue.stop()
  if (transcribing.value) {
    sttAbort?.abort()
    sttAbort = null
    transcribing.value = false
    voiceStatus.value = ''
    micPointerDownAt = 0
    micStartedOnPointerDown = false
    return
  }
  micPointerDownAt = Date.now()
  if (recording.value) {
    micStartedOnPointerDown = false
    void finishMicRecording()
    return
  }
  micStartedOnPointerDown = true
  void startMicRecording()
}

function onMicPointerUp() {
  if (!micStartedOnPointerDown || !micPointerDownAt) return
  const heldMs = Date.now() - micPointerDownAt
  micPointerDownAt = 0
  micStartedOnPointerDown = false
  if (heldMs >= HOLD_TO_TALK_MS && recording.value) {
    void finishMicRecording()
  }
}

function onMicKeydown(event: KeyboardEvent) {
  if (event.key !== 'Enter' && event.key !== ' ') return
  event.preventDefault()
  voiceError.value = ''
  voiceQueue.unlock()
  voiceQueue.stop()
  if (transcribing.value) {
    sttAbort?.abort()
    sttAbort = null
    transcribing.value = false
    voiceStatus.value = ''
    return
  }
  if (recording.value) {
    void finishMicRecording()
  } else {
    void startMicRecording()
  }
}

function stopStreaming() {
  abort?.abort()
  abort = null
  voiceQueue.stop()
}

function resizeComposer() {
  const el = composer.value
  if (!el) return
  el.style.height = 'auto'
  el.style.height = `${Math.min(el.scrollHeight, 200)}px`
}

function onKeydown(event: KeyboardEvent) {
  if (!isSendKey(event)) return
  event.preventDefault()
  send()
}

// Follow the stream unless the user scrolled up to read something.
watch(
  () =>
    props.conversation.messages
      .map((message) => {
        if (message.role === 'tool') return JSON.stringify(message.result).length
        if (message.role === 'assistant') {
          return `${message.content.length + message.thinking.length}:${message.finishReason ?? ''}`
        }
        return message.content.length
      })
      .join(','),
  async () => {
    const el = scroller.value
    if (!el) return
    const nearBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 150
    if (!nearBottom) return
    await nextTick()
    el.scrollTo({ top: el.scrollHeight })
  },
)

async function applyExample(example: ChatExample) {
  if (example.pythonTools !== undefined) {
    props.conversation.pythonTools = example.pythonTools
    showTools.value = true
  }
  if (example.workspaceFiles !== undefined) {
    props.conversation.shellWorkspace = {
      filesJson: JSON.stringify(example.workspaceFiles, null, 2),
      commits: [],
      history: [],
      repositoryUrl: '',
    }
    showWorkspace.value = true
  }
  await send(example.prompt)
}

async function send(text?: string) {
  const content = (text ?? draft.value).trim()
  if (!content || busy.value) return
  // Barge-in: sending a new message immediately stops any prior spoken reply.
  voiceQueue.stop()
  draft.value = ''
  await nextTick()
  resizeComposer()

  const conversation = props.conversation
  const pythonTools = conversation.pythonTools.trim()
  if (!conversation.title) conversation.title = content.slice(0, 80)
  conversation.messages.push({ role: 'user', content })
  persistConversation(conversation)

  busy.value = true
  abort = new AbortController()
  const signal = abort.signal
  try {
    await runToolExchange(conversation, pythonTools, signal)
  } finally {
    busy.value = false
    abort = null
    if (handsFreeActive.value && !transcribing.value) {
      voiceStatus.value = 'Hands-free listening…'
    }
    persistConversation(conversation)
  }
}

async function runToolExchange(conversation: Conversation, pythonTools: string, signal: AbortSignal) {
  let reply: AssistantMessage | null = null
  try {
    const tools = pythonTools ? await fetchToolDefinitions(pythonTools, signal, props.baseUrl) : []
    let workspaceFiles: Record<string, string> | null = null
    if (conversation.shellWorkspace) {
      workspaceFiles = parseWorkspaceFiles(conversation.shellWorkspace.filesJson)
      if (tools.some((tool) => tool.function.name === BASH_TOOL_NAME)) {
        throw new Error(`Python tool name ${JSON.stringify(BASH_TOOL_NAME)} is reserved for the shell workspace`)
      }
      tools.push(BASH_TOOL_DEFINITION)
    }
    if (conversation.webSearch && props.webSearchAvailable) {
      if (tools.some((tool) => tool.function.name === WEB_SEARCH_TOOL_NAME)) {
        throw new Error(`Python tool name ${JSON.stringify(WEB_SEARCH_TOOL_NAME)} is reserved for web search`)
      }
      tools.push(WEB_SEARCH_TOOL_DEFINITION)
    }
    const templateFields = chatTemplateRequestFields(
      conversation.thinkingMode,
      conversation.customInstructions,
      tools,
    )
    await runToolRounds(
      props.params.maxToolRounds,
      async () => {
        const request = modelMessages(conversation)
        reply = appendAssistantReply(conversation)
        await complete(reply, request, tools, templateFields, signal)
        persistConversation(conversation)
        return reply.toolCalls ?? []
      },
      (call) => executeToolCall(conversation, call, pythonTools, workspaceFiles, signal),
    )
  } catch (error) {
    if (isAbortError(error)) {
      markReplyIncomplete(reply)
      appendMissingToolResults(conversation, reply, 'tool call cancelled')
    } else {
      reply ??= appendAssistantReply(conversation)
      appendMissingToolResults(conversation, reply, 'tool call not executed')
      reply.error = error instanceof Error ? error.message : String(error)
    }
  }
}

function markReplyIncomplete(reply: AssistantMessage | null) {
  if (reply) reply.completed = false
}

function appendAssistantReply(conversation: Conversation): AssistantMessage {
  conversation.messages.push({
    role: 'assistant',
    content: '',
    thinking: '',
    rawContent: '',
    rawReasoning: '',
    thinkingSeconds: null,
    error: null,
    completed: false,
    toolCalls: [],
  })
  // Return the reactive proxy so streaming deltas re-render.
  const reply = conversation.messages[conversation.messages.length - 1]
  if (reply.role !== 'assistant') throw new Error('Expected an assistant reply')
  persistConversation(conversation)
  return reply
}

async function executeToolCall(
  conversation: Conversation,
  call: ToolCall,
  pythonTools: string,
  workspaceFiles: Record<string, string> | null,
  signal: AbortSignal,
): Promise<void> {
  let result: unknown
  try {
    if (call.name === BASH_TOOL_NAME) {
      const workspace = conversation.shellWorkspace
      if (!workspace || !workspaceFiles) throw new Error('Shell workspace is not enabled')
      const command = bashCommand(call.arguments)
      const shellResult = await invokeShell(workspaceFiles, workspace.commits, workspace.history, command, signal, props.baseUrl)
      result = shellResult
      if (shellResult.stop_reason === null) workspace.history.push(command)
    } else if (call.name === WEB_SEARCH_TOOL_NAME) {
      if (!conversation.webSearch || !props.webSearchAvailable) throw new Error('Web search is not enabled')
      result = await invokeWebSearch(call.arguments, signal, props.baseUrl)
    } else {
      result = await invokeTool(call.name, pythonTools, call.arguments, signal, props.baseUrl)
    }
  } catch (error) {
    if (isAbortError(error)) throw error
    result = { error: String(error) }
  }
  conversation.messages.push(toolResultMessage(call, result))
  persistConversation(conversation)
}

function persistConversation(conversation: Conversation) {
  conversation.updatedAt = Date.now()
  emit('persist')
}

function appendMissingToolResults(conversation: Conversation, reply: AssistantMessage | null, error: string) {
  const completed = new Set(
    conversation.messages.filter((message) => message.role === 'tool').map((message) => message.toolCallId),
  )
  for (const call of reply?.toolCalls ?? []) {
    if (completed.has(call.id)) continue
    conversation.messages.push(toolResultMessage(call, { error }))
  }
}

function toolResultMessage(call: ToolCall, result: unknown): ToolMessage {
  return {
    role: 'tool',
    name: call.name,
    toolCallId: call.id,
    result,
  }
}

async function complete(
  reply: AssistantMessage,
  messages: ModelMessage[],
  tools: ToolDefinition[],
  templateFields: ReturnType<typeof chatTemplateRequestFields>,
  signal: AbortSignal,
) {
  const shouldSpeak = () => props.composerMode !== 'external' && voiceSettings.speakReplies && !signal.aborted
  let speechEnqueued = false
  if (shouldSpeak()) {
    voiceQueue.beginReply(effectiveVoiceId.value, props.audioInfo)
  }

  const runPass = async (
    passTemplateFields: ReturnType<typeof chatTemplateRequestFields>,
    passMaxTokens: number,
    preserveThinking: { thinking: string; seconds: number | null } | null,
  ): Promise<void> => {
    let rawContent = ''
    let reasoningStream = ''
    let thinkingStartedAt: number | null = null
    const structuredCalls = createToolCallAccumulator()
    const speechSplitter = new SentenceStreamSplitter()

    const debugEnabled = showVllmDebug.value
    const body: Record<string, unknown> = {
      model: props.model,
      messages,
      stream: props.streaming,
      temperature: props.params.temperature,
      max_tokens: passMaxTokens,
      top_p: props.params.topP,
      ...passTemplateFields,
      ...vllmDebugStreamOptions(debugEnabled, props.streaming),
    }
    let requestDebug: VllmRequestDebug | null = null
    if (tools.length) {
      // Permit model-native call generation without requiring vLLM auto-tool parsing.
      // The response handling below also accepts structured calls when a server emits them.
      body.tool_choice = null
    }
    await requestCompletion('v1/chat/completions', body, props.streaming, signal, (data) => {
      if (debugEnabled) requestDebug = requestDebugData(data) ?? requestDebug
      const choice = data.choices?.[0]
      if (choice?.finish_reason) reply.finishReason = choice.finish_reason
      const delta = choice?.delta ?? choice?.message
      if (!delta) return
      const reasoning = delta.reasoning_content ?? delta.reasoning
      if (reasoning) reasoningStream += reasoning
      if (delta.content) rawContent += delta.content
      reply.rawContent = rawContent
      reply.rawReasoning = reasoningStream
      if (tools.length && delta.tool_calls !== undefined) appendToolCallDelta(structuredCalls, delta.tool_calls)

      const split = splitThinking(rawContent, props.chatTemplateProtocol)
      const reasoningSplit = splitThinking(reasoningStream, props.chatTemplateProtocol)
      const streamedThinking = [reasoningSplit.thinking, reasoningSplit.visible].filter(Boolean).join('\n')
      const passThinking = [streamedThinking, split.thinking].filter(Boolean).join('\n')
      reply.thinking = preserveThinking?.thinking
        ? [preserveThinking.thinking, passThinking].filter(Boolean).join('\n\n')
        : passThinking
      if (tools.length) {
        const inline = inlineToolCalls(split.visible, props.chatTemplateProtocol, newId)
        reply.content = inline.visible
        reply.toolCalls = structuredCalls.calls.size ? [] : inline.calls
      } else {
        reply.content = split.visible
        reply.toolCalls = []
      }
      if (reply.thinking && thinkingStartedAt === null) thinkingStartedAt = performance.now()
      if (
        preserveThinking === null &&
        thinkingStartedAt !== null &&
        reply.thinkingSeconds === null &&
        (reply.content || reply.toolCalls.length)
      ) {
        reply.thinkingSeconds = (performance.now() - thinkingStartedAt) / 1000
      }
      if (shouldSpeak() && reply.content) {
        for (const sentence of speechSplitter.push(reply.content)) {
          speechEnqueued = true
          voiceQueue.enqueue(sentence, effectiveVoiceId.value, props.audioInfo, props.baseUrl)
        }
      }
    }, props.baseUrl)
    if (debugEnabled && !signal.aborted) reply.requestDebug = requestDebug ?? { metrics: null, usage: null }

    if (preserveThinking !== null) {
      reply.thinkingSeconds = preserveThinking.seconds
    } else if (thinkingStartedAt !== null && reply.thinkingSeconds === null) {
      reply.thinkingSeconds = (performance.now() - thinkingStartedAt) / 1000
    }
    if (tools.length) {
      const split = splitThinking(rawContent, props.chatTemplateProtocol)
      const inline = inlineToolCalls(split.visible, props.chatTemplateProtocol, newId)
      reply.content = inline.visible
      reply.toolCalls = structuredCalls.calls.size ? finalizeToolCalls(structuredCalls, newId) : inline.calls
    }
    if (shouldSpeak() && reply.content) {
      for (const sentence of speechSplitter.push(reply.content)) {
        speechEnqueued = true
        voiceQueue.enqueue(sentence, effectiveVoiceId.value, props.audioInfo, props.baseUrl)
      }
      const tail = speechSplitter.flush()
      if (tail) {
        speechEnqueued = true
        voiceQueue.enqueue(tail, effectiveVoiceId.value, props.audioInfo, props.baseUrl)
      }
    }
  }

  await runPass(templateFields, props.params.maxTokens, null)

  // Auto-continue once if the model stopped inside thinking (premature EOS or max_tokens) with no visible content.
  if (!signal.aborted && !reply.content.trim() && !reply.toolCalls?.length && !reply.error) {
    const firstFinishReason = reply.finishReason
    const savedThinking = reply.thinking
    const savedSeconds = reply.thinkingSeconds
    const maxCap = props.maxModelLen && props.maxModelLen > 2048 ? props.maxModelLen - 2048 : 65536
    const retryMaxTokens =
      firstFinishReason === 'length'
        ? Math.min(Math.max(props.params.maxTokens * 2, 32768), maxCap)
        : props.params.maxTokens
    const retryTemplateFields: ReturnType<typeof chatTemplateRequestFields> = {
      ...templateFields,
      chat_template_kwargs: {
        ...(templateFields.chat_template_kwargs ?? {}),
        enable_thinking: false,
      },
    }
    reply.finishReason = undefined
    try {
      await runPass(retryTemplateFields, retryMaxTokens, { thinking: savedThinking, seconds: savedSeconds })
      if (reply.content.trim()) {
        reply.autoContinued = true
      } else if (firstFinishReason === 'length') {
        reply.finishReason = 'length'
      }
    } catch (error) {
      if (isAbortError(error)) throw error
      reply.thinking = savedThinking
      reply.thinkingSeconds = savedSeconds
      if (firstFinishReason === 'length') reply.finishReason = 'length'
      reply.error = error instanceof Error ? error.message : String(error)
    }
  }

  if (!speechEnqueued) {
    voiceQueue.stop()
  }
  reply.completed =
    !signal.aborted &&
    !reply.error &&
    reply.finishReason !== 'length' &&
    Boolean(reply.content.trim() || reply.toolCalls?.length)
}

</script>

<template>
  <div class="flex min-h-0 flex-1 flex-col">
    <div ref="scroller" class="min-h-0 flex-1 overflow-y-auto">
      <div v-if="!conversation.messages.length" class="flex h-full items-center justify-center px-6">
        <div class="w-full max-w-2xl">
          <div class="mb-1 text-center font-mono text-sm text-text-secondary">{{ displayName || model || '…' }}</div>
          <div class="mb-5 text-center text-sm text-text-muted">
            Send a message to start. Conversations stay in this browser.
          </div>
          <div v-if="composerMode !== 'external'" class="grid grid-cols-1 gap-2 sm:grid-cols-2">
            <button
              v-for="example in CHAT_EXAMPLES"
              :key="example.label"
              class="rounded-xl border border-surface-border bg-surface-raised px-4 py-3 text-left text-sm text-text-secondary transition-colors hover:border-accent hover:text-text"
              @click="applyExample(example)"
            >
              <span>{{ example.label }}</span>
              <span v-if="example.pythonTools" class="mt-1 block font-mono text-[0.68rem] uppercase tracking-wide text-accent">
                Typed Python tool
              </span>
              <span v-if="example.workspaceFiles" class="mt-1 block font-mono text-[0.68rem] uppercase tracking-wide text-accent">
                ShellSim workspace
              </span>
            </button>
          </div>
          <div v-if="!hasChatTemplate" class="mt-4 text-center text-xs text-text-muted">
            This model reports no chat template — chat requests may fail; try completion mode.
          </div>
        </div>
      </div>
      <pre
        v-else-if="showRawChat"
        class="mx-auto max-w-3xl whitespace-pre-wrap break-words px-4 py-5 font-mono text-xs leading-relaxed text-text-secondary md:px-6"
      >{{ rawChat }}</pre>
      <div v-else class="mx-auto max-w-3xl space-y-4 px-4 py-5 md:px-6">
        <MessageBubble
          v-for="(message, index) in conversation.messages"
          :key="index"
          :message="message"
          :streaming="busy && index === conversation.messages.length - 1"
          :show-vllm-debug="showVllmDebug"
        />
      </div>
    </div>

    <div v-if="composerMode !== 'external'" class="border-t border-surface-border px-3 py-2.5 sm:px-4 sm:py-3">
      <div class="mx-auto max-w-3xl">
        <!-- Mobile collapsed settings bar (<640px): keeps settings in a toggleable menu with zero horizontal scroll. -->
        <div class="mb-2 flex items-center justify-between gap-2 sm:hidden">
          <button
            type="button"
            class="flex items-center gap-1.5 rounded-lg border border-surface-border bg-surface-raised px-2.5 py-1.5 text-xs font-medium text-text-secondary"
            :aria-expanded="showMobileControls"
            @click="voiceQueue.unlock(); showMobileControls = !showMobileControls"
          >
            <span>{{ showMobileControls ? '▾' : '▸' }}</span>
            <span>Voice &amp; tools</span>
          </button>
          <div class="flex items-center gap-2">
            <label
              class="flex cursor-pointer items-center gap-1.5 text-xs font-medium text-text-muted"
              :class="{ 'text-accent': voiceSettings.speakReplies }"
              @click="voiceQueue.unlock()"
            >
              <input v-model="voiceSettings.speakReplies" type="checkbox" class="h-4 w-4 accent-accent" />
              Speak
            </label>
            <button
              v-if="speaking"
              type="button"
              class="rounded-lg border border-status-danger/50 bg-status-danger/10 px-2.5 py-1 text-xs font-medium text-status-danger"
              @click="stopSpeaking"
            >
              Stop audio
            </button>
          </div>
        </div>
        <div
          class="mb-2 flex-wrap items-center justify-between gap-3 rounded-xl border border-surface-border bg-surface-sunken/70 p-2.5 sm:flex sm:rounded-none sm:border-0 sm:bg-transparent sm:p-0"
          :class="showMobileControls ? 'flex' : 'hidden sm:flex'"
        >
          <div class="flex flex-wrap items-center gap-x-4 gap-y-2">
            <button
              class="flex items-center gap-2 text-xs font-medium text-text-muted transition-colors hover:text-text-secondary"
              :class="{ 'text-accent': conversation.pythonTools.trim() }"
              @click="showTools = !showTools"
            >
              <span>{{ showTools ? '▾' : '▸' }}</span>
              <span>Python tools</span>
              <span v-if="conversation.pythonTools.trim()" class="rounded bg-accent/10 px-1.5 py-0.5 text-[0.65rem] uppercase tracking-wide">
                configured
              </span>
            </button>
            <button
              class="flex items-center gap-2 text-xs font-medium text-text-muted transition-colors hover:text-text-secondary"
              :class="{ 'text-accent': conversation.shellWorkspace }"
              @click="showWorkspace = !showWorkspace"
            >
              <span>{{ showWorkspace ? '▾' : '▸' }}</span>
              <span>Shell workspace</span>
              <span v-if="conversation.shellWorkspace" class="rounded bg-accent/10 px-1.5 py-0.5 text-[0.65rem] uppercase tracking-wide">
                enabled
              </span>
            </button>
            <label
              v-if="webSearchAvailable"
              class="flex cursor-pointer items-center gap-2 text-xs font-medium text-text-muted"
              :class="{ 'text-accent': conversation.webSearch }"
              title="Give the model a web_search tool backed by Parallel search"
            >
              <input
                v-model="conversation.webSearch"
                type="checkbox"
                class="accent-accent"
                :disabled="busy"
                @change="persistConversation(conversation)"
              />
              Web search
            </label>
          </div>
          <div class="flex flex-wrap items-center gap-x-3 gap-y-2">
            <label
              class="flex items-center gap-1.5 text-xs font-medium text-text-muted"
              title="Thinking effort: Low skips thinking on easy questions, Medium thinks briefly, High thinks deeply"
            >
              <span>Thinking</span>
              <select
                v-model="conversation.thinkingMode"
                data-testid="thinking-effort-select"
                aria-label="Thinking effort"
                :disabled="busy"
                class="rounded-lg border border-surface-border bg-surface px-1.5 py-1 text-base text-text outline-none transition-colors focus:border-accent sm:py-0.5 sm:text-xs"
                @change="persistConversation(conversation)"
              >
                <option :value="ThinkingMode.Low">Low</option>
                <option :value="ThinkingMode.Medium">Medium</option>
                <option :value="ThinkingMode.Enabled">High</option>
                <option :value="ThinkingMode.Disabled">Off</option>
                <option :value="ThinkingMode.TemplateDefault">Default</option>
              </select>
            </label>
            <label
              class="hidden cursor-pointer items-center gap-2 text-xs font-medium text-text-muted sm:flex"
              :class="{ 'text-accent': voiceSettings.speakReplies }"
              title="Stream assistant replies aloud sentence by sentence (skips thinking blocks and tool calls)"
              @click="voiceQueue.unlock()"
            >
              <input v-model="voiceSettings.speakReplies" type="checkbox" class="accent-accent" />
              Speak replies
            </label>
            <select
              v-if="voiceSettings.speakReplies"
              v-model="effectiveVoiceId"
              aria-label="Voice"
              title="Select hosted or browser fallback voice"
              class="max-w-full rounded-lg border border-surface-border bg-surface px-2 py-1 text-base text-text outline-none transition-colors focus:border-accent sm:max-w-44 sm:py-0.5 sm:text-xs"
            >
              <optgroup
                v-if="audioInfo?.tts && audioInfo.voices.length"
                :label="`Server · ${audioInfo.tts_model?.split('/').pop() || 'TTS'}`"
              >
                <option v-for="v in audioInfo.voices" :key="`hosted:${v.id}`" :value="`hosted:${v.id}`">
                  {{ v.name }}
                </option>
              </optgroup>
              <optgroup label="Browser · Kokoro-82M">
                <option v-for="v in BROWSER_KOKORO_VOICES" :key="`kokoro:${v.id}`" :value="`kokoro:${v.id}`">
                  {{ v.name }}
                </option>
              </optgroup>
            </select>
            <select
              v-if="audioInfo?.stt"
              v-model="voiceSettings.sttMode"
              aria-label="Speech recognition backend"
              title="Choose browser WebGPU Whisper or server Whisper (mobile defaults to server Whisper)"
              class="max-w-full rounded-lg border border-surface-border bg-surface px-2 py-1 text-base text-text outline-none transition-colors focus:border-accent sm:py-0.5 sm:text-xs"
            >
              <option value="browser">Mic: Browser Whisper</option>
              <option value="hosted">Mic: Server Whisper</option>
            </select>
            <label
              class="flex items-center gap-1.5 text-xs font-medium text-text-muted"
              title="Silence duration before hands-free mode ends an utterance and sends"
            >
              <span>VAD silence</span>
              <select
                v-model.number="voiceSettings.vadSilenceMs"
                aria-label="Hands-free silence threshold"
                class="rounded-lg border border-surface-border bg-surface px-1.5 py-0.5 text-base text-text outline-none transition-colors focus:border-accent sm:text-xs"
              >
                <option v-for="ms in VAD_SILENCE_OPTIONS_MS" :key="ms" :value="ms">{{ ms }} ms</option>
              </select>
            </label>
            <label
              class="flex cursor-pointer items-center gap-1.5 text-xs font-medium text-text-muted"
              title="Pause hands-free microphone detection completely while TTS is speaking (otherwise a raised barge-in threshold is used)"
            >
              <input v-model="voiceSettings.vadPauseWhileSpeaking" type="checkbox" class="accent-accent" />
              Pause VAD on TTS
            </label>
            <button
              v-if="speaking"
              class="hidden items-center gap-1 rounded-lg border border-accent/40 bg-accent/10 px-2 py-0.5 text-xs font-medium text-accent transition-colors hover:border-status-danger hover:bg-status-danger/10 hover:text-status-danger sm:flex"
              title="Stop speaking (barge-in)"
              @click="stopSpeaking"
            >
              <span>Stop audio</span>
            </button>
            <label class="flex cursor-pointer items-center gap-2 text-xs font-medium text-text-muted" title="Record and show vLLM timings on each reply">
              <input v-model="showVllmDebug" type="checkbox" class="accent-accent" />
              vLLM debug
            </label>
            <label
              class="flex cursor-pointer items-center gap-2 text-xs font-medium text-text-muted"
              title="Show the whole chat as a plain-text transcript"
            >
              <input v-model="showRawChat" type="checkbox" class="accent-accent" />
              Raw chat
            </label>
          </div>
        </div>
        <div
          v-if="audioReconnecting || voiceStatus || voiceError"
          class="mb-2 flex items-center justify-between gap-2 rounded-lg px-2.5 py-1.5 text-xs"
          :class="
            voiceError
              ? 'bg-status-danger/10 text-status-danger'
              : audioReconnecting
                ? 'border border-amber-500/40 bg-amber-500/10 text-amber-600 dark:text-amber-400'
                : 'bg-surface-sunken text-text-secondary'
          "
        >
          <span class="flex min-w-0 items-center gap-2 break-words">
            <span
              v-if="audioReconnecting && !voiceError"
              data-testid="audio-reconnecting"
              class="inline-flex items-center gap-1.5 font-medium"
            >
              <span class="h-2 w-2 animate-pulse rounded-full bg-amber-500"></span>
              Reconnecting audio…
            </span>
            <span v-else>{{ voiceError || voiceStatus }}</span>
          </span>
          <button v-if="voiceError" class="shrink-0 text-[0.7rem] underline" @click="voiceError = ''">Dismiss</button>
        </div>
        <div v-if="showTools" class="mb-3">
          <textarea
            v-model="conversation.pythonTools"
            rows="7"
            :disabled="busy"
            spellcheck="false"
            placeholder="def lookup(value: str) -> dict[str, str]:&#10;    &quot;&quot;&quot;Describe the tool.&quot;&quot;&quot;&#10;    return {&quot;value&quot;: value}"
            class="w-full resize-y rounded-xl border border-surface-border bg-surface-sunken px-3 py-2 font-mono text-base leading-relaxed text-text outline-none transition-colors focus:border-accent disabled:opacity-60 sm:text-xs"
            @input="emit('persist')"
          ></textarea>
          <p class="mt-1 text-[0.7rem] text-text-muted">
            Define synchronous typed functions. Calls run in an isolated, resource-bounded ShellSim environment.
          </p>
        </div>
        <ShellWorkspacePanel
          v-if="showWorkspace"
          v-model:workspace="conversation.shellWorkspace"
          :disabled="busy"
          @close="showWorkspace = false"
          @persist="persistConversation(conversation)"
        />
        <div class="flex items-end gap-2">
          <textarea
            ref="composer"
            v-model="draft"
            rows="1"
            :placeholder="`Message…${COMPOSER_HINT}`"
            class="max-h-50 min-h-12 min-w-0 flex-1 resize-none rounded-xl border border-surface-border bg-surface-raised px-3.5 py-2.5 text-base leading-relaxed text-text outline-none transition-colors focus:border-accent sm:min-h-10 sm:text-[0.925rem]"
            @input="resizeComposer"
            @keydown="onKeydown"
          ></textarea>
          <button
            type="button"
            data-testid="hands-free-button"
            class="flex h-12 shrink-0 touch-none select-none items-center gap-1.5 rounded-full border px-3 text-xs font-semibold transition-all sm:h-11 sm:rounded-xl"
            :class="
              handsFreeHearing
                ? 'border-status-success bg-status-success/15 text-status-success'
                : handsFreeActive
                  ? 'border-accent bg-accent text-surface'
                  : 'border-surface-border bg-surface-raised text-text-secondary hover:border-accent hover:text-accent'
            "
            :aria-pressed="handsFreeActive"
            :title="
              handsFreeActive
                ? 'Stop hands-free continuous voice listening'
                : 'Start hands-free continuous listening with VAD and barge-in'
            "
            @click="toggleHandsFree"
          >
            <span
              class="h-2 w-2 rounded-full"
              :class="
                handsFreeHearing
                  ? 'animate-ping bg-status-success'
                  : handsFreeActive
                    ? 'animate-pulse bg-surface'
                    : 'bg-text-muted'
              "
            ></span>
            <span class="hidden sm:inline">{{ handsFreeActive ? (handsFreeHearing ? 'Hearing…' : 'Hands-free on') : 'Hands-free' }}</span>
            <span class="sm:hidden">{{ handsFreeActive ? 'Auto' : 'Auto' }}</span>
          </button>
          <button
            type="button"
            data-testid="mic-button"
            class="flex h-14 w-14 shrink-0 touch-none select-none items-center justify-center rounded-full border-2 shadow-sm transition-all sm:h-11 sm:w-11 sm:rounded-xl sm:border"
            :class="
              recording
                ? 'scale-105 border-status-danger bg-status-danger text-white'
                : transcribing
                  ? 'border-accent bg-accent/15 text-accent'
                  : 'border-accent/60 bg-accent/10 text-accent hover:bg-accent hover:text-surface'
            "
            :title="
              recording
                ? 'Tap or release to stop and send'
                : transcribing
                  ? 'Tap to cancel transcription'
                  : speaking
                    ? 'Tap or hold to speak (interrupts audio)'
                    : 'Tap to talk or press and hold'
            "
            :aria-label="recording ? 'Stop recording' : 'Start voice input'"
            @pointerdown.prevent="onMicPointerDown"
            @pointerup="onMicPointerUp"
            @pointercancel="onMicPointerUp"
            @keydown="onMicKeydown"
            @contextmenu.prevent
          >
            <svg v-if="recording" class="h-5 w-5 sm:h-4 sm:w-4" viewBox="0 0 24 24" fill="currentColor">
              <rect x="6" y="6" width="12" height="12" rx="2" />
            </svg>
            <svg v-else class="h-6 w-6 sm:h-5 sm:w-5" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
              <rect x="9" y="2" width="6" height="12" rx="3" />
              <path d="M5 10a7 7 0 0 0 14 0" />
              <path d="M12 19v3m-3 0h6" />
            </svg>
          </button>
          <button
            v-if="busy"
            class="flex h-12 w-12 shrink-0 items-center justify-center rounded-xl border border-surface-border text-text-secondary transition-colors hover:border-status-danger hover:text-status-danger sm:h-11 sm:w-11"
            title="Stop generating"
            @click="stopStreaming"
          >
            <svg class="h-4 w-4" viewBox="0 0 24 24" fill="currentColor"><rect x="5" y="5" width="14" height="14" rx="2" /></svg>
          </button>
          <button
            v-else
            class="flex h-12 w-12 shrink-0 items-center justify-center rounded-xl bg-accent text-surface transition-colors hover:bg-accent-hover disabled:opacity-40 sm:h-11 sm:w-11"
            :disabled="!draft.trim()"
            title="Send"
            @click="voiceQueue.unlock(); send()"
          >
            <svg class="h-4 w-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.2">
              <path d="M12 19V5m-6 6 6-6 6 6" />
            </svg>
          </button>
        </div>
      </div>
    </div>
  </div>
</template>
