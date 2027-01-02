import type { ThinkingMode } from './chat_template'
import type { VllmRequestDebug } from './vllm_debug'

/** Output conventions discovered from the served model's active chat template. */
export interface ChatTemplateProtocol {
  thinking_start: string | null
  thinking_end: string | null
  tool_call_start: string | null
  tool_call_end: string | null
  tool_call_format: 'delimited' | 'json' | null
}

export interface AudioVoiceInfo {
  id: string
  name: string
  language: string
  description: string
}

export interface ServingAudioInfo {
  tts: boolean
  stt: boolean
  tts_model: string | null
  tts_backend: string | null
  tts_streaming: boolean
  sample_rate: number | null
  default_voice: string | null
  voices: AudioVoiceInfo[]
  stt_model: string | null
}

/** Static serving metadata returned by the dashboard server's /info route. */
export interface ServingInfo {
  model: string
  backend: string
  tensor_parallel_size: number
  max_model_len: number | null
  dtype: string
  has_chat_template: boolean
  endpoint: string
  streaming: boolean
  chat_template_protocol: ChatTemplateProtocol
  /** The server holds a Parallel API key and serves the web_search tool. */
  web_search: boolean
  /** The server saves model-feedback reports to Marin storage at /feedback. */
  feedback: boolean
  /** Default system prompt configured by the server for new chats, or null. */
  default_system_prompt?: string | null
  /** Optional friendly display name shown in the dashboard header instead of raw model ID. */
  display_name?: string | null
  /** Hosted audio sidecar capabilities, or null when no audio sidecar is attached. */
  audio?: ServingAudioInfo | null
}

export type ServerStatus = 'connecting' | 'ok' | 'loading' | 'bad'

export interface ToolCall {
  id: string
  name: string
  arguments: Record<string, unknown>
}

export interface UserMessage {
  role: 'user'
  content: string
}

export interface AssistantMessage {
  role: 'assistant'
  /** Visible text with any thinking segment stripped. */
  content: string
  thinking: string
  /** Unparsed decoded text received in the response content field. */
  rawContent?: string
  /** Unparsed decoded text received in reasoning_content or reasoning. */
  rawReasoning?: string
  thinkingSeconds: number | null
  error: string | null
  /** The model request finished; partial or failed responses stay unrated. */
  completed?: boolean
  finishReason?: string
  /** True when the client auto-continued once after an empty/truncated thinking pass. */
  autoContinued?: boolean
  toolCalls?: ToolCall[]
  requestDebug?: VllmRequestDebug
}

export interface ToolMessage {
  role: 'tool'
  result: unknown
  name: string
  toolCallId: string
}

export type ChatMessage = UserMessage | AssistantMessage | ToolMessage

export interface ImportedGitCommit {
  message: string
  author_name: string
  author_email: string
  changes: Record<string, string | null>
}

export interface ShellWorkspace {
  filesJson: string
  commits: ImportedGitCommit[]
  history: string[]
  repositoryUrl: string
}

export interface Conversation {
  id: string
  title: string
  model: string
  system: string
  pythonTools: string
  shellWorkspace: ShellWorkspace | null
  webSearch: boolean
  thinkingMode: ThinkingMode
  customInstructions: string
  createdAt: number
  updatedAt: number
  messages: ChatMessage[]
}

export interface SamplingParams {
  temperature: number
  maxTokens: number
  topP: number
  maxToolRounds: number
}
