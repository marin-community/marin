import type { Conversation, ImportedGitCommit, ServingInfo } from './types'
import type { ToolDefinition } from './python_tools'
import type { SharedChatSnapshot } from './shared_chat'

/** Resolve a path relative to a dashboard URL. The dashboard is served under the
 * Iris controller proxy at /proxy/<name>/, and the proxy does not rewrite
 * bodies — an absolute path like /v1/chat/completions would escape the prefix. */
export const api = (path: string, baseUrl = location.href) => new URL(path, baseUrl).toString()

export async function fetchInfo(baseUrl?: string): Promise<ServingInfo> {
  const response = await fetch(api('info', baseUrl))
  if (!response.ok) throw new Error(`info returned ${response.status}`)
  return response.json()
}

export interface HealthResult {
  ok: boolean
  model: string | null
}

export function isAbortError(error: unknown): boolean {
  return error instanceof DOMException && error.name === 'AbortError'
}

export async function fetchHealth(baseUrl?: string): Promise<HealthResult> {
  const response = await fetch(api('health', baseUrl))
  const body = await response.json().catch(() => ({}))
  return { ok: response.ok, model: body.model ?? null }
}

export async function fetchToolDefinitions(source: string, signal: AbortSignal, baseUrl?: string): Promise<ToolDefinition[]> {
  return postJsonResult('tools', { source }, signal, 'tool definitions', baseUrl)
}

export async function invokeTool(
  name: string,
  source: string,
  arguments_: Record<string, unknown>,
  signal: AbortSignal,
  baseUrl?: string,
): Promise<unknown> {
  return postJsonResult(`tools/${encodeURIComponent(name)}`, { source, arguments: arguments_ }, signal, 'tool', baseUrl)
}

export interface ShellCommandResult {
  exit_code: number
  stdout: string
  stderr: string
  stop_reason: string | null
  unsupported: string[]
  partial_commands: string[]
}

export async function invokeShell(
  files: Record<string, string>,
  commits: ImportedGitCommit[],
  history: string[],
  command: string,
  signal: AbortSignal,
  baseUrl?: string,
): Promise<ShellCommandResult> {
  return postJsonResult('shell', { files, commits, history, command }, signal, 'shell command', baseUrl)
}

export async function invokeWebSearch(
  arguments_: Record<string, unknown>,
  signal: AbortSignal,
  baseUrl?: string,
): Promise<unknown> {
  return postJsonResult('web-search', arguments_, signal, 'web search', baseUrl)
}

export interface RepositorySnapshot {
  files: Record<string, string>
  commits: ImportedGitCommit[]
  skipped_files: number
  truncated_history: boolean
}

export async function importRepository(url: string, signal: AbortSignal): Promise<RepositorySnapshot> {
  return postJsonResult('shell/repository', { url }, signal, 'repository import')
}

export async function createChatShare(snapshot: SharedChatSnapshot): Promise<string> {
  const result = await postJsonResult<{ id: string }>('chat-shares', snapshot, undefined, 'chat share')
  if (typeof result.id !== 'string') throw new Error('chat share returned an invalid ID')
  return result.id
}

export interface FeedbackReport {
  description: string
  /** Self-reported and unverified; empty when the reporter left it blank. */
  reporter: string
  model: string
  /** The saved conversation, or null when the reporter left it out. */
  conversation: Conversation | null
}

/** What the reporter enters in the Report issue dialog. */
export interface ReportInput {
  description: string
  reporter: string
  includeConversation: boolean
}

/** Save a model-feedback report and return its storage URL. */
export async function submitFeedback(report: FeedbackReport): Promise<string> {
  const result = await postJsonResult<{ location: string }>('feedback', report, undefined, 'feedback report')
  if (typeof result.location !== 'string') throw new Error('feedback report returned an invalid location')
  return result.location
}

export interface SpeechRequestOptions {
  voice?: string
  responseFormat?: 'wav' | 'pcm'
  speed?: number
  instruct?: string
}

export class SpeechHttpError extends Error {
  readonly status: number
  readonly retryAfterMs: number | null

  constructor(status: number, message: string, retryAfterMs: number | null = null) {
    super(message)
    this.name = 'SpeechHttpError'
    this.status = status
    this.retryAfterMs = retryAfterMs
  }
}

function parseRetryAfterMs(header: string | null): number | null {
  if (!header) return null
  const secs = Number(header)
  if (Number.isFinite(secs) && secs >= 0) return Math.min(5000, Math.round(secs * 1000))
  return null
}

/** Request synthesized speech from the hosted OpenAI-compatible /v1/audio/speech route. */
export async function requestSpeech(
  input: string,
  options: SpeechRequestOptions,
  signal: AbortSignal,
  baseUrl?: string,
): Promise<Response> {
  const body: Record<string, unknown> = {
    input,
    response_format: options.responseFormat ?? 'wav',
  }
  if (options.voice) body.voice = options.voice
  if (options.speed !== undefined) body.speed = options.speed
  if (options.instruct) body.instruct = options.instruct
  const response = await postJson('v1/audio/speech', body, signal, baseUrl)
  if (!response.ok) {
    throw new SpeechHttpError(
      response.status,
      `speech returned ${response.status}: ${await response.text()}`,
      parseRetryAfterMs(response.headers.get('retry-after')),
    )
  }
  return response
}

/** Transcribe recorded audio via the optional hosted /v1/audio/transcriptions route. */
export async function requestTranscription(
  audioBlob: Blob,
  filename: string,
  signal: AbortSignal,
  baseUrl?: string,
): Promise<string> {
  const form = new FormData()
  form.append('file', audioBlob, filename)
  const response = await fetch(api('v1/audio/transcriptions', baseUrl), {
    method: 'POST',
    body: form,
    signal,
  })
  if (!response.ok) {
    throw new Error(`transcription returned ${response.status}: ${await response.text()}`)
  }
  const payload = await response.json()
  if (typeof payload.text !== 'string') throw new Error('transcription returned invalid payload')
  return payload.text.trim()
}

export async function fetchChatShare(shareId: string): Promise<unknown> {
  const response = await fetch(api(`chat-shares/${encodeURIComponent(shareId)}`))
  if (response.ok) return response.json()
  throw new Error(`chat share returned ${response.status}: ${await response.text()}`)
}

const DEFAULT_STREAM_IDLE_TIMEOUT_MS = 120_000

async function readChunkWithIdleTimeout(
  reader: ReadableStreamDefaultReader<Uint8Array>,
  idleTimeoutMs: number,
): Promise<ReadableStreamReadResult<Uint8Array>> {
  let timer: ReturnType<typeof setTimeout> | null = null
  try {
    return await Promise.race([
      reader.read(),
      new Promise<never>((_resolve, reject) => {
        timer = setTimeout(() => {
          void reader.cancel().catch(() => {})
          reject(new Error('Response stream stalled without completing. Input is unlocked — please try again.'))
        }, idleTimeoutMs)
      }),
    ])
  } finally {
    if (timer !== null) clearTimeout(timer)
  }
}

/** POST an OpenAI request and invoke onData for either buffered JSON or SSE events. */
export async function requestCompletion(
  path: string,
  body: Record<string, unknown>,
  streaming: boolean,
  signal: AbortSignal,
  onData: (data: any) => void,
  baseUrl?: string,
  streamIdleTimeoutMs = DEFAULT_STREAM_IDLE_TIMEOUT_MS,
): Promise<void> {
  const response = await postJson(path, body, signal, baseUrl)
  if (!response.ok || !response.body) {
    throw new Error(`${response.status} — ${await response.text()}`)
  }
  if (!streaming) {
    onData(await response.json())
    return
  }
  const reader = response.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  const emitLine = (line: string): boolean => {
    const trimmed = line.trim()
    if (!trimmed.startsWith('data:')) return false
    const payload = trimmed.slice(5).trim()
    if (payload === '[DONE]') return true
    try {
      onData(JSON.parse(payload))
    } catch {
      // Skip keepalives and partial frames.
    }
    return false
  }
  try {
    while (true) {
      const { done, value } = await readChunkWithIdleTimeout(reader, streamIdleTimeoutMs)
      if (done) {
        buffer += decoder.decode()
        if (buffer.trim()) emitLine(buffer)
        return
      }
      buffer += decoder.decode(value, { stream: true })
      const lines = buffer.split('\n')
      buffer = lines.pop() ?? ''
      for (const line of lines) {
        if (emitLine(line)) return
      }
    }
  } finally {
    reader.releaseLock()
  }
}

function postJson(path: string, body: object, signal: AbortSignal | undefined, baseUrl?: string): Promise<Response> {
  return fetch(api(path, baseUrl), {
    method: 'POST',
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(body),
    signal,
  })
}

async function postJsonResult<T>(
  path: string,
  body: object,
  signal: AbortSignal | undefined,
  label: string,
  baseUrl?: string,
): Promise<T> {
  const response = await postJson(path, body, signal, baseUrl)
  if (response.ok) return response.json()
  throw new Error(`${label} returned ${response.status}: ${await response.text()}`)
}
