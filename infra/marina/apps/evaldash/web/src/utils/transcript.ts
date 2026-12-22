// Turns an ATIF trajectory into the transcript the sample viewer draws: each tool call joined to its
// result, reasoning apart from the reply, scalar usage counts, and time since the first step.
import type {
  Trajectory,
  TrajectoryContent,
  TrajectoryObservationResult,
  TrajectoryToolCall,
} from '@/types/trajectory'

export interface TranscriptToolCall {
  id: string | null
  name: string
  arguments: Record<string, unknown>
  /** The observation recorded for this call; null when the trajectory holds none. */
  result: string | null
}

export interface TranscriptStep {
  id: number
  source: string
  model: string | null
  /** Seconds since the trajectory's first timestamped step. */
  elapsed: number | null
  reasoning: string
  message: string
  /** The message exactly as recorded. It differs from `message` when the converter read structure out of it. */
  raw: string
  calls: TranscriptToolCall[]
  /** Observations no tool call claims, such as terminal output fed back as the next prompt. */
  outputs: string[]
  usage: [string, number][]
  annotations: [string, string][]
  /** The rejection reason when the transcript identifies a reply the harness skipped. */
  notRun: string | null
}

export interface Transcript {
  agent: string | null
  agentVersion: string | null
  model: string | null
  steps: TranscriptStep[]
  totals: [string, number][]
}

/** One argument of a tool call: a short scalar inline, long text as a block, an object or array as a tree. */
export interface ToolArgument {
  name: string
  text: string
  structure: object | null
  block: boolean
  tone: 'removed' | 'added' | null
}

const NOT_RUN = 'not_run'
const INLINE_ARGUMENT_CHARS = 80
const SUMMARY_CHARS = 60

function contentText(content: TrajectoryContent | null | undefined): string {
  if (content === null || content === undefined) return ''
  if (typeof content === 'string') return content
  return content
    .map((part) => (part.type === 'text' ? (part.text ?? '') : `[image: ${part.source?.path ?? 'unavailable'}]`))
    .join('\n')
}

// Terminal panes pad their output with blank lines to a fixed height; collapse those runs so an
// observation shows its content. A content-less result (a sub-agent delegation) keeps its fields.
function observationText(result: TrajectoryObservationResult): string {
  if (result.content === null || result.content === undefined) return JSON.stringify(result, null, 2)
  return contentText(result.content).replace(/\n{3,}/g, '\n\n').replace(/\s+$/, '')
}

function scalarCounts(values: Record<string, unknown> | null | undefined): [string, number][] {
  return Object.entries(values ?? {}).filter((entry): entry is [string, number] => typeof entry[1] === 'number')
}

function seconds(timestamp: string | null | undefined): number | null {
  if (!timestamp) return null
  const parsed = Date.parse(timestamp)
  return Number.isNaN(parsed) ? null : parsed / 1000
}

export function transcriptFromTrajectory(trajectory: Trajectory): Transcript {
  const steps = trajectory.steps ?? []
  const start = steps.map((step) => seconds(step.timestamp)).find((value) => value !== null) ?? null
  return {
    agent: trajectory.agent?.name ?? null,
    agentVersion: trajectory.agent?.version ?? null,
    model: trajectory.agent?.model_name ?? null,
    totals: scalarCounts(trajectory.final_metrics),
    steps: steps.map((step) => {
      const results = step.observation?.results ?? []
      const calls = step.tool_calls ?? []
      const callIds = new Set(calls.map((call) => call.tool_call_id).filter(Boolean))
      const at = seconds(step.timestamp)
      const message = contentText(step.message)
      return {
        id: step.step_id,
        source: step.source,
        model: step.model_name ?? null,
        elapsed: at !== null && start !== null ? at - start : null,
        // Some agents record a tool-calling turn's text as both its message and its reasoning.
        reasoning: step.reasoning_content && step.reasoning_content !== message ? step.reasoning_content : '',
        message,
        raw: typeof step.extra?.raw_message === 'string' ? step.extra.raw_message : message,
        calls: calls.map((call: TrajectoryToolCall) => {
          const matched = results.filter((result) => call.tool_call_id && result.source_call_id === call.tool_call_id)
          return {
            id: call.tool_call_id ?? null,
            name: call.function_name,
            arguments: call.arguments ?? {},
            result: matched.length ? matched.map(observationText).join('\n') : null,
          }
        }),
        outputs: results
          .filter((result) => !result.source_call_id || !callIds.has(result.source_call_id))
          .map(observationText),
        usage: scalarCounts(step.metrics),
        annotations: Object.entries(step.annotations ?? {}).filter(([name]) => name !== NOT_RUN),
        notRun: step.annotations?.[NOT_RUN] ?? null,
      }
    }),
  }
}

/** A tool call's arguments in display order, each classified for display. */
export function toolArguments(args: Record<string, unknown>): ToolArgument[] {
  return Object.entries(args).map(([name, value]) => {
    const structure = typeof value === 'object' && value !== null ? value : null
    const text = typeof value === 'string' ? value : JSON.stringify(value)
    const tone = typeof value !== 'string' ? null : /^old_/.test(name) ? 'removed' : /^new_/.test(name) ? 'added' : null
    return {
      name,
      text,
      structure,
      block: structure !== null || tone !== null || text.includes('\n') || text.length > INLINE_ARGUMENT_CHARS,
      tone,
    }
  })
}

function clipped(text: string): string {
  const line = text.replace(/\*\*/g, '').replace(/\s+/g, ' ').trim()
  return line.length > SUMMARY_CHARS ? `${line.slice(0, SUMMARY_CHARS)}…` : line
}

/** The arguments that hold what a shell or terminal call ran. */
const COMMAND_ARGUMENTS = new Set(['command', 'keystrokes'])

/** The outline label for a step: its first tool call, else the start of what it said. */
export function stepSummary(step: TranscriptStep): string {
  if (!step.calls.length) return clipped(step.message || step.reasoning || step.outputs[0] || '')
  const [first] = step.calls
  const [argument, text] = Object.entries(first.arguments).find(([, value]) => typeof value === 'string') ?? []
  const more = step.calls.length > 1 ? ` +${step.calls.length - 1}` : ''
  if (typeof text !== 'string') return clipped(first.name) + more
  // A command says what a shell call did; any other call needs its tool's name to be told apart.
  return clipped(COMMAND_ARGUMENTS.has(argument ?? '') ? text : `${first.name} ${text}`) + more
}

const UNSAFE_INTEGER = /\d{16,}/

/**
 * The fields of text that wraps multi-line output in a JSON object, as a shell tool that reports
 * `{"returncode": 0, "output": "…"}` does, so the output reads as lines. Null for any other text.
 */
export function wrappedOutput(text: string): Record<string, unknown> | null {
  if (!text.startsWith('{')) return null
  // A number too long to hold exactly would be shown rounded, so such output stays as text.
  if (UNSAFE_INTEGER.test(text)) return null
  let parsed: unknown
  try {
    parsed = JSON.parse(text)
  } catch {
    return null
  }
  if (typeof parsed !== 'object' || parsed === null || Array.isArray(parsed)) return null
  const fields = parsed as Record<string, unknown>
  return Object.values(fields).some((value) => typeof value === 'string' && value.includes('\n')) ? fields : null
}

const ESCAPES: Record<string, string> = { n: '\n', t: '\t', '"': '"', '\\': '\\', '/': '/' }

/**
 * Text with JSON string escapes written out, so a script inside a reply that is not valid JSON reads
 * as lines. This is a reading aid: the raw view keeps the reply as recorded.
 */
export function escapesWrittenOut(text: string): string {
  return text.replace(/\\([nt"\\/])/g, (_, escaped: string) => ESCAPES[escaped])
}

/** Detect an opening JSON object or array delimiter even when the reply is incomplete. */
export function writtenAsData(message: string): boolean {
  return /^\s*[{[]/.test(message)
}

/** Case-insensitive search over a step's message, reasoning, tool calls and output. */
export function stepMatches(step: TranscriptStep, query: string): boolean {
  const needle = query.trim().toLowerCase()
  if (!needle) return true
  const haystack = [
    step.message,
    step.raw,
    step.reasoning,
    ...step.outputs,
    ...step.calls.flatMap((call) => [call.name, JSON.stringify(call.arguments), call.result ?? '']),
  ]
  return haystack.some((text) => text.toLowerCase().includes(needle))
}

export function formatElapsed(elapsed: number): string {
  const total = Math.max(0, Math.round(elapsed))
  const minutes = Math.floor(total / 60)
  return `+${minutes}:${String(total % 60).padStart(2, '0')}`
}
