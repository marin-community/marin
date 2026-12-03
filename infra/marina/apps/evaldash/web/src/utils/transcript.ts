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
  calls: TranscriptToolCall[]
  /** Observations no tool call claims, such as terminal output fed back as the next prompt. */
  outputs: string[]
  usage: [string, number][]
  annotations: [string, string][]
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
        annotations: Object.entries(step.annotations ?? {}),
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

/** The outline label for a step: the tools it called, else the start of what it said. */
export function stepSummary(step: TranscriptStep): string {
  if (step.calls.length) return step.calls.map((call) => call.name).join(', ')
  const text = (step.message || step.reasoning || step.outputs[0] || '').replace(/\s+/g, ' ').trim()
  return text.length > SUMMARY_CHARS ? `${text.slice(0, SUMMARY_CHARS)}…` : text
}

/** Case-insensitive search over a step's message, reasoning, tool calls and output. */
export function stepMatches(step: TranscriptStep, query: string): boolean {
  const needle = query.trim().toLowerCase()
  if (!needle) return true
  const haystack = [
    step.message,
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
