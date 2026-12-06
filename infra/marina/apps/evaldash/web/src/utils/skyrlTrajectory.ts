// Render flat SkyRL eval dumps and schema-v7 retention records as ATIF trajectories.
import type { Trajectory, TrajectoryStep, TrajectoryToolCall } from '@/types/trajectory'

const EVAL_DUMP_KIND = 'skyrl-eval-dump'
const RETENTION_KIND = 'skyrl-turn-v7'

interface VerificationOutcome {
  status?: string
  score?: number | string
  reason?: string
}

const LEGACY_VERIFICATION_STATUS: Record<string, string> = {
  verified: 'graded',
  error: 'infra_error',
}

function verificationOutcome(value: unknown): VerificationOutcome | null {
  if (!isRecord(value)) return null
  const rawStatus = typeof value.status === 'string' ? value.status : undefined
  const rawScore = 'reward' in value ? value.reward : value.score
  const rawReason = 'error' in value ? value.error : value.reason
  return {
    status: rawStatus ? (LEGACY_VERIFICATION_STATUS[rawStatus] ?? rawStatus) : undefined,
    score: typeof rawScore === 'number' || typeof rawScore === 'string' ? rawScore : undefined,
    reason: typeof rawReason === 'string' ? rawReason : undefined,
  }
}

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null && !Array.isArray(value)
}

/** The eval-dump row shape: one trial's flat record. `messages` may be null. */
function isSkyrlEvalDumpRow(value: unknown): value is Record<string, unknown> {
  return isRecord(value) && typeof value.uid === 'string' && typeof value.output_response === 'string'
}

/** The SkyRL schema_v7 turn record shape (`schema_version: 7`, nested response/verification). */
function isSkyrlTurnRecord(value: unknown): value is Record<string, unknown> {
  return isRecord(value) && value.schema_version === 7 && isRecord(value.response)
}

/** Flatten one message's content: a string, or a list of `{type, text}` parts. */
function messageText(content: unknown): string {
  if (typeof content === 'string') return content
  if (Array.isArray(content)) {
    return content
      .map((part) => (typeof part === 'string' ? part : isRecord(part) && typeof part.text === 'string' ? part.text : ''))
      .filter(Boolean)
      .join('\n')
  }
  return ''
}

/** The step source a message role maps to; ATIF's agent step carries the assistant turns. */
function messageSource(role: unknown): string {
  if (role === 'assistant') return 'agent'
  return typeof role === 'string' && role ? role : 'user'
}

/** OpenAI-style tool calls (`{id, function: {name, arguments}}`) onto ATIF's typed calls. */
function toolCallsOf(value: unknown): TrajectoryToolCall[] | undefined {
  if (!Array.isArray(value)) return undefined
  const calls: TrajectoryToolCall[] = []
  for (const call of value) {
    if (!isRecord(call)) continue
    const fn = isRecord(call.function) ? call.function : null
    const name = fn && typeof fn.name === 'string' ? fn.name : ''
    if (!name) continue
    const raw = fn && typeof fn.arguments !== 'undefined' ? fn.arguments : call.arguments
    let args: Record<string, unknown> = {}
    if (typeof raw === 'string') {
      try {
        args = JSON.parse(raw) as Record<string, unknown>
      } catch {
        // A length-stopped dump can contain incomplete JSON; keep its arguments visible as unparsed text.
        args = { unparsed_arguments: raw }
      }
    } else if (isRecord(raw)) {
      args = raw
    }
    calls.push({
      tool_call_id: typeof call.id === 'string' ? call.id : undefined,
      function_name: name,
      arguments: args,
    })
  }
  return calls.length ? calls : undefined
}

/** A record's outcome facts (stop reason, verification) as the string annotations a step carries. */
function recordAnnotations(verification: VerificationOutcome | null, stopReason: string | null, exception: unknown): Record<string, string> | undefined {
  const annotations: Record<string, string> = {}
  if (stopReason) annotations['stop reason'] = stopReason
  if (typeof exception === 'string' && exception) annotations['exception'] = exception
  if (verification !== null) {
    if (verification.status) annotations['verification'] = verification.status
    if (typeof verification.score === 'number') annotations['verifier score'] = String(verification.score)
    else if (typeof verification.score === 'string' && verification.score) annotations['verifier score'] = verification.score
    if (verification.reason) annotations['verifier note'] = verification.reason
  }
  return Object.keys(annotations).length ? annotations : undefined
}

function numericMetrics(value: unknown): Record<string, number> | undefined {
  if (!isRecord(value)) return undefined
  const metrics: Record<string, number> = {}
  for (const [name, metric] of Object.entries(value)) {
    if (typeof metric === 'number') metrics[name] = metric
  }
  return Object.keys(metrics).length ? metrics : undefined
}

function sameMessage(left: unknown, right: unknown): boolean {
  return isRecord(left) && isRecord(right)
    && left.role === right.role
    && messageText(left.content) === messageText(right.content)
    && JSON.stringify(toolCallsOf(left.tool_calls)) === JSON.stringify(toolCallsOf(right.tool_calls))
}

// One record normalized to the fields the adapter renders, whatever shape it arrived in.
interface NormalizedTurn {
  uid: string
  trialKey: string | null
  kind: typeof EVAL_DUMP_KIND | typeof RETENTION_KIND
  sessionId: string
  envClass: string
  promptText: string
  responseText: string
  messages: unknown[] | null
  verification: VerificationOutcome | null
  stopReason: string | null
  exception: unknown
  metrics: Record<string, number> | undefined
}

function normalizeEvalDumpRow(record: Record<string, unknown>): NormalizedTurn {
  return {
    uid: typeof record.uid === 'string' ? record.uid : '',
    trialKey: null,
    kind: EVAL_DUMP_KIND,
    sessionId: typeof record.attempt_id === 'string' ? record.attempt_id : '',
    envClass: typeof record.env_class === 'string' ? record.env_class : '',
    promptText: typeof record.input_prompt === 'string' ? record.input_prompt : '',
    responseText: typeof record.output_response === 'string' ? record.output_response : '',
    messages: Array.isArray(record.messages) ? record.messages : null,
    verification: verificationOutcome(record.verification),
    stopReason: typeof record.stop_reason === 'string' ? record.stop_reason : null,
    exception: record.exception_type,
    metrics: numericMetrics(record.env_metrics),
  }
}

function normalizeTurnRecord(record: Record<string, unknown>): NormalizedTurn {
  const response = isRecord(record.response) ? record.response : {}
  const trajectory = isRecord(record.trajectory) ? record.trajectory : {}
  const disposition = isRecord(record.disposition) ? record.disposition : {}
  const prompt = isRecord(record.prompt) ? record.prompt : {}
  const promptMessages = Array.isArray(prompt.messages) ? prompt.messages : []
  const responseMessages = Array.isArray(response.messages) ? response.messages : []
  const includesPrompt = promptMessages.every((message, index) => sameMessage(message, responseMessages[index]))
  const instanceId = typeof trajectory.instance_id === 'string' ? trajectory.instance_id : ''
  return {
    uid: instanceId || (typeof record.record_id === 'string' ? record.record_id : ''),
    trialKey: instanceId && Number.isInteger(trajectory.repetition_id)
      ? JSON.stringify([RETENTION_KIND, record.run_id, instanceId, trajectory.repetition_id])
      : null,
    kind: RETENTION_KIND,
    sessionId: typeof record.run_id === 'string' ? record.run_id : '',
    envClass: typeof trajectory.environment_class === 'string' ? trajectory.environment_class : '',
    promptText: '',
    responseText: typeof response.text === 'string' ? response.text : '',
    messages: includesPrompt ? responseMessages : [...promptMessages, ...responseMessages],
    verification: verificationOutcome(record.verification_result),
    stopReason: typeof response.stop_reason === 'string' ? response.stop_reason : null,
    exception: disposition.exception_type,
    metrics: numericMetrics(record.metrics),
  }
}

function normalize(value: unknown): NormalizedTurn | null {
  if (isSkyrlEvalDumpRow(value)) return normalizeEvalDumpRow(value)
  if (isSkyrlTurnRecord(value)) return normalizeTurnRecord(value)
  return null
}

function retainedThinking(text: string): { message: string; reasoning: string } {
  const tags = /<\|start_think\|>(.*?)(?:<\|end_think\|>|$)/gs
  const spans = [...text.matchAll(tags)]
  return {
    message: spans.length ? text.replace(tags, '').trim() : text,
    reasoning: spans.map((span) => span[1].trim()).filter(Boolean).join('\n\n'),
  }
}

function joinedReasoning(...values: (string | null | undefined)[]): string | undefined {
  return [...new Set(values.filter(Boolean))].join('\n\n') || undefined
}

function turnSteps(turn: NormalizedTurn): TrajectoryStep[] {
  const steps: TrajectoryStep[] = []
  let stepId = 1
  if (turn.promptText) {
    steps.push({ step_id: stepId++, source: 'user', message: turn.promptText, annotations: { 'content': 'raw input prompt' } })
  }
  for (const message of turn.messages ?? []) {
    if (!isRecord(message)) continue
    const source = messageSource(message.role)
    const text = messageText(message.content)
    const calls = toolCallsOf(message.tool_calls)
    const storedReasoning = source === 'agent' && typeof message.reasoning === 'string'
      ? message.reasoning
      : undefined
    const content = turn.kind === RETENTION_KIND && source === 'agent'
      ? retainedThinking(text)
      : { message: text, reasoning: '' }
    const reasoning = joinedReasoning(storedReasoning, content.reasoning)
    if (!content.message && !calls && !reasoning) continue
    steps.push({
      step_id: stepId++,
      source,
      message: content.message || undefined,
      reasoning_content: reasoning,
      tool_calls: calls,
    })
  }
  // Retained rows can store the same answer twice, with thinking present only in the raw response.
  const annotations = recordAnnotations(turn.verification, turn.stopReason, turn.exception)
  const last = steps[steps.length - 1]
  const raw = turn.kind === RETENTION_KIND
    ? retainedThinking(turn.responseText)
    : { message: turn.responseText, reasoning: '' }
  if (
    turn.responseText && last?.source === 'agent'
    && (last.message === raw.message || (!raw.message && raw.reasoning && last.message))
  ) {
    last.annotations = annotations
    last.reasoning_content = joinedReasoning(last.reasoning_content, raw.reasoning)
  } else if (raw.message || raw.reasoning || annotations) {
    steps.push({
      step_id: stepId, source: 'agent', message: raw.message || undefined,
      reasoning_content: raw.reasoning || undefined, annotations,
    })
  }
  return steps
}

function normalizedTurns(parsed: unknown): NormalizedTurn[] | null {
  const records = (Array.isArray(parsed) ? parsed : [parsed]) as unknown[]
  if (records.length === 0) return null
  const turns: NormalizedTurn[] = []
  for (const record of records) {
    const turn = normalize(record)
    if (turn === null) return null
    turns.push(turn)
  }
  return turns
}

function selectedTrial(turns: NormalizedTurn[], docId?: string): NormalizedTurn {
  const selected = docId !== undefined
    ? turns.filter((turn) => turn.uid === docId)
    : turns
  const documentId = docId === undefined ? '(unspecified)' : JSON.stringify(docId)
  if (selected.length === 0) throw new Error(`No SkyRL record matches doc_id ${documentId}.`)
  if (selected.length > 1) {
    const key = selected[0].trialKey
    // Flat dumps lack a repetition identity; matching uids alone cannot establish one trial.
    if (key === null || selected.some((turn) => turn.trialKey !== key)) {
      throw new Error(`Ambiguous SkyRL records for doc_id ${documentId}: multiple trials or repetitions cannot be distinguished.`)
    }
    // The retention writer stores one record per (run_id, instance_id, repetition_id); a repeat
    // is corrupted input, and concatenating it would interleave two transcripts.
    throw new Error(`Ambiguous SkyRL records for doc_id ${documentId}: ${selected.length} records repeat one (run_id, instance_id, repetition_id) trial.`)
  }
  return selected[0]
}

function trajectoryFromTurn(turn: NormalizedTurn): Trajectory {
  return {
    schema_version: turn.kind,
    session_id: turn.sessionId || undefined,
    agent: { name: turn.envClass || 'skyrl' },
    steps: turnSteps(turn),
    final_metrics: turn.metrics,
  }
}

/** Return null for unknown formats; throw when a recognized list cannot identify one trial. */
export function skyrlTurnsToTrajectory(parsed: unknown, docId?: string): Trajectory | null {
  const turns = normalizedTurns(parsed)
  if (turns === null) return null
  return trajectoryFromTurn(selectedTrial(turns, Array.isArray(parsed) ? docId : undefined))
}
