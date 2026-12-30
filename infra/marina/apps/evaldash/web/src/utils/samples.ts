// Per-sample outcome and a short "why" hint, derived from the fields the reader already returns.
// Kept here (not persisted) so the list and the viewer render the same summary from one place.
import type { SampleCounts, SampleRow } from '@/types/api'

export type SampleOutcome = 'passed' | 'failed' | 'scored' | 'ungraded' | 'errored'

// The correctness filters a sample list offers. 'ungraded' is a real bucket, not a synonym for wrong.
export type SampleFilter = 'all' | 'correct' | 'incorrect' | 'ungraded'

const GSM8K_FINAL_ANSWER_MARKER = '#### '
const INPUT_PREVIEW_CHARS = 120

/** The filters to show for a task: 'ungraded' only appears once the task reports unscored samples. */
export function sampleFilters(counts: SampleCounts | null | undefined): SampleFilter[] {
  const base: SampleFilter[] = counts?.correct === null ? ['all'] : ['all', 'correct', 'incorrect']
  return (counts?.ungraded ?? 0) > 0 ? [...base, 'ungraded'] : base
}

/** The grader's recorded error, if it emitted one (Harbor writes `{reward, error}` into detail). */
function graderError(row: SampleRow): string | null {
  const detail = row.grading?.detail
  if (!detail) return null
  try {
    const parsed = JSON.parse(detail) as { error?: unknown }
    return typeof parsed.error === 'string' && parsed.error ? parsed.error : null
  } catch {
    return null
  }
}

/** The verifier's parenthesized note from `grading.detail` (for example ` (verified, score 1)`), or ''. */
function gradingNote(row: SampleRow): string {
  let parsed: unknown = {}
  try {
    parsed = JSON.parse(row.grading?.detail ?? '{}')
  } catch {
    return '' // detail is the grader's free-form JSON escape hatch
  }
  // The archives dump whole verifier objects here; SkyRL rows carry the literal "null".
  if (typeof parsed !== 'object' || parsed === null) return ''
  const { reason, status, score } = parsed as { reason?: unknown; status?: unknown; score?: unknown }
  if (typeof reason === 'string' && reason) return ` (${truncate(reason)})`
  const statusText = typeof status === 'string' ? status : null
  const scoreText = typeof score === 'number' ? `score ${score}` : null
  if (statusText && scoreText) return ` (${statusText}, ${scoreText})`
  if (statusText || scoreText) return ` (${statusText ?? scoreText})`
  return ''
}

/** A grader error takes precedence; continuous scores have a scored outcome without pass/fail. */
export function sampleOutcome(row: SampleRow): SampleOutcome {
  if (graderError(row)) return 'errored'
  if (row.correct === null || row.correct === undefined) return row.grading?.score != null ? 'scored' : 'ungraded'
  return row.correct ? 'passed' : 'failed'
}

const OUTCOME_CHIP_CLASS: Record<SampleOutcome, string> = {
  passed: 'bg-status-success-bg text-status-success border-status-success-border',
  failed: 'bg-status-danger-bg text-status-danger border-status-danger-border',
  errored: 'bg-status-warning-bg text-status-warning border-status-warning-border',
  scored: 'bg-surface-sunken text-text-muted border-surface-border',
  ungraded: 'bg-surface-sunken text-text-muted border-surface-border',
}

/** Tailwind classes for an outcome chip (bg/text/border), shared by the list and the viewer. */
export function outcomeChipClass(outcome: SampleOutcome): string {
  return OUTCOME_CHIP_CLASS[outcome]
}

function truncate(text: string, n = 48): string {
  const clean = text.replace(/\s+/g, ' ').trim()
  return clean.length > n ? `${clean.slice(0, n)}…` : clean
}

/** The GSM8K answer selected by Evalchemy from a worked reference, when the marker is present. */
export function gsm8kGradedReference(row: SampleRow): string | null {
  if (!/^gsm8k(?:$|[-_])/.test(row.task) || !row.target_text) return null
  const marker = row.target_text.lastIndexOf(GSM8K_FINAL_ANSWER_MARKER)
  if (marker < 0) return null

  const reference = row.target_text.slice(marker + GSM8K_FINAL_ANSWER_MARKER.length)
  const answer = reference.slice(reference.lastIndexOf('=') + 1).trim()
  if (!answer) return null
  // Evalchemy's numeric normalization removes spaces and dollar signs, then commas in unsigned integers.
  const normalized = answer.replace(/[$ ]/g, '')
  return /^\d[\d,]*$/.test(normalized) ? normalized.replace(/,/g, '') : normalized
}

/** Render the one-line Why hint for a sample row. */
export function sampleHint(row: SampleRow): string {
  const error = graderError(row)
  if (error) return `errored: ${truncate(error)}`

  if (sampleOutcome(row) === 'scored') return `score ${row.grading?.score}`

  if (row.kind === 'multiple_choice') {
    const pick = row.model_choice !== null ? (row.choices?.[row.model_choice]?.label ?? '?') : '—'
    const gold = row.target_choice !== null ? (row.choices?.[row.target_choice]?.label ?? '?') : '—'
    if (sampleOutcome(row) === 'ungraded') return `picked ${pick} (ungraded)`
    return row.correct ? `picked ${pick} ✓` : `picked ${pick}, gold ${gold}`
  }

  if (row.kind === 'agentic') {
    const reward = row.grading?.score
    return reward !== null && reward !== undefined ? `reward ${reward}` : 'agentic trial'
  }

  // generation
  const extracted = row.extracted ?? row.output ?? ''
  const target = gsm8kGradedReference(row) ?? row.target_text ?? ''
  const answer = truncate(extracted)
  const reference = truncate(target)
  if (sampleOutcome(row) === 'ungraded') return answer ? `“${answer}” (ungraded)` : `ungraded${gradingNote(row)}`
  if (row.correct) return answer ? `“${answer}” ✓` : `✓${gradingNote(row)}`
  if (!reference) return answer ? `“${answer}”` : `no extracted answer${gradingNote(row)}`
  return `“${answer}” vs “${reference}”`
}

/** What the model answered, in the form the grader compared: the picked choice or the extracted text. */
export function sampleAnswer(row: SampleRow): string | null {
  if (row.kind === 'multiple_choice') {
    const choice = row.model_choice !== null ? row.choices?.[row.model_choice] : undefined
    return choice ? `${choice.label}. ${choice.text}` : null
  }
  return row.extracted ?? null
}

/** The reference the answer was compared with. */
export function sampleTarget(row: SampleRow): string | null {
  if (row.kind === 'multiple_choice') {
    const choice = row.target_choice !== null ? row.choices?.[row.target_choice] : undefined
    return choice ? `${choice.label}. ${choice.text}` : null
  }
  return gsm8kGradedReference(row) ?? row.target_text
}

/** The last thing the model was asked, for a list row: the final user turn or the end of the prompt. */
export function sampleInput(row: SampleRow): string {
  const messages = row.prompt_messages ?? []
  const asked = [...messages].reverse().find((message) => message.role === 'user') ?? messages[messages.length - 1]
  const text = (asked?.content ?? row.prompt_text ?? '').replace(/\s+/g, ' ').trim()
  return text.length > INPUT_PREVIEW_CHARS ? `…${text.slice(-INPUT_PREVIEW_CHARS)}` : text
}

export interface VerifierTest {
  name: string
  outcome: string
}

const PYTEST_OUTCOMES = 'PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS'
const PYTEST_SUMMARY_LINE = new RegExp(`^(${PYTEST_OUTCOMES})\\s+(\\S+)`)
const PYTEST_VERBOSE_LINE = new RegExp(`^(\\S+::\\S+)\\s+(${PYTEST_OUTCOMES})\\b`)

/** Per-test outcomes pytest printed in a verifier log, one entry per test with its last outcome. */
export function verifierTests(log: string): VerifierTest[] {
  const outcomes = new Map<string, string>()
  for (const line of log.split('\n')) {
    const summary = PYTEST_SUMMARY_LINE.exec(line)
    const verbose = summary ? null : PYTEST_VERBOSE_LINE.exec(line)
    if (summary) outcomes.set(summary[2], summary[1])
    else if (verbose) outcomes.set(verbose[1], verbose[2])
  }
  return [...outcomes].map(([name, outcome]) => ({ name, outcome }))
}
