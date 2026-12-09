// ATIF messages from users, agents, systems and tools, with observations and outcome annotations.

// Message and observation content is either plain text or ordered text and image parts.
export interface TrajectoryContentPart {
  type: string
  text?: string | null
  source?: { path?: string } | null
}

export type TrajectoryContent = string | TrajectoryContentPart[]

export interface TrajectoryToolCall {
  tool_call_id?: string
  function_name: string
  arguments: Record<string, unknown>
}

// One observation entry. Most carry `content` (a tool's stdout/terminal state); some carry no
// content — a sub-agent delegation records a `subagent_trajectory_ref` instead.
export interface TrajectoryObservationResult {
  source_call_id?: string | null
  content?: TrajectoryContent | null
  subagent_trajectory_ref?: unknown
}

export interface TrajectoryObservation {
  results?: TrajectoryObservationResult[]
}

export interface TrajectoryStep {
  step_id: number
  timestamp?: string | null
  source: string
  model_name?: string | null
  message?: TrajectoryContent | null
  reasoning_content?: string | null
  tool_calls?: TrajectoryToolCall[] | null
  observation?: TrajectoryObservation | null
  /** Token and cost counts; ATIF also stores token-id and logprob arrays here. */
  metrics?: Record<string, unknown> | null
  /** String outcome facts a step carries where a metric would be numeric: stop reason, verification. */
  annotations?: Record<string, string>
  /** Converter-specific fields. `raw_message` is the reply as written when `message` is a reading of it. */
  extra?: Record<string, unknown> | null
}

export interface TrajectoryAgent {
  name: string
  version?: string
  model_name?: string
}

export interface Trajectory {
  schema_version?: string
  session_id?: string
  agent?: TrajectoryAgent
  steps: TrajectoryStep[]
  final_metrics?: Record<string, unknown> | null
}
