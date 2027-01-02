import type { ToolDefinition } from './python_tools'

export const ThinkingMode = {
  TemplateDefault: 'default',
  Disabled: 'disabled',
  Low: 'low',
  Medium: 'medium',
  Enabled: 'enabled',
} as const

export type ThinkingMode = (typeof ThinkingMode)[keyof typeof ThinkingMode]

/** Modest default for snappy conversational chat; still thinks lightly on multi-step prompts. */
export const DEFAULT_THINKING_MODE: ThinkingMode = ThinkingMode.Low

const MEDIUM_THINKING_INSTRUCTION =
  'Keep internal thinking brief and focused (a few short sentences) for straightforward questions; reserve longer reasoning for genuinely hard multi-step problems.'

export interface ChatTemplateRequestFields {
  skip_special_tokens: false
  tools?: ToolDefinition[]
  chat_template_kwargs?: Record<string, unknown>
}

/** Build the template arguments exposed by the chat UI. */
export function chatTemplateRequestFields(
  thinkingMode: ThinkingMode,
  customInstructions: string,
  tools: ToolDefinition[],
): ChatTemplateRequestFields {
  const chatTemplateArgs: Record<string, unknown> = {}
  const trimmedInstructions = customInstructions.trim()
  if (thinkingMode === ThinkingMode.Enabled) {
    chatTemplateArgs.enable_thinking = true
  } else if (thinkingMode === ThinkingMode.Medium) {
    chatTemplateArgs.enable_thinking = true
    chatTemplateArgs.custom_instructions = trimmedInstructions
      ? `${MEDIUM_THINKING_INSTRUCTION}\n\n${trimmedInstructions}`
      : MEDIUM_THINKING_INSTRUCTION
  } else if (thinkingMode === ThinkingMode.Low) {
    chatTemplateArgs.enable_thinking = 'low'
  } else if (thinkingMode === ThinkingMode.Disabled) {
    chatTemplateArgs.enable_thinking = false
  }
  if (trimmedInstructions && !chatTemplateArgs.custom_instructions) {
    chatTemplateArgs.custom_instructions = trimmedInstructions
  }

  // The response parser needs model-native thinking and tool-call delimiters.
  const fields: ChatTemplateRequestFields = { skip_special_tokens: false }
  if (tools.length) fields.tools = tools
  if (Object.keys(chatTemplateArgs).length) fields.chat_template_kwargs = chatTemplateArgs
  return fields
}
