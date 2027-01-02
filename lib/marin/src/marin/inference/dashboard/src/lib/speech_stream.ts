/** Sentence-boundary splitting and speech sanitization for streaming LLM replies.
 *
 * Keeps thinking blocks, tool calls, and raw multi-line code fences silent while
 * emitting speakable sentences as soon as each boundary closes during streaming.
 */

const ABBREVIATIONS = new Set([
  'dr',
  'mr',
  'mrs',
  'ms',
  'prof',
  'sr',
  'jr',
  'st',
  'vs',
  'etc',
  'fig',
  'no',
  'vol',
  'approx',
  'dept',
  'est',
  'inc',
  'ltd',
  'e.g',
  'i.e',
  'u.s',
  'u.k',
])

const HIDDEN_BLOCK_PATTERNS: readonly RegExp[] = [
  /<\|start_think\|>[\s\S]*?(?:<\|end_think\|>|$)/g,
  /<think>[\s\S]*?(?:<\/think>|$)/gi,
  /<tool_call>[\s\S]*?(?:<\/tool_call>|$)/gi,
  /<\|tool_call\|>[\s\S]*?(?:<\|tool_call_end\|>|$)/g,
]

/** Strip hidden protocol blocks, fenced code dumps, and Markdown punctuation so TTS sounds natural. */
export function sanitizeForSpeech(text: string): string {
  let out = text
  for (const pattern of HIDDEN_BLOCK_PATTERNS) {
    out = out.replace(pattern, ' ')
  }
  // Drop multi-line fenced code blocks (complete or still-streaming) so raw code dumps are not read aloud.
  out = out.replace(/```[\s\S]*?(?:```|$)/g, ' ')
  // Convert Markdown links/images to their readable label.
  out = out.replace(/!\[([^\]]*)\]\([^)]*\)/g, '$1')
  out = out.replace(/\[([^\]]+)\]\([^)]*\)/g, '$1')
  // Strip inline formatting markers while preserving the words inside.
  out = out.replace(/`([^`]+)`/g, '$1')
  out = out.replace(/\*\*([^*]+)\*\*/g, '$1')
  out = out.replace(/__([^_]+)__/g, '$1')
  out = out.replace(/(^|\s)\*([^*]+)\*(?=\s|[.,!?;:]|$)/g, '$1$2')
  out = out.replace(/(^|\s)_([^_]+)_(?=\s|[.,!?;:]|$)/g, '$1$2')
  out = out.replace(/~~([^~]+)~~/g, '$1')
  // Strip heading prefixes and list bullets at line starts.
  out = out.replace(/^\s{0,3}#{1,6}\s+/gm, '')
  out = out.replace(/^\s*[-*+]\s+/gm, '')
  out = out.replace(/^\s*\d+\.\s+/gm, '')
  // Collapse whitespace while keeping paragraph breaks detectable.
  out = out.replace(/\r\n/g, '\n')
  out = out.replace(/[ \t]+/g, ' ')
  out = out.replace(/\n{3,}/g, '\n\n')
  return out.trim()
}

function isAbbreviationBefore(text: string, periodIndex: number): boolean {
  let start = periodIndex - 1
  while (start >= 0 && /[A-Za-z.]/.test(text[start])) start--
  const token = text.slice(start + 1, periodIndex).toLowerCase()
  if (!token) return false
  if (ABBREVIATIONS.has(token)) return true
  // Single-letter initials like "A." or "U.S."
  if (token.length === 1) return true
  return false
}

/** Find the index right after the end of the first completed sentence, or -1 if incomplete. */
function findSentenceEnd(text: string): number {
  const len = text.length
  for (let i = 0; i < len; i++) {
    const ch = text[i]
    // Paragraph break ends a speakable chunk even without terminal punctuation (e.g., a heading).
    if (ch === '\n' && i + 1 < len && text[i + 1] === '\n') {
      return i + 2
    }
    if (ch === '.' || ch === '!' || ch === '?' || ch === '…') {
      // Skip consecutive punctuation like "?!", "...", "!!".
      let end = i + 1
      while (end < len && (text[end] === '.' || text[end] === '!' || text[end] === '?' || text[end] === '…')) {
        end++
      }
      // Include closing quotes/brackets immediately after punctuation.
      while (end < len && (text[end] === '"' || text[end] === "'" || text[end] === ')' || text[end] === ']')) {
        end++
      }
      // Must be followed by whitespace (so we don't split decimals like 0.85, identifiers like dataclasses.replace, or URLs).
      if (end >= len || !/\s/.test(text[end])) {
        i = end - 1
        continue
      }
      // Guard decimals / abbreviations on single periods.
      if (ch === '.' && end === i + 1) {
        if (i > 0 && /\d/.test(text[i - 1]) && end < len && /\d/.test(text[end])) continue
        if (isAbbreviationBefore(text, i)) continue
      }
      return end + 1
    }
  }
  return -1
}

const FIRST_CLAUSE_MIN_CHARS = 14
const FIRST_CLAUSE_MIN_WORDS = 3
const LONG_SENTENCE_CLAUSE_TRIGGER_CHARS = 120
const LONG_SENTENCE_CLAUSE_MIN_CHARS = 60

/** Find the index right after a natural clause boundary (comma, semicolon, colon, dash) once enough words exist. */
function findClauseEnd(text: string, minChars: number, minWords = FIRST_CLAUSE_MIN_WORDS): number {
  const len = text.length
  for (let i = 0; i < len; i++) {
    const ch = text[i]
    const isClausePunct = ch === ',' || ch === ';' || ch === ':' || ch === '—' || ch === '–'
    const isSpacedDash = ch === '-' && i > 0 && /\s/.test(text[i - 1]) && i + 1 < len && /\s/.test(text[i + 1])
    if (!isClausePunct && !isSpacedDash) continue
    // Never split numeric thousands separators like 16,384 or ratios like 1:2.
    if ((ch === ',' || ch === ':') && i > 0 && /\d/.test(text[i - 1]) && i + 1 < len && /\d/.test(text[i + 1])) {
      continue
    }
    let end = i + 1
    while (end < len && (text[end] === '"' || text[end] === "'" || text[end] === ')' || text[end] === ']')) {
      end++
    }
    if (end >= len || !/\s/.test(text[end])) continue
    const prefix = text.slice(0, end).trim()
    if (prefix.length < minChars) continue
    const words = prefix.split(/\s+/).filter((w) => /[A-Za-z0-9]/.test(w))
    if (words.length < minWords) continue
    return end + 1
  }
  return -1
}

/** Incrementally extract completed speakable clauses/sentences from growing streamed visible content.
 *
 * Emits the very first chunk eagerly on a natural clause boundary (once enough words arrive)
 * so TTS time-to-first-audio starts well before long opening sentences complete, then prefers
 * full sentence boundaries while splitting overly long sentences at clause boundaries.
 */
export class SentenceStreamSplitter {
  private consumedLength = 0
  private lastSanitized = ''
  private emittedCount = 0

  /** Feed the latest cumulative visible reply text; returns any newly completed chunks. */
  push(fullVisibleText: string): string[] {
    // Wait while an unclosed fenced code block is still streaming so partial code is never spoken.
    let hadUnclosedFence = false
    const fenceMatches = fullVisibleText.match(/```/g)
    if (fenceMatches && fenceMatches.length % 2 === 1) {
      hadUnclosedFence = true
      const openFence = fullVisibleText.lastIndexOf('```')
      fullVisibleText = fullVisibleText.slice(0, openFence)
    }

    const endedWithWhitespace = hadUnclosedFence || /\s$/.test(fullVisibleText)
    let sanitized = sanitizeForSpeech(fullVisibleText)
    if (endedWithWhitespace && sanitized.length > 0 && !/\s$/.test(sanitized)) {
      sanitized += ' '
    }
    this.lastSanitized = sanitized
    if (sanitized.length <= this.consumedLength) return []

    const emitted: string[] = []
    let remaining = sanitized.slice(this.consumedLength)
    while (true) {
      const sentenceBoundary = findSentenceEnd(remaining)
      let boundary = sentenceBoundary
      if (this.emittedCount === 0) {
        const clauseBoundary = findClauseEnd(remaining, FIRST_CLAUSE_MIN_CHARS, FIRST_CLAUSE_MIN_WORDS)
        if (clauseBoundary !== -1 && (boundary === -1 || clauseBoundary < boundary)) {
          boundary = clauseBoundary
        }
      } else if (boundary === -1 && remaining.length >= LONG_SENTENCE_CLAUSE_TRIGGER_CHARS) {
        boundary = findClauseEnd(remaining, LONG_SENTENCE_CLAUSE_MIN_CHARS, 6)
      }
      if (boundary === -1) break
      const candidate = remaining.slice(0, boundary).trim()
      this.consumedLength += boundary
      remaining = remaining.slice(boundary)
      if (candidate && /[A-Za-z0-9]/.test(candidate)) {
        emitted.push(candidate)
        this.emittedCount++
      }
    }
    return emitted
  }

  /** Flush any trailing incomplete sentence once the assistant stream finishes. */
  flush(): string | null {
    if (this.lastSanitized.length <= this.consumedLength) return null
    const tail = this.lastSanitized.slice(this.consumedLength).trim()
    this.consumedLength = this.lastSanitized.length
    if (!tail || !/[A-Za-z0-9]/.test(tail)) return null
    this.emittedCount++
    return tail
  }

  reset(): void {
    this.consumedLength = 0
    this.lastSanitized = ''
    this.emittedCount = 0
  }
}
