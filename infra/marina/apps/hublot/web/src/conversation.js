const start = '<|start_think|>';
const end = '<|end_think|>';

function splitThinking(text) {
  // A quoted delimiter inside an ordinary answer isn't a reasoning prefix.
  if (!text?.trimStart().startsWith(start)) return null;
  const from = text.indexOf(start) + start.length;
  const to = text.indexOf(end, from);
  return to < 0
    ? { thinking: text.slice(from), answer: '', partial: true }
    : { thinking: text.slice(from, to), answer: text.slice(to + end.length), partial: false };
}

function recordedReasoning(message) {
  if (!message?.attributes_json) return null;
  try {
    const attrs = JSON.parse(message.attributes_json);
    const text = attrs?.reasoning ?? attrs?.reasoning_content;
    return typeof text === 'string' ? text : null;
  } catch (error) {
    if (error instanceof SyntaxError) return null;
    throw error;
  }
}

// A turn can have saved thinking but no answer. Its tokens can still tell us
// whether the model closed the block. Keep decoded text separate from the original.
export function messageParts({ message, generation, invalid_message_json: invalid }, decoded) {
  const role = message?.role ?? (generation ? 'assistant' : 'unparsed');
  const content = message?.content;
  const wire = generation?.response_text;
  const json = message?.content_json === 'null' ? null : message?.content_json;
  const original = content || json || wire || invalid;
  if (role !== 'assistant') return { role, original, answer: original, markdown: role === 'user' && !!content };

  const inline = splitThinking(content);
  const transport = splitThinking(wire);
  const saved = inline ?? transport;
  const reasoning = recordedReasoning(message);
  const answer = inline?.answer ?? (content || json || (transport?.answer ?? wire) || invalid);
  const missingAnswer = !answer?.trim() && !message?.tool_calls?.length;
  const needsTokens = !saved || saved.partial;
  const inspect = !!generation?.response_token_ids?.length && needsTokens && (missingAnswer || !reasoning);

  // Keep the grader's answer verbatim. A decoded suffix can also include
  // transport tokens or a serialized tool call.
  const output = splitThinking(decoded);
  const block = saved?.partial ? output ?? saved : saved ?? output;
  const thinking = block?.thinking ?? splitThinking(reasoning)?.thinking ?? reasoning;
  return {
    role, original, answer, thinking, inspect, missingAnswer, unclosed: !!output?.partial,
    markdown: !json && !invalid,
  };
}
