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

// "blank" describes the stored turn even after we decode a preview. "inspect"
// means its tokens may add evidence. Only decoded output can confirm a cutoff.
export function messageParts({ message, generation, invalid_message_json: invalid }, decoded) {
  const role = message?.role ?? (generation ? 'assistant' : 'unparsed');
  const content = message?.content;
  const wire = generation?.response_text;
  const json = message?.content_json === 'null' ? null : message?.content_json;
  const original = content || json || wire || invalid || decoded;
  if (role !== 'assistant') return { role, original, answer: original, markdown: role === 'user' && !!content };

  const inline = splitThinking(content);
  const transport = splitThinking(wire);
  const saved = inline ?? transport;
  const reasoning = recordedReasoning(message);
  const answer = inline?.answer ?? (content || json || (transport?.answer ?? wire) || invalid);
  const blank = !answer?.trim() && !message?.tool_calls?.length && !saved?.thinking && !reasoning;
  const inspect = !!generation?.response_token_ids?.length && !reasoning && (!saved || saved.partial);

  // Keep the grader's answer verbatim. A decoded suffix can also include
  // transport tokens or a serialized tool call.
  const output = splitThinking(decoded);
  const block = saved?.partial ? output ?? saved : saved ?? output;
  const thinking = block?.thinking ?? splitThinking(reasoning)?.thinking ?? reasoning;
  return {
    role, original, answer, thinking, inspect, blank, unclosed: !!output?.partial,
    markdown: !json && !invalid,
  };
}
