import { lazy, Suspense, useEffect, useRef, useState } from 'react';
import { messageParts } from './conversation.js';
import { toolArguments } from './display.js';

function Failure({ attempt }) {
  const { failure, outcome, stop_reason: reason } = attempt;
  if (!failure && outcome.status === 'graded') return null;
  return <section className="rollout-failure" aria-label="Recorded failure">
    <strong>{failure?.exception_type ?? outcome.status.replaceAll('_', ' ')}</strong>
    {failure?.operation && <span> during {failure.operation}</span>}
    {failure?.cause_type && <span> · {failure.cause_type}</span>}
    <p>{outcome.reason || reason.replaceAll('_', ' ')}</p>
    {failure?.diagnostics_json && <details>
      <summary>Recorded diagnostics</summary>
      <pre>{failure.diagnostics_json}</pre>
    </details>}
  </section>;
}

function messageLink(location, turn) {
  const params = new URLSearchParams(location);
  params.set('turn', turn);
  return '?' + params;
}

const previewLength = 2048;
const Markdown = lazy(() => import('./Markdown.js'));

function MessageText({ text, markdown, selected }) {
  const [expanded, setExpanded] = useState(false);
  const render = () => markdown
    ? <Suspense fallback={<pre>{text}</pre>}><Markdown text={text} /></Suspense>
    : <pre>{text}</pre>;
  if (text.length <= 800 || selected) return render();
  return <details onToggle={event => setExpanded(event.currentTarget.open)}>
    <summary>{text.slice(0, 160)}…</summary>
    {expanded ? render() : <pre>{text}</pre>}
  </details>;
}

async function decode(query, ids, signal) {
  if (ids.length > 262_144) throw new Error('This response exceeds the limit of 262,144 tokens.');
  const response = await fetch(import.meta.env.BASE_URL + 'api/decode?' + query, {
    method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(ids), signal,
  });
  const data = await response.json();
  if (!response.ok) throw new Error(data.error ?? 'The decoder is unavailable.');
  return data.text;
}

function Message({ entry, index, turn, selected, location, followLink, decodeQuery }) {
  const target = useRef(null);
  const [raw, setRaw] = useState(false);
  const [open, setOpen] = useState(false);
  const [decoded, setDecoded] = useState(null);
  const [error, setError] = useState('');
  const { message, generation } = entry;
  const ids = generation?.response_token_ids;
  const { role, original, answer, markdown, thinking, inspect, missingAnswer, unclosed } = messageParts(entry, decoded);
  useEffect(() => {
    if (selected) target.current.scrollIntoView({ block: 'start' });
  }, [selected]);

  const requested = inspect && (open || missingAnswer);
  useEffect(() => {
    if (!requested || decoded !== null || error) return;
    const pending = new AbortController();
    const load = () => decode(decodeQuery, ids, pending.signal)
      .then(setDecoded)
      .catch(error => { if (!pending.signal.aborted) setError(error.message); });
    // A long trace can contain many empty turns. Preview only those in view.
    const observer = new IntersectionObserver(entries => {
      if (!entries.some(entry => entry.isIntersecting)) return;
      observer.disconnect();
      load();
    });
    if (missingAnswer) observer.observe(target.current);
    else load();
    return () => { observer.disconnect(); pending.abort(); };
  }, [requested, decoded, error, missingAnswer, decodeQuery, ids]);

  const body = thinking || (missingAnswer && decoded);
  // A Unicode code point can take two UTF-16 units.
  const preview = missingAnswer && !open && body
    ? Array.from(body.slice(0, 2 * previewLength)).slice(0, previewLength) : null;
  return <article ref={target} className="rollout-message" data-role={role} aria-current={selected || undefined}>
    <header>
      <strong>{role}</strong>
      <a href={messageLink(location, turn)} onClick={followLink}>Message {index + 1}</a>
      {generation && <span>{ids.length.toLocaleString()} tokens · Stop reason <code>{generation.stop_reason || 'unknown'}</code></span>}
      {message?.tool_call_id && <code>{message.tool_call_id}</code>}
      {markdown && (original || decoded) && <button type="button" onClick={() => { setRaw(!raw); setOpen(false); }}>
        {raw ? 'Formatted' : original ? 'Original text' : 'Decoded text'}
      </button>}
    </header>
    {raw ? <pre>{original || decoded}</pre> : <>
      {missingAnswer && <p className="rollout-note">
        {(unclosed || generation?.stop_reason === 'length') && <>
          {generation?.stop_reason === 'length' ? 'The model reached its token limit' : 'The model stopped'}
          {unclosed && ' before closing its thinking block'}.{' '}
        </>}
        No answer or tool call was saved.
      </p>}
      {error && <p className="rollout-note" role="status">Cannot decode output. {error}</p>}
      {(thinking || (inspect && !error)) && <details className="rollout-thinking"
        onToggle={event => setOpen(event.currentTarget.open)}>
        <summary>{thinking ? 'Thinking' : missingAnswer ? 'Full output' : 'Check for thinking'}</summary>
        {open && (body ? <pre>{body}</pre> : <p>{decoded === null ? 'Decoding…' : 'No thinking block found.'}</p>)}
      </details>}
      {preview && <div className="rollout-preview">
        <small>Preview · First {preview.length.toLocaleString()} characters</small>
        <pre>{preview.join('')}</pre>
      </div>}
      {answer && <MessageText text={answer} markdown={markdown} selected={selected} />}
    </>}
    {message?.tool_calls?.map((call, i) => <details className="rollout-tool" key={i} open={selected}>
      <summary>{call.name} <code>{call.id}</code></summary>
      <pre>{toolArguments(call.arguments_json)}</pre>
    </details>)}
  </article>;
}

export default function Conversation({ decodeQuery, record: { attempt, conversations }, location, followLink }) {
  const selected = location.get('turn');
  let longest = null;
  let last = null;
  let matched = false;
  const chats = conversations.map((chat, position) => {
    const messages = chat.messages.map((entry, index) => {
      const turn = chat.conversation_index + '.' + index;
      const tokens = entry.generation?.response_token_ids.length ?? 0;
      if (tokens > (longest?.tokens ?? 0)) longest = { tokens, turn };
      last = turn;
      if (selected === turn) matched = true;
      return <Message key={index} {...{ decodeQuery, entry, index, turn, location, followLink }} selected={selected === turn} />;
    });
    return <section className="rollout-chat" key={chat.conversation_index}>
      {conversations.length > 1 && <h3>Conversation {position + 1}</h3>}
      {messages}
      {chat.unanswered_request && <p className="rollout-state">The last request has no saved response.</p>}
    </section>;
  });
  return <>
    <Failure attempt={attempt} />
    {last && <div className="rollout-jumps">
      {longest && <a href={messageLink(location, longest.turn)} onClick={followLink}>Longest response</a>}
      <a href={messageLink(location, last)} onClick={followLink}>Last message</a>
    </div>}
    {selected && !matched && <p role="alert">This attempt has no message at the linked position.</p>}
    {!conversations.length && <p className="rollout-state">No conversation was saved for this attempt.</p>}
    {chats}
  </>;
}
