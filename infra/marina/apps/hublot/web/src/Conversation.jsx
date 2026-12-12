import { useEffect, useRef } from 'react';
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

function Message({ entry, index, turn, selected, location, followLink }) {
  const target = useRef(null);
  const { message, generation } = entry;
  const text = message?.content ?? message?.content_json ?? generation?.response_text ?? entry.invalid_message_json;
  const role = message?.role ?? (generation ? 'assistant' : 'unparsed');
  useEffect(() => {
    if (selected) target.current.scrollIntoView({ block: 'start' });
  }, [selected]);
  return <article ref={target} className="rollout-message" data-role={role} aria-current={selected || undefined}>
    <header>
      <strong>{role}</strong>
      <a href={messageLink(location, turn)} onClick={followLink}>Message {index + 1}</a>
      {generation && <span>{generation.response_token_ids.length.toLocaleString()} tokens</span>}
      {message?.tool_call_id && <code>{message.tool_call_id}</code>}
    </header>
    {text && (text.length > 800 && !selected
      ? <details><summary>{text.slice(0, 160)}…</summary><pre>{text}</pre></details>
      : <pre>{text}</pre>)}
    {message?.tool_calls?.map((call, i) => <details className="rollout-tool" key={i} open={selected}>
      <summary>{call.name} <code>{call.id}</code></summary>
      <pre>{toolArguments(call.arguments_json)}</pre>
    </details>)}
  </article>;
}

export default function Conversation({ record: { attempt, conversations }, location, followLink }) {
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
      return <Message key={index} {...{ entry, index, turn, location, followLink }} selected={selected === turn} />;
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
