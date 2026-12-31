import { test } from 'node:test';
import assert from 'node:assert/strict';
import { createElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { messageParts } from '../src/conversation.js';
import Markdown from '../src/Markdown.js';

const generation = { response_token_ids: [1, 2, 3], stop_reason: 'length' };
const prefix = '<|start_think|>work<|end_think|>';
const answer = '  **answer**\r\n\t\n';

test('tool turns use saved thinking and keep the exact original', () => {
  const message = { role: 'assistant', content: prefix + answer, tool_calls: [{ name: 'find' }] };
  const parts = messageParts({ message, generation });
  assert.equal(parts.original, prefix + answer);
  assert.equal(parts.thinking, 'work');
  assert.equal(parts.answer, answer);
  assert.equal(parts.inspect, false);
  assert.equal(messageParts({ message: { ...message, content: null }, generation }).missingAnswer, false);
});

test('decoding fills missing thinking without replacing or repeating the graded answer', () => {
  const message = { role: 'assistant', content: answer, attributes_json: '{"reasoning":null}' };
  assert.equal(messageParts({ message, generation }).inspect, true);
  const parts = messageParts({ message, generation }, prefix + 'answer<|eot_id|>');
  assert.equal(parts.original, answer);
  assert.equal(parts.answer, answer);
  assert.equal(parts.thinking, 'work');
  const wire = messageParts({ message, generation: { ...generation, response_text: prefix + answer } });
  assert.equal(wire.thinking, 'work');
  assert.equal(wire.inspect, false);
});

test('only the decoded output establishes that thinking never closed', () => {
  const message = { role: 'assistant', content_json: 'null', attributes_json: '{' };
  const entry = { message, generation };
  assert.equal(messageParts(entry).missingAnswer, true);
  assert.equal(messageParts(entry).unclosed, false);
  assert.equal(messageParts(entry, 'plain text').unclosed, false);
  assert.equal(messageParts(entry, prefix).unclosed, false);
  const partial = '<|start_think|>work';
  const saved = { message: { ...message, content: partial }, generation };
  assert.equal(messageParts(saved).unclosed, false);
  assert.equal(messageParts(saved, partial).missingAnswer, true);
  assert.equal(messageParts(saved, partial).unclosed, true);
  const parts = messageParts(entry, partial);
  assert.equal(parts.unclosed, true);
  assert.equal(parts.thinking, 'work');
  assert.ok(!parts.original);
  const notes = { ...message, attributes_json: '{"reasoning":"work"}' };
  const recorded = messageParts({ message: notes, generation });
  assert.equal(recorded.missingAnswer, true);
  assert.equal(recorded.inspect, true);
  assert.equal(recorded.thinking, 'work');
});

test('unparsed messages and tools stay plain, and user text can quote thinking tags', () => {
  assert.equal(messageParts({ invalid_message_json: 'broken' }).markdown, false);
  assert.equal(messageParts({ message: { role: 'tool', content: answer } }).markdown, false);
  assert.equal(messageParts({ message: { role: 'user', content: prefix } }).answer, prefix);
  const message = { role: 'assistant', content: answer, attributes_json: '{"reasoning":"notes"}' };
  assert.equal(messageParts({ message, generation }).thinking, 'notes');
  assert.equal(messageParts({ message, generation }).inspect, false);
});

test('Markdown renders ordinary formatting without active content or remote images', () => {
  const text = [
    '## Title', '- **bold** and *emphasis*', '| a | b |\n|---|---|\n| 1 | 2 |',
    '```js\n  code\n```', '[docs](https://example.org/)', '[bad](javascript:alert(1))',
    '[bad](data:text/html,x)', '[bad](//example.org/)', '<script>run()</script>',
    '<img src=x onerror=run()>', '![<img src=x>](https://example.org/img)',
  ].join('\n\n');
  const html = renderToStaticMarkup(createElement(Markdown, { text }));
  for (const tag of ['h2', 'ul', 'strong', 'em', 'table', 'pre', 'code']) assert.ok(html.includes('<' + tag));
  assert.match(html, /href="https:\/\/example.org\/" rel="noreferrer"/);
  assert.equal(html.match(/href=/g).length, 1);
  assert.doesNotMatch(html, /<(script|img|iframe)/i);
});
