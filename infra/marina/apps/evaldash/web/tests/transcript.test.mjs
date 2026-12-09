import assert from 'node:assert/strict'
import test from 'node:test'

import { verifierTests } from '../src/utils/samples.ts'
import { blocks } from '../../../../web/markdown.ts'
import { startsExpanded } from '../src/utils/jsonTree.ts'
import {
  stepMatches,
  stepSummary,
  toolArguments,
  transcriptFromTrajectory,
  escapesWrittenOut,
  wrappedOutput,
  writtenAsData,
} from '../src/utils/transcript.ts'

const trajectory = {
  agent: { name: 'terminus', version: '2', model_name: 'snowball' },
  final_metrics: { total_prompt_tokens: 300, extra: { note: 'ignored' } },
  steps: [
    { step_id: 1, timestamp: '2026-11-01T10:00:00Z', source: 'user', message: [{ type: 'text', text: 'Fix the merge.' }] },
    {
      step_id: 2,
      timestamp: '2026-11-01T10:01:05Z',
      source: 'agent',
      reasoning_content: 'Inspect the repository first.',
      message: 'Looking at the log.',
      tool_calls: [
        { tool_call_id: 'a', function_name: 'bash', arguments: { command: 'git log --oneline' } },
        { tool_call_id: 'b', function_name: 'read_file', arguments: { path: 'README.md' } },
      ],
      observation: {
        results: [
          { source_call_id: 'b', content: 'readme body' },
          { source_call_id: 'a', content: 'abc123 initial\n\n\n\n\n' },
          { content: 'terminal screen' },
        ],
      },
      metrics: { prompt_tokens: 120, completion_tokens: 40, prompt_token_ids: [1, 2, 3] },
    },
  ],
}

test('each tool call carries its own result and unclaimed observations stay separate', () => {
  const transcript = transcriptFromTrajectory(trajectory)
  const [user, agent] = transcript.steps

  assert.equal(user.message, 'Fix the merge.')
  assert.deepEqual(agent.calls.map((call) => [call.name, call.result]), [
    ['bash', 'abc123 initial'],
    ['read_file', 'readme body'],
  ])
  assert.deepEqual(agent.outputs, ['terminal screen'])
  assert.equal(agent.reasoning, 'Inspect the repository first.')
  assert.equal(agent.elapsed, 65)
  assert.deepEqual(agent.usage, [['prompt_tokens', 120], ['completion_tokens', 40]])
  assert.deepEqual(transcript.totals, [['total_prompt_tokens', 300]])
})

test('a tool call without a recorded observation has no result', () => {
  const transcript = transcriptFromTrajectory({
    steps: [{ step_id: 1, source: 'agent', tool_calls: [{ tool_call_id: 'x', function_name: 'submit', arguments: {} }] }],
  })
  assert.equal(transcript.steps[0].calls[0].result, null)
})

test('text recorded as both message and reasoning is shown once', () => {
  const [step] = transcriptFromTrajectory({
    steps: [{ step_id: 1, source: 'agent', message: 'Run the tests.', reasoning_content: 'Run the tests.' }],
  }).steps
  assert.equal(step.message, 'Run the tests.')
  assert.equal(step.reasoning, '')
})

test('search covers messages, reasoning, tool arguments and output', () => {
  const [user, agent] = transcriptFromTrajectory(trajectory).steps
  for (const query of ['looking at', 'REPOSITORY', '--oneline', 'readme body', 'terminal screen']) {
    assert.equal(stepMatches(agent, query), true, query)
    assert.equal(stepMatches(user, query), false, query)
  }
  assert.equal(stepMatches(user, '  '), true)
  assert.equal(stepSummary(agent), 'git log --oneline +1')
  assert.equal(stepSummary(user), 'Fix the merge.')
})

test('tool arguments separate short values from long text and mark edits', () => {
  const shown = toolArguments({ path: 'a.py', old_str: 'x = 1', new_str: 'x = 2', script: 'a\nb', options: { force: true } })
  assert.deepEqual(shown.map((argument) => [argument.name, argument.block, argument.tone]), [
    ['path', false, null],
    ['old_str', true, 'removed'],
    ['new_str', true, 'added'],
    ['script', true, null],
    ['options', true, null],
  ])
  assert.deepEqual(shown.at(-1).structure, { force: true })
  assert.equal(shown[0].structure, null)
})

test('a nested group starts expanded only when it has few entries', () => {
  assert.equal(startsExpanded({ force: true, paths: ['a.py', 'b.py'] }), true)
  assert.equal(startsExpanded({ judge: { text: 'x'.repeat(100_000) } }), true)
  assert.equal(startsExpanded(Array.from({ length: 500 }, (_, i) => i)), false)
})

test('verifier tests are read from pytest summary and verbose lines', () => {
  const log = [
    'tests/test_outputs.py::test_merge PASSED [ 50%]',
    'tests/test_outputs.py::test_history FAILED [100%]',
    '=========== short test summary info ===========',
    'FAILED tests/test_outputs.py::test_history - AssertionError',
    '1 failed, 1 passed in 0.2s',
  ].join('\n')
  assert.deepEqual(verifierTests(log), [
    { name: 'tests/test_outputs.py::test_merge', outcome: 'PASSED' },
    { name: 'tests/test_outputs.py::test_history', outcome: 'FAILED' },
  ])
})

test('output wrapped in a JSON object reads as lines, and other text is left as written', () => {
  assert.deepEqual(wrappedOutput('{"returncode": 1, "output": "a.go:3: error\\nFAIL"}'), {
    returncode: 1,
    output: 'a.go:3: error\nFAIL',
  })
  // a file the agent printed is its own text, even when it is JSON
  assert.equal(wrappedOutput('{"version": 18446744073709551615, "name": "pkg"}'), null)
  // an id too long for a JavaScript number would be shown rounded
  assert.equal(wrappedOutput('{"job": 18446744073709551615, "output": "a\\nb"}'), null)
  assert.equal(wrappedOutput('{not json'), null)
  assert.equal(wrappedOutput('total 0\ndrwxr-xr-x 2 root root'), null)
})

test('a reply written as JSON is not read as prose', () => {
  assert.equal(writtenAsData('{"analysis": "if [[ -z $x ]]; then"'), true)
  assert.equal(writtenAsData('Looking at the log.'), false)
})

test('a numbered list keeps the numbers it was written with', () => {
  const [list] = blocks('3. third\n4. fourth\n7. seventh')
  assert.deepEqual(list.numbers, [3, 4, 7])
})

test('string escapes in an unreadable reply are written out for reading', () => {
  const reply = String.raw`{"keystrokes": "echo \"hi\"\nsed 's/\\n/x/' a\tb`
  assert.equal(escapesWrittenOut(reply), '{"keystrokes": "echo "hi"\nsed \'s/\\n/x/\' a\tb')
})

test('the step list names the tool unless the call is a command', () => {
  const summary = (name, args) =>
    stepSummary(
      transcriptFromTrajectory({
        steps: [{ step_id: 1, source: 'agent', tool_calls: [{ tool_call_id: 'a', function_name: name, arguments: args }] }],
      }).steps[0],
    )
  assert.equal(summary('bash', { command: 'ls -la' }), 'ls -la')
  assert.equal(summary('bash_command', { keystrokes: 'make\n', duration: 1 }), 'make')
  assert.equal(summary('edit', { path: 'src/foo.py', old_text: 'a' }), 'edit src/foo.py')
  assert.equal(summary('read', { path: 'src/foo.py' }), 'read src/foo.py')
  assert.equal(summary('finish', {}), 'finish')
})
