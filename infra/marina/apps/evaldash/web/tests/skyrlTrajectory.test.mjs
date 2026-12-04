import test from 'node:test'
import assert from 'node:assert/strict'

import { skyrlTurnsToTrajectory } from '../src/utils/skyrlTrajectory.ts'
import { EVAL_DUMP_ROW, EVAL_DUMP_ROW_NULL_MESSAGES } from './fixtures/skyrlEvalDump.mjs'
import { SCHEMA_V7_STOP, SCHEMA_V7_LENGTH } from './fixtures/skyrlRetention.mjs'

test('an eval-dump row renders tool-carrying assistant turns, the tool reply, and the raw response', () => {
  const trajectory = skyrlTurnsToTrajectory(EVAL_DUMP_ROW)
  const sources = trajectory.steps.map((step) => step.source)
  assert.deepEqual(sources, ['user', 'system', 'user', 'agent', 'tool', 'agent', 'agent'])
  const callStep = trajectory.steps[3]
  assert.equal(callStep.tool_calls.length, 1)
  assert.equal(callStep.tool_calls[0].tool_call_id, 'chatcmpl-tool-b14c4605f90e32a0')
  assert.equal(callStep.tool_calls[0].function_name, 'bash')
  assert.ok(String(callStep.tool_calls[0].arguments.command).includes('result.json'))
  assert.equal(trajectory.steps[4].message, '(no output)')
  const raw = trajectory.steps.at(-1)
  assert.ok(raw.message.includes('<tool_call>'))
  assert.equal(raw.annotations['verification'], 'verified')
  assert.equal(raw.annotations['verifier score'], '1')
  assert.equal(trajectory.schema_version, 'skyrl-eval-dump')
  assert.equal(trajectory.session_id, 'a73813cd0729')
})

test('a null-messages eval-dump row still renders its prompt and outcome', () => {
  const trajectory = skyrlTurnsToTrajectory(EVAL_DUMP_ROW_NULL_MESSAGES)
  assert.equal(trajectory.steps.length, 2)
  assert.equal(trajectory.steps[0].message, EVAL_DUMP_ROW_NULL_MESSAGES.input_prompt)
  assert.equal(trajectory.steps[1].annotations['verification'], 'verified')
})

test('a retained answer includes its raw thinking and outcome in one turn', () => {
  const record = {
    ...SCHEMA_V7_STOP,
    response: {
      ...SCHEMA_V7_STOP.response,
      text: '<|start_think|>Recheck the two groups.<|end_think|>15',
    },
  }
  const trajectory = skyrlTurnsToTrajectory(record)
  const sources = trajectory.steps.map((step) => step.source)
  assert.deepEqual(sources, ['user', 'user', 'agent'])
  assert.equal(trajectory.steps[2].message, '15')
  const raw = trajectory.steps.at(-1)
  assert.equal(raw.reasoning_content, 'Recheck the two groups.')
  assert.equal(raw.annotations['stop reason'], 'stop')
  assert.equal(raw.annotations['verifier score'], '1')
  assert.equal(trajectory.schema_version, 'skyrl-turn-v7')
  assert.equal(trajectory.agent.name, 'taskcompendium')
  assert.equal(trajectory.session_id, 'micro210-reval-exp1-rl16@2026.11.24.28')
})

test('a length-stopped schema_v7 record shows its stop_reason', () => {
  const trajectory = skyrlTurnsToTrajectory(SCHEMA_V7_LENGTH)
  const raw = trajectory.steps.at(-1)
  assert.equal(raw.annotations['stop reason'], 'length')
  assert.equal(raw.annotations['verifier score'], '0')
  assert.ok(raw.reasoning_content.includes('The user wants me to solve'))
  assert.equal(raw.message, undefined)
})

test('a list spanning uids requires an unambiguous viewed sample', () => {
  const lengthUid = SCHEMA_V7_LENGTH.trajectory.instance_id
  assert.throws(() => skyrlTurnsToTrajectory([SCHEMA_V7_STOP, SCHEMA_V7_LENGTH]), /Ambiguous SkyRL records/)
  assert.throws(
    () => skyrlTurnsToTrajectory([SCHEMA_V7_STOP, SCHEMA_V7_LENGTH], 'missing'),
    /No SkyRL record matches doc_id "missing"/,
  )
  const viewed = skyrlTurnsToTrajectory([SCHEMA_V7_STOP, SCHEMA_V7_LENGTH], lengthUid)
  assert.equal(viewed.steps.at(-1).annotations['stop reason'], 'length')
  assert.equal(viewed.agent.name, 'taskcompendium')
})

test('distinct repetitions of one instance never merge into the viewed trajectory', () => {
  const repeated = {
    ...SCHEMA_V7_STOP,
    trajectory: { ...SCHEMA_V7_STOP.trajectory, repetition_id: 1 },
    response: { ...SCHEMA_V7_STOP.response, text: 'a different trial' },
  }
  const uid = SCHEMA_V7_STOP.trajectory.instance_id
  assert.throws(() => skyrlTurnsToTrajectory([SCHEMA_V7_STOP, repeated], uid), (error) => {
    assert.ok(error.message.includes(`doc_id ${JSON.stringify(uid)}`))
    assert.match(error.message, /Ambiguous.*repetitions/)
    return true
  })
  assert.throws(() => skyrlTurnsToTrajectory([SCHEMA_V7_STOP, repeated]), /Ambiguous SkyRL records/)
})

test('flat dump lists reject same-uid rows without a producer-defined trial key', () => {
  const another = { ...EVAL_DUMP_ROW, ordinal: EVAL_DUMP_ROW.ordinal + 1, output_response: 'another repetition' }
  assert.throws(
    () => skyrlTurnsToTrajectory([EVAL_DUMP_ROW, another], EVAL_DUMP_ROW.uid),
    /Ambiguous SkyRL records for doc_id "12"/,
  )
  const viewed = skyrlTurnsToTrajectory([EVAL_DUMP_ROW, EVAL_DUMP_ROW_NULL_MESSAGES], EVAL_DUMP_ROW_NULL_MESSAGES.uid)
  assert.equal(viewed.steps.at(-1).annotations['verification'], 'verified')
  assert.equal(viewed.steps.length, 2)
})

test('a no-evidence retention record keeps its saved prompt and shows the raw answer once', () => {
  const response = '<think>work through the question</think>15'
  const record = {
    ...SCHEMA_V7_STOP,
    response: { ...SCHEMA_V7_STOP.response, text: response, messages: [{ role: 'assistant', content: response }] },
  }
  const trajectory = skyrlTurnsToTrajectory(record)
  assert.deepEqual(trajectory.steps.map((step) => step.message), [
    ...record.prompt.messages.map((message) => message.content),
    response,
  ])
  assert.equal(trajectory.steps.at(-1).annotations['stop reason'], 'stop')
  assert.equal(trajectory.steps.at(-1).annotations['verification'], 'verified')
})

test('saved prompt messages already present with response metadata are not duplicated', () => {
  const record = {
    ...SCHEMA_V7_STOP,
    response: {
      ...SCHEMA_V7_STOP.response,
      messages: SCHEMA_V7_STOP.response.messages.map((message) => ({
        role: message.role, content: message.content, annotations: null,
      })),
    },
  }
  const trajectory = skyrlTurnsToTrajectory(record)
  assert.deepEqual(
    trajectory.steps.filter((step) => step.source === 'user').map((step) => step.message),
    record.prompt.messages.map((message) => message.content),
  )
  assert.equal(trajectory.steps.at(-1).message, '15')
  assert.match(trajectory.steps.at(-1).reasoning_content, /We need to solve the problem/)
})

test('records repeating one retention identity are refused instead of concatenated', () => {
  const uid = SCHEMA_V7_STOP.trajectory.instance_id
  const replay = {
    ...SCHEMA_V7_STOP,
    response: { ...SCHEMA_V7_STOP.response, text: 'a different transcript' },
  }
  // The retention writer emits one record per (run_id, instance_id, repetition_id) tuple, so a
  // second match is corrupted input; merging it would interleave two different transcripts.
  assert.throws(() => skyrlTurnsToTrajectory([SCHEMA_V7_STOP, replay], uid), (error) => {
    assert.ok(error.message.includes(`doc_id ${JSON.stringify(uid)}`))
    assert.match(error.message, /Ambiguous SkyRL records/)
    assert.match(error.message, /repeat one \(run_id, instance_id, repetition_id\) trial/)
    return true
  })
  assert.throws(() => skyrlTurnsToTrajectory([SCHEMA_V7_STOP, SCHEMA_V7_STOP]), /Ambiguous SkyRL records/)
})

test('incomplete tool argument JSON stays visible as unparsed text', () => {
  const argumentsText = '{"command": "unfinished'
  const record = {
    ...EVAL_DUMP_ROW,
    messages: [{ role: 'assistant', content: null, tool_calls: [{
      id: 'truncated', function: { name: 'bash', arguments: argumentsText },
    }] }],
  }
  const trajectory = skyrlTurnsToTrajectory(record)
  const call = trajectory.steps.find((step) => step.tool_calls)?.tool_calls[0]
  assert.equal(call.function_name, 'bash')
  assert.equal(call.arguments.unparsed_arguments, argumentsText)
  assert.equal(trajectory.steps.at(-1).message, record.output_response)
})

test('assistant turns keep attached reasoning and reasoning-only turns', () => {
  const record = {
    ...SCHEMA_V7_STOP,
    response: {
      ...SCHEMA_V7_STOP.response,
      text: '15',
      messages: [
        { role: 'assistant', content: null, reasoning: 'Set up the calculation.' },
        { role: 'assistant', content: '15', reasoning: 'Check the arithmetic.' },
      ],
    },
  }
  const assistant = skyrlTurnsToTrajectory(record).steps.filter((step) => step.source === 'agent')
  assert.deepEqual(assistant.map((step) => [step.message, step.reasoning_content]), [
    [undefined, 'Set up the calculation.'],
    ['15', 'Check the arithmetic.'],
  ])
})

test('unrecognized artifacts return null rather than a SkyRL selection diagnostic', () => {
  assert.equal(skyrlTurnsToTrajectory({ steps: [] }, 'missing'), null)
  assert.equal(skyrlTurnsToTrajectory({ summary: 'another artifact format' }), null)
})
