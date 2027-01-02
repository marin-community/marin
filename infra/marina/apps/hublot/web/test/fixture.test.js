import { test } from 'node:test';
import assert from 'node:assert/strict';
import { appendDetailPage, detailPrefix, refreshStart, replaceTail, retainDetails } from '../src/refresh.js';
import { flowGraph, cards, DISPATCH_DETAIL_CARD, GRAPH_SAMPLE_LIMIT, OVERVIEW_SAMPLE_LIMIT, SAMPLE_SLICE_MS } from '../src/contracts.js';
import {
  createDetailSeries, createMeasurements, createSampledSeries, createSummarySeries, cumulativeRate, sampleEnds, waitShare,
} from '../src/measurements.js';
import {
  canceledAttemptCount, cardsWithSamples, promptOccupancyAtLongestWait, recordedNodeSettings, timingDistribution, toolArguments,
} from '../src/display.js';
import { driverPhases, driverSetup } from '../src/phases.js';
import { attemptLink, latestLink, listParams, matchesRolloutPage, rolloutRequest, taskLink, tasksLink } from '../src/rolloutLinks.js';

test('tool arguments show multiline commands and preserve incomplete payloads', () => {
  const command = 'cd /tmp\nprintf "done"';
  const args = JSON.stringify({ command });
  assert.equal(toolArguments(JSON.stringify(args)), 'command: ' + command);
  assert.equal(toolArguments(args), 'command: ' + command);
  assert.equal(toolArguments(JSON.stringify('{"command":')), '{"command":');
});

test('a match on another page links back to the pinned sample list and task ranking', () => {
  const tasks = 'view=rollouts&group=tasks&rank=retries&direction=desc&tasksPage=3&filter=math';
  const row = { task_id: 'math/A & B', phase: 'eval', evaluation: 'x+y' };
  const attempts = new URLSearchParams(taskLink(tasks, row, 'snapshot'));
  attempts.set('page', '2');
  attempts.set('sort', 'generated_tokens');
  attempts.set('q', 'result');
  const detail = attemptLink(attempts, { attempt_id: 'run/1', rollout_id: 'r&2' }, 'snapshot',
    { conversation_index: 4, path: ['messages', 2, 'message', 'content'] });
  const request = (url) => rolloutRequest('execution', '2026-12-05', url);
  const record = request(detail);
  const params = new URLSearchParams(record.query);
  assert.equal(params.get('attempt'), 'run/1');
  assert.equal(params.get('rollout'), 'r&2');
  assert.equal(params.get('commit_id'), 'snapshot');
  assert.deepEqual(JSON.parse(record.field), [4, 'messages', 2, 'message', 'content']);
  const back = listParams(detail);
  const list = new URLSearchParams(request(back).query);
  assert.deepEqual([list.get('task'), list.get('evaluation'), list.get('phase')], ['math/A & B', 'x+y', 'eval']);
  assert.deepEqual([list.get('q'), list.get('sort'), list.get('offset')], ['result', 'generated_tokens', '25']);
  const latest = new URLSearchParams(request(latestLink(back)).query);
  assert.equal(latest.has('commit_id'), false);
  list.delete('commit_id');
  assert.deepEqual([...latest], [...list]);
  const ranking = request(tasksLink(back));
  assert.equal(ranking.path, 'rollout-tasks');
  assert.deepEqual([ranking.page, ranking.sort, ranking.term], [2, 'retries', 'math']);
  assert.equal(new URLSearchParams(ranking.query).get('commit_id'), 'snapshot');
});

const window = { from: 0, to: 50_000 };
const counter = (engine, timestamp_ms, value, seq = timestamp_ms + 1) => ({
  cluster: 'fixture-cluster', service: 'marinskyrl', execution_uid: 'iris:fixture',
  process_index: '0', resource: { pid: 10 }, attributes: { engine },
  timestamp_ms, value, seq,
});

test('per-engine rates preserve a zero, make gaps visible, and recover after a reset', () => {
  const rows = [
    ...[[0, 100], [10, 160], [20, 160], [30, 3], [40, 23], [50, 73]]
      .map(([t, value]) => counter('a', t * 1000, value)),
    ...[[0, 200], [10, 340], [20, 340], [30, 450], [50, 650]]
      .map(([t, value]) => counter('b', t * 1000, value)),
  ];
  assert.deepEqual(cumulativeRate(rows, window).map((point) => point.value), [20, 0, null, null, null]);
  assert.deepEqual(cumulativeRate(rows.filter((row) => row.attributes.engine === 'a'), window)
    .map((point) => point.value), [6, 0, null, 2, 5]);

  const shiftedScrapes = [counter('a', -2000, 40), counter('a', 8000, 140),
    counter('a', 18000, 340), counter('a', 18000, 300, 17)];
  assert.equal(cumulativeRate(shiftedScrapes, window)[0].value, 12);
});

test('native deltas sum, an empty bin is missing, and a reported zero remains zero', () => {
  const rows = [0, 2, 3].map((value, index) => ({
    name: 'rollout_groups', value, timestamp_ms: [10_000, 30_000, 30_100][index],
    seq: index, attributes_json: '{"disposition":"consumed"}',
  }));
  const data = createMeasurements(rows, window).series.admissions[0].data;
  assert.deepEqual(data.map((point) => point.value), [null, 0, null, 0.5, null]);
});

test('rates use configured GPUs for the fleet view and preserve real zeros and gaps', () => {
  const rows = [[0, 70], [10_000, 150], [20_000, 150], [40_000, 310]].map(([timestamp_ms, value]) => ({
    name: 'generation_tokens_total', timestamp_ms, value, seq: timestamp_ms + 1,
    attributes_json: '{"engine":"fixture","metric_source":"vllm","source_temporality":"cumulative_snapshot"}',
  }));
  const { series } = createMeasurements(rows, window, [], 8);
  assert.equal(series.generationPerGpu.length, 1);
  assert.deepEqual(series.generationPerGpu[0].data.map((point) => point.value), [1, 0, null, null, null]);
  assert.deepEqual(series.generation[0].data.map((point) => point.value), [8, 0, null, null, null]);
  assert.equal(createMeasurements(rows, window).series.generationPerGpu, undefined);

  const summary = createSummarySeries(
    [{ name: 'generation_tokens_total', reason: null, bucket_start: 60_000, value: 80 }],
    { from: 0, to: 65_000 }, 30_000, 'generation', 8,
  );
  assert.deepEqual(summary.generation[0].data.map((point) => point.value), [null, null, 16]);
  assert.deepEqual(summary.generationPerGpu[0].data.map((point) => point.value), [null, null, 2]);

  const sampled = createSampledSeries(
    [{ name: 'generation_tokens_total', reason: null, bucket_start: 60_000, value: 80 }],
    [{ from: 60_000, to: 65_000 }, { from: 0, to: 30_000 }], 'generation', 8,
  );
  assert.equal(sampled.generation[0].kind, 'scatter');
  assert.deepEqual(sampled.generationPerGpu[0].data.map(({ start, t, value }) => [start, t, value]),
    [[0, 15_000, null], [60_000, 62_500, 2]]);
});

test('overview samples fill gaps across a long run after the first graph reads', () => {
  const hour = 3_600_000;
  const range = { from: hour, to: 14 * hour };
  const wait = { start: 12 * hour, end: 13 * hour, kind: 'rollout_wait' };
  const ends = sampleEnds(range, [wait]);
  assert.deepEqual(ends.slice(0, 2), [range.to, wait.end]);
  assert.ok(Math.min(...ends.slice(0, GRAPH_SAMPLE_LIMIT)) < range.from + hour);
  assert.equal(ends.length, OVERVIEW_SAMPLE_LIMIT);
  const chronological = [...ends].sort((a, b) => a - b);
  for (let index = 1; index < chronological.length; index++) {
    const gap = chronological[index] - chronological[index - 1];
    assert.ok(gap >= SAMPLE_SLICE_MS && gap <= 2 * hour / 3);
  }
});

test('inference timing pairs skewed scrapes and leaves gaps on missing counts and resets', () => {
  const rows = (phase, engine, samples) => samples.flatMap(([timestamp, seconds, requests]) =>
    [['sum', seconds], ['count', requests]].filter(([, value]) => value !== null).map(([suffix, value]) => ({
      ...counter(engine, timestamp + (suffix === 'count' ? 1 : 0), value),
      name: 'request_' + phase + '_time_seconds_' + suffix,
      attributes_json: { engine, metric_source: 'vllm', source_kind: 'histogram', source_temporality: 'cumulative_snapshot' },
    })));
  const samples = [
    ...rows('prefill', 'a', [[0, 0, 0], [10_000, 3, 2], [20_000, 3, 2], [30_000, 4, 1], [40_000, 6, 3]]),
    ...rows('prefill', 'b', [[0, 0, 0], [10_000, 15, 6], [20_000, 15, 6], [30_000, 25, 10], [40_000, 29, 12]]),
    ...rows('decode', 'a', [[0, 0, 0], [10_000, 14, 2], [15_000, 19, null], [20_000, 24, 4], [30_000, 30, 6]]),
  ];
  const { series } = createMeasurements(samples, window);
  const round = ({ value }) => value === null ? null : Number(value.toFixed(6));
  assert.deepEqual(series.prefillTime[0].data.map(round), [2.25, null, null, 1.5, null]);
  assert.equal(round(series.prefillTime[1].data[0]), 1.5);
  assert.deepEqual(series.decodeTime[0].data.map(round), [7, null, 3, null, null]);

  const incomplete = samples.filter((row) => row.attributes_json.engine !== 'b' || !row.name.endsWith('_sum'));
  const { series: partial } = createMeasurements(incomplete, window);
  assert.equal(partial.prefillTime[0].data.length, 0);
  assert.equal(round(partial.prefillTime[1].data[0]), 1.5);
});

test('six recorded seconds in a ten-second bin is 60 percent', () => {
  const waits = [{ start: 4000, end: 9500 }, { start: 7000, end: 10000 }];
  const phases = [...waits, { start: 10000, end: 20000 }];
  assert.deepEqual(waitShare(waits, phases, window).map((point) => point.value),
    [60, 0, null, null, null]);
});

test('dispatch coverage places a completed wait over the time it occupied', () => {
  const records = [
    { timestamp_ms: 10_000, value: 10, wait: 'slot' },
    { timestamp_ms: 23_000, value: 13, wait: 'prompt' },
  ].map(({ wait, ...row }, seq) => ({
    ...row, seq, name: 'rollout_wait_seconds', attributes_json: JSON.stringify({ wait, stat: 'sum' }),
  }));
  const { series } = createMeasurements(records, { from: 0, to: 30_000 });
  assert.deepEqual(series.slotWaitTime[0].data.map((point) => point.value), [10, 0, null]);
  assert.deepEqual(series.promptWaitTime[0].data.map((point) => point.value), [0, 10, 3]);
  assert.equal(series.promptWait[0].data[0].waitStart, 10_000);
});

test('a prompt wait ending without a recorded launch adds no prompt starts', () => {
  const rows = [
    { name: 'rollout_call', timestamp_ms: 18_000, seq: 1, body_json: '{"started_unix_ms":5000}' },
    { name: 'rollout_waits', timestamp_ms: 42_000, seq: 2, value: 1, attributes_json: '{"wait":"prompt"}' },
    { name: 'rollout_wait_seconds', timestamp_ms: 42_000, seq: 3, value: 22,
      attributes_json: '{"wait":"prompt","stat":"sum"}' },
  ];
  const { series } = createMeasurements(rows, window);
  assert.deepEqual(series.promptItems[0].data.map((point) => point.value), [0.1, null, null, null, null]);
  assert.equal(series.promptWait[0].data[0].value, 22);
});

test('Dispatch summarizes occupancy at the longest prompt wait with run coverage', () => {
  const attempt = (start, end) => ({
    name: 'rollout_call', timestamp_ms: end, seq: end,
    body_json: { started_unix_ms: start, finished_unix_ms: end },
  });
  const wait = (timestamp_ms, value) => ({
    name: 'rollout_wait_seconds', timestamp_ms, seq: timestamp_ms, value,
    attributes_json: { wait: 'prompt', stat: 'sum' },
  });
  const rows = [attempt(1000, 23_000), attempt(2000, 35_000), wait(5500, 5), wait(40_000, 20),
    { name: 'rollout_groups', timestamp_ms: 14_000, seq: 14_000, value: 1, attributes_json: { disposition: 'stale' } }];
  const run = { start_ms: 0, end_ms: 45_000, trainingRows: 2 };
  const series = createDetailSeries(rows, window, DISPATCH_DETAIL_CARD, run);
  const waits = series.promptWait[0].data;
  assert.equal(promptOccupancyAtLongestWait(waits, window).outstanding, 1);
  assert.equal(promptOccupancyAtLongestWait(waits, { from: 0, to: 15_000 }).outstanding, 0);
  const partial = { from: 10_000, to: 50_000 };
  const partialWaits = createDetailSeries(rows, partial, DISPATCH_DETAIL_CARD, run).promptWait[0].data;
  assert.equal(promptOccupancyAtLongestWait(partialWaits, partial), null);
});

test('batch volumes use consumed groups from the complete wait, while releases keep their recorded time', () => {
  const disposition = (name, timestamp_ms, value, disposition = 'consumed') => ({
    name, timestamp_ms, value, seq: timestamp_ms, attributes_json: { step: '1', disposition },
  });
  const rows = [
    disposition('rollout_groups', 2_000, 1),
    disposition('rollout_group_tokens', 2_001, 300),
    disposition('rollout_groups', 13_300, 1, 'stale'),
    disposition('rollout_group_tokens', 13_301, 125, 'stale'),
    disposition('rollout_groups', 22_300, 1),
    disposition('rollout_group_tokens', 22_301, 450),
    disposition('rollout_groups', 24_300, 1),
    disposition('rollout_group_tokens', 24_301, 550),
    { name: 'async_phase_window', timestamp_ms: 26_000, seq: 26_000,
      attributes_json: { phase: 'rollout_wait', outcome: 'success', step: '1' },
      body_json: { started_unix_ms: 4_000, finished_unix_ms: 26_000 } },
  ];
  const { series } = createMeasurements(rows, window);
  assert.deepEqual(series.batchGroups[0].data.map(({ t, value }) => [t, value]), [[26_000, 2]]);
  assert.deepEqual(series.batchTokens[0].data.map(({ t, value }) => [t, value]), [[26_000, 1_000]]);
  assert.deepEqual(series.promptReleases[0].data.map((p) => p.count ?? null), [1, null, 2, null, null]);
  const partial = createMeasurements(rows, { from: 10_000, to: 50_000 }).series;
  assert.deepEqual(partial.batchGroups[0].data, []);
  assert.deepEqual(partial.batchTokens[0].data, []);
});

test('recorded worker intervals give concurrency, and only successful calls supply handoff tokens', () => {
  const attempt = (start, end, outcome, tokens) => ({
    name: 'rollout_call', timestamp_ms: end, seq: end,
    attributes_json: { outcome }, body_json: {
      started_unix_ms: start, finished_unix_ms: end, response_tokens: tokens,
    },
  });
  const rows = [attempt(2000, 18_000, 'success', 180), attempt(4000, 8000, 'success', 80),
    attempt(31_000, 37_000, 'failure', 370)];
  const { series } = createMeasurements(rows, window);
  assert.deepEqual(series.activeAttempts[0].data.map((point) => point.value), [2, 1, 0, 1, null]);
  assert.deepEqual(series.attemptTime[0].data.map((point) => point.value), [4, 16, 6]);
  assert.deepEqual(series.handoffTokens[0].data.map((point) => point.count ?? null), [80, 180, null, null, null]);
});

test('rollout pages combine overlapping counts and distinguish idle buckets from gaps', () => {
  const row = (name, point_ms, value, samples = 1) => ({ name, point_ms, value, reason: null, samples });
  const pages = [
    row('attemptCoverage', 7000, 20_000),
    row('activeAttempts', 10_000, 1),
    row('dispatched', 10_000, 1),
    row('attemptTime', 20_000, 20),
    // A later page contributes to an earlier bucket as well as its own.
    row('attemptCoverage', 12_000, 38_000),
    row('activeAttempts', 10_000, 1),
    row('dispatched', 10_000, 1),
    row('activeAttempts', 30_000, 1),
    row('attemptTime', 20_000, 40, 3),
  ];
  const summary = createSummarySeries(pages, window, 10_000, 'rolloutMetrics');
  assert.deepEqual(summary.activeAttempts[0].data.map((point) => point.value), [null, 2, 0, 1, null]);
  assert.equal(summary.dispatched[0].data[1].count, 2);
  assert.equal(summary.attemptTime[0].data[2].value, 35);

  const partial = createSummarySeries(pages.slice(0, 4), window, 10_000, 'rolloutMetrics', null, { complete: false });
  assert.deepEqual(partial.activeAttempts[0].data.map((point) => point.value), [null, 1, null, null, null]);
});

test('Workers counts canceled attempts by their recorded finish times', () => {
  const attempt = (end, outcome) => ({
    name: 'rollout_call', timestamp_ms: end, seq: end, attributes_json: { outcome },
    body_json: { started_unix_ms: end - 1000, finished_unix_ms: end },
  });
  const rows = [attempt(12_000, 'success'), attempt(18_001, 'cancelled'),
    attempt(18_200, 'cancelled'), attempt(35_500, null)];
  const attempts = createMeasurements(rows, window).series.attemptTime[0].data;
  assert.equal(canceledAttemptCount(attempts, window), 2);
  assert.equal(canceledAttemptCount(attempts, { from: 18_001, to: 18_200 }), 1);
  assert.equal(canceledAttemptCount(attempts, { from: 10_000, to: 15_000 }), 0);
  assert.equal(canceledAttemptCount(attempts, { from: 30_000, to: 40_000 }), null);
  assert.equal(canceledAttemptCount([{ t: 20_000, outcome: 'cancelled', count: 7 }], window), 7);
});

test('timing distributions count observations in the selected window, including zero and bucket boundaries', () => {
  const data = [0, .01, .105, 6, 601, 99].map((value, i) => ({ t: i * 10_000, value }));
  const { count, p50, p95, buckets } = timingDistribution(data, window);
  assert.deepEqual([count, p50, p95], [5, .105, 601]);
  assert.deepEqual(buckets.map((bucket) => bucket.count), [2, 0, 1, 0, 1, 0, 0, 0, 0, 1]);
  assert.equal(timingDistribution(data, { from: 1000, to: 9000 }), null);
});

test('controls have content for recorded zeros and breakdowns, while missing values stay passive', () => {
  const model = {
    window, run: {}, configuration: { strategy: '' }, batchTarget: null, maxStaleness: 0,
    series: {
      quarantined: [{ data: [{ t: 0, value: 0 }] }],
      calls: [{ data: [{ t: 0, value: null }] }],
      kvCache: [{ group: 'Engine 0', data: [{ t: 0, value: 15 }] }],
    },
  };
  assert.deepEqual(recordedNodeSettings('buffer', model).map(({ value }) => value), [0]);
  assert.deepEqual(recordedNodeSettings('trainer', model), []);
  assert.deepEqual([...cardsWithSamples(model)], ['source', 'inference']);
});

test('training-only startup logs show the training dataset count', () => {
  const row = (line) => ({ key: '/user/job/0:0', line });
  const rows = [
    row('skyrl_train.dataset.dataset:_read_files_and_tokenize:88 - Filtered dataset size: 164'),
    row('    batch_policy: rolling'),
    row('    eval_interval: -1'),
  ];
  const startup = { includesStartup: true, asyncTraining: true };
  assert.deepEqual(driverSetup(rows, startup), { batchPolicy: 'rolling', trainingRows: 164 });
  assert.equal(driverSetup(rows, { ...startup, includesStartup: false }).trainingRows, null);
  assert.equal(driverSetup(rows, { ...startup, asyncTraining: false }).trainingRows, null);
  assert.equal(driverSetup(rows.slice(0, 2), startup).trainingRows, null);
});

test('trainer timer names locate phases even when the caller changes', () => {
  const row = (epoch_ms, seq, tail, method = '_finalize_training') => ({ epoch_ms, seq, key: '/user/job/0:0',
    line: 'skyrl_train.trainer:' + method + ':682 - ' + tail });
  const rows = [
    row(79_000, 5, "Finished: 'save_checkpoints', time cost: 19.00s", '_save_intermediate_checkpoint'),
    row(90_000, 1, "Finished: 'eval', time cost: 10.00s", '_evaluate_and_log'),
    row(110_000, 2, "Finished: 'eval', time cost: 9.00s"),
    row(141_000, 3, "Finished: 'save_checkpoints', time cost: 31.00s"),
    row(145_000, 4, 'Saved final checkpoint.'),
  ];
  assert.deepEqual(driverPhases(rows).map(({ kind, start, end }) => [kind, start, end]), [
    ['checkpoint', 60_000, 79_000], ['evaluation', 80_000, 90_000], ['evaluation', 101_000, 110_000],
    ['checkpoint', 110_000, 145_000],
  ]);
  assert.deepEqual(driverPhases([...rows, { ...rows[0], key: '/user/job/0:1' }]), []);
});

test('expansion rewires the same typed edge and chart in both directions', () => {
  const collapsed = flowGraph(false, true);
  const expanded = flowGraph(true, true);
  for (const edge of collapsed.edges) {
    const next = expanded.edges.find((candidate) => candidate.id === edge.id);
    assert.equal(next.card, edge.card);
    assert.equal(next.payload, edge.payload);
    assert.equal(next.kind, edge.kind);
    assert.equal(next.from[1], edge.from[1]);
    assert.equal(next.to[1], edge.to[1]);
    assert.equal(next.from[0], edge.from[0] === 'rollouts' ? 'workers' : edge.from[0]);
    assert.equal(next.to[0], edge.to[0] === 'rollouts'
      ? (['prompts', 'leases'].includes(edge.id) ? 'dispatch' : 'workers') : edge.to[0]);
    assert.ok(cards[next.card]);
  }
  assert.deepEqual(flowGraph(false, true), collapsed);
  assert.equal(flowGraph(false, false).edges.some(({ id }) => id === 'gradeSubmit'), false);
});

test('a delayed trial count repairs a batch without moving the window or duplicating failures', () => {
  const before = { run: { start_ms: 0 }, window, cursor: '42', observations: 8 };
  assert.equal(refreshStart(before, { ...before, appended: 0 }), null);
  const late = refreshStart(before, { ...before, observations: 9, appended: 1, changed_ms: 30_000 });
  assert.equal(late, 30_000);
  assert.equal(refreshStart(before, { ...before, observations: 7, appended: 0 }), 0);
  assert.equal(refreshStart(before, { ...before, observations: 9, appended: 0 }), 0);

  const metric = (metric, value, step, timestamp_ms = 31_000) => ({
    name: 'training_metric_value', value, timestamp_ms, source: 'trainer',
    attributes_json: { metric: 'generate/' + metric, step, payload_kind: 'training' },
  });
  const zero = metric('outcome/submission_failure', 0, '1', 1000);
  const fail = metric('outcome/submission_failure', 2, '2');
  const trials = metric('num_trials', 8, '2', late);
  const rows = replaceTail([zero, metric('num_trials', 4, '1', 1001), fail], [trials, fail], late);
  const { series } = createMeasurements(rows, window);
  assert.deepEqual(series.submissionFailure[0].data.map(({ value, trials }) => [value, trials]), [[0, 4], [2, 8]]);
  assert.deepEqual(series.submissionRate[0].data.map((p) => p.value), [0, 25]);
  for (const other of [[], [trials, trials], [{ ...trials, source: 'worker' }], [metric('num_trials', 8, '1')],
    [{ ...trials, attributes_json: { ...trials.attributes_json, payload_kind: 'eval' } }],
    [metric('num_trials', 0, '2')], [metric('num_trials', 1, '2')]]) {
    const batch = createMeasurements([fail, ...other], window).series;
    assert.equal(batch.submissionFailure[0].data[0].value, 2);
    assert.equal(batch.submissionRate[0].data[0].value, null);
  }
});

test('running uses configured GPUs, including zero requests, and prefill uses prompt tokens', () => {
  const snapshot = (engine, t, value) => ({
    timestamp_ms: t, name: 'num_requests_running', value,
    attributes_json: { engine, metric_source: 'vllm', source_temporality: 'current_snapshot' },
  });
  const rows = [snapshot('a', 1, 12), snapshot('b', 1, 8), snapshot('a', 11000, 0),
    snapshot('b', 11000, 0), snapshot('b', 21000, 0)];
  const get = (inferenceGpus) => createDetailSeries(rows, window, 'inference', { inferenceGpus });
  assert.deepEqual(get(4).runningPerGpu[0].data.map((point) => point.value), [5, 0, null, null, null]);
  for (const n of [undefined, 0, 1.5]) assert.equal(get(n).runningPerGpu, undefined);
  const buckets = ['num_requests_running', 'prompt_tokens_total', 'generation_tokens_total']
    .map((name, i) => ({ name, bucket_start: 0, value: [20, 800, 400][i], engines: 2, reason: null }));
  for (const series of [createSummarySeries(buckets, window, 10_000, 'inferenceDefaults', 4),
    createSampledSeries(buckets, [{ from: 0, to: 10_000 }], 'inferenceDefaults', 4)]) {
    assert.equal(series.runningPerGpu[0].data[0].value, 5);
    assert.equal(series.promptTokensPerGpu[0].data[0].value, 20);
    assert.equal(series.generationPerGpu[0].data[0].value, 10);
  }
});

test('refresh replaces rollout source pages and aligns counter overlap on the original grid', () => {
  const hour = 3_600_000;
  const range = { from: 0, to: 2 * hour };
  const newer = { ...range, to: range.to + 15_000 };
  const span = (value) => ({ name: 'activeAttempts', point_ms: 0, value, reason: null, samples: 1 });
  const card = 'rolloutMetrics';
  const page = (value, next = null) => ({ bucketMs: 30_000, next, buckets: [span(value)] });
  const first = appendDetailPage(page(2, hour), null, range, card, {});
  const old = appendDetailPage(page(1), first, range, card, {});
  const prefix = detailPrefix(old, newer, range.to - 1000, card);
  assert.equal(prefix.next, hour);
  const updated = appendDetailPage(page(4), prefix, newer, card, {});
  assert.equal(updated.series.activeAttempts[0].data[0].value, 6);
  assert.equal(detailPrefix(old, newer, 1000, card), null);
  const fleet = { window: range, bucketMs: 30_000, buckets: [0, range.to - 30_000].map((bucket_start) => ({ bucket_start })) };
  const kept = detailPrefix(fleet, newer, range.to, 'inferenceDefaults');
  assert.equal(kept.next, range.to - 30_000);
  assert.deepEqual(kept.buckets, [{ bucket_start: 0 }]);
  assert.equal(detailPrefix(fleet, { from: 0, to: 4 * hour }, range.to, 'inferenceDefaults'), null);
  assert.equal(detailPrefix(fleet, { ...newer, from: hour }, range.to, 'inferenceDefaults'), null);
});

test('a failed update keeps the last complete curve and retries from the first missed change', () => {
  const oldest = { window, rows: [{ timestamp_ms: 1000 }] };
  const pending = { window, next: 10_000 };
  const first = retainDetails({ inference: [pending, oldest] }, window, 15_000);
  const next = retainDetails(first, { from: 0, to: 65_000 }, 60_000);
  assert.deepEqual(next.inference, [{ ...oldest, cached: true, since: 15_000 }]);
});

test('returning to a pinned rollout page reuses only its own archive and filters', () => {
  const request = { path: 'rollouts', page: 'run=a&offset=0', data: { commit_id: 'saved' } };
  assert.ok(matchesRolloutPage(request, 'rollouts', request.page, 'saved'));
  assert.ok(!matchesRolloutPage(request, 'rollouts', request.page, 'new'));
  assert.ok(!matchesRolloutPage(request, 'rollouts', 'run=a&offset=25', 'saved'));
  assert.ok(!matchesRolloutPage(request, 'rollouts', 'run=b&offset=0', 'saved'));
  assert.ok(!matchesRolloutPage(request, 'rollout-tasks', request.page, 'saved'));
});
