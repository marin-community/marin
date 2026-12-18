import { test } from 'node:test';
import assert from 'node:assert/strict';
import { flowGraph, cards, DISPATCH_DETAIL_CARD, GRAPH_SAMPLE_LIMIT, OVERVIEW_SAMPLE_LIMIT, SAMPLE_SLICE_MS } from '../src/contracts.js';
import {
  createDetailSeries, createMeasurements, createSampledSeries, createSummarySeries, cumulativeRate, sampleEnds, waitShare,
} from '../src/measurements.js';
import {
  canceledAttemptCount, cardsWithSamples, promptOccupancyAtLongestWait, recordedNodeSettings, timingDistribution, toolArguments,
} from '../src/display.js';
import { driverPhases, driverSetup } from '../src/phases.js';
import { attemptLink, latestLink, listParams, rolloutRequest, taskLink, tasksLink } from '../src/rolloutLinks.js';
import { cardCopy, trendText } from '../src/analysis/findingCopy.js';
import { largestExcess } from '../src/analysis/findingLabels.js';
import { optimizerHealth, policyHealth } from '../src/analysis/runHealth.js';
import { lagAreaSeries, lagTrendText, summarizePolicyLag } from '../src/analysis/policyLag.js';
import { barCountForWidth, groupSmallSegments } from '../src/analysis/barGeometry.js';
import { drawChart } from '../src/analysis/chartEngine.js';

test('policy lag uses exact count-weighted distances within the selected optimizer range', () => {
  const events = [
    { step: 1, lag: 0, count: 2 }, { step: 1, lag: 5, count: 3 }, { step: 1, lag: 12, count: 1 },
    { step: 2, lag: 3, count: 1 }, { step: 2, lag: 8, count: 4 },
    { step: 4, lag: 16, count: 1 },
  ];
  const updates = [{ step: 1, timestamp_ms: 100 }, { step: 2, timestamp_ms: 200 }];
  const stats = summarizePolicyLag(events, updates, { first: 1, last: 2 });
  assert.equal(stats.total, 11);
  assert.equal(stats.older, 9);
  assert.equal(stats.mean, 62 / 11);
  assert.equal(stats.median, 5);
  assert.equal(stats.p90, 8);
  assert.deepEqual(stats.distribution.filter(({ count }) => count), [
    { name: '0', count: 2 }, { name: '3', count: 1 }, { name: '4–7', count: 3 }, { name: '8+', count: 5 },
  ]);
  assert.deepEqual(stats.steps.map(({ step, mean, p90 }) => [step, mean, p90]), [[1, 4.5, 12], [2, 7, 8]]);
  const timed = summarizePolicyLag(events, updates, { start_ms: 200, end_ms: 300 });
  assert.equal(timed.total, 5);
  assert.equal(timed.median, 8);
  assert.equal(summarizePolicyLag(events, updates, { first: 5 }).mean, null);

  const full = summarizePolicyLag(events, updates, {}, [2]);
  const areas = lagAreaSeries(full);
  assert.deepEqual(full.steps.map(({ step, lowCoverage }) => [step, lowCoverage]),
    [[1, false], [2, true], [4, false]]);
  assert.deepEqual(areas.map(({ name }) => name), ['0', '3', '4–7', '8+']);
  for (const [index, step] of [1, 2, 4].entries()) {
    let cumulative = 0;
    for (const area of areas) {
      const point = area.data[index];
      assert.equal(point.value[0], step);
      assert.ok(Math.abs(point.bottom - cumulative) < 1e-12);
      cumulative += point.value[1];
    }
    assert.ok(Math.abs(cumulative - 1) < 1e-12);
  }
  assert.equal(areas[0].data[0].value[1], 2 / 6);
  assert.equal(areas.at(-1).data[1].value[1], 4 / 5);

  function render(series) {
    const polygons = [], strips = [], hatches = [], hits = [];
    let path, rectangle, clipping, previous;
    const context = {
      globalAlpha: 1,
      scale() {}, setLineDash() {}, beginPath() { path = []; },
      moveTo(x, y) { path.push([x, y]); }, lineTo(x, y) { path.push([x, y]); },
      closePath() {}, fillText() {},
      save() { previous = { clipping, alpha: this.globalAlpha }; },
      restore() { clipping = previous.clipping; this.globalAlpha = previous.alpha; },
      rect(x, y, width, height) { rectangle = { x, y, width, height }; },
      clip() { clipping = rectangle; },
      stroke() {
        if (clipping) hatches.push({ ...clipping, color: this.strokeStyle, alpha: this.globalAlpha, path: path.slice() });
      },
      fill() { polygons.push({ path: path.slice(), color: this.fillStyle, alpha: this.globalAlpha }); },
      fillRect(x, y, width, height) { strips.push({ x, y, width, height, color: this.fillStyle, alpha: this.globalAlpha }); },
    };
    for (const _ of drawChart({ getContext: () => context }, {
      series, domain: [.5, 4.5], width: 334, height: 252, x: 'Optimizer step', y: 'Share',
      format: String, formatX: String, boundaries: [], colors: ['#e1eef5', '#549cba', '#236d96', '#123e65'],
      coverageColors: ['#152b40', '#d4dfe9', '#566b7d'], max: 1,
    }, hits)) {}
    return { polygons, strips, hatches, hits };
  }
  const previous = globalThis.window;
  globalThis.window = { devicePixelRatio: 1 };
  try {
    const { polygons, strips, hatches, hits } = render(areas);
    const unmarked = render(areas.map((row) => ({ ...row, data: row.data.map((point) => ({ ...point, lowCoverage: false })) })));
    assert.deepEqual(hits.map(({ value }) => value[0]), [1, 2, 4]);
    assert.ok(hits.every(({ width, height }) => width === 71 && height > 100));
    assert.equal(polygons.length, 2 * areas.length);
    for (const { path } of polygons) {
      const xs = path.map(([x]) => x);
      assert.ok(Math.max(...xs) <= 180.001 || Math.min(...xs) >= 250.999);
    }
    assert.deepEqual(polygons, unmarked.polygons);
    assert.deepEqual([...new Set(polygons.map(({ color, alpha }) => [color, alpha].join('/')))],
      ['#e1eef5/1', '#549cba/1', '#236d96/1', '#123e65/1']);
    assert.deepEqual(unmarked.hatches, []);
    assert.deepEqual(unmarked.strips, []);
    const { x, y, width, height } = hits[1];
    assert.deepEqual(strips, [{ x, y: y + height + 2, width, height: 3, color: '#566b7d', alpha: 1 }]);
    assert.deepEqual(hatches.map(({ path, ...rest }) => rest), [
      { x, y, width, height, color: '#152b40', alpha: .65 },
      { x, y, width, height, color: '#d4dfe9', alpha: .65 },
    ]);
    assert.ok(hatches.every(({ path }) => path.length > 2 && path[0][0] !== path[1][0] && path[0][1] !== path[1][1]));
  } finally {
    globalThis.window = previous;
  }
});

test('lag trend describes the resume and later covered steps independently', () => {
  const events = [
    { step: 1, lag: 0, count: 90 }, { step: 1, lag: 9, count: 10 },
    { step: 2, lag: 0, count: 20 }, { step: 2, lag: 8, count: 30 },
    { step: 3, lag: 10, count: 100 },
    { step: 4, lag: 0, count: 12 }, { step: 4, lag: 8, count: 18 },
    { step: 5, lag: 0, count: 28 }, { step: 5, lag: 8, count: 42 },
    { step: 7, lag: 8, count: 100 },
    { step: 8, lag: 8, count: 100 },
    { step: 9, lag: 0, count: 10 },
    { step: 10, lag: 0, count: 30 }, { step: 10, lag: 8, count: 10 },
    { step: 11, lag: 8, count: 100 },
    { step: 12, lag: 0, count: 40 }, { step: 12, lag: 8, count: 10 },
    { step: 13, lag: 8, count: 100 },
  ];
  const low = [3, 8, 11, 13];
  const stats = summarizePolicyLag(events, [], {}, low);
  assert.equal(lagTrendText(stats, [4], 3),
    'Lag 8+ share rose from 26.7% to 60% after resume 4, then fell to 20% by step 12.');
  const narrow = summarizePolicyLag(events, [], { first: 2 }, low);
  assert.equal(lagTrendText(narrow, [4], 3), 'Lag 8+ share fell from 60% to 20% by step 12 after resume 4.');
  const early = summarizePolicyLag(events, [], { last: 7 }, low);
  assert.equal(lagTrendText(early, [4], 3), 'Lag 8+ share rose from 26.7% to 60% after resume 4.');
  const steady = summarizePolicyLag(events.map((row) => ({ ...row, lag: 0 })), [], {}, low);
  assert.equal(lagTrendText(steady, [4], 3), '');
});

test('small stack segments conserve counts and dense stop bins retain eight pixels at the final edge', () => {
  const segments = [2, 5, 8, 35, 50].map((count) => ({ count }));
  const grouped = groupSmallSegments(segments, 95);
  assert.deepEqual(grouped.map(({ count }) => count), [15, 35, 50]);
  assert.equal(grouped[0].items.length, 3);
  const labeled = groupSmallSegments([2, 3, 4, 19, 72].map((count) => ({ count })), 334, 38, 8);
  assert.deepEqual(labeled.map(({ count }) => count), [9, 19, 72]);
  assert.equal(barCountForWidth(356), 10);
  const context = {
    scale() {}, setLineDash() {}, beginPath() {}, moveTo() {}, lineTo() {}, stroke() {}, fillText() {}, fillRect() {},
  };
  const canvas = { getContext: () => context };
  const previous = globalThis.window;
  globalThis.window = { devicePixelRatio: 1 };
  try {
    const hits = [];
    const data = [...Array.from({ length: 9 }, (_, i) => [4.5 + i * 10, 0.5]), [90, 0.25]];
    for (const _ of drawChart(canvas, {
      series: [{ name: 'Timeouts', type: 'bar', stack: 'stop', barWidth: 18, data }],
      domain: [-.5, 90.5], width: 334, height: 218, x: 'Lease step', y: 'Share',
      format: String, formatX: String, boundaries: [], colors: ['#055fa6'], max: 1,
    }, hits)) {}
    assert.equal(hits.length, data.length);
    assert.ok(hits.every(({ width, x }) => width >= 8 && x >= 52 && x + width <= 322));
    assert.ok(hits.every((hit, i) => i === 0 || hits[i - 1].x + hits[i - 1].width <= hit.x));
  } finally {
    globalThis.window = previous;
  }
});

test('run health distinguishes old spikes, recent spikes and missing mismatch evidence', () => {
  const spike = { step: 39, grad_norm_z: 7 };
  assert.deepEqual(optimizerHealth([spike, { step: 47, grad_clipped: false }]), {
    value: '1 gradient spike · last at step 39', details: ['clipping off'], level: 'watch',
  });
  assert.equal(optimizerHealth([spike, { step: 46 }]).level, 'act');
  assert.equal(optimizerHealth([{ step: 46, raw_grad_norm: 'NaN' }]).level, 'act');
  assert.equal(optimizerHealth([{ step: 46, grad_norm_z: 6 }]).level, 'ok');
  assert.equal(optimizerHealth([{ step: 46 }]).level, 'unknown');
  const ages = { token_age_mean: 4.75, token_age_max: 14 };
  assert.deepEqual(policyHealth({ ...ages, kl_k1: 0.1, ess_fraction: 0.3 }), {
    value: 'Age 4.8 mean · 14 max', details: ['KL 0.1 · ESS 30%', 'Within verl guide'], level: 'ok',
  });
  assert.equal(policyHealth({ ...ages, kl_k1: -0.101 }).level, 'act');
  assert.equal(policyHealth({ ...ages, kl_k1: 0, ess_fraction: 0.29 }).level, 'act');
  assert.equal(policyHealth({ ...ages, kl_k1: 0, ess_fraction: 'NaN' }).level, 'unknown');
});

test('finding copy uses the selected cost and distinguishes deadline time from attempt time', () => {
  const selection = { total: 100, generatedTokens: 1000, metric: 'tokens', resume: 55, window: 8, sourceLabel: (name) => name };
  const issue = {
    reason: 'total_turn_timeout', rollouts: 20, tokens: 200, token_count: 20, seconds: 7200,
    trend: { before: .04, before_steps: 2, after: .12, after_steps: 7, recent: .10, recent_steps: 4 }, verdict: { level: 'act', median: .035 },
    sources: [{ name: 'Smartie', rollouts: 16, generated: 40 }, { name: 'Polaris', rollouts: 4, generated: 20 }],
    decision: { limits: [2700], attempt_p90: 2800 },
  };
  const copy = cardCopy(issue, selection);
  assert.match(copy.happened, /20 rollouts \(20%\).*conversation.*training/);
  assert.match(copy.matters, /200 recorded response tokens/);
  assert.match(copy.next, /Smartie \(40% timed out\).*whole-attempt P90 of 2,800 s.*2,700 s deadline.*resume 55/);
  assert.equal(trendText(issue.trend, selection.resume), 'Before resume 55 · 4% (2 steps). After · 12% (7 steps). Latest · 10% (4 steps).');
  assert.match(cardCopy(issue, { ...selection, metric: 'seconds' }).matters, /2 recorded rollout hours/);
  assert.match(cardCopy({ ...issue, decision: { ...issue.decision, deadline_p90: 2680 } }, selection).next,
    /deadline was 2,680 s at P90/);
  assert.match(cardCopy({ ...issue, reason: 'all_pass' }, selection).next, /Smartie \(40%\) and Polaris \(20%\)/);
});

test('source takeaways prefer the largest excess losses across sizeable sources', () => {
  const candidates = [
    { name: 'smaller', total: 1293, fraction: .276, baseline: .045 },
    { name: 'Smartie', total: 14873, fraction: .26, baseline: .045 },
    { name: 'Polaris', total: 25492, fraction: .565, baseline: .40 },
    { name: 'tiny', total: 368, fraction: 1, baseline: 0 },
  ];
  assert.deepEqual(largestExcess(candidates).map(({ name }) => name), ['Polaris', 'Smartie']);
});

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
