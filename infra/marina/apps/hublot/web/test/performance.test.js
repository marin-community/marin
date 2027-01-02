import { test } from 'node:test';
import assert from 'node:assert/strict';
import { assess, prefixEvidence, rules } from '../src/performance.js';

const minute = 60000;
const range = { from: 0, to: 30 * minute };
const phase = (kind, step, start, end) => ({ kind, step: String(step), start, end });
const indices = [0, 1, 2, 3];
function fixture() {
  const phases = indices.flatMap((i) => [
    phase('rollout_wait', i, i * 300000, i * 300000 + 10000),
    phase('training', i, i * 300000 + 10000, i * 300000 + 150000),
  ]);
  const steps = indices.map((step) => ({ step, trials: 100, failures: 1, generated: 100000, rejected: 100,
    loss: 60000, core: 150, cycle: 155, inference: 8, policy: 8, token_age: 1, group_age: 2, dwell: 10 }));
  const fleet = indices.map((i) => ({ t: i * minute, engines: 10, active_samples: 10, queue_samples: 10,
    block_start: 0, matched_running: 5, matched_prompt: 1000000, matched_engines: 10,
    model: 'a', running: 5, waiting: 0, idle: 0, queued: 0, kv: .95, pressure: 0,
    pairs: 10, inputs: 10, queries: 1000000, hits: 900000, prompt: 1000000, tokens: 100000, decode: 1000 }));
  const waits = indices.map((i) => ({ t: i * minute, env_queue: 1, env_exec: 5, calls: 100,
    attempts: 10, model_client_await: 100 }));
  return { phases, steps, fleet, waits, snapshots: [] };
}
const incidents = (f, view = range) => assess(f, view, f).incidents;
const findings = (f, view) => incidents(f, view).flatMap((i) => i.items);
const ids = (f, view) => findings(f, view).map((item) => item.id);

function starve(f) {
  for (const i of [0, 1]) {
    f.phases[2 * i].end += 90000;
    f.phases[2 * i + 1].start += 90000;
    f.phases[2 * i + 1].end += 90000;
    for (let j = 0; j < 3; j++) f.snapshots.push({ epoch: 'one', ordinal: i * 3 + j, step: i,
      stage: j ? 'sample' : 'wait', time_ms: i * 300000 + j * 15000,
      families: { full: [1, 0, [[i, 0, 1]]], short: [2, 8, [[i + 1, 0, 5]]] } });
  }
}

const after = (rows, patch) => rows.slice(2).forEach((r) => Object.assign(r, patch));
const cases = {
  learner: starve,
  family: starve,
  starvation(f) {
    f.phases = [phase('rollout_wait', 1, 0, 240000)];
    after(f.fleet, { running: 1 });
  },
  prefix: (f) => after(f.fleet, { hits: 0 }),
  prefill: (f) => after(f.fleet, { matched_prompt: 2500000, decode: 1500 }),
  imbalance: (f) => after(f.fleet, { idle: 2, queued: 2 }),
  pressure: (f) => after(f.fleet, { pressure: 2, capacity: 2 }),
  sandbox: (f) => after(f.waits, { env_queue: 8 }),
  lookahead: (f) => after(f.steps, { token_age: 5, group_age: 6, dwell: 250 }),
  waste: (f) => after(f.steps, { rejected: 20000 }),
  efficiency: (f) => after(f.steps, { loss: 20000 }),
  overhead(f) {
    for (const i of [0, 1]) f.phases.push(phase('checkpoint', i, 160000 + i * 300000, 285000 + i * 300000));
  },
};

for (const { id } of rules) test(id + ' needs positive evidence inside the selected range', () => {
  const f = fixture();
  assert.deepEqual(ids(f), []);
  cases[id](f);
  const item = findings(f).find((item) => item.id === id);
  assert.ok(item?.charts.length);
  assert.ok(!ids(f, { from: 1300000, to: 1800000 }).includes(id));
  assert.deepEqual(ids({ phases: [], steps: [], fleet: [], waits: [], snapshots: [] }), []);
});

test('a family is only short when repeated complete readings agree in one epoch', () => {
  const f = fixture();
  starve(f);
  assert.equal(incidents(f).length, 1);
  assert.deepEqual(ids(f), ['learner', 'family']);
  f.snapshots[4].epoch = 'two';
  assert.deepEqual(ids(f), ['learner']);
  f.snapshots[4].epoch = 'one';
  f.snapshots[4].families = { full: [1, 0, []], short: [2, 0, []] };
  assert.deepEqual(ids(f), ['learner']);
  f.snapshots[4].families = null;
  assert.deepEqual(ids(f), ['learner']);
});

test('compare paired token deltas and distinguish no traffic, absent counters, zero queries and low reuse', () => {
  const row = { pairs: 2, engines: 2, inputs: 2, prompt: 3000000, queries: 0, hits: 0 };
  assert.ok(prefixEvidence([row]));
  assert.ok(prefixEvidence([{ ...row, engines: 100, pairs: 96, inputs: 95 }]));
  assert.equal(prefixEvidence([{ ...row, engines: 100, pairs: 96, inputs: 10 }]), undefined);
  for (const patch of [{ prompt: 0 }, { pairs: 1 }, { queries: null }, { hits: 5 }, { queries: 3000000 }])
    assert.equal(prefixEvidence([{ ...row, ...patch }]), undefined);
  const f = fixture();
  f.fleet[2].queries = 10;
  f.fleet[2].hits = 0;
  assert.deepEqual(ids(f), []);
});

test('gaps, restarts, changing concurrency, intentional pauses and overlap invalidate comparisons', () => {
  for (const id of ['prefill', 'starvation', 'imbalance', 'pressure', 'sandbox', 'prefix']) {
    const f = fixture();
    cases[id](f);
    f.phases.push(phase('evaluation', 0, 120000, 180000));
    assert.ok(!ids(f).includes(id));
  }
  const f = fixture();
  cases.prefill(f);
  f.fleet[3].matched_running = 20;
  assert.deepEqual(ids(f), []);
  cases.efficiency(f);
  f.steps[3].step = 1;
  assert.deepEqual(ids(f), []);
  cases.overhead(f);
  f.phases.at(-1).start -= 40000;
  assert.deepEqual(ids(f), []);
});

test('no inference demand, stale arrivals, rising completions and failed submissions', () => {
  const f = fixture();
  after(f.fleet, { running: 0 });
  after(f.waits, { calls: 200, env_queue: 10 });
  after(f.steps, { token_age: 8, group_age: 7 });
  assert.deepEqual(ids(f), []);
  f.series = { submissionRate: [{ data: [{ step: '3', t: 1060000, failures: 12, trials: 100, rate: 12 }] }] };
  assert.deepEqual(ids(f), ['waste']);
  assert.equal(findings(f)[0].charts[0].data[0].value, 12);
});

test('prefer nonzero credit when available and never compare mixed measures or allocations', () => {
  const f = fixture();
  for (const s of f.steps) s.nonzero = s.step < 2 ? 50000 : 10000;
  assert.equal(findings(f)[0].charts[0].data[1].value, 20000 / (310 * 16 / 3600));
  f.steps[1].nonzero = null;
  assert.deepEqual(ids(f), []);
  cases.efficiency(f);
  assert.equal(findings(f)[0].charts[0].data[1].value, 40000 / (310 * 16 / 3600));
  f.steps[1].policy = 4;
  assert.deepEqual(ids(f), []);
});

test('an unfinished wait stops at the latest continuous sample and expires on a gap, restart or take', () => {
  const f = fixture();
  f.phases = [];
  const view = { from: 0, to: 75000 };
  f.snapshots = [4, 3, 2, 1, 0].map((i) => ({
    step: 1, epoch: 'a', ordinal: i, stage: i ? 'sample' : 'wait', time_ms: i * 15000,
  }));
  const [result] = findings(f, view);
  assert.equal(result.id, 'learner');
  assert.equal(result.to, 60000);
  assert.deepEqual(ids(f), []);
  for (const patch of [{ stage: 'take' }, { ordinal: 9 }, { epoch: 'b' }]) {
    const rows = f.snapshots.map((s, i) => i === 1 ? { ...s, ...patch } : s);
    assert.deepEqual(ids({ ...f, snapshots: rows }, view), []);
  }
});

test('prefill compares complete cohorts and stays quiet if timing coverage disappears', () => {
  const f = fixture();
  cases.prefill(f);
  f.fleet[2].matched_engines = 0;
  assert.deepEqual(ids(f), []);
  f.fleet[2].matched_engines = 10;
  f.fleet[3].block_start = 4 * minute;
  assert.deepEqual(ids(f), []);
});

function cacheRun(rates) {
  const f = fixture();
  const sync = { ...phase('weight_sync', 7, 2 * minute, 2.5 * minute), outcome: 'success' };
  const fleet = rates.map((rate, i) => ({ ...f.fleet[0], t: i * minute, hits: rate * 1000000 }));
  return { ...f, fleet, phases: [sync], events: [], start: 0, end: fleet.length * minute };
}

test('prefix recovery weights the baseline by tokens and stops at the first recovered minute', () => {
  const f = cacheRun([.8, .9, 0, .1, .6, .77, .78, .1]);
  Object.assign(f.fleet[1], { hits: 2700000, queries: 3000000 });
  f.events.push({ kind: 'sync_complete', step: '7', reason: 'training_step', t: 2.5 * minute + 1, duration: 30 });
  const [item] = findings(f);
  assert.equal(item.id, 'prefix');
  assert.match(item.detail, /88%/);
  assert.equal(item.from, 2.5 * minute);
  assert.equal(item.to, 7 * minute);
  assert.deepEqual(item.charts.find((c) => c.unit === '%').data.map((p) => p.value), [80, 90, 10, 60, 77, 78]);
});

test('a brief cold cache stays quiet but repeated dips can add up', () => {
  const f = cacheRun([.9, .9, 0, .2, .9, .9, 0, .6, .9]);
  const second = f.fleet.splice(6);
  assert.deepEqual(ids(f), []);
  assert.match(assess(f, range, f).cacheNote, /150 s/);
  f.events.push({ kind: 'sync_complete', step: '8', reason: 'training_step', t: 6.5 * minute, duration: 30 });
  f.fleet.push(...second);
  const [item] = findings(f);
  assert.equal(item.id, 'prefix');
  assert.equal(item.to, 9 * minute);
  assert.equal(item.from, 6.5 * minute);
});

test('recovery needs a stable baseline, sustained volume and continuous paired counters', () => {
  for (const patch of [{ pairs: 7 }, { hits: null }, { hits: -1 }, { queries: 0 }, { queries: 100 }, { model: 'b' }]) {
    const f = cacheRun([.9, .9, 0, .1, .2, .4, .85]);
    Object.assign(f.fleet[4], patch);
    assert.deepEqual(ids(f), []);
  }
  const f = cacheRun([.9, .9, 0, .1, .2]);
  assert.equal(findings(f)[0].to, 5 * minute);
  f.phases.push(phase('checkpoint', 7, 4 * minute, 5 * minute));
  assert.deepEqual(ids(f), []);
  assert.deepEqual(ids(cacheRun([.6, .95, 0, .1, .2])), []);
  const light = cacheRun([.9, .9, 0, .1, .2]);
  for (const r of light.fleet.slice(0, 2)) Object.assign(r, { hits: 9000000, queries: 10000000 });
  assert.deepEqual(ids(light), []);
});

test('only a successful training publication can time recovery', () => {
  const f = cacheRun([.9, .9, .9, .1, .2]);
  f.phases[0].outcome = 'failed';
  assert.deepEqual(ids(f), []);
  f.phases = [];
  const missing = assess(f, range, f).cacheNote;
  for (const reason of ['initial', 'checkpoint_restore', 'evaluation']) {
    f.events = [{ kind: 'sync_complete', reason, t: 2.5 * minute, duration: 30, step: '7' }];
    assert.deepEqual(ids(f), []);
    assert.equal(assess(f, range, f).cacheNote, missing);
  }
  f.events = [];
  assert.equal(findings(f)[0].id, 'prefix');
  assert.match(assess(f, range, f).cacheNote, /cannot show recovery/);
});
