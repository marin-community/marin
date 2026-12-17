import { signals } from './contracts.js';
import { phaseTypes } from './phases.js';

const minute = 60000;
const minInput = 1000000;
const coverage = .9;
const recoveryTolerance = .10;
const valid = Number.isFinite;
const sum = (rows, key) => rows.reduce((total, row) => total + row[key], 0);
const mean = (rows, key) => sum(rows, key) / rows.length;
const pct = (fraction) => Math.round(100 * fraction) + '%';
const fmt = (value) => value.toLocaleString('en-US', { maximumFractionDigits: 1 });
const overlap = (a, b) => a.from < b.to && b.from < a.to;
const span = (p) => ({ from: p.start, to: p.end });
const observed = 'Observed';
const possible = 'Possible';

function trace(rows, key, label, unit) {
  const signal = signals[key];
  return { id: key, label: label ?? signal.label, unit: unit ?? signal.unit, kind: 'scatter',
    data: rows.filter((row) => valid(row[key])).map((row) => ({ t: row.t, value: row[key], step: row.step })) };
}

// Walk backward to keep the latest qualifying example. Never bridge a missing sample.
function recent(rows, n, check) {
  for (let end = rows.length; end >= n; end--) {
    const batch = rows.slice(end - n, end);
    if (batch.some((b, i) => i && !adjacent(batch[i - 1], b))) continue;
    const result = check(batch);
    if (result) return { from: batch[0].from, to: batch.at(-1).to, ...result };
  }
}

function comparable(a, b) {
  return a.model === b.model &&
    (a.engines == null || Math.min(a.engines, b.engines) >= .85 * Math.max(a.engines, b.engines));
}

function adjacent(a, b) {
  if (a.step == null) return b.t - a.t === minute && comparable(a, b);
  return b.step === a.step + 1 && a.to <= b.from && b.from - a.to < 5 * minute && !b.breakBefore;
}

function updates(phases, steps, range, submissions) {
  const facts = new Map(steps.map((s) => [s.step, s]));
  const failures = new Map(submissions.filter((r) => r.t >= range.from && r.t < range.to)
    .map((r) => [Number(r.step), r]));
  const training = new Map();
  for (const p of phases.filter((p) => p.kind === 'training')) {
    const step = Number(p.step);
    training.set(step, training.has(step) ? null : p);
  }
  const pauses = phases.filter((p) => ['evaluation', 'checkpoint', 'startup'].includes(p.kind));
  return phases.filter((p) => p.kind === 'rollout_wait').flatMap((p) => {
    const step = Number(p.step);
    const train = training.get(step);
    if (!train || p.step == null || train.step == null || p.start < range.from || train.end > range.to ||
        train.start < p.end || train.end <= train.start || train.start - p.end > 5 * minute ||
        [p, train].some((s) => s.outcome && s.outcome !== 'success') ||
        pauses.some((s) => overlap(span(s), { from: p.start, to: train.end }))) return [];
    const metrics = facts.get(step);
    const failure = failures.get(step);
    const f = metrics?.last_ms < p.start ? null : metrics;
    const trials = failure ? failure.trials : f?.trials;
    const failed = failure ? failure.failures : f?.failures;
    const wait = (p.end - p.start) / 1000;
    const duration = (train.end - train.start) / 1000;
    const from = p.start;
    const to = train.end;
    return [{ ...f, step, from, to, t: p.end, wait, training: duration,
      breakBefore: pauses.some((s) => s.end <= from && s.end > from - 5 * minute),
      share: wait / (duration + wait), gpus: f?.policy + f?.inference,
      failures: failed, trials,
      failureRate: trials > 0 && valid(failed) ? failed / trials : null }];
  });
}

// Only the last continuous run of samples after a recorded wait is evidence
// of an open wait. Never extend through a take, restart or silent period.
function unfinished(snapshots, phases, range) {
  const latest = snapshots[0];
  if (latest?.stage !== 'sample' || latest.time_ms >= range.to || range.to - latest.time_ms > 30000) return;
  let last = latest;
  for (const row of snapshots.slice(1)) {
    if (row.epoch !== latest.epoch || row.step !== latest.step || row.ordinal !== last.ordinal - 1 ||
        last.time_ms - row.time_ms > 30000 || row.time_ms < range.from || row.stage === 'take') return;
    last = row;
    if (row.stage !== 'wait') continue;
    const from = row.time_ms, to = latest.time_ms;
    if (to - from < minute || phases.some((p) =>
      (Number(p.step) === row.step && ['rollout_wait', 'training'].includes(p.kind)) ||
      (p.end > from && p.start < to))) return;
    return { step: row.step, from, to, t: to - 1, wait: (to - from) / 1000, pending: true };
  }
}

function learner({ batches, pending }) {
  if (pending) return { ...pending, level: observed,
    detail: 'Step ' + pending.step + ' waited at least ' + fmt(pending.wait) + ' s through the last buffer sample.',
    charts: [trace([pending], 'wait')] };
  return recent(batches, 1, ([b]) => b.wait >= 60 && b.share >= .3 && {
    level: observed, detail: `Step ${b.step} waited ${fmt(b.wait)} s for a batch (${pct(b.share)} of wait + training).`,
    charts: [trace([b], 'wait'), trace([{ ...b, t: b.to - 1 }], 'training')],
  });
}

function shortage(s) {
  if (!s.families) return null;
  const families = Object.entries(s.families);
  if (families.length < 2) return null;
  const short = [];
  for (const [name, cell] of families) {
    if (!Array.isArray(cell) || !(cell[0] > 0) || !Array.isArray(cell[2])) return null;
    let ready = 0;
    for (const entry of cell[2]) {
      if (!Array.isArray(entry) || !entry.every(Number.isInteger) || entry.length !== 3) return null;
      if (entry[0] === s.step) ready += entry[2];
    }
    if (ready < cell[0]) short.push({ name, missing: cell[0] - ready });
  }
  return short.length === 1 ? short[0] : null;
}

function family({ batches, snapshots, pending }) {
  const samples = snapshots.filter((s) => s?.epoch && ['sample', 'wait'].includes(s.stage))
    .sort((a, b) => a.time_ms - b.time_ms);
  return recent(pending ? [...batches, pending] : batches, 2, (pair) => {
    const points = pair.map((b) => {
      const rows = samples.filter((s) => s.step === b.step && s.time_ms >= b.from && s.time_ms < b.t);
      if (rows[0]?.stage !== 'wait' || rows[0].time_ms > b.from + 15000 || b.wait < 60) return;
      const first = shortage(rows[0]);
      if (!first) return;
      const last = rows.find((s) => s.time_ms >= rows[0].time_ms + 30000);
      if (!last || rows.slice(0, rows.indexOf(last) + 1).some((s, i) =>
        s.epoch !== last.epoch || shortage(s)?.name !== first.name ||
        (i && (s.ordinal !== rows[i - 1].ordinal + 1 || s.time_ms - rows[i - 1].time_ms > 30000)))) return;
      return { ...first, t: rows[0].time_ms, epoch: last.epoch };
    });
    if (!points[0] || points[0].name !== points[1]?.name || points[0].epoch !== points[1].epoch) return;
    return { detail: `Only ${points[0].name} was short at opening and through 30 s on steps ${pair[0].step}–${pair[1].step}.`,
      charts: [trace(points, 'missing', 'Short at opening', 'groups'), trace(pair, 'wait')] };
  });
}

function lookahead({ batches }) {
  return recent(batches, 2, (pair) => pair.every((b) => b.token_age >= 4 && b.group_age >= 4 &&
      b.dwell >= 120 && b.dwell >= b.training) && {
    detail: `Groups spent ${fmt(mean(pair, 'dwell'))} s ready on average. Mean token age was ${fmt(mean(pair, 'token_age'))} steps.`,
    charts: [trace(pair, 'dwell'), trace(pair, 'token_age', 'Loss token age', 'policy steps'),
      trace(pair, 'group_age', signals.lagMean.label, signals.lagMean.unit)],
  });
}

function waste({ batches }) {
  return recent(batches, 1, ([b]) => {
    const details = [], charts = [];
    if (b.rejected >= 10000 && b.generated >= b.rejected && b.rejected >= .1 * b.generated) {
      details.push(`${fmt(b.rejected)} rejected response tokens (${pct(b.rejected / b.generated)} of recorded dispositions)`);
      charts.push(trace([b], 'rejected', 'Rejected response', 'tokens'));
    }
    if (b.trials >= 100 && b.failureRate >= .05 && b.failureRate <= 1) {
      details.push(`${b.failures} of ${b.trials} trials failed to submit`);
      charts.push(trace([b], 'failures', signals.submissionFailure.label, 'trials'));
    }
    if (details.length) return { level: observed, detail: `Step ${b.step} · ${details.join(' · ')}.`, charts };
  });
}

function efficiency({ batches }) {
  return recent(batches, 4, (rows) => {
    const precise = rows.every((b) => valid(b.nonzero));
    const key = precise ? 'nonzero' : 'loss';
    if (!rows.every((b) => b.policy > 0 && b.inference > 0 && b.policy === rows[0].policy &&
        b.inference === rows[0].inference && b.generated > 0 && valid(b[key]) && b.core > 0 &&
        b.cycle >= b.core && b.cycle <= 1.2 * b.core)) return;
    const rates = [rows.slice(0, 2), rows.slice(2)].map((pair) => {
      const hours = sum(pair, 'cycle') * pair[0].gpus / 3600;
      return { t: pair[1].t, useful: sum(pair, key) / hours, output: sum(pair, 'generated') / hours };
    });
    const [a, b] = rates;
    if (a.useful > 0 && b.useful <= .7 * a.useful && b.useful / b.output <= .7 * a.useful / a.output) {
      const label = precise ? 'Nonzero-advantage tokens' : 'Loss tokens (proxy)';
      return { detail: `${label} per GPU-hour fell ${pct(1 - b.useful / a.useful)}. Their share of recorded output also fell.`,
        charts: [trace(rates, 'useful', label, 'tokens/GPU-h'), trace(rates, 'output', 'Recorded output', 'tokens/GPU-h')] };
    }
  });
}

function overhead({ phases, range }) {
  const trains = phases.filter((p) => p.kind === 'training' && p.step != null && (!p.outcome || p.outcome === 'success'));
  const costs = phases.filter((p) => ['weight_sync', 'checkpoint', 'evaluation'].includes(p.kind));
  for (const kind of new Set(costs.map((p) => p.kind))) {
    const points = [];
    for (const [index, next] of trains.entries()) {
      const prev = trains[index - 1];
      if (!prev || Number(next.step) !== Number(prev.step) + 1) continue;
      const gaps = costs.filter((c) => c.kind === kind && c.start >= range.from && c.end <= range.to && c.start >= prev.end && c.end <= next.start &&
        c.end - c.start >= minute && !phases.some((p) => p !== c && overlap(span(c), span(p))));
      if (gaps.length !== 1) continue;
      const [gap] = gaps;
      const seconds = (gap.end - gap.start) / 1000;
      if (seconds >= (next.start - prev.end) / 2000) points.push({ ...span(gap), t: gap.start, seconds });
    }
    if (points.length >= 2) return { from: points.at(-2).from, to: points.at(-1).to,
      detail: `${phaseTypes[kind].label} occupied ${fmt(sum(points.slice(-2), 'seconds'))} s across two gaps between updates.`,
      charts: [trace(points.slice(-2), 'seconds', phaseTypes[kind].label, 's')] };
  }
}

function covered(r) {
  return r.engines > 0 && r.active_samples >= coverage * r.engines && r.queue_samples >= coverage * r.engines;
}

function starvation({ fleet, phases, pending }) {
  return recent(fleet, 4, (rows) => {
    const [a, b, c, d] = rows;
    const demand = (pending && pending.from <= c.from && pending.to >= d.to) ||
      phases.some((p) => p.kind === 'rollout_wait' && p.start <= c.from && p.end >= d.to);
    if (!demand || !rows.every(covered) || Math.min(a.running, b.running) < 1 ||
        ![c, d].every((r) => r.waiting === 0 && r.running <= .5 * Math.min(a.running, b.running))) return;
    const dispatch = [c, d].some((r) => r.slot >= 1 || r.promptWait >= 1);
    return { from: c.from, detail: `Running requests per engine fell from ${fmt(b.running)} to ${fmt(d.running)} with sampled queues empty during batch wait. ${dispatch ? 'Dispatch also waited.' : 'Dispatch delay is unconfirmed.'}`,
      charts: [trace(rows, 'running', 'Running per engine'), trace(rows, 'waiting', 'Longest queue'),
        trace(rows, 'slot', signals.slotWait.label, 's'), trace(rows, 'promptWait')] };
  });
}

function paired(r) {
  return r.pairs > 0 && r.pairs >= coverage * r.engines && valid(r.hits) &&
    valid(r.queries) && r.hits >= 0 && r.hits <= r.queries;
}

// Input is already differenced within each counter series. Weight rates by tokens.
function reuse(rows) {
  const queries = sum(rows, 'queries');
  if (queries >= minInput && rows.every((r) => paired(r) && r.queries > 0)) return sum(rows, 'hits') / queries;
}

// Return a warning only for measured drops or zero queries with substantial input.
export function prefixEvidence(rows, baseline = []) {
  if (!rows.length || !rows.every(paired)) return;
  const queries = sum(rows, 'queries');
  if (queries === 0 && rows.every((r) => r.inputs >= coverage * r.engines && r.prompt > 0) && sum(rows, 'prompt') >= minInput) {
    return `Zero cache queries for ${fmt(sum(rows, 'prompt'))} input tokens on reporting engines. Check cache settings and counters.`;
  }
  const before = reuse(baseline), rate = reuse(rows);
  if (before >= .5 && rate <= before - .25)
    return `Reuse fell from ${pct(before)} to ${pct(rate)} across ${fmt(queries)} queried tokens.`;
}

function cacheCharts(rows) {
  const rates = rows.map((r) => ({ ...r, reuse: r.queries > 0 ? 100 * r.hits / r.queries : null }));
  return [trace(rates, 'reuse', 'Prefix hits', '%'), trace(rows, 'hits', 'Cache hits', 'tokens'),
    trace(rows, 'queries', 'Cache queries', 'tokens'), trace(rows, 'prompt', 'Input', 'tokens')];
}

// A training sync can appear both as a phase and a completion event. Exclude
// the transfer from both sides of the comparison, including partial minutes.
function weightSyncs(phases, events, window) {
  const syncs = phases.filter((p) => p.kind === 'weight_sync' && p.end >= window.start && p.start < window.end);
  for (const e of events) {
    if (e.kind !== 'sync_complete' || e.t < window.start || e.t >= window.end || !(e.duration > 0)) continue;
    if (e.reason === 'training_step' && syncs.some((p) => p.kind === 'weight_sync' && p.step === e.step)) continue;
    syncs.push({ start: e.t - Math.round(e.duration * 1000), end: e.t, step: e.step,
      outcome: e.reason === 'training_step' ? 'success' : null });
  }
  return syncs.sort((a, b) => a.end - b.end);
}

function recovery(fleet, markers) {
  const cycles = [];
  for (const marker of markers) {
    const start = Math.ceil(marker.end / minute) * minute;
    const end = Math.floor(marker.start / minute) * minute;
    const baseline = fleet.filter((r) => r.from >= end - 2 * minute && r.to <= end);
    if (baseline.length !== 2 || !adjacent(...baseline) ||
        !baseline.every((r) => valid(reuse([r])))) continue;
    const before = reuse(baseline);
    if (before < .5 || baseline.some((r) => Math.abs(r.hits / r.queries - before) > recoveryTolerance)) continue;
    const rows = [];
    let low = 1, deficit = 0, recovered = false;
    for (const row of fleet) {
      if (row.from < start) continue;
      const rate = reuse([row]);
      if (!valid(rate) || row.from !== start + rows.length * minute ||
          !comparable(rows.at(-1) ?? baseline[1], row)) break;
      rows.push(row);
      low = Math.min(low, rate);
      if (rate >= before - recoveryTolerance) {
        recovered = true;
        break;
      }
      deficit += before * row.queries - row.hits;
    }
    if (!rows.length) continue;
    const to = rows.at(-1).to;
    const seconds = Math.ceil((to - marker.end) / 1000);
    const status = recovered ? `within ${100 * recoveryTolerance} points by ${seconds} s` : `still below range at ${seconds} s`;
    const detail = `Step ${marker.step} · Prefix reuse after weight publication · ${pct(before)} baseline, ` +
      `${pct(low)} minimum, ${status} across ${fmt(sum(rows, 'queries'))} queried tokens.`;
    cycles.push({ from: marker.end, to, detail, rows: [...baseline, ...rows],
      below: rows.length - Number(recovered), deficit: deficit / mean(baseline, 'queries') });
  }
  // One cold minute is expected. Require repeated evidence and a shortfall
  // equivalent to half a minute of this model's usual query volume.
  const dips = cycles.filter((c) => c.below);
  if (sum(dips, 'below') >= 2 && sum(dips, 'deficit') >= .5) {
    const latest = dips.at(-1);
    const repeated = dips.length > 1 ? `Reuse dipped after ${dips.length} publications. ` : '';
    return { from: latest.from, to: latest.to, detail: repeated + latest.detail, charts: cacheCharts(latest.rows),
      next: 'Cold caches are expected. Compare the hit rate and query volume with the two minutes before publication.' };
  }
  return { summary: cycles.at(-1)?.detail };
}

function cacheSummary(models, markers) {
  if (!markers.length) return 'No confirmed training publication in the engine window. Hit rates alone cannot show recovery.';
  if (models.some((group) => group.cache.charts)) return null;
  return models.find((group) => group.cache.summary)?.cache.summary ??
    'Cache recovery needs comparable traffic on both sides of publication.';
}

function prefix({ fleet, cache }) {
  if (cache.charts) return cache;
  const check = (rows, baseline = []) => {
    const detail = prefixEvidence(rows, baseline);
    if (detail) return { detail, from: rows[0].from, charts: cacheCharts([...baseline, ...rows]) };
  };
  return recent(fleet, 4, (rows) => check(rows.slice(2), rows.slice(0, 2))) ??
    recent(fleet, 2, (rows) => check(rows));
}

function prefill({ fleet }) {
  return recent(fleet, 4, (rows) => {
    if (!rows.every((r) => r.block_start === rows[0].t && r.matched_engines >= Math.min(16, r.engines) &&
        r.matched_running > 0 && r.matched_prompt > 0 &&
        r.tokens >= 10000 && r.decode > 0) ||
        Math.max(...rows.map((r) => r.matched_running)) > 1.25 * Math.min(...rows.map((r) => r.matched_running))) return;
    const before = rows.slice(0, 2), after = rows.slice(2);
    const rate = (pair) => 1000 * sum(pair, 'decode') / sum(pair, 'tokens');
    if (!after.every((r) => r.matched_prompt >= 2 * mean(before, 'matched_prompt') && r.ms >= 1.3 * rate(before))) return;
    return { from: after[0].from, detail: `Decode rose from ${fmt(rate(before))} to ${fmt(rate(after))} ms/token as input at least doubled on ${rows[0].matched_engines} matched engines.`,
      charts: [trace(rows, 'ms', 'Request decode', 'ms/token'), trace(rows, 'matched_prompt', 'Matched input', 'tokens'),
        trace(rows, 'matched_running', 'Matched running', 'requests/engine')] };
  });
}

function imbalance({ fleet }) {
  return recent(fleet, 2, (rows) => rows.every((r) => covered(r) && r.idle >= .1 * r.engines &&
    r.queued >= .1 * r.engines) && {
    detail: `At least ${Math.min(...rows.map((r) => r.queued))} engines queued while ${Math.min(...rows.map((r) => r.idle))} were nearly idle for two minutes.`,
    charts: [trace(rows, 'queued', 'With queues', 'engines'), trace(rows, 'idle', 'Nearly idle', 'engines')],
  });
}

function pressure({ fleet }) {
  return recent(fleet, 2, (rows) => rows.every((r) => r.pressure > 0) && {
    level: observed, detail: `At least ${Math.min(...rows.map((r) => r.pressure))} engines per minute had ≥90% KV use with capacity waits or preemption.`,
    charts: [trace(rows, 'occupancy', 'Peak engine mean KV use', '%'), trace(rows, 'pressure', 'Under pressure', 'engines'),
      trace(rows, 'capacity', signals.waitingCapacity.label, 'requests'), trace(rows, 'preemptions', 'Preemptions', 'events')],
  });
}

function sandbox({ waits }) {
  return recent(waits, 4, (rows) => {
    const a = rows.slice(0, 2), b = rows.slice(2);
    if (!rows.every((r) => r.attempts >= 5 && r.calls > 0 && valid(r.env_queue) &&
        valid(r.env_exec) && valid(r.model_client_await)) ||
        !b.every((r) => r.env_queue >= Math.max(2, 2 * mean(a, 'env_queue'), r.env_exec / 4)) ||
        sum(b, 'calls') > 1.1 * sum(a, 'calls')) return;
    return { from: b[0].from, detail: `Environment queueing rose from ${fmt(mean(a, 'env_queue'))} to ${fmt(mean(b, 'env_queue'))} s per attempt. Completed awaits stayed flat or fell.`,
      charts: [trace(rows, 'env_queue', signals.environmentQueue.label, 's'),
        trace(rows, 'env_exec', signals.environmentExecution.label, 's'),
        trace(rows, 'model_client_await', signals.modelAwait.label, 's'), trace(rows, 'calls', 'Recorded awaits', 'calls/min')] };
  });
}

export const rules = [
  ['learner', learner, 'Learner waiting', 'trainer', 'Check which groups were missing when the batch opened.'],
  ['family', family, 'Family bottleneck', 'buffer', 'Inspect quota shortfalls. Leases do not count as ready groups.'],
  ['starvation', starvation, 'Inference starved', 'inference', 'Check lease and prompt waits before changing capacity.'],
  ['prefix', prefix, 'Prefix reuse', 'inference', 'Compare prompt overlap and model settings. Zero queries alone cannot prove caching is off.'],
  ['prefill', prefill, 'Prefill interference', 'inference', 'Compare request lengths. Completion mix can also change decode time.', 's'],
  ['imbalance', imbalance, 'Uneven load', 'inference', 'Check routing and engine capacity within the same model.'],
  ['pressure', pressure, 'KV cache pressure', 'inference', 'Check capacity waits and request lengths.', '%'],
  ['sandbox', sandbox, 'Sandbox queueing', 'environment', 'Compare execution and model waits. Attempt summaries cannot locate worker placement delays.'],
  ['lookahead', lookahead, 'Excess lookahead', 'buffer', 'Check admission quotas. Mean dwell cannot establish a missed slot.'],
  ['waste', waste, 'Rejected or unsubmitted work', 'workers', 'Check long attempts in Rollouts. Trial counts do not measure their tokens or learning value.'],
  ['efficiency', efficiency, 'Training yield fell', 'trainer', 'Compare two pairs of updates. Output covers recorded groups. Token counts cannot measure learning.'],
  ['overhead', overhead, 'Training overhead', 'trainer', 'Check the schedule. Time outside training may be intentional.'],
].map(([id, check, title, node, next, unit = 'requests']) => ({ check, id, title, node, next, unit }));

export function assess(model, range, data) {
  const phases = model.phases.filter((p) => p.start < range.to && p.end > range.from);
  const batches = updates(phases, data.steps, range, model.series?.submissionRate?.[0]?.data ?? []);
  const syncs = weightSyncs(phases, model.events ?? [], data);
  const markers = syncs.filter((p) => p.outcome === 'success' && p.step != null && p.end > p.start &&
    p.end < data.end && syncs.filter((s) => s.step === p.step).length === 1);
  const pauses = [...syncs, ...phases.filter((p) => ['startup', 'evaluation', 'checkpoint'].includes(p.kind))];
  const intervals = (rows) => rows.map((r) => ({ ...r, from: r.t, to: r.t + minute }))
    .filter((r) => r.from >= range.from && r.to <= range.to && !pauses.some((p) => overlap(r, span(p))));
  const waits = intervals(data.waits);
  const fleet = intervals(data.fleet).sort((a, b) => a.t - b.t).map((r) => {
    const dispatch = waits.find((w) => w.t === r.t);
    return { ...r, slot: dispatch?.slot, promptWait: dispatch?.prompt, occupancy: valid(r.kv) ? r.kv * 100 : null,
      ms: r.tokens > 0 && valid(r.decode) ? 1000 * r.decode / r.tokens : null };
  });
  const pending = unfinished(data.snapshots, phases, range);
  const context = { range, phases, batches, pending, fleet, waits, snapshots: data.snapshots };
  const models = [...new Set(fleet.map((r) => r.model))].map((name) => {
    const rows = fleet.filter((r) => r.model === name);
    return { fleet: rows, cache: recovery(rows, markers) };
  });
  const incidents = [];
  for (const rule of rules) {
    const result = rule.node === 'inference'
      ? models.map((group) => rule.check({ ...context, ...group })).filter(Boolean).sort((a, b) => b.to - a.to)[0]
      : rule.check(context);
    if (!result) continue;
    const item = { ...rule, level: possible, ...result, charts: result.charts.filter((c) => c.data.length) };
    const matches = incidents.filter((i) => overlap(item, i));
    const items = [...matches.flatMap((i) => i.items), item];
    for (const match of matches) incidents.splice(incidents.indexOf(match), 1);
    incidents.push({ from: Math.min(...items.map((i) => i.from)), to: Math.max(...items.map((i) => i.to)), items });
  }
  return { incidents: incidents.sort((a, b) => b.to - a.to), cacheNote: cacheSummary(models, markers) };
}
