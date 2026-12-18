import { share } from './findingLabels.js';

const BUCKETS = ['<0', '0', '1', '2', '3', '4–7', '8+'];
const MIN_WINDOW_STEPS = 2;
const MIN_WINDOW_COUNT = 20;
const MIN_SHARE_CHANGE = .05;

function bucketCounts(counts) {
  const distribution = BUCKETS.map((name) => ({ name, count: 0 }));
  for (const [lag, count] of counts) {
    distribution[lag < 0 ? 0 : lag < 4 ? lag + 1 : lag < 8 ? 5 : 6].count += count;
  }
  return distribution;
}

function summarize(counts) {
  const total = [...counts.values()].reduce((sum, count) => sum + count, 0);
  const distribution = bucketCounts(counts);
  if (!total) return { total, mean: null, median: null, p90: null, older: 0, distribution };
  const ordered = [...counts].sort(([a], [b]) => a - b);
  function quantile(fraction) {
    let rank = Math.ceil(fraction * total);
    for (const [lag, count] of ordered) {
      rank -= count;
      if (rank <= 0) return lag;
    }
  }
  return {
    total, mean: ordered.reduce((sum, [lag, count]) => sum + lag * count, 0) / total,
    median: quantile(.5), p90: quantile(.9),
    older: ordered.reduce((sum, [lag, count]) => sum + (lag > 0 ? count : 0), 0),
    distribution,
  };
}

export function summarizePolicyLag(events, updates, selection, lowCoverageSteps = []) {
  const timestamps = new Map(updates.map(({ step, timestamp_ms }) => [step, timestamp_ms]));
  const totals = new Map(), byStep = new Map();
  for (const { step, lag, count } of events) {
    const timestamp = timestamps.get(step);
    if ((selection.first != null && step < selection.first) || (selection.last != null && step > selection.last)
      || (selection.start_ms != null && (timestamp == null || timestamp < selection.start_ms))
      || (selection.end_ms != null && (timestamp == null || timestamp >= selection.end_ms))) continue;
    if (count <= 0) continue;
    totals.set(lag, (totals.get(lag) ?? 0) + count);
    if (!byStep.has(step)) byStep.set(step, new Map());
    const counts = byStep.get(step);
    counts.set(lag, (counts.get(lag) ?? 0) + count);
  }
  const lowCoverage = new Set(lowCoverageSteps);
  return {
    ...summarize(totals),
    steps: [...byStep].sort(([a], [b]) => a - b).map(([step, counts]) => ({
      step, ...summarize(counts), lowCoverage: lowCoverage.has(step),
    })),
  };
}

export function lagAreaSeries(stats) {
  const cumulative = stats.steps.map(() => 0);
  return stats.distribution.flatMap(({ name, count }, bucket) => count ? [{
    name, type: 'area', stack: 'lag', data: stats.steps.map((row, index) => {
      const bottom = cumulative[index] / row.total;
      const amount = row.distribution[bucket].count;
      cumulative[index] += amount;
      return {
        value: [row.step, amount / row.total], bottom,
        lowCoverage: row.lowCoverage, stepStats: row,
      };
    }),
  }] : []);
}

function staleShare(rows) {
  const total = rows.reduce((sum, row) => sum + row.total, 0);
  const stale = rows.reduce((sum, row) => sum + row.distribution.at(-1).count, 0);
  return rows.length >= MIN_WINDOW_STEPS && total >= MIN_WINDOW_COUNT ? stale / total : null;
}

function describeChange(before, after) {
  if (before == null || after == null || Math.abs(after - before) < MIN_SHARE_CHANGE) return null;
  const direction = after > before ? 'rose' : 'fell';
  return { direction, before: share(before, 1), after: share(after, 1) };
}

export function lagTrendText(stats, boundaries, window) {
  const resume = boundaries.findLast((step) => step <= (stats.steps.at(-1)?.step ?? -Infinity));
  if (resume == null) return '';
  const covered = stats.steps.filter(({ lowCoverage }) => !lowCoverage);
  const before = staleShare(covered.filter(({ step }) => step >= resume - window && step < resume));
  const after = staleShare(covered.filter(({ step }) => step >= resume && step < resume + window));
  const latestRows = covered.filter(({ step }) => step >= resume + window).slice(-window);
  const reset = describeChange(before, after);
  const later = describeChange(after, staleShare(latestRows));
  if (reset) {
    const text = `Lag 8+ share ${reset.direction} from ${reset.before} to ${reset.after} after resume ${resume}`;
    return later ? `${text}, then ${later.direction} to ${later.after} by step ${latestRows.at(-1).step}.` : text + '.';
  }
  return later ? `Lag 8+ share ${later.direction} from ${later.before} to ${later.after} by step ${latestRows.at(-1).step} after resume ${resume}.` : '';
}
