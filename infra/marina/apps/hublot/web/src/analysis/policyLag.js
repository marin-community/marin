const BUCKETS = ['<0', '0', '1', '2', '3', '4–7', '8+'];

function summarize(counts) {
  const total = [...counts.values()].reduce((sum, count) => sum + count, 0);
  if (!total) return { total, mean: null, median: null, p90: null, older: 0 };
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
  };
}

export function summarizePolicyLag(events, updates, selection) {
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
  const distribution = BUCKETS.map((name) => ({ name, count: 0 }));
  for (const [lag, count] of totals) {
    distribution[lag < 0 ? 0 : lag < 4 ? lag + 1 : lag < 8 ? 5 : 6].count += count;
  }
  return {
    ...summarize(totals), distribution,
    steps: [...byStep].sort(([a], [b]) => a - b).map(([step, counts]) => ({ step, ...summarize(counts) })),
  };
}
