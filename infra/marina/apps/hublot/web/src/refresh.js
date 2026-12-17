import { DISPATCH_DETAIL_CARD, inferenceTabGroups, METRIC_POINTS, MIN_WINDOW_MS, RAW_METRIC_WINDOW_MS, ROLLOUT_CARD } from './contracts.js';
import { BUCKET_MS, createDetailSeries, createSummarySeries, MAX_COUNTER_GAP_MS, MAX_SCRAPE_SKEW_MS, MIN_SUMMARY_BUCKET_MS } from './measurements.js';

export function sameRange(left, right) {
  return left?.from === right?.from && left?.to === right?.to;
}

// Keep one completed curve per card. If a refresh failed, its earlier
// invalidation point still applies when we try again.
export function retainDetails(cache, range, start) {
  return Object.fromEntries(Object.entries(cache).flatMap(([key, entries]) => {
    const entry = entries.find((item) => !item.sampled && item.next == null &&
      (sameRange(item.window, range) || item.cached));
    if (!entry) return [];
    const since = Math.min(entry.since ?? start, start);
    return [[key, [{ ...entry, cached: true, since }]]];
  }));
}

// seq follows ingestion, timestamps follow the work. A change to the older row count
// (e.g. retention or forwarded data below the cursor) invalidates the prefix.
export function refreshStart(previous, result) {
  const { from, to } = result.window;
  const full = from !== previous.window.from || to < previous.window.to ||
    result.run.start_ms !== previous.run.start_ms || result.run.end_ms !== previous.run.end_ms;
  if (full) return from;
  if (previous.cursor == null || result.cursor == null) return to === previous.window.to ? null : from;
  if (result.observations - result.appended !== previous.observations) return from;
  if (!result.appended && to === previous.window.to) return null;
  return Math.max(from, Math.min(result.changed_ms ?? previous.window.to, previous.window.to, to - MIN_WINDOW_MS));
}

export function replaceTail(previous, rows, since) {
  if (!previous) return rows;
  return [...previous.filter((row) => row.timestamp_ms < since), ...rows.filter((row) => row.timestamp_ms >= since)];
}

// Only reuse pages on the same bucket grid. Rollout pages are owned by completion
// time, even when they contribute to earlier buckets. Replace whole source pages.
export function detailPrefix(entry, range, since, card) {
  if (!entry || since == null || entry.window.from !== range.from || entry.window.to > range.to) return null;
  const duration = range.to - range.from;
  const change = Math.min(entry.window.to, since);
  if (duration <= RAW_METRIC_WINDOW_MS || card === DISPATCH_DETAIL_CARD) {
    if (!entry.rows || change - range.from <= MIN_WINDOW_MS) return null;
    return { rows: entry.rows, since: Math.min(change, range.to - MIN_WINDOW_MS) };
  }
  const width = Math.max(MIN_SUMMARY_BUCKET_MS, Math.ceil(duration / (METRIC_POINTS * BUCKET_MS)) * BUCKET_MS);
  if (entry.bucketMs !== width) return null;
  if (card === ROLLOUT_CARD) {
    const index = entry.pages.findLastIndex((page) => page.start <= change);
    if (index <= 0) return null;
    const { start, offset } = entry.pages[index];
    return { next: start, buckets: entry.buckets.slice(0, offset), pages: entry.pages.slice(0, index) };
  }
  const overlap = MAX_COUNTER_GAP_MS + MAX_SCRAPE_SKEW_MS;
  const next = range.from + Math.floor((change - overlap - range.from) / width) * width;
  if (next <= range.from) return null;
  return { next, buckets: entry.buckets.filter((row) => row.bucket_start < next) };
}

export function appendDetailPage(page, previous, window, card, run) {
  const { bucketMs, next } = page;
  if (page.rows) {
    const rows = replaceTail(previous?.rows, page.rows, previous?.since);
    return { window, bucketMs, rows, rangeSpecific: card === ROLLOUT_CARD || card === DISPATCH_DETAIL_CARD,
      series: createDetailSeries(rows, window, card, run) };
  }
  const buckets = previous?.buckets ? [...previous.buckets, ...page.buckets] : page.buckets;
  const pages = card === ROLLOUT_CARD ? [...(previous?.pages ?? []),
    { start: previous?.next ?? window.from, offset: previous?.buckets?.length ?? 0 }] : null;
  if (next != null) return { window, bucketMs, next, buckets, pages };
  const group = inferenceTabGroups[card];
  if (group) {
    const seriesByCard = Object.fromEntries(group.map((id) =>
      [id, createSummarySeries(buckets, window, bucketMs, id, run.inferenceGpus)]));
    return { window, bucketMs, seriesByCard, buckets };
  }
  return { window, bucketMs, buckets, pages, rangeSpecific: card === ROLLOUT_CARD,
    series: createSummarySeries(buckets, window, bucketMs, card, run.inferenceGpus) };
}
