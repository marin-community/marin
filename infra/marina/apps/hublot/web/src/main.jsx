import { Activity, lazy, Suspense, useEffect, useMemo, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { hasRolloutDetail } from './rolloutLinks.js';
import { LiveStatus, usePoll } from './Live.jsx';
import { Evidence, WarningList, usePerformance } from './Performance.jsx';
import { Flow } from './Flow.jsx';
import { InspectorCard, MetricsProgress } from './Inspector.jsx';
import { NodeInfo } from './NodeInfo.jsx';
import { ChartLegend, FlowLegend, TimeLegend } from './Legends.jsx';
import {
  BACKGROUND_READ_PAUSE_MS, cards, deferredCards, DISPATCH_DETAIL_CARD, FIRST_SAMPLE_BATCH_SIZE, FLEET_CARD,
  flowGraph, GRAPH_SAMPLE_LIMIT, inferenceMetricCards, inferenceTabGroups, metricCards, MAX_WINDOW_ROWS, MIN_WINDOW_MS,
  RAW_METRIC_WINDOW_MS, ROLLOUT_CARD, rolloutCards, RUN_POLL_MS, SAMPLE_BATCH_SIZE,
} from './contracts.js';
import { cardsWithSamples, elapsed, hasValues, shortName, utc } from './display.js';
import {
  createSampledSeries, createSummarySeries, MIN_SUMMARY_BUCKET_MS, sampleEnds,
} from './measurements.js';
import { appendDetailPage, detailPrefix, refreshStart, replaceTail, retainDetails, sameRange } from './refresh.js';
import { createRunModel } from './run.js';
import './style.css';

const minRange = MIN_WINDOW_MS;
const appBase = import.meta.env.BASE_URL;
const BufferReplay = lazy(() => import('./BufferReplay.jsx'));
const Rollouts = lazy(() => import('./Rollouts.jsx'));
const metricSettleMs = 350;
const busyRetryLimitMs = 30_000;
const metricCacheSize = 3;
const rulerWidth = 1000;
const sampledPrefix = 'sampled:';
const runReadSteps = 2;
const graphMetrics = [...deferredCards, ROLLOUT_CARD];
const metricGroupByCard = Object.fromEntries(Object.entries(inferenceTabGroups)
  .flatMap(([group, ids]) => ids.map((id) => [id, group])));
const metricNames = {
  [inferenceMetricCards.s]: 'Prefill and decode',
  [inferenceMetricCards['%']]: 'KV cache',
  inferenceDefaults: 'Requests and token rates',
  inferenceOtherTabs: 'Timing and KV cache',
  [ROLLOUT_CARD]: 'Rollout activity',
  [DISPATCH_DETAIL_CARD]: 'Dispatch waits',
};

async function readOverview(result, signal, previous, since, onRetry) {
  const execution = result.run;
  const query = runParams(execution.id, result.window);
  if (execution.start_ms != null) query.set('run_start', execution.start_ms);
  if (execution.end_ms != null) query.set('run_end', execution.end_ms);
  const reuse = previous && since > result.window.from;
  if (reuse) {
    query.set('since', since);
    if (previous.run.phasesOnly) query.set('view', 'phases');
  }
  const timeline = await readTimeline(query, signal, onRetry);
  if (signal.aborted) return null;
  const rows = replaceTail(query.has('since') ? previous.rows : null, timeline.rows, since);
  if (query.has('since') && !timeline.phasesOnly && rows.length > MAX_WINDOW_ROWS) {
    return readOverview(result, signal, previous, result.window.from, onRetry);
  }
  const driverRows = timeline.driverRows ?? previous?.driverRows;
  const run = { ...execution, ...timeline.runSettings, phasesOnly: timeline.phasesOnly,
    driverReadFailed: timeline.driverRows === null };
  return { ...createRunModel({ ...result, ...timeline, rows, driverRows, run }), rows, driverRows };
}

function runParams(run, window) {
  const params = new URLSearchParams({ run });
  if (window) {
    params.set('from', window.from);
    params.set('to', window.to);
  }
  return params;
}

function lookupParams(run, date) {
  const params = runParams(run);
  if (date) params.set('date', date);
  return params;
}

class RunRequestError extends Error {
  constructor(message, status, choices, retryMs) {
    super(message);
    this.status = status;
    this.choices = choices;
    this.retryMs = retryMs;
  }
}

async function readApi(path, search, signal) {
  const response = await fetch(appBase + 'api/' + path + '?' + search, { signal });
  const data = await response.json();
  if (!response.ok) {
    const seconds = Number(response.headers.get('Retry-After'));
    const retryMs = [429, 503].includes(response.status) && Number.isFinite(seconds) ? seconds * 1000 : 0;
    throw new RunRequestError(data.error ?? 'Hublot could not load the data.', response.status, data.choices, retryMs);
  }
  return data;
}

function retryDelayMs(error) {
  return error instanceof RunRequestError && error.retryMs > 0 ? error.retryMs + Math.random() * 250 : 0;
}

async function readForeground(path, search, { signal, active = () => true, onRetry } = {}) {
  const retryUntil = performance.now() + busyRetryLimitMs;
  while (!signal?.aborted && active()) {
    try {
      return await readApi(path, search, signal);
    } catch (error) {
      const wait = retryDelayMs(error);
      if (!wait || signal?.aborted || performance.now() + wait > retryUntil) throw error;
      onRetry?.();
      await new Promise((resolve) => setTimeout(resolve, wait));
    }
  }
  return null;
}

async function readTimeline(search, signal, onRetry) {
  const read = () => readForeground('window', search, { signal, onRetry });
  if (!search.has('view')) {
    try {
      return await read();
    } catch (error) {
      if (!(error instanceof RunRequestError) || ![422, 504].includes(error.status)) throw error;
      search.delete('since');
      search.set('view', 'phases');
    }
  }
  const phases = await read();
  if (!phases) return null;
  const rows = phases.rows.slice();
  let cursor = phases.nextPhase;
  while (cursor) {
    search.set('phase_cursor', cursor);
    const page = await read();
    if (!page) return null;
    rows.push(...page.rows);
    cursor = page.nextPhase;
  }
  return { ...phases, rows, phasesOnly: true };
}

async function readSamplePage(query, ends) {
  // Marina's proxy forwards only one value per query parameter.
  query.set('until', ends.join(','));
  const page = await readApi('samples', query);
  if (page.samples.length !== ends.length) throw new Error('Incomplete sample response.');
  return page;
}

function covers(view, range) {
  return view && range && view.window.from <= range.from && view.window.to >= range.to;
}

function coversDetail(view, range) {
  return covers(view, range) && (sameRange(view.window, range) || (!view.rangeSpecific &&
    (view.bucketMs == null || (view.bucketMs === MIN_SUMMARY_BUCKET_MS && range.to - range.from > RAW_METRIC_WINDOW_MS))));
}

function appendSamplePage(page, previous, window, card, gpus) {
  const samples = previous ? [...previous.samples, ...page.samples] : page.samples;
  const buckets = previous ? [...previous.buckets, ...page.buckets] : page.buckets;
  const series = createSampledSeries(buckets, samples, card, gpus);
  return { window, sampled: true, samples, buckets, series };
}

function deferBackgroundRetry(error, pace, key, range) {
  const wait = retryDelayMs(error);
  if (!wait) return false;
  const now = performance.now();
  const retry = pace.retry;
  const since = retry?.key === key && sameRange(retry.window, range) ? retry.since : now;
  if (now + wait >= since + busyRetryLimitMs) return false;
  pace.retry = { key, window: range, since };
  pace.nextStart = Math.max(pace.nextStart, now + wait);
  return true;
}

function sampledKey(card) {
  return sampledPrefix + card;
}

function sampledGroup(card) {
  if (card === ROLLOUT_CARD || card === DISPATCH_DETAIL_CARD) return null;
  return deferredCards.has(card) ? FLEET_CARD : card;
}

function sampledView(results, range) {
  return results?.find((result) => sameRange(result.window, range)) ??
    results?.find((result) => covers(result, range));
}

function samplesRead(view, range) {
  return sameRange(view?.window, range) ? view?.samples.length ?? 0 : 0;
}

function metricError(errors, key, range) {
  const error = errors[key];
  return sameRange(error?.range, range) ? error?.message : null;
}

function metricCard(id, inferenceUnit, range) {
  if (id === 'inference') return inferenceMetricCards[inferenceUnit];
  if (id === 'dispatch' && range && range.to - range.from > RAW_METRIC_WINDOW_MS) return DISPATCH_DETAIL_CARD;
  return rolloutCards.has(id) ? ROLLOUT_CARD : id;
}

function OpeningRun() {
  return (
    <div className="empty-box">
      <h2>Opening run</h2>
    </div>
  );
}

function runLocation() {
  const search = window.location.search;
  const params = new URLSearchParams(search);
  return {
    id: params.get('run') ?? '',
    date: params.get('date') ?? '',
    commitId: params.get('commit_id'),
    detail: hasRolloutDetail(params),
    view: ['rollouts', 'buffer'].includes(params.get('view')) ? params.get('view') : 'overview',
    search,
  };
}

function runViewLink(run, date, view, commitId) {
  const params = lookupParams(run, date);
  if (view !== 'overview') params.set('view', view);
  if (commitId) params.set('commit_id', commitId);
  return '?' + params;
}

function rulerWaits(waits, duration) {
  if (waits.length <= rulerWidth) return waits;
  const marks = [];
  for (const wait of waits) {
    const previous = marks.at(-1);
    if (previous && wait.start <= previous.end + duration / rulerWidth) {
      previous.end = Math.max(previous.end, wait.end);
    } else {
      marks.push({ ...wait });
    }
  }
  return marks;
}

function TimeBar({ loaded, range, setRange, cursor, waits, origin, hasRunStart, reset }) {
  const duration = loaded.to - loaded.from;
  const waitMarks = useMemo(() => rulerWaits(waits, duration), [waits, duration]);
  const left = (range.from - loaded.from) / duration * 100;
  const right = (range.to - loaded.from) / duration * 100;
  const zoomed = range.from !== loaded.from || range.to !== loaded.to;
  const sliderEnd = Math.ceil(duration / 1000);
  const sliderValue = (time) => time === loaded.to ? sliderEnd : Math.round((time - loaded.from) / 1000);
  const timestamp = (event) => Math.min(loaded.to, loaded.from + Number(event.target.value) * 1000);
  const elapsedText = (time) => elapsed(time, origin) + ' elapsed. ' + utc(time);
  return (
    <section className="time-bar" aria-label="Shared time range">
      <div className="time-display">
        <strong>{hasRunStart ? 'Run time' : 'Window time'}</strong>
        {zoomed && <span data-testid="selected-range" title={utc(range.from) + ' to ' + utc(range.to)}>
          {elapsed(range.from, origin)}–{elapsed(range.to, origin)}
        </span>}
      </div>
      <div className="time-ruler">
        <div className="ruler-track" aria-hidden="true">
          <i className="ruler-range" style={{ left: left + '%', right: (100 - right) + '%' }} />
          {waitMarks.map((span) => {
            const start = (Math.max(span.start, loaded.from) - loaded.from) / duration * 100;
            const end = (Math.min(span.end, loaded.to) - loaded.from) / duration * 100;
            return <i key={span.id} className="ruler-wait" style={{ left: start + '%', width: (end - start) + '%' }} />;
          })}
          {cursor !== null && <i className="ruler-cursor" style={{ left: ((cursor - loaded.from) / duration * 100) + '%' }} />}
        </div>
        <input type="range" aria-label="Range start" aria-valuetext={elapsedText(range.from)}
          min={0} max={sliderEnd} value={sliderValue(range.from)}
          onChange={(event) => setRange({ ...range, from: Math.min(timestamp(event), range.to - minRange) })} />
        <input type="range" aria-label="Range end" aria-valuetext={elapsedText(range.to)}
          min={0} max={sliderEnd} value={sliderValue(range.to)}
          onChange={(event) => setRange({ ...range, to: Math.max(timestamp(event), range.from + minRange) })} />
        <div className="ruler-endpoints" aria-hidden="true">
          <span>{elapsed(loaded.from, origin)}</span><span>{elapsed(loaded.to, origin)}</span>
        </div>
      </div>
      <div className="time-actions">
        <TimeLegend />
        <button type="button" onClick={reset} disabled={range.from === loaded.from && range.to === loaded.to}>Full window</button>
      </div>
    </section>
  );
}

function RunHeading({ model }) {
  const { start_ms, end_ms, inferenceGpus, policyGpus, batchPolicy, trainingRows } = model.run;
  return (
    <section className="run-heading" aria-label="Resolved execution"
      data-execution={model.run.execution_uid} data-cluster={model.run.cluster} data-job={model.run.job_id}>
      <div className="run-title">
        <h2 title={model.run.run_id ?? model.run.job_id}>{shortName(model.run.run_id || model.run.job_id)}</h2>
      </div>
      <div className="run-origin">
        <details>
          <summary>Run details</summary>
          <dl>
            <dt>Run ID</dt><dd>{model.run.run_id || 'Unavailable'}</dd>
            <dt>Cluster</dt><dd>{model.run.cluster}</dd>
            <dt>Execution UID</dt><dd>{model.run.execution_uid}</dd>
            <dt>Iris job</dt><dd>{model.run.job_id || 'Unavailable'}</dd>
            <dt>Source</dt><dd>Finelog · {model.deployment} · {model.namespace}</dd>
            {start_ms != null && <><dt>Run started</dt><dd>{utc(start_ms)}</dd></>}
            {end_ms != null && <><dt>Run ended</dt><dd>
              {utc(end_ms)}{start_ms != null && ' · ' + elapsed(end_ms, start_ms) + ' elapsed'}
            </dd></>}
            {(inferenceGpus || policyGpus) && <>
              <dt>Configured GPUs</dt>
              <dd>{[inferenceGpus && inferenceGpus + ' inference', policyGpus && policyGpus + ' trainer']
                .filter(Boolean).join(' · ')}</dd>
            </>}
            {(batchPolicy || trainingRows != null || model.batchTarget != null) && <>
              <dt>Batching</dt><dd>{[
                batchPolicy === 'full_batch' ? 'Full batch' : batchPolicy === 'rolling' ? 'Rolling' : null,
                trainingRows != null && trainingRows + ' training rows',
                model.batchTarget != null && model.batchTarget + ' groups per batch',
              ].filter(Boolean).join(' · ')}</dd>
            </>}
            {model.maxStaleness != null && <><dt>Staleness limit</dt><dd>{model.maxStaleness} policy steps</dd></>}
            <dt>Loaded window</dt><dd>{utc(model.window.from)} to {utc(model.window.to)}</dd>
            {model.run.driverReadFailed && <><dt>Driver logs</dt><dd>Finelog could not load driver timings for this window.</dd></>}
          </dl>
        </details>
      </div>
    </section>
  );
}

function useRunRefresh(resolved, overview, navigation, enabled, detailRequest, onRefresh) {
  const [status, setStatus] = useState(null);
  const [retrying, setRetrying] = useState(false);
  const { view, date, detail } = navigation;
  const key = resolved && view + resolved.run.id + date;
  const follow = enabled && resolved && resolved.run.end_ms == null && !(view === 'rollouts' && detail);
  useEffect(() => setStatus(null), [key]);
  const busy = usePoll(follow && view !== 'buffer' ? key : null, view === 'rollouts' ? 60000 : RUN_POLL_MS, async (signal) => {
    try {
      await detailRequest.current?.done;
      if (signal.aborted) return;
      const query = lookupParams(resolved.run.id, date);
      if (view === 'overview') {
        query.set('overview', 'true');
        if (resolved.cursor != null) query.set('after_seq', resolved.cursor);
      }
      const onRetry = () => setRetrying(true);
      const result = await readForeground('run', query, { signal, onRetry });
      if (signal.aborted) return;
      const since = view === 'overview' ? refreshStart(resolved, result) : null;
      const next = since != null || (view === 'overview' && overview?.run.driverReadFailed)
        ? await readOverview(result, signal, overview, since ?? result.window.from, onRetry) : null;
      if (signal.aborted) return;
      onRefresh(result, next, since);
      setStatus({ checked: Date.now() });
    } catch (error) {
      if (!signal.aborted) setStatus((previous) => ({ ...previous, error: error.message }));
    } finally {
      setRetrying(false);
    }
  });
  return { ...status, busy, retrying: busy && retrying };
}

// Keep one execution in this tab. Reopening the run always bypasses the cache.
const reuseMs = 60 * 60 * 1000;

function App() {
  const [navigation, setNavigation] = useState(runLocation);
  const { id, date, view: runView } = navigation;
  const [runInput, setRunInput] = useState(navigation.id);
  const [dateHint, setDateHint] = useState(navigation.date);
  const [inputError, setInputError] = useState('');
  const [runRequest, setRunRequest] = useState(0);
  const [rolloutLocation, setRolloutLocation] = useState(null);
  const [paused, setPaused] = useState(false);
  const [checked, setChecked] = useState(null);
  const [timelineRun, setTimelineRun] = useState(null);
  const [timelineError, setTimelineError] = useState(null);
  const [overview, setOverview] = useState(null);
  const [resolution, setResolution] = useState(null);
  const sameRun = resolution && (id === resolution.result.run.id || id === resolution.id) && date === resolution.date;
  const resolved = sameRun && runRequest === resolution.request ? resolution.result : null;
  const [rolloutsEnded, setRolloutsEnded] = useState(false);
  const [load, setLoad] = useState(() => ({ state: navigation.id ? 'finding' : 'idle' }));
  const [metricCache, setMetricCache] = useState({});
  const [metricErrors, setMetricErrors] = useState({});
  const [detailRequests, setDetailRequests] = useState([]);
  const [detailLoad, setDetailLoad] = useState(null);
  const detailRequest = useRef(null);
  const detailInterest = useRef(null);
  const backgroundPace = useRef({ nextStart: 0, retry: null });
  const [expanded, setExpanded] = useState(false);
  const pendingUpdate = useRef(null);
  const [{ range, since }, setChartWindow] = useState({ range: null });
  const [focus, setFocus] = useState(null);
  const [revision, setRevision] = useState(0);
  const [hover, setHover] = useState(null);
  const [point, setPoint] = useState(null);
  const activeCursor = hover ?? point;
  const cursor = activeCursor?.time ?? null;
  const [selected, setSelected] = useState(null);
  const [inferenceUnit, setInferenceUnit] = useState('requests');
  const [infoNode, setInfoNode] = useState(null);
  const [pins, setPins] = useState([]);
  const [inspectorOpen, setInspectorOpen] = useState(false);
  const [sideWidth, setSideWidth] = useState(438);
  const [resizing, setResizing] = useState(false);
  const workspace = useRef(null);
  const cardRefs = useRef(new Map());
  const chartOrder = useMemo(() => selected && !pins.includes(selected) ? [selected, ...pins] : pins, [selected, pins]);
  const fineViews = useMemo(() => {
    if (!range) return {};
    const complete = (id) => metricCache[id]?.find((entry) => !entry.cached && entry.next == null && coversDetail(entry, range));
    return Object.fromEntries([...metricCards].map((id) => {
      const shared = complete(metricGroupByCard[id]);
      return [id, complete(id) ?? (shared && {
        window: shared.window, bucketMs: shared.bucketMs, series: shared.seriesByCard[id],
      })];
    }));
  }, [metricCache, range]);
  const partialDetails = useMemo(() => {
    if (!range) return {};
    const readSoFar = (id) => metricCache[id]?.find((entry) => entry.next != null && sameRange(entry.window, range));
    return Object.fromEntries([...Object.keys(inferenceTabGroups), ...metricCards].map((id) => {
      const shared = readSoFar(metricGroupByCard[id]);
      const own = readSoFar(id);
      return [id, shared && (!own || shared.next > own.next) ? shared : own];
    }));
  }, [metricCache, range]);
  const sampledViews = useMemo(() => range ? Object.fromEntries(
    [FLEET_CARD, inferenceMetricCards.s, inferenceMetricCards['%']].map((id) =>
      [id, sampledView(metricCache[sampledKey(id)], range)]),
  ) : {}, [metricCache, range]);
  const cachedRolloutView = useMemo(() => {
    if (!range || fineViews[ROLLOUT_CARD]) return null;
    const view = metricCache[ROLLOUT_CARD]?.find((entry) => !entry.cached && entry.series && covers(entry, range));
    if (!view) return null;
    const series = Object.fromEntries(Object.entries(view.series)
      .filter(([id]) => id !== 'batchGroups' && id !== 'batchTokens'));
    return { ...view, cached: true, series };
  }, [fineViews, metricCache, range]);
  const metricViews = useMemo(() => {
    return Object.fromEntries([...metricCards].flatMap((id) => {
      // Keep completed curves visible while the next window loads.
      const prior = (key) => metricCache[key]?.find((entry) =>
        entry.next == null && (entry.cached || (entry.window.from === range?.from && entry.window.to < range.to)));
      const cached = prior(id) ?? prior(metricGroupByCard[id]);
      const preview = sampledViews[sampledGroup(id)];
      const view = fineViews[id] ?? (id === ROLLOUT_CARD ? cachedRolloutView : null) ?? (preview && cards[id] ? {
        ...preview,
        series: Object.fromEntries(cards[id].series.filter((name) => name in preview.series)
          .map((name) => [name, preview.series[name]])),
      } : preview) ?? (cached && {
        window: cached.window, cached: true, bucketMs: cached.bucketMs,
        series: cached.seriesByCard?.[id] ?? cached.series,
      });
      return view ? [[id, view]] : [];
    }));
  }, [cachedRolloutView, fineViews, metricCache, range, sampledViews]);
  const model = useMemo(() => {
    if (!overview) return null;
    const series = Object.assign({ ...overview.series }, ...Object.values(metricViews).map((result) => result.series));
    return { ...overview, series };
  }, [overview, metricViews]);
  const partialViews = useMemo(() => {
    if (!overview || !range) return {};
    return Object.fromEntries([...metricCards].flatMap((id) => {
      const page = partialDetails[id];
      if (!page || metricViews[id]?.cached || fineViews[id] || (id === ROLLOUT_CARD && cachedRolloutView)) return [];
      const loaded = { from: range.from, to: page.next };
      const series = createSummarySeries(page.buckets, loaded, page.bucketMs, id, overview.run.inferenceGpus,
        { complete: false });
      if (!Object.values(series).some((curves) => curves.some((curve) => hasValues(curve, loaded)))) return [];
      return [[id, { window: range, bucketMs: page.bucketMs, series, partial: true }]];
    }));
  }, [cachedRolloutView, fineViews, metricViews, overview, partialDetails, range]);
  const inspectorModel = useMemo(() => model && ({
    ...model, series: Object.assign({ ...model.series }, ...Object.values(partialViews).map((view) => view.series)),
  }), [model, partialViews]);
  const run = overview?.run;
  const ended = resolved?.run.end_ms != null;
  const samplePlan = useMemo(() => overview && range ? sampleEnds(range, overview.phases) : [], [overview, range]);
  const fleetKey = sampledKey(FLEET_CARD);
  const fleetReady = [...deferredCards].every((id) => fineViews[id]);
  const fleetError = !fleetReady && metricError(metricErrors, fleetKey, range);
  const detailBusy = detailLoad != null;
  const openMetrics = inspectorOpen ? chartOrder.map((id) => metricCard(id, inferenceUnit, range))
    .filter((id) => metricCards.has(id)) : [];
  // Timing and KV counters are only visible in their respective tabs.
  const metricOrder = [...graphMetrics, ...inferenceTabGroups.inferenceOtherTabs.filter((id) => openMetrics.includes(id))];
  const dashboardReadSteps = runReadSteps + metricOrder.length;
  const missingMetrics = metricOrder.filter((id) => !fineViews[id]);
  const focusedMetric = inspectorOpen ? metricCard(selected, inferenceUnit, range) : null;
  const nextAutomaticMetric = [focusedMetric, ...openMetrics, ...missingMetrics].find((id) =>
    metricCards.has(id) && !fineViews[id] && !metricError(metricErrors, id, range));
  const automaticGroup = metricGroupByCard[nextAutomaticMetric];
  const readTogether = automaticGroup && range && range.to - range.from > RAW_METRIC_WINDOW_MS &&
    !metricError(metricErrors, automaticGroup, range);
  const nextAutomaticDetail = readTogether ? automaticGroup : nextAutomaticMetric;
  const graphSampleLimit = fleetReady ? 0 : Math.min(GRAPH_SAMPLE_LIMIT, samplePlan.length);
  const fleetSamplesRead = samplesRead(sampledViews[FLEET_CARD], range);
  const chartUsesFleet = !readTogether && openMetrics.some((id) =>
    sampledGroup(id) === FLEET_CARD && !fineViews[id] && !partialViews[id]);
  const fleetSampleLimit = chartUsesFleet ? samplePlan.length : graphSampleLimit;
  const loadingFleet = since == null && fleetSamplesRead < fleetSampleLimit && !fleetError;
  const nextDetail = detailRequests.find(({ card, window }) =>
    !fineViews[card] && sameRange(window, range) &&
    !metricError(metricErrors, card, range))?.card;
  const nextSample = readTogether || since != null ? undefined : openMetrics.filter((id) => !fineViews[id] && !partialViews[id])
    .map(sampledGroup).find((id) => id && id !== FLEET_CARD && samplesRead(sampledViews[id], range) < samplePlan.length &&
      !metricError(metricErrors, sampledKey(id), range));
  const nextRead = nextDetail ?? (loadingFleet && fleetSamplesRead === 0 ? fleetKey : null)
    ?? (nextSample && sampledKey(nextSample)) ?? (loadingFleet ? fleetKey : null) ?? nextAutomaticDetail;
  const loadingCards = new Set(loadingFleet && fleetSamplesRead < graphSampleLimit ? deferredCards : []);
  if (!fineViews[ROLLOUT_CARD] && !metricError(metricErrors, ROLLOUT_CARD, range)) {
    for (const id of rolloutCards) loadingCards.add(id);
  }
  if (detailLoad) loadingCards.add(detailLoad.card);
  const availableCards = useMemo(() => {
    if (!model) return new Set();
    return new Set([...cardsWithSamples(model), ...deferredCards, ...(fineViews[ROLLOUT_CARD] ? [] : rolloutCards)]);
  }, [fineViews, model]);
  const edgeMap = useMemo(() => model
    ? new Map(flowGraph(expanded, model.run.separateGrading).edges.map((edge) => [edge.id, edge]))
    : new Map(), [expanded, model]);

  useEffect(() => {
    const pop = () => setNavigation(runLocation());
    window.addEventListener('popstate', pop);
    return () => window.removeEventListener('popstate', pop);
  }, []);

  function resetRun() {
    setRunInput(id);
    setDateHint(date);
    if (detailRequest.current) detailRequest.current.cancelled = true;
    setRolloutLocation(null);
    setRolloutsEnded(false);
    if (!sameRun) setPaused(false);
    setChecked(null);
    setTimelineRun(null);
    setTimelineError(null);
    setOverview(null);
    setFocus(null);
    setResolution(null);
    setMetricCache({});
    setMetricErrors({});
    setDetailRequests([]);
    backgroundPace.current.retry = null;
    setDetailLoad(null);
    setHover(null);
    setPoint(null);
    if (!sameRun) {
      setExpanded(false);
      setPins([]);
      setSelected(null);
      setInferenceUnit('requests');
      setInfoNode(null);
      setInspectorOpen(false);
    }
  }

  useEffect(() => {
    setInputError('');
    if (resolved && Date.now() - resolution.loadedAt < reuseMs) {
      setHover(null);
      return;
    }
    const heldRange = sameRun && paused ? range : null;
    resetRun();
    if (!id) {
      setLoad({ state: 'idle' });
      return;
    }
    const params = lookupParams(id, date);
    if (runView === 'overview') params.set('overview', 'true');
    pendingUpdate.current = null;
    setLoad({ state: 'finding' });
    const pending = new AbortController();
    (async () => {
      try {
        await detailRequest.current?.done;
        if (pending.signal.aborted) return;
        const result = await readForeground('run', params, { signal: pending.signal });
        if (pending.signal.aborted) return;
        setResolution({ id, date, request: runRequest, loadedAt: Date.now(), result });
        setChartWindow({ range: heldRange && covers(result, heldRange) ? heldRange : result.window });
        setLoad({ state: 'ready' });
      } catch (error) {
        if (!pending.signal.aborted) {
          setLoad({
            state: 'error',
            message: error instanceof RunRequestError ? error.message : 'Hublot could not load the run from Marina.',
            choices: error.choices,
            canSearchDate: [404, 502, 504].includes(error.status),
          });
        }
      }
    })();
    return () => pending.abort();
  }, [id, date, runView, runRequest]);

  const linkId = resolved && (!date && id === resolved.run.execution_uid ? id : resolved.run.id);
  useEffect(() => {
    if (linkId && runView === 'overview') history.replaceState(null, '', runViewLink(linkId, date, runView, navigation.commitId));
  }, [linkId, date, runView, navigation.commitId]);

  // Once requested, let the timeline finish even if the user changes panes.
  useEffect(() => {
    if (runView === 'overview' && resolved && !overview) setTimelineRun(resolved);
  }, [runView, resolved, overview]);

  const needsTimeline = !!resolved && !overview && runView === 'overview';
  useEffect(() => {
    if (!timelineRun) return;
    const controller = new AbortController();
    setTimelineError(null);
    readOverview(timelineRun, controller.signal).then((next) => {
      if (!next || controller.signal.aborted) return;
      setChecked(Date.now());
      setOverview(next);
    }).catch((error) => {
      if (!controller.signal.aborted) setTimelineError(error.message);
    });
    return () => controller.abort();
  }, [timelineRun]);

  const canRefresh = runView === 'rollouts' ? !rolloutsEnded : !!overview && !paused;
  const refresh = useRunRefresh(resolved, overview, navigation,
    load.state === 'ready' && canRefresh, detailRequest, (result, next, start) => {
      if (runView === 'rollouts') {
        // An archive poll has no overview cursor or worker activity.
        setRolloutsEnded(result.run.end_ms != null);
        return;
      }
      setChecked(Date.now());
      if (next) {
        if (start != null) {
          if (start < Math.floor(overview.window.to / 60000) * 60000) setRevision((r) => r + 1);
          const earliest = Math.min(pendingUpdate.current ?? start, start);
          pendingUpdate.current = overview.run.inferenceGpus === next.run.inferenceGpus ? earliest : result.window.from;
        }
        setOverview(next);
      }
      setResolution((previous) => ({ ...previous, result }));
    });

  // Finish the current metric pass before advancing. A later poll may bring
  // an older record, so retain the earliest change across all pending polls.
  useEffect(() => {
    if (paused || !overview || pendingUpdate.current == null || (!ended && (nextRead || detailBusy))) return;
    const start = pendingUpdate.current;
    pendingUpdate.current = null;
    setMetricCache((current) => retainDetails(current, range, start));
    setMetricErrors({});
    setDetailRequests([]);
    setChartWindow({ range: overview.window, since: start });
  }, [overview, range, nextRead, detailBusy, ended, paused]);

  useEffect(() => {
    detailInterest.current = { range, cards: inspectorOpen ? chartOrder.map((id) => metricCard(id, inferenceUnit, range)) : [] };
  }, [chartOrder, inferenceUnit, inspectorOpen, range]);

  useEffect(() => {
    if (runView !== 'overview' || !resolved || !overview || !range || !nextRead || detailBusy || refresh.busy) return;
    const sampled = nextRead.startsWith(sampledPrefix);
    const background = nextRead !== nextDetail;
    const card = sampled ? nextRead.slice(sampledPrefix.length) : nextRead;
    const view = sampledViews[card];
    const offset = sampled ? samplesRead(view, range) : 0;
    const cached = metricCache[card]?.find((entry) => entry.cached);
    const partial = partialDetails[card] ?? detailPrefix(cached, range, cached?.since, card);
    const delay = background
      ? Math.max(offset || partial ? 0 : metricSettleMs, backgroundPace.current.nextStart - performance.now())
      : 0;
    const timer = setTimeout(() => {
      if (detailRequest.current) return;
      const windowQuery = runParams(overview.run.id, range);
      windowQuery.set('card', card);
      const request = { cancelled: false, done: null };
      detailRequest.current = request;
      setDetailLoad({ key: nextRead, card });
      const active = () => {
        const interest = detailInterest.current;
        return !request.cancelled && sameRange(range, interest.range) &&
          (!sampled || card === FLEET_CARD || interest.cards.includes(card));
      };
      const onRetry = () => setDetailLoad({ key: nextRead, card, retrying: true });
      const remember = (entry) => setMetricCache((current) => ({
        ...current,
        [nextRead]: [entry, ...(current[nextRead] ?? []).filter((earlier) =>
          earlier.cached ? entry.next != null : !sameRange(earlier.window, range))].slice(0, metricCacheSize),
      }));
      request.done = (async () => {
        try {
          const { inferenceGpus } = overview.run;
          if (sampled) {
            const batchSize = offset ? SAMPLE_BATCH_SIZE : FIRST_SAMPLE_BATCH_SIZE;
            const limit = card === FLEET_CARD ? fleetSampleLimit : samplePlan.length;
            const page = await readSamplePage(windowQuery, samplePlan.slice(offset, Math.min(offset + batchSize, limit)));
            backgroundPace.current.retry = null;
            if (!active()) return;
            remember(appendSamplePage(page, offset ? view : null, range, card, inferenceGpus));
            return;
          }
          if (partial?.next != null) windowQuery.set('after', partial.next);
          if (partial?.since != null) windowQuery.set('since', partial.since);
          if (background) windowQuery.set('background', 'true');
          const page = background ? await readApi('window', windowQuery)
            : await readForeground('window', windowQuery, { active, onRetry });
          if (background) backgroundPace.current.retry = null;
          if (request.cancelled || !page) return;
          if (partial?.rows && page.rows && partial.rows.length + page.rows.length > MAX_WINDOW_ROWS) {
            // Reapply the full read limit and allow dense rollouts to fall back to buckets.
            windowQuery.delete('since');
            windowQuery.delete('background');
            const full = await readForeground('window', windowQuery, { active, onRetry });
            if (full && !request.cancelled) remember(appendDetailPage(full, null, range, card, overview.run));
            return;
          }
          const entry = appendDetailPage(page, partial, range, card, overview.run);
          remember(entry);
        } catch (error) {
          if (background && active() && deferBackgroundRetry(error, backgroundPace.current, nextRead, range)) return;
          if (background) backgroundPace.current.retry = null;
          if (!request.cancelled) setMetricErrors((current) => ({
            ...current,
            [nextRead]: { range, message: error instanceof RunRequestError ? error.message : 'Hublot could not load these metrics.' },
          }));
        } finally {
          if (background) {
            const pace = backgroundPace.current;
            pace.nextStart = Math.max(pace.nextStart, performance.now() + BACKGROUND_READ_PAUSE_MS);
          }
          detailRequest.current = null;
          if (!request.cancelled) setDetailLoad(null);
        }
      })();
    }, delay);
    return () => clearTimeout(timer);
  }, [detailBusy, fleetSampleLimit, inferenceUnit, nextDetail, nextRead, overview, partialDetails, range,
    sampledViews, samplePlan, runView, refresh.busy, metricCache]);

  useEffect(() => {
    if (!inspectorOpen || !selected) return;
    const frame = requestAnimationFrame(() => cardRefs.current.get(selected)?.scrollIntoView({ block: 'nearest' }));
    return () => cancelAnimationFrame(frame);
  }, [inspectorOpen, selected]);

  function openRun(run, date = '') {
    const id = run.trim();
    if (!id) {
      setInputError('Enter a run ID.');
      return;
    }
    navigate(runViewLink(id, date, runView));
    setRunRequest((count) => count + 1);
  }

  function navigate(link) {
    if (window.location.search !== link) history.pushState(null, '', link);
    setNavigation(runLocation());
  }

  function followLink(event) {
    if (event.button !== 0 || event.altKey || event.ctrlKey || event.metaKey || event.shiftKey) return;
    event.preventDefault();
    navigate(event.currentTarget.search);
  }

  function selectRange(next) {
    setFocus(null);
    if (!ended) setPaused(true);
    setHover(null);
    setPoint((current) => current && current.time >= next.from && current.time < next.to ? current : null);
    setChartWindow((current) => sameRange(current.range, next) ? current : { range: next });
  }

  function focusSpan(span) {
    const from = Math.max(model.window.from, Math.min(span.start, model.window.to - minRange));
    const to = Math.min(model.window.to, Math.max(span.end + 1, from + minRange));
    selectRange({ from, to });
  }

  function inspect(id) {
    if (!availableCards.has(id)) return;
    if (id === 'dispatch' || id === 'workers') setExpanded(true);
    setInspectorOpen(true);
    setSelected(id);
    if (point && point.id !== id && !pins.includes(point.id)) setPoint(null);
    if (inspectorOpen && selected === id) cardRefs.current.get(id)?.scrollIntoView({ block: 'nearest' });
  }

  function closeCard(id) {
    setPins((current) => current.filter((pin) => pin !== id));
    if (selected === id) setSelected(null);
    if (point?.id === id) setPoint(null);
  }

  function moveCard(id, direction) {
    setPins((current) => {
      const next = [...current];
      const index = next.indexOf(id);
      const destination = index + direction;
      if (destination < 0 || destination >= next.length) return current;
      [next[index], next[destination]] = [next[destination], next[index]];
      return next;
    });
  }

  function resizeSidebar(width) {
    const size = workspace.current.clientWidth;
    setSideWidth(Math.max(322, Math.min(width, size - 445)));
  }

  const waits = useMemo(() => overview?.phases.filter(({ kind, start, end }) =>
    kind === 'rollout_wait' && start < overview.window.to && end >= overview.window.from) ?? [], [overview]);
  const origin = model?.run.start_ms ?? model?.window.from;
  function detailForCard(id) {
    const rollout = rolloutCards.has(id);
    if (!rollout && !deferredCards.has(id)) return null;
    const card = metricCard(id, inferenceUnit, range);
    const view = partialViews[card] ?? metricViews[card] ??
      (card === DISPATCH_DETAIL_CARD ? partialViews[ROLLOUT_CARD] ?? metricViews[ROLLOUT_CARD] : null);
    const fine = !!fineViews[card];
    const sampleCount = samplesRead(sampledViews[sampledGroup(card)], range);
    const covered = fine || (rollout ? card === DISPATCH_DETAIL_CARD && !!fineViews[ROLLOUT_CARD] :
      sampleCount >= samplePlan.length);
    const wantsDetail = !fine && detailRequests.some((request) => request.card === card && sameRange(request.window, range));
    const key = rollout ? card : sampledKey(sampledGroup(card));
    const detailError = fine ? null : metricError(metricErrors, card, range);
    const error = detailError ?? (fine || wantsDetail ? null : metricError(metricErrors, key, range));
    return {
      card, key, fine, covered, wantsDetail, error, detailError, rollout,
      unit: id === 'inference' ? inferenceUnit : null,
      window: view?.window,
      bucketMs: view?.bucketMs,
      cached: !!view?.cached,
      sampled: !!view?.sampled,
      partial: !!view?.partial,
    };
  }

  function retryMetrics(key) {
    if (backgroundPace.current.retry?.key === key) backgroundPace.current.retry = null;
    setMetricErrors((current) => ({ ...current, [key]: null }));
  }

  function loadDetail(card) {
    retryMetrics(card);
    setDetailRequests((current) => [{ card, window: range }, ...current.filter((request) => request.card !== card)]);
  }

  function progressForMetrics() {
    if (!overview || !range) {
      if (load.state === 'finding') return { label: 'Finding execution', percent: 0 };
      if (needsTimeline && !timelineError) return { label: 'Loading timeline', percent: Math.floor(100 / dashboardReadSteps) };
      return null;
    }
    function fractionRead(id) {
      const page = partialDetails[id];
      return page ? (page.next - range.from) / (range.to - range.from) : 0;
    }
    if (nextDetail) {
      const queued = detailLoad && detailLoad.key !== nextDetail;
      const title = metricNames[nextDetail] ?? cards[nextDetail].title;
      const label = (queued ? 'Detail queued · ' : 'Loading detail · ') + title;
      return { label, percent: partialDetails[nextDetail] ? Math.floor(100 * fractionRead(nextDetail)) : undefined };
    }
    const loadingMetric = detailLoad?.key ?? nextRead;
    if (!missingMetrics.length) return null;
    // Each metric group contributes the share of the selected range that has been read.
    let completed = dashboardReadSteps - missingMetrics.length;
    for (const id of missingMetrics) completed += fractionRead(id);
    const percent = Math.min(99, Math.floor(100 * completed / dashboardReadSteps));
    if (loadingMetric) {
      const title = metricNames[loadingMetric] ?? cards[loadingMetric]?.title;
      const retrying = backgroundPace.current.retry?.key === loadingMetric;
      const verb = retrying ? 'Retrying' : since != null ? 'Updating' : 'Loading';
      return { label: verb + ' · ' + (title ?? 'Chart samples'), percent };
    }
    return { label: 'Chart data incomplete', percent, onRetry: () => {
      setChartWindow({ range });
      missingMetrics.forEach(retryMetrics);
    } };
  }

  const visibleRange = !paused && !ended && model ? model.window : range;
  const report = usePerformance(runView === 'overview' ? overview : null, visibleRange,
    !paused && !ended, revision, readForeground, detailRequest);
  function chooseWarning(incident) {
    const times = incident.items.flatMap((item) => item.charts.flatMap((s) => s.data.map((p) => p.t)));
    const padding = Math.max(minRange, Math.round((incident.to - incident.from) / 10));
    focusSpan({ start: Math.min(incident.from, ...times) - padding, end: Math.max(incident.to, ...times) + padding });
    setPoint(null);
    setInspectorOpen(true);
    setFocus({ ...incident, previous: focus?.previous ?? visibleRange });
  }
  const metricsProgress = progressForMetrics();
  return (
    <div className="app">
      <header className="top-bar">
        <div className="brand">
          <img className="brand-mark" src={appBase + 'hublot.svg'} width="30" height="30" alt="" />
          <h1>Hublot</h1>
        </div>
        {resolved && <nav className="run-navigation" aria-label="Run views">
          {[['overview', 'Overview'], ['buffer', 'Buffer'], ['rollouts', 'Rollouts']].map(([key, label]) =>
            <a key={key} href={key === runView ? navigation.search
              : key === 'rollouts' && rolloutLocation?.run === resolved.run.id
                ? rolloutLocation.search : runViewLink(resolved.run.id, date, key, navigation.commitId)} onClick={followLink}
              aria-current={runView === key ? 'page' : undefined}>{label}</a>)}
        </nav>}
        {resolved && <RunHeading model={model ?? resolved} />}
        <div className="top-controls">
          <form className="run-form" onSubmit={(event) => {
            event.preventDefault();
            openRun(runInput, runInput === navigation.id || runInput === run?.id ? navigation.date : '');
          }}>
            <label className="sr-only" htmlFor="run-id">Run ID</label>
            <input id="run-id" placeholder="Paste a Finelog run ID or Iris execution UID"
              spellCheck={false} autoComplete="off" value={runInput}
              onChange={(event) => setRunInput(event.target.value)} />
            <button type="submit" className="primary-button">Open run</button>
          </form>
        </div>
      </header>
      {inputError && <div className="form-error" role="alert">{inputError}</div>}
      {load.state !== 'ready' && <main className="empty">
        {load.state === 'idle' && <div className="empty-box">
          <h2>Open a run</h2>
          <p>Paste an exact run ID, Iris job path, or execution UID to inspect activity across the loop.</p>
        </div>}
        {load.state === 'finding' && <OpeningRun />}
        {load.state === 'error' && <div className="empty-box">
          <div role="alert"><h2>Run unavailable</h2><p>{load.message}</p></div>
          {load.canSearchDate && <form className="lookup-date" onSubmit={(event) => {
            event.preventDefault();
            openRun(navigation.id, dateHint);
          }}>
            <label>Run start date (UTC)<input type="date" required value={dateHint}
              onChange={(event) => setDateHint(event.target.value)} /></label>
            <button type="submit" className="primary-button">Search by date</button>
          </form>}
          {load.choices?.length > 0 && <ul className="run-choices">
            {load.choices.map((choice) => <li key={choice.id}>
              <button type="button" onClick={() => openRun(choice.id, navigation.date)}>
                <strong>{choice.cluster} · {choice.execution_uid}</strong>
                <small>{choice.job_id} · {utc(choice.last_ms)}</small>
              </button>
            </li>)}
          </ul>}
        </div>}
      </main>}
      {needsTimeline && <main className="empty">
        {timelineError ? <div role="alert">{timelineError} <button onClick={() => openRun(id, date)}>Retry</button></div> : <OpeningRun />}
      </main>}
      {resolved && <Activity mode={runView === 'buffer' ? 'visible' : 'hidden'}>
        <main className="buffer-page">
          <Suspense fallback={<p role="status">Opening buffer…</p>}>
            <BufferReplay key={resolution.loadedAt} resolved={resolved} read={readForeground}
              onOverview={() => {
                setInspectorOpen(true);
                setSelected('trainer');
                navigate(runViewLink(resolved.run.id, date, 'overview', navigation.commitId));
              }} />
          </Suspense>
        </main>
      </Activity>}
      {resolved && <Activity mode={runView === 'rollouts' ? 'visible' : 'hidden'}>
        <main className="rollouts-page">
          <Suspense fallback={<p role="status">Opening Rollouts…</p>}>
            <Rollouts setRolloutLocation={setRolloutLocation} ended={ended || rolloutsEnded} runError={refresh.error}
              key={resolution.loadedAt} run={resolved.run.id} date={date}
              urlSearch={runView === 'rollouts' ? navigation.search : rolloutLocation?.search ?? ''}
              read={readForeground} navigate={navigate} followLink={followLink} />
          </Suspense>
        </main>
      </Activity>}
      {model && range && resolved && <Activity mode={runView === 'overview' ? 'visible' : 'hidden'}><main className="dashboard">
        <LiveStatus ended={ended} paused={paused} checked={refresh.checked ?? checked} latest={resolved.latest_ms}
          retrying={refresh.retrying || detailLoad?.retrying || Boolean(nextRead && backgroundPace.current.retry)}
          partial={!!missingMetrics.length || model.run.driverReadFailed || model.run.phasesOnly || resolved.activity?.unavailable}
          activity={resolved.activity}
          refreshing={refresh.busy} error={refresh.error}
          waiting={!model.phases.length && resolved.latest_ms === model.run.start_ms} onPause={() => selectRange(visibleRange)}
          onResume={ended ? null : () => {
            setFocus(null);
            setPaused(false);
            setPoint(null);
            setChartWindow((current) => sameRange(current.range, model.window) ? current : { range: model.window });
          }}>
          <WarningList report={report} onChoose={chooseWarning} origin={origin} />
          {model.run.driverReadFailed && <span role="alert">Driver timings unavailable</span>}
          {model.run.phasesOnly && <span>Timeline only</span>}
        </LiveStatus>
        <TimeBar loaded={model.window} range={visibleRange} setRange={selectRange} cursor={cursor}
          waits={waits} origin={origin} hasRunStart={model.run.start_ms != null}
          reset={() => selectRange(model.window)} />
        <div className={'workspace' + (resizing ? ' resizing' : '') + (inspectorOpen ? '' : ' inspector-folded')} ref={workspace}
          style={{ '--sidebar': sideWidth + 'px' }}>
          <section className="flow-pane" aria-label="Rollout flow">
            <div className="pane-heading">
              <h2>Flow</h2>
              <FlowLegend />
            </div>
            <Flow affected={report.affected} model={model} availableCards={availableCards} loadingCards={loadingCards} expanded={expanded} setExpanded={setExpanded} selected={selected}
              onInspect={inspect} onInfo={setInfoNode} range={visibleRange} cursor={cursor} resizing={resizing} />
            <div className="flow-foot">
              <span>{cursor === null ? 'Latest point in view' : 'At ' + elapsed(cursor, origin) + ' elapsed'}</span>
              {fleetError ? <div className="fleet-error">
                <span role="status" title={fleetError}>Inference summary unavailable</span>
                <button type="button" className="related-card"
                  onClick={() => retryMetrics(fleetKey)}>Retry summary</button>
              </div> : <span>Click a node or stream to inspect it</span>}
            </div>
            {model.run.phasesOnly && <p className="missing-line">Finelog could not load the full step history.
              The timeline and rollout charts remain available.</p>}
          </section>
          {inspectorOpen && <div className="sidebar-handle" role="separator" aria-label="Resize inspector"
            aria-orientation="vertical" aria-valuemin={322} aria-valuenow={sideWidth}
            tabIndex={0} onPointerDown={(event) => {
              event.currentTarget.setPointerCapture(event.pointerId);
              setResizing(true);
            }} onPointerMove={(event) => {
              if (event.currentTarget.hasPointerCapture(event.pointerId)) {
                resizeSidebar(workspace.current.getBoundingClientRect().right - event.clientX);
              }
            }} onLostPointerCapture={() => setResizing(false)}
            onKeyDown={(event) => {
              if (event.key === 'ArrowLeft' || event.key === 'ArrowRight') {
                event.preventDefault();
                resizeSidebar(sideWidth + (event.key === 'ArrowLeft' ? 24 : -24));
              }
            }} />}
          <aside className="inspector" aria-label="Inspector">
            <div className="pane-heading inspect-heading">
              <h2>Inspector</h2>
              {inspectorOpen && <ChartLegend phases={model.phases} />}
              <button type="button" className="fold-button"
                title={inspectorOpen ? 'Fold inspector' : 'Open inspector'}
                aria-label={inspectorOpen ? 'Fold inspector' : 'Open inspector'}
                aria-expanded={inspectorOpen} aria-controls="inspector-charts"
                onClick={() => { setHover(null); setInspectorOpen(!inspectorOpen); }}>
                <i className="panel-icon" aria-hidden="true" />
              </button>
            </div>
            <div id="inspector-charts" className="inspect-stack" data-testid="chart-stack" hidden={!inspectorOpen}>
              {focus && <Evidence run={model.run.id} read={readForeground} focus={focus} origin={origin} range={visibleRange} cursor={cursor}
                setHover={setHover} onPoint={setPoint} available={availableCards}
                back={() => selectRange(focus.previous)} inspect={(item) => {
                  if (item.node === 'inference') setInferenceUnit(item.unit);
                  inspect(item.node);
                  requestAnimationFrame(() => cardRefs.current.get(item.node)?.scrollIntoView({ block: 'nearest' }));
                }} />}
              {!focus && !chartOrder.length && <p className="inspector-empty">Select a node or stream. Pin a chart to keep it while you compare others.</p>}
              {chartOrder.map((id) => {
                const detail = detailForCard(id);
                return <InspectorCard key={id} id={id} edge={edgeMap.get(id)}
                  model={inspectorModel} availableCards={availableCards} range={visibleRange} origin={origin} hover={hover} setHover={setHover}
                  detail={detail} metricsProgress={metricsProgress} onSelectUnit={setInferenceUnit}
                  onLoadDetail={() => loadDetail(detail.card)} onRetryMetrics={() => retryMetrics(detail.key)}
                  cursor={activeCursor} point={point?.id === id ? point : null} onPoint={(next) => { if (next && !focus) selectRange(visibleRange); setPoint(next); }} onInspect={inspect}
                  onPin={(pin) => { setSelected(pin); setPins((current) => current.includes(pin) ? current.filter((p) => p !== pin) : [...current, pin]); }}
                  onClose={closeCard} onMove={moveCard} onFocusSpan={focusSpan}
                  onBuffer={() => navigate(runViewLink(model.run.id, date, 'buffer', navigation.commitId))}
                  pinned={pins.includes(id)} pinIndex={pins.indexOf(id)} pinCount={pins.length}
                  active={selected === id} register={(node) => {
                    if (node) cardRefs.current.set(id, node);
                    else cardRefs.current.delete(id);
                  }} />;
              })}
            </div>
          </aside>
        </div>
        {infoNode && <NodeInfo id={infoNode} model={model} onClose={() => setInfoNode(null)} />}
      </main></Activity>}
      {runView === 'overview' && metricsProgress && <MetricsProgress {...metricsProgress} />}
    </div>
  );
}

createRoot(document.getElementById('root')).render(<App />);
