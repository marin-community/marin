import { useEffect, useEffectEvent, useMemo, useRef, useState } from 'react';
import { nodes } from './contracts.js';
import { usePoll } from './Live.jsx';
import { clock, compact, elapsed, number } from './display.js';
import { TimePlot, colors as evidenceColors } from './Inspector.jsx';
import { assess } from './performance.js';
import './performance.css';

const minute = 60000;
function times({ from, to }) {
  const date = (t) => new Date(t).toISOString().slice(5, 10);
  return date(from) === date(to) ? clock(from) + '–' + clock(to) + ' UTC' :
    date(from) + ' ' + clock(from) + '–' + date(to) + ' ' + clock(to) + ' UTC';
}

export function usePerformance(model, range, live, revision, read, detailRequest) {
  const [result, setResult] = useState(null);
  const [retry, setRetry] = useState(0);
  const run = model?.run.id;
  const from = range?.from;
  // Read at the exact visible end on open, once per new minute and on trainer updates.
  const end = live ? Math.floor(range?.to / minute) : range?.to;
  const key = run && range && JSON.stringify([run, from, end, live, model.phases.length, revision, retry]);
  const currentEnd = useEffectEvent(() => range.to);
  useEffect(() => {
    if (!key) return;
    const controller = new AbortController();
    const timer = setTimeout(async () => {
      await detailRequest.current?.done;
      if (controller.signal.aborted) return;
      const to = currentEnd();
      try {
        const data = await read('performance', new URLSearchParams({ run, from, to }), { signal: controller.signal });
        if (!controller.signal.aborted) setResult({ key, data, to });
      } catch {
        if (!controller.signal.aborted) setResult({ key, failed: true });
      }
    }, 450);
    return () => { clearTimeout(timer); controller.abort(); };
  }, [key, run, from, read, detailRequest]);
  const current = key && result?.key === key ? result : null;
  const data = current?.data;
  const to = current?.to;
  const { incidents, cacheNote } = useMemo(() => data
    ? assess(model, { from, to }, data) : { incidents: [] }, [data, model, from, to]);
  const affected = new Set(incidents.flatMap((i) => i.items.map((item) => item.node)));
  if (affected.has('dispatch') || affected.has('workers')) affected.add('rollouts');
  return { incidents, cacheNote, affected, data, from, to, failed: current?.failed, retry: () => setRetry((n) => n + 1) };
}

export function WarningList({ report, onChoose, origin }) {
  const { data, incidents, failed, retry, to } = report;
  const menu = useRef(null);
  const count = incidents.length;
  const missing = data && [!data.steps.length && 'batch metrics', !data.snapshots.length && 'family snapshots',
    !data.fleet.length && 'engines', !data.waits.some((row) => row.attempts) && 'environment waits',
    !data.fleet.some((row) => row.pairs) && 'paired cache counters',
    !data.fleet.some((row) => row.matched_engines) && 'matched decode timings'].filter(Boolean);
  return <details className="performance-menu" ref={menu}
    onToggle={(event) => {
      const left = event.currentTarget.getBoundingClientRect().left;
      event.currentTarget.style.setProperty('--menu-left', left + 'px');
    }} onKeyDown={(event) => {
    if (event.key === 'Escape') {
      menu.current.open = false;
      menu.current.querySelector('summary').focus();
    }
  }} onBlur={(event) => {
    if (event.relatedTarget && !event.currentTarget.contains(event.relatedTarget)) menu.current.open = false;
  }}>
    <summary className={count ? 'has-warnings' : ''}>{failed ? 'Checks unavailable' : !data ? 'Checking performance…' :
      count ? count + (count === 1 ? ' warning' : ' warnings') : 'Performance checks'}</summary>
    <div className="performance-list">
      <strong>Performance checks</strong>
      {failed ? <button type="button" onClick={retry}>Retry performance checks</button> : data && <>
        {incidents.map((incident) => <button type="button" key={incident.from} onClick={() => {
          menu.current.open = false;
          onChoose(incident);
        }}>
          <span>{elapsed(incident.from, origin)} elapsed · {times(incident)}</span>
          {incident.items.map((item) => <span key={item.id}>
            <strong>{item.level} · {item.title}</strong> {item.detail}
          </span>)}
          <b>Inspect evidence →</b>
        </button>)}
        {!count && <p>No warning found in the available samples.</p>}
        <p>Latest example per check through {clock(to)} UTC. Overlapping findings count once.</p>
        {data.start < data.end && <p>Engine and environment checks cover {times({ from: data.start, to: data.end })}. Zoom to check earlier minutes.</p>}
        {report.cacheNote && data.fleet.some((r) => r.pairs) && <p>{report.cacheNote}</p>}
        {missing.length > 0 && <p>Missing {missing.join(', ')}.</p>}
        {data.history > report.from && <p>Batch and family checks cover the latest 24 hours in view.</p>}
        {data.invalid && <p>Some buffer snapshots were unreadable.</p>}
        {data.partial && <p>Some records exceeded the read limit. Narrow the range.</p>}
      </>}
    </div>
  </details>;
}

const empty = [];
export function Evidence({ run, read, focus, origin, range, cursor, setHover, onPoint, back, inspect, available }) {
  const heading = useRef(null);
  useEffect(() => { heading.current.focus(); }, [focus]);
  const charts = useMemo(() => {
    const groups = new Map();
    for (const item of focus.items) for (const series of item.charts) {
      const entries = groups.get(series.unit) ?? [];
      const existing = entries.find((s) => s.id === series.id);
      if (existing) {
        const points = new Map([...existing.data, ...series.data].map((p) => [p.t, p]));
        existing.data = [...points.values()].sort((a, b) => a.t - b.t);
      } else entries.push({ ...series });
      groups.set(series.unit, entries);
    }
    return [...groups];
  }, [focus]);
  return <section className="performance-evidence" onPointerLeave={() => setHover(null)}>
    <div><h3 ref={heading} tabIndex={-1}>Evidence</h3><button type="button" onClick={back}>Previous range</button></div>
    <small>Shaded interval · {times(focus)}</small>
    {focus.items.map((item) => <article key={item.id}>
      <strong>{item.level} · {item.title}</strong>
      <p>{item.detail} {item.next}</p>
      {item.id === 'waste' && <FailedAttempts key={item.from} run={run} read={read} item={item} />}
      {available.has(item.node) && <button type="button" onClick={() => inspect(item)}>Inspect {nodes[item.node].label}</button>}
    </article>)}
    {charts.map(([unit, series]) => <div key={unit} className="evidence-plot">
      {series.map((s, index) => {
        const point = s.data.reduce((a, b) => cursor == null || Math.abs(b.t - cursor) <= Math.abs(a.t - cursor) ? b : a);
        return <div key={s.id}><i style={{ background: evidenceColors[index] }} />{s.label}
          <strong>{compact(point.value, unit)}</strong><small>at {elapsed(point.t, origin)}</small></div>;
      })}
      <TimePlot id="evidence" cardTitle="Performance" series={series} unit={unit} range={range} origin={origin}
        cursor={cursor} setHover={setHover} onPoint={onPoint} events={empty} phases={empty} highlight={focus} />
    </div>)}
  </section>;
}

// The archive index can take substantially longer to build than a telemetry read.
function FailedAttempts({ run, read, item }) {
  const [result, setResult] = useState(null);
  const loading = result?.state === 'loading';
  usePoll(loading ? run : null, 3000, async (signal) => {
    try {
      const data = await read('failed-submissions', new URLSearchParams({ run, from: item.from, to: item.to }), { signal });
      if (!signal.aborted) setResult(data);
    } catch {
      if (!signal.aborted) setResult({ state: 'failed' });
    }
  }, true);
  if (!result) return <button type="button" onClick={() => setResult({ state: 'loading' })}>Measure failed attempts in archive</button>;
  if (loading) return <p role="status">Reading archive…</p>;
  if (result.state) return <p>Archive unavailable.</p>;
  return <p>{result.count ? <>{number.format(result.tokens)} tokens across {result.count} failed submissions.
    The longest used {number.format(result.longest)} tokens.</> : 'No failed submissions recorded.'}
    {' '}Counts training attempts that finished in this interval across the archive, including retries.
    They may belong to other batches or runs.</p>;
}
