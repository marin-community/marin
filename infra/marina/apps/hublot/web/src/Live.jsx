import { useEffect, useEffectEvent, useState } from 'react';

import { elapsed, number, utc } from './display.js';

const clock = new Intl.DateTimeFormat(undefined, { timeStyle: 'medium' });

export const runPollMs = 15000;

// Schedule from completion so a slow read never queues more work.
export function usePoll(key, delay, read, immediate = false) {
  const tick = useEffectEvent(read);
  const [busy, setBusy] = useState(false);
  useEffect(() => {
    if (!key) return;
    const controller = new AbortController();
    let timer;
    async function poll(first = false) {
      if (first || !document.hidden) {
        setBusy(true);
        await tick(controller.signal);
        if (controller.signal.aborted) return;
        setBusy(false);
      }
      timer = setTimeout(poll, delay);
    }
    if (immediate) poll(true);
    else timer = setTimeout(poll, delay);
    return () => {
      clearTimeout(timer);
      controller.abort();
      setBusy(false);
    };
  }, [key, delay, immediate]);
  return busy;
}

function Activity({ sample, now }) {
  if (sample?.unavailable) return <span role="alert">Worker check failed</span>;
  if (!sample) return <span title="No worker snapshot in the last five minutes. This run may not report unfinished responses.">Active responses unknown</span>;
  const { timestamp_ms: time, workers, reporting, families } = sample;
  if (now - time > 60_000 || time > now + 15_000) {
    return <span className="activity-warning" title={utc(time)}>Stale worker snapshot · {clock.format(time)}</span>;
  }
  if (!families) return <span className="activity-warning">Active responses unknown · {reporting}/{workers} workers</span>;
  if (!families.length) return <span title={utc(time)}>Workers idle · 0 active responses</span>;
  const active = families.reduce((sum, row) => sum + row.count, 0);
  const ordered = [...families].sort((a, b) => b.oldest_ms - a.oldest_ms);
  const oldest = ordered[0];
  return <details className="response-activity">
    <summary title="Unfinished responses by task family">
      {number.format(active)} active {active === 1 ? 'response' : 'responses'} · Oldest {elapsed(oldest.oldest_ms, 0)} (<span>{oldest.family}</span>)
    </summary>
    <div>
      <table>
        <thead><tr><th>Task family</th><th>Active</th><th>Oldest</th></tr></thead>
        <tbody>{ordered.map(({ family, count, oldest_ms }) => <tr key={family}>
          <td>{family}</td><td>{number.format(count)}</td><td>{elapsed(oldest_ms, 0)}</td>
        </tr>)}</tbody>
      </table>
      <p>At {clock.format(time)} across {workers} workers. Includes training and evaluation, from queueing through retries and individual grading.</p>
    </div>
  </details>;
}

export function LiveStatus({ ended, paused, checked, latest, error, waiting, loading, refreshing, finished,
  retrying, partial, activity, onPause, onResume, once, children }) {
  const [now, setNow] = useState(Date.now);
  useEffect(() => {
    setNow(Date.now());
    if (ended || paused) return;
    const timer = setInterval(() => setNow(Date.now()), 5000);
    return () => clearInterval(timer);
  }, [ended, paused]);
  const overdue = checked && now - checked > 45000;
  const quiet = latest && now - latest > 120000;
  let label = 'Live';
  if (ended) label = 'Run ended';
  else if (paused) label = 'Paused';
  else if (error) label = checked ? 'Stale' : 'Error';
  else if (loading) label = 'Loading';
  else if (overdue || quiet) label = 'Stale';
  else if (waiting) label = 'Waiting';
  else if (partial) label = 'Partial';
  const format = (time) => ended || Math.abs(now - time) >= 86400000 ? new Date(time).toLocaleString() : clock.format(time);
  return <div className="live-strip">
    <strong data-state={label} aria-busy={!!refreshing}>{label}</strong>
    {latest != null && <span title={utc(latest)}>Latest activity {format(latest)}</span>}
    {finished != null && <span title={utc(finished)}>Latest saved attempt finished {format(finished)}</span>}
    {checked && <span title={utc(checked)}>Checked {clock.format(checked)}</span>}
    {retrying ? <span role="status">Retrying…</span> : refreshing && <span role="status">Checking…</span>}
    {partial && label !== 'Partial' && <span>Partial data</span>}
    {label === 'Stale' && !error && <span>{overdue ? 'Check overdue' : 'Telemetry quiet'}</span>}
    {error && <span role="alert">{error}</span>}
    {!ended && latest != null && <Activity sample={activity} now={now} />}
    {children}
    {onResume && (ended || paused
      ? <button type="button" onClick={onResume}>{ended || once ? 'Check latest' : 'Follow latest'}</button>
      : <button type="button" onClick={onPause}>Pause</button>)}
  </div>;
}
