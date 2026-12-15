import { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { MAX_OVERVIEW_DAYS } from './contracts.js';
import { LiveStatus, usePoll } from './Live.jsx';
import { clock, elapsed, utc } from './display.js';
import { atTime, counts, estimatedTimeline, recordedTimeline, snapshots } from './buffer.js';
import './buffer.css';

const overlap = 120000;
const replayWindow = MAX_OVERVIEW_DAYS * 86400000;

function useBufferHistory(resolved, date, read, paused) {
  const { run, window: range } = resolved;
  const [ended, setEnded] = useState(run.end_ms != null);
  const [history, setHistory] = useState(null);
  const [checked, setChecked] = useState(null);
  const [error, setError] = useState(null);
  const [reload, setReload] = useState(0);
  const cache = useRef({});
  const polling = !paused && (!ended || !checked);
  const busy = usePoll(polling ? run.id + reload : null, 15000, async (signal) => {
    try {
      const prior = cache.current;
      const end = ended ? (prior.end ?? range.to) : Math.max(range.to, Date.now());
      const start = Math.max(range.from, end - replayWindow);
      const params = new URLSearchParams({ run: run.id, from: Math.max(start, (prior.through ?? start) - overlap), to: end });
      const rows = [];
      let page, terminal = ended, through = prior.through;
      do {
        page = await read('buffer', params, { signal });
        if (signal.aborted) return;
        rows.push(...page.rows);
        through = page.through ?? through;
        terminal ||= page.ended;
        if (page.next) params.set('cursor', page.next);
      } while (page.next);
      const unique = snapshots(prior.unique, rows, start);
      if (unique.size) {
        if (unique !== prior.unique) setHistory(recordedTimeline(unique));
        cache.current = { unique, through, end };
      } else {
        const query = new URLSearchParams({ run: run.id, from: start, to: end });
        if (date) query.set('date', date);
        if (prior.revision) query.set('revision', prior.revision);
        const data = await read('buffer-archive', query, { signal });
        if (signal.aborted || data.state === 'loading') return;
        if (data.state !== 'unchanged') {
          setHistory(data.events ? estimatedTimeline(data) : {
            unavailable: data.unavailable ?? 'No snapshots or matching rolling archive are available for this run.',
          });
        }
        cache.current = { through: end, end, revision: data.revision };
      }
      setError(null);
      setChecked(Date.now());
      setEnded(terminal);
    } catch (e) {
      if (!signal.aborted) setError(e.message);
    }
  }, true);

  function refresh() {
    // Revisit missed snapshots or request the complete trainer history for archive replay.
    if (cache.current.revision) cache.current = { end: cache.current.end };
    else if (history?.repairFrom != null) cache.current.through = history.repairFrom;
    setChecked(null);
    setReload((n) => n + 1);
  }
  return { history, checked, ended, error, busy, refresh };
}

export default function BufferReplay({ resolved, date, read }) {
  const [position, setPosition] = useState(null);
  const [speed, setSpeed] = useState(60);
  const [playing, setPlaying] = useState(false);
  const paused = position !== null;
  const { history, checked, ended, error, busy, refresh } = useBufferHistory(resolved, date, read, paused);
  const { frames, steps, archive, gaps, restarts } = history ?? {};
  const start = frames?.[0]?.time_ms;
  const end = frames?.at(-1)?.time_ms;
  const time = position?.time_ms ?? end;
  const frame = position?.stage ? position : frames && atTime(frames, time);
  const focused = steps?.find((entry) => [entry.wait, entry.take, entry.after].includes(frame)) ??
    steps?.find((entry) => (entry.take ?? entry.wait).time_ms >= time) ?? steps?.at(-1);
  const summary = counts(frame);
  const selection = counts(focused?.take);
  const estimated = archive?.estimated[focused?.step];
  const estimatedTotal = useMemo(() => archive && Object.values(archive.estimated).reduce((a, b) => a + b, 0), [archive]);

  useEffect(() => {
    if (!playing) return;
    let previous = performance.now();
    const timer = setInterval(() => {
      const now = performance.now();
      const delta = (now - previous) * speed;
      previous = now;
      setPosition((current) => ({ time_ms: Math.min(end, current.time_ms + delta) }));
    }, 40);
    return () => clearInterval(timer);
  }, [playing, speed, end]);
  useEffect(() => {
    if (time >= end) setPlaying(false);
  }, [time, end]);

  const jump = useCallback((point) => {
    setPlaying(false);
    setPosition(point);
  }, []);

  return <>
    <LiveStatus ended={ended} paused={paused} checked={checked} latest={end} refreshing={busy}
      waiting={!!history?.unavailable} loading={!history} error={error}>
      {!ended && !paused && frames && <button onClick={() => jump({ time_ms: end })}>Pause live</button>}
      {(paused || ended || error) && <button onClick={() => {
        jump(null);
        refresh();
      }}>{ended || !paused ? 'Check latest' : 'Return to live'}</button>}
    </LiveStatus>
    {!frames ? <p className="buffer-empty" role="status">{history?.unavailable ?? (error ? 'Replay unavailable.' : 'Reading buffer history…')}</p> :
      <article className="buffer-replay">
        <section>
          <div className="buffer-line">
            <h2>Completed rollout groups</h2>
            <div className="buffer-actions">
              <time title={utc(time)}>{elapsed(time, start)} elapsed</time>
              <button className="play" disabled={start === end} onClick={() => {
                if (!playing) setPosition({ time_ms: time >= end ? start : time });
                setPlaying(!playing);
              }}>{playing ? 'Pause' : '▶ Play'}</button>
              <select aria-label="Playback speed" value={speed} onChange={(e) => setSpeed(Number(e.target.value))}>
                {[1, 10, 30, 60, 120, 300, 600].map((n) => <option value={n} key={n}>{n}×</option>)}
              </select>
            </div>
          </div>
          <p>{archive ? 'Estimated from archived finishes and trainer waits' : `Recorded at waits, selections and 15-second intervals · Up to ${MAX_OVERVIEW_DAYS} days`}
            {' · '}{clock(time, true)} UTC</p>
          <Timeline history={history} time={time} jump={jump} focused={focused} total={summary?.total} />
          {focused && <div className="buffer-line">
            <div className="buffer-actions">
              <select aria-label="Choose step" value={focused.id} onChange={(e) => {
                const selected = steps.find((item) => item.id === e.target.value);
                jump(selected.wait ?? selected.take);
              }}>
                {steps.map((item) => <option key={item.id} value={item.id}>
                  Step {item.step}{restarts ? ' · ' + clock((item.wait ?? item.take).time_ms) : ''}
                </option>)}
              </select>
              {Object.entries({ wait: 'Wait starts', take: 'Just before', after: 'Just after' }).map(([key, label]) =>
                <button key={key} aria-pressed={!!focused[key] && frame === focused[key]} disabled={!focused[key]}
                  onClick={() => jump(focused[key])}>{label}</button>)}
            </div>
            <strong>{selection ? <>
              Step {focused.step} takes {selection.quota} groups · {selection.total} → {counts(focused.after).total}
              {estimated ? ' · ' + estimated + ' estimated' : ''}
            </> : 'Selection unavailable'}</strong>
          </div>}
        </section>
        {summary ? <Breakdown frame={frame} summary={summary} /> :
          <p className="buffer-empty">{frame?.omitted === 'size'
            ? 'This buffer exceeded the snapshot size limit.'
            : 'Counts unavailable here. The next complete snapshot resumes the replay.'}</p>}
        <footer>
          {!!(gaps || restarts) && <p>Gaps or incomplete readings · {gaps} &nbsp; Restarts · {restarts}</p>}
          {archive && <p>Arrival uses the last response finish. Selection uses the end of the trainer wait.
            {' '}Hublot estimates {estimatedTotal} batch assignments in family completion order.
            {' '}Incomplete or unmatched groups excluded · {archive.excluded}. Unfinished work is unavailable.</p>}
          <p>Age counts updates from dispatch to the next batch. Stale drops so far · {frame?.stale ?? '—'}.
            {!archive && ' Leased groups include work waiting to start.'}</p>
        </footer>
      </article>}
  </>;
}

function Timeline({ history, time, jump, focused, total }) {
  const { frames, steps } = history;
  const start = frames[0].time_ms, end = frames.at(-1).time_ms;
  const span = Math.max(end - start, 1);
  const percent = (t) => (t - start) * 100 / span + '%';
  const { max, path } = useMemo(() => {
    const totals = frames.map((f) => counts(f)?.total);
    const max = Math.max(1, totals.reduce((result, n) => Math.max(result, n ?? 0), 0));
    let path = '', open = false;
    for (let i = 0; i < frames.length; i++) {
      const x = Math.round((frames[i].time_ms - start) / span * 10000) / 10;
      if (open) path += 'H' + x;
      open = totals[i] != null;
      if (!open) continue;
      path += (totals[i - 1] == null ? 'M' + x + ' ' : 'V') + (100 - totals[i] * 100 / max).toFixed(2);
    }
    return { path, max };
  }, [frames, start, span]);
  return <div className="buffer-timeline">
    <Markers steps={steps} focused={focused} start={start} span={span} jump={jump} />
    <div className="buffer-plot" onPointerDown={(e) => {
      e.currentTarget.setPointerCapture(e.pointerId);
      seek(e);
    }} onPointerMove={(e) => { if (e.currentTarget.hasPointerCapture(e.pointerId)) seek(e); }}>
      <span>{max}</span><span>0</span>
      <svg viewBox="0 0 1000 100" preserveAspectRatio="none" role="img" aria-label="Completed groups waiting over time">
        {steps.map(({ wait, take, id }) => wait && take && <rect key={id} x={percent(wait.time_ms)}
          width={(take.time_ms - wait.time_ms) * 100 / span + '%'} height="100" fill="#eaf4fa" />)}
        <path d={path} fill="none" vectorEffect="non-scaling-stroke" strokeWidth="2" stroke="#087693" />
      </svg>
      <i style={{ left: percent(time) }}>{total != null && <b style={{ bottom: total * 100 / max + '%' }} />}</i>
    </div>
    <input type="range" aria-label="Replay time" aria-valuetext={utc(time)} min={start} max={end}
      value={Math.round(time)} onChange={(e) => jump({ time_ms: Number(e.target.value) })} />
    <div className="buffer-line"><span>{clock(start)} UTC</span><span>{clock(end)} UTC</span></div>
  </div>;
  function seek(e) {
    const rect = e.currentTarget.getBoundingClientRect();
    jump({ time_ms: start + Math.round(span * Math.min(1, Math.max(0, (e.clientX - rect.left) / rect.width))) });
  }
}

function Markers({ steps, focused, start, span, jump }) {
  const strip = useRef(null);
  const [width, setWidth] = useState(0);
  useEffect(() => {
    const observer = new ResizeObserver(([entry]) => setWidth(entry.contentRect.width));
    observer.observe(strip.current);
    return () => observer.disconnect();
  }, []);
  const offset = (item) => ((item.take ?? item.wait).time_ms - start) / span;
  let last = -Infinity;
  return <div ref={strip} className="buffer-markers">{steps.map((item) => {
    const left = offset(item);
    const spacing = 28 / Math.max(1, width);
    if (item !== focused && (left - last < spacing || Math.abs(left - offset(focused)) < spacing)) return null;
    last = left;
    return <button key={item.id} aria-label={'Step ' + item.step} title={'Step ' + item.step}
      aria-pressed={item === focused} style={{ left: left * 100 + '%' }}
      onClick={() => jump(item.take ?? item.wait)}>{item.step}</button>;
  })}</div>;
}

function Breakdown({ frame, summary }) {
  const { total, quota, ready, rows, leased, oldest, atLimit } = summary;
  const needs = rows.filter((row) => row.ready < row.quota).map((row) => (row.quota - row.ready) + ' ' + row.name);
  const scale = Math.max(4, ...rows.map((row) => Math.ceil(row.total / row.quota)));
  return <>
    <div className="buffer-stats">
      <div>In buffer<b>{total}</b>{leased == null ? 'Leases unavailable' : leased + ' unfinished leases'}</div>
      <div>Ready for step {frame.step}<b>{ready} / {quota}</b>{ready === quota ? 'Batch ready' : (quota - ready) + ' short'}</div>
      <div>For later batches<b>{total - ready}</b>Assigned to later steps</div>
      <div>Oldest policy age<b>{oldest ?? '—'}</b>{atLimit} at the limit of {frame.limit}</div>
    </div>
    <section>
      <div className="buffer-line"><h3>Buffer by family</h3>
        <div className="buffer-legend">Policy age in updates {['0', '1–3', '4–7', '8+'].map((label, i) =>
          <span key={i}><i className={'age-' + i} />{label}</span>)}</div>
      </div>
      <div className="buffer-table">
        <table><thead><tr><th>Quota family</th><th>In buffer</th><th>Next batch</th><th>Later</th>
          <th>One division per batch quota</th><th>Oldest</th><th>Leased</th></tr></thead>
          <tbody>{rows.map((row) => <tr key={row.name} className={row.ready < row.quota ? 'short' : ''}>
            <th scope="row">{row.name}</th><td>{row.total}</td><td>{row.ready} / {row.quota}</td>
            <td>{row.total - row.ready}</td>
            <td><div className="buffer-bar" style={{ '--division': 100 / scale + '%' }}>
              {row.ages.map((n, i) => <i key={i} className={'age-' + i} style={{ width: 100 * n / row.quota / scale + '%' }}
                title={n + ' groups'} />)}
            </div></td>
            <td>{row.oldest ?? '—'}</td><td>{row.leased ?? '—'}</td>
          </tr>)}</tbody>
        </table>
      </div>
      <div className="buffer-need">{needs.length ? 'Still needed for step ' + frame.step + ' · ' + needs.join(', ') : 'All quotas met for step ' + frame.step}</div>
    </section>
  </>;
}
