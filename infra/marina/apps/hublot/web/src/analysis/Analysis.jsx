import { startTransition, useCallback, useDeferredValue, useEffect, useMemo, useState } from 'react';
import { LiveStatus, usePoll } from '../Live.jsx';
import { utc } from '../display.js';
import { attemptLink } from '../rolloutLinks.js';
import { Chart, DeferredPanel, display, groupLabel, label, Missing, SectionReadout } from './Chart.jsx';
import { Health, Mismatch, Pages, SliceDetails, Slices, Stops, Waterfall } from './Panels.jsx';
import { Findings } from './Findings.jsx';
import { StageFunnel } from './StageFunnel.jsx';
import { lossReason, stageName } from './findingLabels.js';
import './analysis.css';

const PAGE = 40;
const FILTER = { source: '', family: '', first: '', last: '', group_by: 'family', sort: 'count', descending: true, offset: 0, stop_offset: 0 };
const TOKEN_FIELDS = [['token_index', 'Token'], ['turn_index', 'Turn'], ['token_id', 'Token ID'],
  ['behavior_logprob', 'Behavior logprob'], ['trainer_logprob', 'Trainer logprob'], ['log_ratio', 'Log ratio (derived)'],
  ['ratio', 'Ratio (derived)'], ['tis_weight', 'Capped trainer ratio'], ['clipped', 'Clipped'],
  ['advantage', 'Advantage'], ['loss_mask', 'Loss mask'], ['nonfinite_field', 'Nonfinite field']];
const CORRECTION_FIELDS = new Set(['tis_weight', 'clipped']);
const READ_PATH = 'analysis';
const NO_WAITS = [];

function initialFilters(search) {
  const params = new URLSearchParams(search);
  return { ...FILTER, ...Object.fromEntries(['source', 'family', 'first', 'last', 'group_by']
    .filter((name) => params.has('a_' + name)).map((name) => [name, params.get('a_' + name)])) };
}

function useRead(read, path, query, revision = 0, keepPrevious = false) {
  const [state, setState] = useState({});
  const key = path + '?' + query;
  useEffect(() => {
    if (!query) return;
    const controller = new AbortController();
    read(path, query, { signal: controller.signal }).then((data) => {
      if (!controller.signal.aborted) startTransition(() => setState({ data, key, revision }));
    }).catch((error) => {
      if (!controller.signal.aborted) setState((last) => ({
        data: keepPrevious ? last.data : null, error: error.message, key, revision,
      }));
    });
    return () => controller.abort();
  }, [read, key, revision, keepPrevious]);
  return { data: state.key === key || keepPrevious ? state.data : null, error: state.key === key ? state.error : null,
    pending: !!query && (state.key !== key || state.revision !== revision) };
}

function paramsFrom(base, patch) {
  const query = new URLSearchParams(base);
  for (const [key, value] of Object.entries(patch)) {
    if (value === null || value === undefined || value === '') query.delete(key);
    else query.set(key, value);
  }
  return query;
}

function barCount() {
  const width = window.innerWidth;
  const plot = width <= 820 ? width - 48 : (width - 130) / 2;
  return Math.max(6, Math.min(80, Math.floor((plot - 70) / 16)));
}

function sliceParams(base, { group_by, sort, descending, offset }) {
  return paramsFrom(base, { group_by, sort, descending, offset }).toString();
}

function useSliceReader(read, base, prefetchReady) {
  const requests = useMemo(() => new Map(), [base]);
  const cachedRead = useCallback((path, query) => {
    if (!requests.has(query)) {
      if (requests.size === 12) requests.delete(requests.keys().next().value);
      const entry = { promise: read(path, query).then((data) => {
        entry.data = data;
        return data;
      }).catch((error) => {
        requests.delete(query);
        throw error;
      }) };
      requests.set(query, entry);
    }
    return requests.get(query).promise;
  }, [read, requests]);
  useEffect(() => {
    if (!base || !prefetchReady) return;
    let timer;
    let cancelled = false;
    async function prefetch() {
      for (const group_by of ['task', 'source', 'reason']) {
        if (cancelled) return;
        try {
          await cachedRead(READ_PATH + '/slices', sliceParams(base, { ...FILTER, group_by }));
        } catch {
          // The interactive request can retry and display its own read error.
        }
      }
    }
    const frame = requestAnimationFrame(() => { timer = setTimeout(prefetch, 0); });
    return () => { cancelled = true; cancelAnimationFrame(frame); clearTimeout(timer); };
  }, [base, cachedRead, prefetchReady]);
  return [cachedRead, requests];
}

function rolloutLink(run, date, commit, row) {
  return attemptLink('?' + paramsFrom('', { run: row.archive_run ?? run, date: row.archive_run ? null : date,
    view: 'rollouts' }), row, row.archive_commit_id ?? commit);
}

function TokenInspector({ read, base, row, commit, run, date, followLink, close, producer }) {
  const [offset, setOffset] = useState(null);
  const query = paramsFrom(base, { rollout: row.rollout_id, attempt: row.attempt_id, offset, commit_id: commit });
  const result = useRead(read, READ_PATH + '/trace', query.toString());
  const data = result.data;
  const record = data?.rollout;
  const facts = record && [
    ['Raw reward', record.reward_raw], ['Shaped reward', record.reward_shaped], ['Group size', record.group_size],
    ['Group reward min', record.group_reward_min], ['Group reward max', record.group_reward_max],
    ['Group reward population std. dev.', record.group_reward_std], ['Mean loss-token advantage', record.advantage],
    ['Clip low', record.clip_low], ['Clip high', record.clip_high], ['TIS cap', record.tis_cap],
    ['TIS-truncated tokens', record.tis_truncated_tokens], ['Band-masked tokens', record.band_masked_tokens],
    ['Clipped-low tokens', record.clipped_low_tokens], ['Clipped-high tokens', record.clipped_high_tokens],
    ['Nonfinite tokens', record.nonfinite_tokens], ['First nonfinite token', record.first_nonfinite_token],
    ['First nonfinite field', record.first_nonfinite_field],
  ];
  const missingDecisions = data?.status === 'available'
    ? TOKEN_FIELDS.filter(([key]) => CORRECTION_FIELDS.has(key) && data.tokens.every((token) => token[key] == null))
      .map(([, title]) => title)
    : [];
  return <div className="analysis-trace">
    <div className="analysis-controls"><h3>Rollout {row.rollout_id}</h3>
      {commit && <a href={rolloutLink(run, date, commit, row)} onClick={followLink}>Open conversation</a>}
      <button type="button" onClick={close}>Back to rollouts</button></div>
    {result.error && <p className="missing-line" role="alert">{result.error}</p>}
    {result.pending && <p className="analysis-note" role="status">Reading the recorded token trace…</p>}
    {facts && <dl className="analysis-statistics">{facts.map(([name, value]) =>
      <div key={name}><dt>{name}</dt><dd>{display(value)}</dd></div>)}</dl>}
    {data?.status === 'not_recorded' && <Missing field="trainer logprobs and flagged token trace" producer={producer} />}
    {data?.status === 'not_flagged' && <p className="missing-line">This rollout has no flagged trace.</p>}
    {data?.status === 'out_of_range' && <p className="missing-line">No tokens in this page.</p>}
    {!!data?.flags?.length && <p className="analysis-note">Trace flags · {data.flags.map(label).join(', ')}</p>}
    {missingDecisions.length > 0 && <p className="analysis-note">
      {missingDecisions.join(', ')} unavailable for these tokens.
    </p>}
    {data?.tokens.length > 0 && <>
      <div className="analysis-table-scroll"><table className="analysis-table">
        <thead><tr>{TOKEN_FIELDS.map(([field, title]) => <th key={field}>{title}</th>)}</tr></thead>
        <tbody>{data.tokens.map((token) =>
          <tr key={token.token_index} className={token.token_index === record.first_nonfinite_token ? 'analysis-nonfinite' : undefined}>
            {TOKEN_FIELDS.map(([key]) => {
              const nonfinite = key === token.nonfinite_field || (key === 'nonfinite_field' && token.nonfinite_field);
              return <td key={key} className={nonfinite ? 'analysis-nonfinite-field' : undefined}>
                {display(token[key])}
              </td>;
            })}
          </tr>)}</tbody>
      </table></div>
      <div className="analysis-controls analysis-pages">
        <button disabled={!data.offset} onClick={() => setOffset(Math.max(0, data.offset - 120))}>Previous tokens</button>
        <button disabled={data.next == null} onClick={() => setOffset(data.next)}>Next tokens</button>
      </div>
    </>}
  </div>;
}

function Inspector({ read, base, selected, close, run, date, commit, followLink, producer }) {
  const [rollout, setRollout] = useState(selected.rollout ?? null);
  const [offset, setOffset] = useState(0);
  const [drillScope, setDrillScope] = useState({});
  const query = paramsFrom(base, { ...selected, ...drillScope, offset, sort: null, descending: null, slice: null, rollout: null });
  const result = useRead(read, READ_PATH + '/rollouts', rollout ? '' : query.toString());
  const { data } = result;
  const rows = data?.rows ?? [];
  const stageEvidence = selected.loss_stage || selected.missing_record != null;
  const labelledBy = 'analysis-inspector-title';
  function drill(patch) {
    setOffset(0);
    setDrillScope((current) => ({ ...current, ...patch }));
  }
  const families = data?.families ?? [];
  const sources = data?.sources ?? [];
  return <aside className="inspector analysis-inspector" aria-labelledby={labelledBy}>
    <div className="pane-heading"><h2 id={labelledBy}>Which rollouts match this selection?</h2>
      {selected.step != null && <span>Step {selected.step}</span>}
      {selected.loss_stage && <span>{stageName(selected.loss_stage)}</span>}
      {selected.missing_record && <span>Missing records</span>}
      <button className="fold-button" type="button" onClick={close}>Close</button>
    </div>
    <div className="inspect-card">
      <SectionReadout guide="Open a rollout to see its outcome, timing and any recorded token trace."
        takeaway={rollout ? `Showing rollout ${rollout.rollout_id}.` : data ? `${display(data.total)} rollouts match these filters.` : null} />
      {selected.slice && <SliceDetails slice={selected.slice} />}
      {rollout ? <TokenInspector key={rollout.rollout_id} read={read} base={paramsFrom(base, { offset: null })}
        row={rollout} commit={commit} run={run} date={date} followLink={followLink} close={() => setRollout(null)} producer={producer} />
        : <>
          <div className="analysis-controls">
            {selected.group_value_filter && <span>{label(selected.group_by)} · {groupLabel(selected.group_value_filter)}</span>}
            {selected.consumed && <span>Consumed groups</span>}
            {Object.keys(drillScope).length > 0 && <button onClick={() => { setOffset(0); setDrillScope({}); }}>Clear drill filters</button>}
          </div>
          {families.length > 0 && <div className="analysis-controls" aria-label="Consumed groups by family">
            {families.map(({ family, groups }) => <button key={family ?? ''} onClick={() => drill({ selected_family: family, missing_family: family == null })}>
              {groupLabel(family)} · {display(groups)} groups</button>)}
          </div>}
          {sources.length > 0 && <div className="analysis-controls" aria-label="Sources in this family">
            {sources.map(({ source, count }) => <button key={source ?? ''} title={source ?? undefined}
              onClick={() => drill({ source, missing_source: source == null })}>{groupLabel(source)} · {display(count)}</button>)}
          </div>}
          {result.error && <p className="missing-line" role="alert">{result.error}</p>}
          {result.pending && <p className="analysis-note" role="status">Finding matching rollouts…</p>}
          {!!rows.length && <div className="analysis-table-scroll"><table className="analysis-table">
            <thead><tr>{['Task', 'Group', 'Rollout', 'Fate', ...(stageEvidence ? ['Stage evidence'] : []),
              'Reward', 'Response tokens', 'Attempt elapsed (s)'].map((name) =>
              <th key={name}>{name}</th>)}</tr></thead>
            <tbody>{rows.map((row) => <tr key={row.attempt_id + '/' + row.rollout_id}>
              <td><button className="analysis-text-button" disabled={!row.task_id} onClick={() => drill({ selected_task: row.task_id })}>{row.task_id ?? '—'}</button></td>
              <td><button className="analysis-text-button" disabled={!row.group_id} onClick={() => drill({ selected_group: row.group_id, selected_attempt: row.attempt_id })}>{row.group_id ?? '—'}</button></td>
              <td><button className="analysis-text-button" onClick={() => setRollout(row)}>{row.rollout_id}</button></td>
              <td>{label(row.fate_reason ?? row.fate)}</td>
              {stageEvidence && <td>{lossReason(row.loss_evidence)}</td>}
              <td>{display(row.reward_raw)}</td>
              <td>{display(row.response_tokens)}</td><td>{display(row.elapsed_seconds)}</td>
            </tr>)}</tbody>
          </table></div>}
          <Pages total={data?.total ?? 0} offset={offset} limit={PAGE} change={setOffset} />
        </>}
    </div>
  </aside>;
}

function Scatter({ read, base, inspect }) {
  const [offset, setOffset] = useState(0);
  const query = paramsFrom(base, { scatter: true, offset, limit: 180 });
  const { data } = useRead(read, READ_PATH + '/rollouts', query.toString());
  const series = useMemo(() => [{
    type: 'scatter', name: 'Rollouts', data: (data?.rows ?? [])
      .filter((row) => typeof row.log_ratio_abs_max === 'number')
      .map((row) => ({ value: [row.lag, row.log_ratio_abs_max], rollout: row })),
  }], [data]);
  return <>
    <Chart title="Per-rollout lag versus maximum absolute log ratio" x="Lag" y="|log ratio| max" series={series}
      select={({ data }) => inspect({ rollout: data.rollout })} />
    <div className="analysis-controls">
      <button onClick={() => inspect({ scatter: true })}>Inspect recorded rollouts</button>
      <Pages total={data?.total ?? 0} offset={offset} limit={180} change={setOffset} />
    </div>
  </>;
}

export default function Analysis({ run, window, date, search, navigate, followLink, read, TimeBar }) {
  const [filter, setFilter] = useState(() => initialFilters(search));
  const [range, setRange] = useState(null);
  const [held, hold] = useState(null);
  const [paused, setPaused] = useState(false);
  const [revision, refresh] = useState(0);
  const [selected, select] = useState(null);
  const [showFates, setShowFates] = useState(false);
  const [bars, setBars] = useState(barCount);
  useEffect(() => {
    const resize = () => setBars(barCount());
    globalThis.addEventListener('resize', resize);
    return () => globalThis.removeEventListener('resize', resize);
  }, []);
  const archivePin = new URLSearchParams(search).get('commit_id');
  const lookup = useMemo(() => paramsFrom('', { run: run.id, date, commit_id: archivePin }), [run.id, date, archivePin]);
  const query = paramsFrom(lookup, {
    source: filter.source, family: filter.family, first: filter.first, last: filter.last, stop_offset: filter.stop_offset, bar_count: bars,
    ...(range ? { start_ms: range.from, end_ms: range.to } : {}),
  });
  const result = useRead(read, READ_PATH, query.toString(), revision, true);
  const data = result.data;
  const commit = data?.commit_id;
  const defaultSlices = ['group_by', 'sort', 'descending', 'offset'].every((key) => filter[key] === FILTER[key]);
  const sliceBase = data ? paramsFrom(query, { revision: data.revision, stop_offset: null, bar_count: null }).toString() : '';
  const [readSlices, sliceCache] = useSliceReader(read, sliceBase, !result.pending && !result.error);
  const sliceQuery = !defaultSlices && data ? sliceParams(sliceBase, filter) : '';
  const cachedSlice = sliceCache.get(sliceQuery)?.data;
  const slices = useRead(readSlices, READ_PATH + '/slices', cachedSlice ? '' : sliceQuery);
  const waits = useDeferredValue(data?.waits ?? NO_WAITS);
  const loaded = data?.window ? { from: data.window[0], to: data.window[1] } : window;
  const selection = range && range.from >= loaded.from && range.to <= loaded.to ? range : held ?? loaded;
  const steps = (range && data?.selection_steps) || data?.available_steps;
  const domain = useMemo(() => [Number(steps?.[0] ?? 0) - .5, Number(steps?.[1] ?? 1) + .5], [steps]);
  const stepDomain = useMemo(() => [filter.first === '' ? domain[0] : Number(filter.first) - .5,
    filter.last === '' ? domain[1] : Number(filter.last) + .5], [filter.first, filter.last, domain]);
  usePoll(!paused && run.end_ms == null ? run.id : null, 60_000, async () => refresh((value) => value + 1));
  const inspectorBase = paramsFrom(query, { stop_offset: null, bar_count: null, commit_id: commit, revision: data?.revision }).toString();
  useEffect(() => {
    function restore() {
      setFilter(initialFilters(globalThis.location.search));
      select(null);
    }
    globalThis.addEventListener('popstate', restore);
    return () => globalThis.removeEventListener('popstate', restore);
  }, []);

  function change(patch) {
    const next = { ...filter, ...patch };
    if ('first' in patch || 'last' in patch || 'source' in patch || 'family' in patch) next.stop_offset = 0;
    setFilter(next);
    const params = paramsFrom(search, Object.fromEntries(['source', 'family', 'first', 'last', 'group_by'].map((key) =>
      ['a_' + key, next[key] === FILTER[key] ? null : next[key]])));
    if ('?' + params !== search) startTransition(() => navigate('?' + params));
  }

  const inspect = useCallback((opts) => {
    if (result.pending || result.error) return;
    select({ opts, base: inspectorBase, commit });
    requestAnimationFrame(() => document.getElementById('analysis-inspector-title')?.scrollIntoView({ block: 'nearest' }));
  }, [commit, inspectorBase, result.error, result.pending]);
  const scatter = useMemo(() => data?.scatter_available ? <Scatter read={read} base={inspectorBase}
    inspect={inspect} /> : null, [data?.scatter_available, read, inspectorBase, inspect]);

  return <main className="dashboard analysis-dashboard">
    <LiveStatus ended={run.end_ms != null} paused={paused} latest={selection.to - 1} checked={data?.captured_at
      ? Date.parse(data.captured_at) : null} refreshing={result.pending} error={result.error}
      onPause={() => { hold(selection); setPaused(true); }}
      onResume={run.end_ms == null ? () => { setPaused(false); hold(null); setRange(null); refresh((value) => value + 1); } : null} />
    <TimeBar loaded={loaded} range={selection} setRange={(next) => { setRange(next); setPaused(true); }}
      cursor={null} waits={waits} origin={loaded.from} hasRunStart={run.start_ms === loaded.from}
      reset={() => { hold(null); setRange(null); }} />
    <div className="analysis-overview">
      <div className="pane-heading"><h1>Analysis</h1>
        <div className="analysis-controls">
          {data?.captured_at && <span className="analysis-note">Captured {utc(Date.parse(data.captured_at))}</span>}
          <button type="button" onClick={() => refresh((value) => value + 1)}>Check latest</button>
        </div>
      </div>
      <div className="analysis-controls analysis-filters">
        <label>First step <input type="number" min="0" value={filter.first} placeholder={data?.available_steps?.[0]}
          onChange={(event) => change({ first: event.target.value, offset: 0 })} /></label>
        <label>Last step <input type="number" min="0" value={filter.last} placeholder={data?.available_steps?.[1]}
          onChange={(event) => change({ last: event.target.value, offset: 0 })} /></label>
        {[['source', 'Source', data?.sources], ['family', 'Family', data?.families]].map(([key, title, values]) =>
          <label key={key}>{title}<select aria-label={title}
            value={(key === 'source' && data?.source_aliases?.[filter.source]) || filter[key]}
            onChange={(event) => change({ [key]: event.target.value, offset: 0 })}>
            <option value="">All</option>{(values ?? []).map((value) => <option key={value}>{value}</option>)}
          </select></label>)}
      </div>
      {result.error && <p className="missing-line" role="alert">{result.error}</p>}
      {result.pending && !data && <p className="analysis-note" role="status">Loading run analysis…</p>}
      {data && <details className="analysis-details analysis-coverage"><summary>Coverage and sources</summary>
        {data.provenance.length > 0 && <p className="analysis-note">{data.provenance.join(' · ')}</p>}
        {Object.entries(data.source_aliases ?? {}).map(([alias, source]) => <p className="analysis-note" key={alias}>
          Archive label <code>{alias}</code> is grouped under <code>{source}</code>.
        </p>)}
        {data.notes.map((note) => <p className="analysis-note" key={note}>{note}</p>)}
        {data.missing_times > 0 && <p className="analysis-note">{display(data.missing_times)} rollouts have no archive time.</p>}
      </details>}
      {selected && <Inspector key={JSON.stringify(selected)} read={read} base={selected.base} selected={selected.opts}
        close={() => select(null)} run={run.id} date={date} commit={selected.commit} followLink={followLink} producer={data?.producer} />}
      {data && <div className="analysis-grid">
        <Findings data={data} inspect={inspect} change={change} />
        <StageFunnel data={data} inspect={inspect} domain={stepDomain} />
        <details className="analysis-details analysis-recorded-fates" onToggle={(event) => setShowFates(event.currentTarget.open)}>
          <summary>Recorded fates by lease step</summary>
          {showFates && <Waterfall data={data} inspect={inspect} domain={stepDomain} />}
        </details>
        <Health data={data} inspect={inspect} domain={stepDomain} />
        <DeferredPanel panel="analysis-slices">
          <Slices slices={defaultSlices ? data.slices : cachedSlice ?? slices.data} pending={!cachedSlice && !defaultSlices && slices.pending}
            error={!defaultSlices && slices.error} filter={filter} change={change} inspect={inspect} />
        </DeferredPanel>
        <DeferredPanel panel="analysis-mismatch" placeholder={700}>
          <Mismatch data={data} inspect={inspect} domain={stepDomain} scatter={scatter} />
        </DeferredPanel>
        <DeferredPanel panel="analysis-stops" placeholder={850}>
          <Stops data={data} inspect={inspect} domain={stepDomain} offset={filter.stop_offset} page={(stop_offset) => change({ stop_offset })} />
        </DeferredPanel>
      </div>}
    </div>
  </main>;
}
