import { startTransition, useCallback, useDeferredValue, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { LiveStatus, usePoll } from '../Live.jsx';
import { attemptLink } from '../rolloutLinks.js';
import { Chart, DeferredPanel, display, groupLabel, label, SectionReadout } from './Chart.jsx';
import { Health, Mismatch, Pages, SliceDetails, Slices, Stops } from './Panels.jsx';
import { Findings } from './Findings.jsx';
import { revealEvidence, RunHealth } from './RunHealth.jsx';
import { StageFunnel } from './StageFunnel.jsx';
import { count, lossReason, share, stageName } from './findingLabels.js';
import { barCountForWidth } from './barGeometry.js';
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
const CLOCK = new Intl.DateTimeFormat(undefined, { timeStyle: 'medium' });
const HOURS = new Intl.NumberFormat('en-US', { maximumSignificantDigits: 3 });

function initialFilters(search) {
  const params = new URLSearchParams(search);
  return { ...FILTER, ...Object.fromEntries(['source', 'family', 'first', 'last', 'group_by']
    .filter((name) => params.has('a_' + name)).map((name) => [name, params.get('a_' + name)])) };
}

function useRead(read, path, query, revision = 0, keepPrevious = false) {
  const [state, setState] = useState({});
  const [attempt, retry] = useState(0);
  const key = path + '?' + query;
  useLayoutEffect(() => {
    if (!query) return;
    const controller = new AbortController();
    read(path, query, { signal: controller.signal }).then((data) => {
      if (controller.signal.aborted) return;
      const show = () => setState({ data, key, revision, query, attempt });
      if (path === READ_PATH) show();
      else startTransition(show);
    }).catch((error) => {
      if (!controller.signal.aborted) setState((last) => ({
        data: keepPrevious ? last.data : null, error: error.message, key, revision, query: keepPrevious ? last.query : null, attempt,
      }));
    });
    return () => controller.abort();
  }, [read, key, revision, keepPrevious, attempt]);
  return { data: state.key === key || keepPrevious ? state.data : null, error: state.key === key ? state.error : null,
    query: state.query, retry: () => retry((value) => value + 1),
    pending: !!query && (state.key !== key || state.revision !== revision || state.attempt !== attempt) };
}

function paramsFrom(base, patch) {
  const query = new URLSearchParams(base);
  for (const [key, value] of Object.entries(patch)) {
    if (value === null || value === undefined || value === '') query.delete(key);
    else query.set(key, value);
  }
  return query;
}

function StepInput({ bound, value, steps, other, change }) {
  const isFirst = bound === 'first';
  const [minimum, maximum] = steps ?? [];
  const shown = value === '' ? (isFirst ? minimum : maximum) ?? '' : value;
  const [draft, edit] = useState(null);
  const apply = useCallback(() => {
    if (draft == null) return;
    const step = Number(draft);
    const otherStep = Number(other);
    if (draft === '' || (Number.isInteger(step) && step >= minimum && step <= maximum &&
        (other === '' || (isFirst ? step <= otherStep : step >= otherStep)))) {
      if (String(shown) !== draft) change({ [bound]: draft, offset: 0 });
    }
    edit(null);
  }, [bound, change, draft, isFirst, maximum, minimum, other, shown]);
  useEffect(() => {
    if (draft == null) return;
    const timer = setTimeout(apply, 400);
    return () => clearTimeout(timer);
  }, [apply, draft]);
  return <label>{isFirst ? 'First step' : 'Last step'} <input type="number" step="1" min={minimum} max={maximum}
    value={draft ?? shown} onChange={(event) => {
      const next = event.target.value;
      if (next === '' && value !== '' && draft == null && event.nativeEvent.inputType?.startsWith('delete')) {
        change({ [bound]: '', offset: 0 });
      } else edit(next);
    }} onBlur={apply}
    onKeyDown={(event) => { if (event.key === 'Enter') apply(); }} /></label>;
}

function sliceParams(base, { group_by, sort, descending, offset }) {
  return paramsFrom(base, { group_by, sort, descending, offset }).toString();
}

function isRunScope(base) {
  const scope = new URLSearchParams(base);
  return !['first', 'last', 'source', 'family', 'start_ms', 'end_ms'].some((key) => scope.has(key));
}

function SlicePanel({ read, base, data, filter, change, inspect }) {
  const query = sliceParams(base, filter);
  const result = useRead(read, READ_PATH + '/slices', query);
  useEffect(() => {
    if (result.pending || result.error || query !== sliceParams(base, FILTER) || !isRunScope(base)) return;
    const controller = new AbortController();
    const timer = setTimeout(async () => {
      for (const group_by of ['source', 'reason', 'task']) {
        if (controller.signal.aborted) break;
        try {
          await read(READ_PATH + '/slices', sliceParams(base, { ...FILTER, group_by }), { signal: controller.signal });
        } catch {
          break;
        }
      }
    }, 350);
    return () => { clearTimeout(timer); controller.abort(); };
  }, [base, query, read, result.error, result.pending]);
  const baseline = Object.values(data.run_stage_rates).reduce((sum, value) => sum + value, 0);
  return <Slices slices={result.data} pending={result.pending} error={result.error}
    filter={filter} change={change} inspect={inspect} baseline={baseline} />;
}

function StopPanel({ read, base, data, inspect, offset, page }) {
  const element = useRef(null);
  const [bars, setBars] = useState(null);
  useLayoutEffect(() => {
    let timer;
    const observer = new ResizeObserver(([entry]) => {
      const count = barCountForWidth(entry.contentRect.width);
      clearTimeout(timer);
      setBars((previous) => previous ?? count);
      timer = setTimeout(() => setBars(count), 180);
    });
    observer.observe(element.current);
    return () => { observer.disconnect(); clearTimeout(timer); };
  }, []);
  const query = bars == null ? null : paramsFrom(base, { bar_count: bars, stop_offset: offset }).toString();
  const result = useRead(read, READ_PATH + '/stops', query, 0, true);
  return <div ref={element}>
    {result.data ? <Stops data={data} stops={result.data} inspect={inspect} offset={offset} page={page} />
      : <p role="status" className="analysis-note">{result.error ? 'Could not read stop reasons.' : 'Loading stop reasons…'}</p>}
  </div>;
}

function Optimizer({ read, base, data, inspect, domain, evidence, setEvidence }) {
  const lagSelection = useMemo(() => {
    const scope = new URLSearchParams(base);
    return Object.fromEntries(['first', 'last', 'start_ms', 'end_ms']
      .map((key) => [key, scope.has(key) ? Number(scope.get(key)) : null]));
  }, [base]);
  const query = paramsFrom(base, { first: null, last: null, start_ms: null, end_ms: null, source: null, family: null }).toString();
  const result = useRead(read, READ_PATH + '/trainer', query);
  useLayoutEffect(() => {
    if (evidence && revealEvidence(evidence)) setEvidence(null);
  }, [evidence, result.data, result.error, setEvidence]);
  const signals = result.data ? { ...result.data, boundaries: data.boundaries,
    lagWindow: data.findings.window, scatter_available: data.scatter_available, producer: data.producer } : null;
  const drill = useCallback((options) => inspect({ ...options, runWide: true }), [inspect]);
  const scatter = useMemo(() => data.scatter_available ? <Scatter read={read} base={query} inspect={drill} /> : null,
    [data.scatter_available, read, query, drill]);
  return <section id="analysis-optimizer" className="analysis-optimizer" aria-label="Optimizer update">
    <Health data={signals ?? { updates: data.optimizer, boundaries: data.boundaries }} inspect={drill} domain={domain} />
    {signals ? <Mismatch data={signals} inspect={drill} domain={domain} scatter={scatter} lagSelection={lagSelection} />
      : <p id={result.error ? 'analysis-mismatch' : undefined} className="analysis-note" role="status">
        {result.error ? 'Could not read lag and mismatch.' : 'Loading lag and mismatch…'}</p>}
  </section>;
}

function ReadError({ result, children }) {
  return result.error && <div className="analysis-controls" role="alert"><span>{children}</span>
    <button type="button" onClick={result.retry}>Retry</button></div>;
}

function rolloutLink(run, date, commit, row) {
  return attemptLink('?' + paramsFrom('', { run: row.archive_run ?? run, date: row.archive_run ? null : date,
    view: 'rollouts' }), row, row.archive_commit_id ?? commit);
}

function TokenInspector({ read, base, row, commit, run, date, followLink, close }) {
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
  ].filter(([, value]) => value != null);
  const missingDecisions = data?.status === 'available'
    ? TOKEN_FIELDS.filter(([key]) => CORRECTION_FIELDS.has(key) && data.tokens.every((token) => token[key] == null))
      .map(([, title]) => title)
    : [];
  return <div className="analysis-trace">
    <div className="analysis-controls"><h3>Rollout {row.rollout_id.slice(0, 8)}</h3><CopyID value={row.rollout_id} />
      {(commit || row.archive_commit_id) && <a className="analysis-primary" href={rolloutLink(run, date, commit, row)} onClick={followLink}>Open conversation</a>}
      <button type="button" onClick={close}>Back to rollouts</button></div>
    <ReadError result={result}>Could not read the token trace.</ReadError>
    {result.pending && <p className="analysis-note" role="status">Reading the recorded token trace…</p>}
    {!!facts?.length && <dl className="analysis-statistics">{facts.map(([name, value]) =>
      <div key={name}><dt>{name}</dt><dd>{display(value)}</dd></div>)}</dl>}
    {data?.status === 'not_recorded' && <p className="analysis-note">This run’s archive contains rollout records and has no token trace table.</p>}
    {data?.status === 'not_flagged' && <p className="analysis-note">The archive stores traces for flagged or sampled rollouts, and this rollout has no trace.</p>}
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

function CopyID({ value, icon }) {
  const [status, setStatus] = useState(null);
  async function copy(event) {
    const parent = event.currentTarget.parentElement;
    try {
      if (!navigator.clipboard) throw new Error('Clipboard unavailable');
      await navigator.clipboard.writeText(value);
    } catch {
      const input = document.createElement('textarea');
      input.value = value;
      input.style.position = 'fixed';
      input.style.opacity = '0';
      parent.appendChild(input);
      input.select();
      const copied = document.execCommand('copy');
      input.remove();
      if (!copied) { setStatus(value); return; }
    }
    setStatus('Copied');
  }
  return <button type="button" onClick={copy} className="analysis-copy" aria-label={status ?? 'Copy ID'} title={value}>
    {status ?? (icon ? '⧉' : 'Copy ID')}</button>;
}

function Inspector({ read, base, selected, close, run, date, commit, followLink, opener, steps }) {
  const [rollout, setRollout] = useState(selected.rollout ?? null);
  const [offset, setOffset] = useState(0);
  const [drillScope, setDrillScope] = useState({});
  const modal = useRef(null);
  useEffect(() => {
    const dialog = modal.current;
    dialog.showModal();
    return () => { dialog.close(); opener?.focus({ preventScroll: true }); };
  }, [opener]);
  const query = paramsFrom(base, { ...selected, ...drillScope, offset, sort: null, descending: null, slice: null, rollout: null, runWide: null });
  const result = useRead(read, READ_PATH + '/rollouts', rollout ? '' : query.toString());
  const { data } = result;
  const rows = data?.rows ?? [];
  function drill(patch) {
    setOffset(0);
    setDrillScope((current) => ({ ...current, ...patch }));
  }
  const families = data?.families ?? [];
  const sources = data?.sources ?? [];
  const chips = [
    ['loss_stage', stageName(query.get('loss_stage'))],
    ['loss_reasons', query.get('loss_reasons')?.split(',').map(lossReason).join(', ')],
    ['source', query.has('source') ? groupLabel(query.get('source')) : null],
    ['family', query.has('family') ? groupLabel(query.get('family')) : null],
    ['missing_record', query.get('missing_record') === 'true' ? 'Missing records' : null],
    ['step', query.has('step') ? `Step ${query.get('step')}` : null],
    ['first', query.has('first') ? `From ${query.get('first')}` : null],
    ['last', query.has('last') ? `Through ${query.get('last')}` : null],
    ['drill_first', query.has('drill_first') ? `From ${query.get('drill_first')}` : null],
    ['drill_last', query.has('drill_last') ? `Through ${query.get('drill_last')}` : null],
    ['start_ms', query.has('start_ms') || query.has('end_ms') ? 'Time window' : null],
    ['stop_category', query.has('stop_category') ? lossReason(query.get('stop_category')) : null],
    ['timeout', query.has('timeout') ? lossReason(query.get('timeout')) : null],
    ['group_value_filter', query.has('group_value_filter') ? groupLabel(query.get('group_value_filter')) : null],
    ['selected_task', query.get('selected_task')],
    ['selected_group', query.get('selected_group')?.slice(0, 8)],
    ['selected_family', query.has('selected_family') ? groupLabel(query.get('selected_family')) : null],
    ['consumed', query.get('consumed') === 'true' ? 'Consumed groups' : null],
  ].filter(([, text]) => text);
  const headingSteps = steps && (query.get('step') ?? `${query.get('first') ?? steps[0]}–${query.get('last') ?? steps[1]}`);
  function removeChip(key) {
    setRollout(null);
    drill(key === 'start_ms' ? { start_ms: null, end_ms: null }
      : key === 'selected_group' ? { selected_group: null, selected_attempt: null } : { [key]: null });
  }
  return <dialog ref={modal} className="analysis-inspector" aria-labelledby="analysis-inspector-title"
    onCancel={(event) => { event.preventDefault(); close(); }}>
    <div className="pane-heading"><h2 id="analysis-inspector-title">Which rollouts match this selection?</h2>
      <button className="fold-button" type="button" onClick={close}>Close</button>
    </div>
    <div className="inspect-card">
      {chips.length > 0 && <div className="analysis-chips" aria-label="Inspector filters">{chips.map(([key, text]) =>
        <button type="button" key={key} aria-label={`Remove ${text}`} onClick={() => removeChip(key)}>{text} ×</button>)}</div>}
      <SectionReadout guide="Open a rollout to see its outcome, timing and any recorded token trace."
        takeaway={rollout ? `Showing rollout ${rollout.rollout_id.slice(0, 8)}.` : data ? `${count(data.total)} rollouts match these filters.` : null} />
      {headingSteps && <p className="analysis-note">{query.get('consumed') === 'true' ? 'Optimizer' : 'Lease'} steps {headingSteps}</p>}
      {selected.slice && <SliceDetails slice={selected.slice} />}
      {rollout ? <TokenInspector key={rollout.rollout_id} read={read} base={paramsFrom(base, { offset: null })}
        row={rollout} commit={commit} run={run} date={date} followLink={followLink} close={() => setRollout(null)} />
        : <>
          {families.length > 0 && <div className="analysis-controls" aria-label="Consumed groups by family">
            {families.map(({ family, groups }) => <button className="analysis-filter-button" key={family ?? ''}
              onClick={() => drill({ selected_family: family, missing_family: family == null })}>{groupLabel(family)} · {count(groups)} groups</button>)}
          </div>}
          {sources.length > 0 && <div className="analysis-controls" aria-label="Sources in this family">
            {sources.map(({ source, count: total }) => <button className="analysis-filter-button" key={source ?? ''} title={source ?? undefined}
              onClick={() => drill({ source, missing_source: source == null })}>{groupLabel(source)} · {count(total)}</button>)}
          </div>}
          <ReadError result={result}>Could not read matching rollouts.</ReadError>
          {result.pending && <p className="analysis-note" role="status">Finding matching rollouts…</p>}
          {!!rows.length && <div className="analysis-table-scroll"><table className="analysis-table">
            <thead><tr><th>Task</th><th>Group</th><th>Rollout</th><th>Stage evidence</th><th>Reward</th><th>Response tokens</th><th>Rollout hours</th></tr></thead>
            <tbody>{rows.map((row) => <tr key={row.attempt_id + '/' + row.rollout_id}>
              <td data-label="Task"><button className="analysis-filter-button" disabled={!row.task_id} onClick={() => drill({ selected_task: row.task_id })}>{row.task_id ?? '—'}</button></td>
              <td data-label="Group"><button className="analysis-filter-button" disabled={!row.group_id} title={row.group_id}
                onClick={() => drill({ selected_group: row.group_id, selected_attempt: row.attempt_id })}>{row.group_id?.slice(0, 8) ?? '—'}</button>
                {row.group_id && <> <CopyID value={row.group_id} icon /></>}</td>
              <td data-label="Rollout"><button className="analysis-text-button" title={row.rollout_id} onClick={() => setRollout(row)}>{row.rollout_id.slice(0, 8)}</button> <CopyID value={row.rollout_id} icon /></td>
              <td data-label="Stage evidence">{stageName(row.stage)}{row.stage !== row.loss_evidence && ` · ${lossReason(row.loss_evidence)}`}</td>
              <td data-label="Reward">{display(row.reward_raw)}</td><td data-label="Response tokens">{display(row.response_tokens)}</td>
              <td data-label="Rollout hours">{row.elapsed_seconds == null ? '—' : HOURS.format(row.elapsed_seconds / 3600)}</td>
            </tr>)}</tbody>
          </table></div>}
          <Pages total={data?.total ?? 0} offset={offset} limit={PAGE} change={setOffset} />
        </>}
    </div>
  </dialog>;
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
  const [evidence, setEvidence] = useState(null);
  const archivePin = new URLSearchParams(search).get('commit_id');
  const lookup = useMemo(() => paramsFrom('', { run: run.id, date, commit_id: archivePin }), [run.id, date, archivePin]);
  const query = paramsFrom(lookup, {
    source: filter.source, family: filter.family, first: filter.first, last: filter.last,
    ...(range ? { start_ms: range.from, end_ms: range.to } : {}),
  });
  const result = useRead(read, READ_PATH, query.toString(), revision, true);
  const data = result.data;
  const commit = data?.commit_id;
  const detailBase = useMemo(() => data ? paramsFrom(result.query, { revision: data.revision, commit_id: commit }).toString() : '',
    [result.query, data, commit]);
  const defaultSlices = detailBase && isRunScope(detailBase) &&
    sliceParams(detailBase, filter) === sliceParams(detailBase, FILTER) ? sliceParams(detailBase, FILTER) : '';
  useEffect(() => {
    if (!defaultSlices) return;
    const controller = new AbortController();
    let timer;
    const frame = requestAnimationFrame(() => {
      timer = setTimeout(() => {
        if (!document.getElementById('analysis-slices-heading')) {
          read(READ_PATH + '/slices', defaultSlices, { signal: controller.signal }).catch(() => {});
        }
      }, 350);
    });
    return () => { cancelAnimationFrame(frame); clearTimeout(timer); controller.abort(); };
  }, [defaultSlices, read]);
  const waits = useDeferredValue(data?.waits ?? NO_WAITS);
  const loaded = data?.window ? { from: data.window[0], to: data.window[1] } : window;
  const selection = range && range.from >= loaded.from && range.to <= loaded.to ? range : held ?? loaded;
  const steps = (range && data?.selection_steps) || data?.available_steps;
  const domain = useMemo(() => [Number(steps?.[0] ?? 0) - .5, Number(steps?.[1] ?? 1) + .5], [steps]);
  const stepDomain = useMemo(() => [filter.first === '' ? domain[0] : Number(filter.first) - .5,
    filter.last === '' ? domain[1] : Number(filter.last) + .5], [filter.first, filter.last, domain]);
  usePoll(!paused && run.end_ms == null ? run.id : null, 60_000, async () => refresh((value) => value + 1));
  useEffect(() => {
    function restore() {
      setFilter(initialFilters(globalThis.location.search));
      select(null);
    }
    globalThis.addEventListener('popstate', restore);
    return () => globalThis.removeEventListener('popstate', restore);
  }, []);

  const change = useCallback((patch) => {
    const next = { ...filter, ...patch };
    if ('first' in patch || 'last' in patch || 'source' in patch || 'family' in patch) next.stop_offset = 0;
    setFilter(next);
    const params = paramsFrom(search, Object.fromEntries(['source', 'family', 'first', 'last', 'group_by'].map((key) =>
      ['a_' + key, next[key] === FILTER[key] ? null : next[key]])));
    if ('?' + params !== search) startTransition(() => navigate('?' + params));
  }, [filter, search, navigate]);

  const page = useCallback((stop_offset) => change({ stop_offset }), [change]);
  const inspect = useCallback(({ runWide, ...opts }) => {
    if (result.pending || result.error) return;
    const base = runWide ? paramsFrom(detailBase, { first: null, last: null, start_ms: null, end_ms: null, source: null, family: null }).toString() : detailBase;
    select({ opts, base, commit, opener: document.activeElement });
  }, [commit, detailBase, result.error, result.pending]);
  const activeFilters = Object.entries({ first: filter.first && `From ${filter.first}`, last: filter.last && `Through ${filter.last}`,
    source: filter.source && groupLabel(data?.source_aliases?.[filter.source] ?? filter.source), family: filter.family && groupLabel(filter.family),
    time: range && 'Time window' }).filter(([, title]) => title);
  const resetTime = () => { hold(null); setRange(null); };
  const lengthAlert = data?.findings.length_stop.level;
  const showStops = (lengthAlert && lengthAlert !== 'ok') || ['total_turn_timeout', 'model_turn_timeout', 'tool_turn_timeout', 'attempt_timeout', 'sandbox_start_timeout', 'grader_timeout']
    .some((reason) => data?.findings.issues[reason] && data.findings.issues[reason].verdict.level !== 'ok');
  const runDomain = useMemo(() => [Number(data?.available_steps?.[0] ?? 0) - .5, Number(data?.available_steps?.[1] ?? 1) + .5], [data?.available_steps]);

  return <main className="dashboard analysis-dashboard">
    <LiveStatus ended={run.end_ms != null} paused={paused} latest={selection.to - 1} checked={data?.captured_at
      ? Date.parse(data.captured_at) : null} refreshing={result.pending} error={result.error}
      onPause={() => { hold(selection); setPaused(true); }}
      onResume={run.end_ms == null ? () => { setPaused(false); hold(null); setRange(null); refresh((value) => value + 1); } : null} />
    <div className="analysis-overview">
      <div className="analysis-scope" aria-label="Analysis scope">
        <div className="pane-heading"><h1>Analysis</h1>
          <div className="analysis-controls">
            {data?.captured_at && <span className="analysis-note">Captured {CLOCK.format(Date.parse(data.captured_at))}</span>}
            <button type="button" onClick={() => refresh((value) => value + 1)}>Check latest</button>
          </div>
        </div>
        <div className="analysis-controls analysis-filters">
          <StepInput bound="first" value={filter.first} steps={data?.available_steps} other={filter.last} change={change} />
          <StepInput bound="last" value={filter.last} steps={data?.available_steps} other={filter.first} change={change} />
          {[['source', 'Source', data?.sources], ['family', 'Family', data?.families]].map(([key, title, values]) =>
            <label key={key}>{title}<select aria-label={title}
              value={(key === 'source' && data?.source_aliases?.[filter.source]) || filter[key]}
              onChange={(event) => change({ [key]: event.target.value, offset: 0 })}>
              <option value="">All</option>{(values ?? []).map((value) => <option key={value} value={value} title={value}>{groupLabel(value)}</option>)}
            </select></label>)}
        </div>
        <details className="analysis-time-window"><summary>Time window</summary><TimeBar loaded={loaded} range={selection}
          setRange={(next) => { setRange(next); setPaused(true); }} cursor={null} waits={waits} origin={loaded.from}
          hasRunStart={run.start_ms === loaded.from} reset={resetTime} /></details>
        {activeFilters.length > 0 && <div className="analysis-chips" aria-label="Active filters">
          {activeFilters.map(([key, title]) => <button key={key} type="button" aria-label={`Remove ${title}`}
            onClick={() => key === 'time' ? resetTime() : change({ [key]: '', offset: 0 })}>{title} ×</button>)}
          <button type="button" onClick={() => { resetTime(); change({ source: '', family: '', first: '', last: '', offset: 0 }); }}>Clear</button>
        </div>}
      </div>
      <ReadError result={result}>Could not read run analysis.</ReadError>
      {result.pending && !data && <p className="analysis-note" role="status">Loading run analysis…</p>}
      {selected && <Inspector key={JSON.stringify(selected.opts)} read={read} base={selected.base} selected={selected.opts}
        close={() => select(null)} run={run.id} date={date} commit={selected.commit} followLink={followLink}
        opener={selected.opener} steps={data?.available_steps} />}
      {data && <div className="analysis-grid">
        <RunHealth data={data} jump={(target) => {
          setEvidence(target);
          document.getElementById('analysis-optimizer')?.scrollIntoView();
        }} />
        <Findings data={data} inspect={inspect} change={change} scope={filter} />
        <StageFunnel data={data} inspect={inspect} domain={stepDomain} />
        <DeferredPanel panel="analysis-optimizer" placeholder={570}>
          <Optimizer read={read} base={detailBase} data={data} inspect={inspect} domain={runDomain}
            evidence={evidence} setEvidence={setEvidence} />
        </DeferredPanel>
        <details id="analysis-stop-section" className="analysis-details" open={showStops || undefined}>
          <summary>Stop reasons and timeouts</summary>
          <DeferredPanel panel="analysis-stops" placeholder={680}>
            <StopPanel read={read} base={detailBase} data={data} inspect={inspect} offset={filter.stop_offset} page={page} />
          </DeferredPanel>
        </details>
        <DeferredPanel panel="analysis-slices">
          <SlicePanel read={read} base={detailBase} data={data} filter={filter} change={change} inspect={inspect} />
        </DeferredPanel>
        <details id="analysis-data-notes" className="analysis-details analysis-coverage"><summary>Data notes</summary>
          <SectionReadout guide="Check where records came from and which outcomes are missing."
            takeaway={`${count(data.findings.missing.rollouts)} rollouts (${share(data.findings.missing.rollouts, data.coverage.rollouts)}) lack stage evidence.`} />
          {data.provenance.length > 0 && <p>{data.provenance.join(' · ')}</p>}
          {Object.entries(data.source_aliases ?? {}).map(([alias, source]) => <p key={alias}>
            Archive label <code>{alias}</code> is grouped under <code>{source}</code>.</p>)}
          {data.notes.map((note) => <p key={note}>{note}</p>)}
          {!data.funnel.trainer_recorded && <p>Trainer-stage rollout outcomes are absent in this capture. <a href={data.producer}>Levanter rollout diagnostics</a></p>}
          {data.missing_times > 0 && <p>{display(data.missing_times)} rollouts have no archive time.</p>}
          <div className="analysis-controls">{data.findings.missing.reasons.map(({ stage, reason, rollouts }) =>
            <button key={reason} type="button" onClick={() => inspect({ loss_stage: stage, loss_reasons: reason, missing_record: true })}>
              {lossReason(reason)} · {count(rollouts)}</button>)}</div>
        </details>
      </div>}
    </div>
  </main>;
}
