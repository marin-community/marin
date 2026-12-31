import { lazy, Suspense, useEffect, useState } from 'react';
import { LiveStatus, usePoll } from './Live.jsx';
import { flexRender, getCoreRowModel, useReactTable } from '@tanstack/react-table';
import { ROLLOUT_COLUMNS, ROLLOUT_PAGE_SIZE, ROLLOUT_SEARCH_MAX_LENGTH, ROLLOUT_TASK_COLUMNS } from './contracts.js';
import { attemptLink, latestLink, listParams, matchesRolloutPage, rolloutRequest, taskLink, tasksLink } from './rolloutLinks.js';
import Conversation from './Conversation.jsx';
import './rollouts.css';

const RolloutTree = lazy(() => import('./RolloutTree.jsx'));
const pageSize = ROLLOUT_PAGE_SIZE;
const buildPollMs = 1500;
const number = new Intl.NumberFormat();
const reward = new Intl.NumberFormat(undefined, { maximumFractionDigits: 6 });
const utc = new Intl.DateTimeFormat(undefined, {
  timeZone: 'UTC', month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit', timeZoneName: 'short',
});
const formatters = { number: number.format, reward: reward.format, utc: utc.format };
const optionalColumns = ROLLOUT_COLUMNS.filter(({ optional }) => optional);
const emptyCell = '—';

function duration(seconds) {
  if (seconds < 1 && seconds > 0) return number.format(seconds * 1000) + ' ms';
  if (seconds < 60) return number.format(seconds) + ' s';
  const rounded = Math.round(seconds);
  return Math.floor(rounded / 60) + 'm ' + String(rounded % 60).padStart(2, '0') + 's';
}

const timingHint = 'Time from the first model call through the last, including gaps between turns and excluding final grading.';

function TaskName({ row }) {
  const text = row.task_id.replace(/([a-f0-9]{10})[a-f0-9]{50,}$/, '$1…');
  return <span title={row.task_id}>{text}
    {row.phase === 'eval' && <small className="rollout-eval">Eval · {row.evaluation ?? 'unnamed'}</small>}
  </span>;
}

function Outcome({ value, error }) {
  return <>
    <span className={'rollout-outcome ' + (value === 'graded' ? 'graded' : '')}>{value.replaceAll('_', ' ')}</span>
    {error && <span className="rollout-error-type">{error}</span>}
  </>;
}

function FailureCount({ row }) {
  const portion = row.failures / row.attempts;
  return <span className="rollout-failures">
    <span>{number.format(row.failures)} / {number.format(row.attempts)}</span>
    <span className="rollout-fraction"><span style={{ width: 100 * portion + '%' }} /></span>
    <small>{Math.round(100 * portion)}%</small>
    {row.submission_failures > 0 && <small className="rollout-invalid">
      {row.submission_failures} invalid submission{row.submission_failures === 1 ? '' : 's'}
    </small>}
  </span>;
}

function tableColumns(request, followLink, data) {
  const { location, term, ranking, task } = request;
  const fields = ranking ? ROLLOUT_TASK_COLUMNS : ROLLOUT_COLUMNS;
  const columns = fields.filter(({ id }) => {
    if (id === 'conversation_seconds') return data.has_timing;
    if (id === 'sample') return task !== null;
    if (id === 'task_id') return task === null;
    return true;
  }).map(({ id: key, label, format, optional }) => ({
    accessorKey: key,
    header: label,
    enableHiding: Boolean(optional),
    sortDescFirst: format !== 'text' && key !== 'sample',
    cell: ({ row: { original: row }, getValue }) => {
      const value = getValue();
      if (key === 'task_id') {
        const href = ranking ? taskLink(location, row, data.commit_id) : attemptLink(location, row, data.commit_id);
        return <a href={href} onClick={followLink}><TaskName row={row} /></a>;
      }
      if (key === 'sample') {
        return <a href={attemptLink(location, row, data.commit_id)} onClick={followLink}>
          Sample {value}{row.retry_index > 0 && <strong> · Retry {row.retry_index}</strong>}
        </a>;
      }
      if (key === 'failures') return <FailureCount row={row} />;
      if (key === 'outcome') return <Outcome value={value} error={row.error_type} />;
      if (key === 'step' && value != null) return (row.phase === 'eval' ? 'Eval ' : 'Policy ') + value;
      if (key === 'conversation_seconds' && value != null) {
        return <span title={timingHint}>{duration(value)}
          {ranking && row.measured < row.attempts && <small> · {row.measured} timed</small>}
        </span>;
      }
      return value == null ? emptyCell : formatters[format]?.(value) ?? value;
    },
  }));
  if (term && !ranking) columns.push({
    id: 'match', header: 'Text match', enableSorting: false, enableHiding: false,
    cell: ({ row }) => <a className="rollout-match" href={attemptLink(location, row.original, data.commit_id, row.original.match)}
      title="Open matching field" onClick={followLink}>{row.original.match.snippet}</a>,
  });
  return columns;
}

function RolloutTable({ data, request, navigate, followLink, columnVisibility, setColumnVisibility }) {
  const { sort, descending, page, term, task, ranking, keys, location } = request;
  const { rows, total } = data;
  const noun = ranking ? 'task' : 'attempt';
  const sorting = [{ id: sort, desc: descending }];
  const pagination = { pageIndex: page, pageSize };
  const table = useReactTable({
    data: rows,
    columns: tableColumns(request, followLink, data),
    getCoreRowModel: getCoreRowModel(),
    getRowId: (row) => ranking ? JSON.stringify([row.task_id, row.phase, row.evaluation])
      : JSON.stringify([row.attempt_id, row.rollout_id]),
    manualPagination: true,
    manualSorting: true,
    rowCount: total,
    enableMultiSort: false,
    enableSortingRemoval: false,
    state: { sorting, pagination, columnVisibility },
    onColumnVisibilityChange: setColumnVisibility,
    onSortingChange: (update) => {
      const [next] = update(sorting);
      const params = listParams(location);
      params.set(keys.sort, next.id);
      params.set(keys.order, next.desc ? 'desc' : 'asc');
      params.delete(keys.page);
      navigate('?' + params);
    },
    onPaginationChange: (update) => {
      const params = listParams(location);
      params.set(keys.page, update(pagination).pageIndex + 1);
      navigate('?' + params);
    },
  });
  return <>
    <div className="rollout-table-controls">
      <p aria-live="polite">{number.format(total)} {term ? 'matching ' : ''}{noun}{total === 1 ? '' : 's'}</p>
      {ranking && <p>Failures include errors, invalid tasks and invalid submissions. A zero reward alone is valid.</p>}
      {task !== null && <p>Retries share the original sample number.</p>}
      {!ranking && <details className="rollout-column-picker">
        <summary>Columns</summary>
        <fieldset aria-label="Additional columns">
          {table.getAllLeafColumns().filter((column) => column.getCanHide()).map((column) =>
            <label key={column.id}>
              <input type="checkbox" checked={column.getIsVisible()} onChange={column.getToggleVisibilityHandler()} />
              {column.columnDef.header}
            </label>)}
        </fieldset>
      </details>}
    </div>
    {(data.has_timing || ranking) && <p className="rollout-timing-note">
      {data.has_timing ? timingHint + ' A dash means no time was recorded.' : 'This snapshot has no conversation times.'}
    </p>}
    <div className="rollout-table-scroll" tabIndex={0} aria-label={ranking ? 'Tasks' : 'Rollout attempts'}>
      <table className="rollout-table">
        <thead>{table.getHeaderGroups().map((group) => <tr key={group.id}>
          {group.headers.map((header) => {
            const order = header.column.getIsSorted();
            const label = flexRender(header.column.columnDef.header, header.getContext());
            return <th key={header.id} scope="col" aria-sort={order ? (order === 'desc' ? 'descending' : 'ascending') : undefined}>
              {header.column.getCanSort()
                ? <button type="button" onClick={header.column.getToggleSortingHandler()}>
                  {label} <span aria-hidden="true">{order === 'desc' ? '↓' : order === 'asc' ? '↑' : '↕'}</span>
                </button>
                : label}
            </th>;
          })}
        </tr>)}</thead>
        <tbody>{table.getRowModel().rows.map((row) => <tr key={row.id}>
          {row.getVisibleCells().map((cell) =>
            <td key={cell.id} className={'rollout-cell-' + cell.column.id}>
              {/* Keep the link mounted when focus pauses live updates before the click. */}
              {cell.column.columnDef.cell(cell.getContext())}
            </td>)}
        </tr>)}</tbody>
      </table>
    </div>
    <div className="rollout-pagination">
      <span>{number.format(page * pageSize + 1)}–{number.format(Math.min(total, (page + 1) * pageSize))}
        {' of ' + number.format(total)}</span>
      <button type="button" disabled={!table.getCanPreviousPage()} onClick={() => table.previousPage()}>Previous</button>
      <button type="button" disabled={!table.getCanNextPage()} onClick={() => table.nextPage()}>Next</button>
    </div>
  </>;
}

function RolloutDetail({ data: { record, counts, commit_id: commit, conversation_seconds: seconds }, request, followLink }) {
  const [copyStatus, setCopyStatus] = useState('');
  const { attempt, conversations } = record;
  const { field, location, task } = request;
  const decodeQuery = new URLSearchParams(request.query);
  decodeQuery.set('commit_id', commit);
  decodeQuery.delete('rollout');
  const raw = field || location.has('raw');
  const toggle = new URLSearchParams(location);
  toggle.delete('field');
  if (raw) toggle.delete('raw');
  else toggle.set('raw', '1');
  const step = attempt.phase === 'eval' ? attempt.evaluation_step : attempt.policy_step;
  return <>
    <div className="rollout-detail-actions">
      <a href={'?' + listParams(location)} onClick={followLink}>← {task !== null ? 'Back to attempts' : 'Back to rollouts'}</a>
      <button type="button" onClick={async () => {
        try {
          await navigator.clipboard.writeText(window.location.href);
          setCopyStatus('Link copied');
        } catch {
          setCopyStatus('Copy the link from the address bar.');
        }
      }}>Copy link</button>
      <span role="status">{copyStatus}</span>
    </div>
    <div className="rollout-detail-heading">
      <small>Saved snapshot · Updates paused</small>
      <h2>{attempt.task_id}</h2>
      <code>{attempt.rollout_id}</code>{attempt.retry_index > 0 && <strong> · Retry {attempt.retry_index}</strong>}
      <dl className="rollout-facts">
        <div><dt>Outcome</dt><dd><Outcome value={attempt.outcome.status} /></dd></div>
        <div><dt>{attempt.phase === 'eval' ? 'Eval step' : 'Policy step'}</dt><dd>{step ?? emptyCell}</dd></div>
        <div><dt>Reward</dt><dd>{attempt.outcome.reward == null ? emptyCell : reward.format(attempt.outcome.reward)}</dd></div>
        <div><dt>Generated tokens</dt><dd>{number.format(counts.generated_tokens)}</dd></div>
        <div><dt>Longest response (tokens)</dt><dd>{number.format(counts.longest_response_tokens)}</dd></div>
        <div><dt>Tool calls</dt><dd>{number.format(counts.tool_calls)}</dd></div>
        {seconds != null && <div title={timingHint}><dt>Conversation time</dt><dd>{duration(seconds)}</dd></div>}
        <div><dt>Conversations</dt><dd>{number.format(conversations.length)}</dd></div>
      </dl>
    </div>
    <div className="rollout-record-controls">
      <h3>{raw ? 'Stored JSON' : conversations.length ? 'Conversation' : 'Attempt'}</h3>
      <a href={'?' + toggle} onClick={followLink}>{raw ? 'Read attempt' : 'View stored JSON'}</a>
    </div>
    {raw ? <Suspense fallback={<p role="status">Opening rollout JSON…</p>}>
      <RolloutTree record={record} field={field} />
    </Suspense> : <Conversation decodeQuery={decodeQuery.toString()} record={record} location={location} followLink={followLink} />}
  </>;
}

const columnKey = 'hublot.rollouts.columns';
function savedColumns() {
  const defaults = Object.fromEntries(optionalColumns.map(({ id }) => [id, false]));
  try {
    const saved = JSON.parse(localStorage.getItem(columnKey));
    for (const key of Object.keys(defaults)) if (saved?.[key] === true) defaults[key] = true;
  } catch (error) {
    if (!(error instanceof DOMException || error instanceof SyntaxError)) throw error;
    console.warn('Hublot could not read the saved columns.', error.name);
  }
  return defaults;
}

function useColumns() {
  const [columnVisibility, setColumnVisibility] = useState(savedColumns);
  const [saveError, setSaveError] = useState(false);
  function changeColumns(update) {
    const next = typeof update === 'function' ? update(columnVisibility) : update;
    setColumnVisibility(next);
    try {
      localStorage.setItem(columnKey, JSON.stringify(next));
      setSaveError(false);
    } catch (error) {
      if (!(error instanceof DOMException)) throw error;
      setSaveError(true);
    }
  }
  return { columnVisibility, changeColumns, saveError };
}

function useRolloutRequest(path, query, read, mode) {
  const [retrying, setRetrying] = useState(false);
  const following = mode === 'follow';
  // Keep the last list while inspecting one attempt.
  const list = useState(null);
  const detail = useState(null);
  const [request, setRequest] = path === 'rollout' ? detail : list;
  const [retry, setRetry] = useState(0);
  const params = new URLSearchParams(query);
  const commit = params.get('commit_id');
  const pinned = commit !== null;
  params.delete('commit_id');
  const page = params.toString();
  const exact = request?.query === query && request.path === path;
  const current = exact || matchesRolloutPage(request, path, page, commit) ? request : null;

  async function load(signal) {
    try {
      const search = new URLSearchParams(query);
      if (!pinned && current?.data?.commit_id) search.set('known_commit', current.data.commit_id);
      const data = await read(path, search, { signal, onRetry: () => setRetrying(true) });
      if (signal.aborted) return;
      if (data.state === 'loading') {
        setRequest({ ...current, path, query, page, retry, data: current?.data ?? data, loading: true, manual: !following });
      } else {
        setRequest({ path, query, page, retry, data: data.state === 'unchanged' ? current.data : data, checked: Date.now() });
      }
    } catch (error) {
      if (!signal.aborted) setRequest({ ...current, path, query, page, retry, loading: false, error: error.message });
    } finally {
      setRetrying(false);
    }
  }

  const loading = current?.loading && (!current.checked || following || current.manual);
  const manual = retry !== current?.retry && (mode !== 'paused' || !current?.checked);
  const immediate = !current || (!pinned && !exact) || manual;
  const key = immediate || following || loading ? path + query + ':' + retry : null;
  const reading = usePoll(key, loading ? buildPollMs : 10000, load, immediate);
  return { current, retrying: reading && retrying, loading, refreshing: reading || loading, reload: () => setRetry((count) => count + 1) };
}

export default function Rollouts({ run, date, ended, runError, setRolloutLocation, urlSearch: search, read, navigate, followLink }) {
  const request = rolloutRequest(run, date, search);
  const { detail, query, path, term, keys, task, ranking, location } = request;
  const [input, setInput] = useState(term);
  const { columnVisibility, changeColumns, saveError } = useColumns();
  const [paused, setPaused] = useState(false);
  const pinned = location.has('commit_id');
  const inspect = Boolean(term) || request.page > 0 || task !== null;
  const hold = paused || pinned || detail || inspect;
  const mode = paused ? 'paused' : hold || ended ? 'once' : 'follow';
  const { current, refreshing, retrying, loading, reload } = useRolloutRequest(path, query, read, mode);
  useEffect(() => { setInput(term); }, [term, path, task]);
  const data = current?.data;
  if (data?.commit_id) location.set('commit_id', data.commit_id);
  useEffect(() => {
    if (current?.query === query && data?.commit_id && !new URLSearchParams(search).has('commit_id')) {
      const pinned = new URLSearchParams(search);
      pinned.set('commit_id', data.commit_id);
      history.replaceState(null, '', '?' + pinned);
    }
    setRolloutLocation({ run, search: hold || ended ? window.location.search : search });
  }, [current?.query, query, data?.commit_id, search, run, hold, ended, setRolloutLocation]);

  function submitSearch(text) {
    const params = listParams(location);
    params.delete(keys.page);
    if (text) params.set(keys.term, text);
    else params.delete(keys.term);
    navigate('?' + params);
  }

  const firstPage = listParams(location);
  firstPage.delete(keys.page);
  const attempts = listParams(location);
  attempts.delete('group');
  if (detail && data && data.state !== 'loading') {
    return <RolloutDetail key={query} data={data} request={request} followLink={followLink} />;
  }
  function latest() {
    setPaused(false);
    if (pinned) navigate(latestLink(search));
    reload();
  }
  return <>
    <LiveStatus ended={ended} paused={hold} checked={current?.checked} once={inspect}
      retrying={retrying} partial={loading && !!current?.checked} error={runError || current?.error} finished={data?.latest_finish_ms}
      loading={!data || data.state === 'loading'} waiting={!data?.total} refreshing={refreshing}
      onPause={() => setPaused(true)} onResume={latest}>
      <span>A finished attempt may wait for its group and grading before it appears.</span>
    </LiveStatus>
    {saveError && <p role="status">This browser could not save your column choices. They apply to this tab only.</p>}
    <section className="rollout-list" onPointerMove={(event) => {
      if (!hold && event.target.closest('tbody')) setPaused(true);
    }} onFocus={() => setPaused(true)} aria-label="Saved rollouts">
    <div className="rollout-list-heading">
      {detail ? <a href={'?' + listParams(location)} onClick={followLink}>← Back to attempts</a>
        : task !== null ? <div className="rollout-selection">
          <a href={tasksLink(location)} onClick={followLink}>← Back to tasks</a>
          <h2>{task}</h2>
          {location.get('phase') === 'eval' && <p>Evaluation · {location.get('evaluation') ?? 'unnamed'}</p>}
        </div> : <div className="rollout-group">
          <a href={'?' + attempts} aria-current={!ranking ? 'page' : undefined} onClick={followLink}>Attempts</a>
          <a href={tasksLink(location)} aria-current={ranking ? 'page' : undefined} onClick={followLink}>By task</a>
        </div>}
      {!detail && <form className="rollout-search" role="search" onSubmit={(event) => {
        event.preventDefault();
        submitSearch(input);
      }}>
        <label className="sr-only" htmlFor="rollout-search">{ranking ? 'Filter task IDs' : 'Search rollout text'}</label>
        <input id="rollout-search" type="search" placeholder={ranking ? 'Filter by task ID' : 'Search prompts, replies, and tools'}
          maxLength={ROLLOUT_SEARCH_MAX_LENGTH} value={input} onChange={(event) => setInput(event.target.value)} />
        <button type="submit" className="primary-button">{ranking ? 'Filter' : 'Search'}</button>
        {term && <button type="button" onClick={() => submitSearch('')}>Clear</button>}
      </form>}
    </div>
    {current?.error && !current.checked ? <div className="rollout-state" role="alert">
      <button type="button" onClick={reload}>Retry</button>
    </div> : !data || data.state === 'loading' ? <p className="rollout-state" role="status">
      {detail ? 'Loading rollout…' : data?.stage === 'search' ? 'Searching saved rollout text…'
        : data?.state === 'loading' ? 'Preparing saved rollouts…' : 'Loading rollouts…'}
    </p> : data.state === 'absent' ? <p className="rollout-state">{ended ? 'No FineStore rollout archive was found for this run.' : 'Waiting for the first archive.'}</p>
      : data.total === 0 ? <p className="rollout-state">{term ? (ranking ? 'No task IDs match this filter.' : 'No rollouts match this search.')
        : task !== null ? 'This snapshot has no attempts for this task.' : ended ? 'This archive has no saved rollouts.' : 'Waiting for the first saved attempt.'}</p>
      : data.rows.length === 0 ? <p className="rollout-state">
        This page is empty. <a href={'?' + firstPage} onClick={followLink}>First page</a>
      </p> : <RolloutTable data={data} request={request} navigate={navigate} followLink={followLink}
        columnVisibility={columnVisibility} setColumnVisibility={changeColumns} />}
    </section>
  </>;
}
