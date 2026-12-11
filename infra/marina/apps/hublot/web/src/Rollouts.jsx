import { lazy, Suspense, useEffect, useState } from 'react';
import { flexRender, getCoreRowModel, useReactTable } from '@tanstack/react-table';
import { ROLLOUT_COLUMNS, ROLLOUT_PAGE_SIZE, ROLLOUT_SEARCH_MAX_LENGTH } from './contracts.js';
import './rollouts.css';

const RolloutTree = lazy(() => import('./RolloutTree.jsx'));
const pageSize = ROLLOUT_PAGE_SIZE;
const buildPollMs = 1500;
const defaultSort = 'finished_at_ms';
const number = new Intl.NumberFormat();
const reward = new Intl.NumberFormat(undefined, { maximumFractionDigits: 6 });
const utc = new Intl.DateTimeFormat(undefined, {
  timeZone: 'UTC', month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit', timeZoneName: 'short',
});
const formatters = { number: number.format, reward: reward.format, utc: utc.format };
const optionalColumns = ROLLOUT_COLUMNS.filter(({ optional }) => optional);
const emptyCell = '—';

function detailLink(search, row, commitId, match) {
  const params = new URLSearchParams(search);
  params.set('attempt', row.attempt_id);
  params.set('rollout', row.rollout_id);
  params.set('commit_id', commitId);
  if (match) params.set('field', JSON.stringify([match.conversation_index, ...match.path]));
  return '?' + params;
}

function listParams(search) {
  const params = new URLSearchParams(search);
  for (const key of ['attempt', 'rollout', 'commit_id', 'field']) params.delete(key);
  return params;
}

function Outcome({ value }) {
  return <span className={'rollout-outcome ' + (value === 'graded' ? 'graded' : '')}>
    {value.replaceAll('_', ' ')}
  </span>;
}

function tableColumns(urlSearch, followLink, term, commitId) {
  const columns = ROLLOUT_COLUMNS.map(({ id: key, label, format, optional }) => ({
    accessorKey: key,
    header: label,
    enableHiding: Boolean(optional),
    sortDescFirst: format !== 'text',
    cell: ({ row, getValue }) => {
      const value = getValue();
      if (key === 'task_id') {
        return <a href={detailLink(urlSearch, row.original, commitId)} onClick={followLink}>{value}</a>;
      }
      if (key === 'outcome') return <Outcome value={value} />;
      if (key === 'step' && value != null) return (row.original.phase === 'eval' ? 'Eval ' : 'Policy ') + value;
      return value == null ? emptyCell : formatters[format]?.(value) ?? value;
    },
  }));
  if (term) columns.push({
    id: 'match', header: 'Text match', enableSorting: false, enableHiding: false,
    cell: ({ row }) => <a className="rollout-match" href={detailLink(urlSearch, row.original, commitId, row.original.match)}
      title="Open matching field" onClick={followLink}>{row.original.match.snippet}</a>,
  });
  return columns;
}

function RolloutTable({ rows, total, commitId, sort, descending, page, term, urlSearch, navigate, followLink, columnVisibility,
  setColumnVisibility }) {
  const sorting = [{ id: sort, desc: descending }];
  const pagination = { pageIndex: page, pageSize };
  const table = useReactTable({
    data: rows,
    columns: tableColumns(urlSearch, followLink, term, commitId),
    getCoreRowModel: getCoreRowModel(),
    getRowId: (row) => JSON.stringify([row.attempt_id, row.rollout_id]),
    manualPagination: true,
    manualSorting: true,
    rowCount: total,
    enableMultiSort: false,
    enableSortingRemoval: false,
    state: { sorting, pagination, columnVisibility },
    onColumnVisibilityChange: setColumnVisibility,
    onSortingChange: (update) => {
      const [next] = update(sorting);
      const params = listParams(urlSearch);
      params.set('sort', next.id);
      params.set('order', next.desc ? 'desc' : 'asc');
      params.delete('page');
      navigate('?' + params);
    },
    onPaginationChange: (update) => {
      const params = listParams(urlSearch);
      params.set('page', update(pagination).pageIndex + 1);
      navigate('?' + params);
    },
  });
  return <>
    <div className="rollout-table-controls">
      <p aria-live="polite">{number.format(total)} {term ? 'matching ' : ''}{total === 1 ? 'attempt' : 'attempts'}</p>
      <details className="rollout-column-picker">
        <summary>Columns</summary>
        <fieldset aria-label="Additional columns">
          {table.getAllLeafColumns().filter((column) => column.getCanHide()).map((column) =>
            <label key={column.id}>
              <input type="checkbox" checked={column.getIsVisible()} onChange={column.getToggleVisibilityHandler()} />
              {column.columnDef.header}
            </label>)}
        </fieldset>
      </details>
    </div>
    <div className="rollout-table-scroll" tabIndex={0} aria-label="Rollout attempts table">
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
              {flexRender(cell.column.columnDef.cell, cell.getContext())}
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

function RolloutDetail({ data: { record, counts }, field, urlSearch, followLink }) {
  const [copyStatus, setCopyStatus] = useState('');
  const { attempt, conversations } = record;
  const step = attempt.phase === 'eval' ? attempt.evaluation_step : attempt.policy_step;
  return <>
    <div className="rollout-detail-actions">
      <a href={'?' + listParams(urlSearch)} onClick={followLink}>← Back to rollouts</a>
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
      <h2>{attempt.task_id}</h2>
      <code>{attempt.rollout_id}</code>
      <dl className="rollout-facts">
        <div><dt>Outcome</dt><dd><Outcome value={attempt.outcome.status} /></dd></div>
        <div><dt>{attempt.phase === 'eval' ? 'Eval step' : 'Policy step'}</dt><dd>{step ?? emptyCell}</dd></div>
        <div><dt>Reward</dt><dd>{attempt.outcome.reward == null ? emptyCell : reward.format(attempt.outcome.reward)}</dd></div>
        <div><dt>Generated tokens</dt><dd>{number.format(counts.generated_tokens)}</dd></div>
        <div><dt>Longest response (tokens)</dt><dd>{number.format(counts.longest_response_tokens)}</dd></div>
        <div><dt>Tool calls</dt><dd>{number.format(counts.tool_calls)}</dd></div>
        <div><dt>Conversations</dt><dd>{number.format(conversations.length)}</dd></div>
      </dl>
    </div>
    <Suspense fallback={<p role="status">Opening rollout JSON…</p>}>
      <RolloutTree record={record} field={field} />
    </Suspense>
  </>;
}

function useRolloutRequest(path, query, read) {
  const [request, setRequest] = useState(null);
  const [retry, setRetry] = useState(0);
  useEffect(() => {
    const pending = new AbortController();
    let timer;
    async function load() {
      try {
        const data = await read(path, query, { signal: pending.signal });
        if (pending.signal.aborted) return;
        setRequest({ query, data });
        if (data.state === 'loading') timer = setTimeout(load, buildPollMs);
      } catch (error) {
        if (!pending.signal.aborted) setRequest({ query, error: error.message });
      }
    }
    load();
    return () => {
      pending.abort();
      clearTimeout(timer);
    };
  }, [path, query, read, retry]);

  function reload() {
    setRequest(null);
    setRetry((count) => count + 1);
  }

  return { current: request?.query === query ? request : null, reload };
}

function rolloutRequest(run, date, search) {
  const location = new URLSearchParams(search);
  location.set('run', run);
  const sort = ROLLOUT_COLUMNS.some(({ id }) => id === location.get('sort')) ? location.get('sort') : defaultSort;
  const descending = location.get('order') !== 'asc';
  const requestedPage = Number(location.get('page'));
  const page = Number.isSafeInteger(requestedPage) && requestedPage > 0 && requestedPage * pageSize <= Number.MAX_SAFE_INTEGER
    ? requestedPage - 1 : 0;
  const term = location.get('q') ?? '';
  const attempt = location.get('attempt');
  const rollout = location.get('rollout');
  const detail = attempt !== null && rollout !== null;
  const params = new URLSearchParams({ run });
  if (date) params.set('date', date);
  if (detail) {
    params.set('attempt', attempt);
    params.set('rollout', rollout);
    const commitId = location.get('commit_id');
    if (commitId !== null) params.set('commit_id', commitId);
  } else {
    params.set('sort', sort);
    params.set('order', descending ? 'desc' : 'asc');
    params.set('offset', page * pageSize);
    params.set('limit', pageSize);
    if (term) params.set('q', term);
  }
  return { sort, descending, page, term, detail, field: location.get('field'), urlSearch: location.toString(),
    query: params.toString() };
}

export default function Rollouts({ run, date, urlSearch: search, read, navigate, followLink }) {
  const { sort, descending, page, term, detail, field, urlSearch, query } = rolloutRequest(run, date, search);
  const [input, setInput] = useState(term);
  const [columnVisibility, setColumnVisibility] = useState(() =>
    Object.fromEntries(optionalColumns.map(({ id }) => [id, false])));
  const { current, reload } = useRolloutRequest(detail ? 'rollout' : 'rollouts', query, read);
  useEffect(() => { setInput(term); }, [term]);

  function submitSearch(text) {
    const params = listParams(urlSearch);
    params.delete('page');
    if (text) params.set('q', text);
    else params.delete('q');
    navigate('?' + params);
  }

  const data = current?.data;
  const firstPage = listParams(urlSearch);
  firstPage.delete('page');
  if (detail && data) {
    return <RolloutDetail key={query} data={data} field={field} urlSearch={urlSearch} followLink={followLink} />;
  }
  return <section className="rollout-list" aria-label="Saved rollouts">
    <div className="rollout-list-heading">
      <h2>{detail ? 'Saved rollout' : 'Rollouts'}</h2>
      {detail ? <a href={'?' + listParams(urlSearch)} onClick={followLink}>Back to rollouts</a> :
        <form className="rollout-search" role="search" onSubmit={(event) => {
          event.preventDefault();
          submitSearch(input);
        }}>
          <label className="sr-only" htmlFor="rollout-search">Search rollout text</label>
          <input id="rollout-search" type="search" placeholder="Search prompts, replies, and tools"
            maxLength={ROLLOUT_SEARCH_MAX_LENGTH} value={input} onChange={(event) => setInput(event.target.value)} />
          <button type="submit" className="primary-button">Search</button>
          {term && <button type="button" onClick={() => submitSearch('')}>Clear</button>}
        </form>}
    </div>
    {current?.error ? <div className="rollout-state" role="alert">
      <p>{current.error}</p>
      <button type="button" onClick={reload}>Retry</button>
    </div> : !data || data.state === 'loading' ? <p className="rollout-state" role="status">
      {detail ? 'Loading rollout…' : data?.stage === 'search' ? 'Searching saved rollout text…'
        : data?.state === 'loading' ? 'Preparing saved rollouts…' : 'Loading rollouts…'}
    </p> : data.state === 'absent' ? <p className="rollout-state">No FineStore rollout archive was found for this run.</p>
      : data.total === 0 ? <p className="rollout-state">{term ? 'No rollouts match this search.' : 'This archive has no saved rollouts.'}</p>
      : data.rows.length === 0 ? <p className="rollout-state">
        This page has no rollouts. <a href={'?' + firstPage} onClick={followLink}>First page</a>
      </p> : <RolloutTable rows={data.rows} total={data.total} commitId={data.commit_id} sort={sort} descending={descending}
        page={page} term={term} urlSearch={urlSearch} navigate={navigate} followLink={followLink}
        columnVisibility={columnVisibility} setColumnVisibility={setColumnVisibility} />}
  </section>;
}
