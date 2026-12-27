import { ROLLOUT_COLUMNS, ROLLOUT_PAGE_SIZE, ROLLOUT_TASK_COLUMNS } from './contracts.js';

export function listParams(search) {
  const params = new URLSearchParams(search);
  for (const key of ['attempt', 'rollout', 'field', 'turn', 'raw']) params.delete(key);
  return params;
}

export function latestLink(search) {
  const next = new URLSearchParams(search);
  next.delete('commit_id');
  return '?' + next;
}

export function attemptLink(search, row, commitId, match) {
  const params = listParams(search);
  params.set('attempt', row.attempt_id);
  params.set('rollout', row.rollout_id);
  params.set('commit_id', commitId);
  if (match) {
    params.set('field', JSON.stringify([match.conversation_index, ...match.path]));
    params.set('turn', match.conversation_index + '.' + match.path[1]);
  }
  return '?' + params;
}

export function tasksLink(search) {
  const params = listParams(search);
  for (const key of ['task', 'phase', 'evaluation', 'sort', 'order', 'page', 'q']) params.delete(key);
  params.set('group', 'tasks');
  return '?' + params;
}

export function taskLink(search, row, commitId) {
  const params = new URLSearchParams(tasksLink(search));
  params.set('task', row.task_id);
  params.set('phase', row.phase);
  if (row.evaluation != null) params.set('evaluation', row.evaluation);
  const rank = params.get('rank');
  if (rank === 'longest_response_tokens' || rank === 'conversation_seconds') {
    params.set('sort', rank);
    params.set('order', 'desc');
  }
  params.set('commit_id', commitId);
  return '?' + params;
}

const rankingKeys = { sort: 'rank', order: 'direction', page: 'tasksPage', term: 'filter' };
const attemptKeys = { sort: 'sort', order: 'order', page: 'page', term: 'q' };

export function hasRolloutDetail(params) {
  return params.has('attempt') && params.has('rollout');
}

export function rolloutRequest(run, date, search) {
  const location = new URLSearchParams(search);
  location.set('run', run);
  const task = location.get('task');
  const ranking = task === null && location.get('group') === 'tasks';
  const keys = ranking ? rankingKeys : attemptKeys;
  const columns = ranking ? ROLLOUT_TASK_COLUMNS : ROLLOUT_COLUMNS;
  const requestedSort = location.get(keys.sort);
  const defaultSort = ranking ? 'failures' : task === null ? 'finished_at_ms' : 'sample';
  const sort = columns.some(({ id }) => id === requestedSort && (id !== 'sample' || task !== null))
    ? requestedSort : defaultSort;
  const descending = (location.get(keys.order) ?? (sort === 'sample' ? 'asc' : 'desc')) !== 'asc';
  const requestedPage = Number(location.get(keys.page));
  const page = Number.isSafeInteger(requestedPage) && requestedPage > 0
    && requestedPage * ROLLOUT_PAGE_SIZE <= Number.MAX_SAFE_INTEGER ? requestedPage - 1 : 0;
  const term = location.get(keys.term) ?? '';
  const detail = hasRolloutDetail(location);
  const params = new URLSearchParams({ run });
  if (date) params.set('date', date);
  if (location.has('commit_id')) params.set('commit_id', location.get('commit_id'));
  if (detail) {
    params.set('attempt', location.get('attempt'));
    params.set('rollout', location.get('rollout'));
  } else {
    params.set('sort', sort);
    params.set('order', descending ? 'desc' : 'asc');
    params.set('offset', page * ROLLOUT_PAGE_SIZE);
    params.set('limit', ROLLOUT_PAGE_SIZE);
    if (term) params.set('q', term);
    if (task !== null) {
      params.set('task', task);
      params.set('phase', location.get('phase') ?? 'train');
      if (location.has('evaluation')) params.set('evaluation', location.get('evaluation'));
    }
  }
  return {
    path: detail ? 'rollout' : ranking ? 'rollout-tasks' : 'rollouts',
    query: params.toString(), location, task, ranking, keys, sort, descending, page, term, detail, field: location.get('field'),
  };
}

// The table URL gains a commit after the first response. Keep that page
// when returning to its pinned URL, but never reuse it for another commit.
export function matchesRolloutPage(request, path, page, commit) {
  return request?.path === path && request.page === page &&
    (commit === null || request.data?.commit_id === commit);
}
