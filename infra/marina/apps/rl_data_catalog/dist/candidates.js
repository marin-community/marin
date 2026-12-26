/* Copyright The Marin Authors. SPDX-License-Identifier: Apache-2.0 */

// The untracked-candidate view lists sources that no Atlas catalog row holds in
// any status. Every row names the ingest inputs that proposed it; the declared
// use, priority and declaration step come from the served payload, so the page
// keeps no policy of its own.
const number = new Intl.NumberFormat('en-US');
const PRIORITY_VALUES = ['P0', 'P1', 'P2', 'P3'];
const PRIORITY_RANK = {P0: 0, P1: 1, P2: 2, P3: 3};
const PRIVILEGED_ORIGIN = 'https://applets.marina.oa.dev';
const ATLAS_APPLET_ID = 'c9742a15-fb46-4d56-bc88-aa916351ebd3';
const IS_PUBLIC_READONLY =
  location.hostname === 'atlas.oa.dev' || location.hostname.startsWith('public.');
const state = {rows: [], inputs: [], declaration: null, load: null, search: '', input: 'all', use: 'all', priority: 'all'};

function privilegedCandidatesUrl() {
  const path = location.pathname.startsWith(`/a/${ATLAS_APPLET_ID}`)
    ? location.pathname
    : `/a/${ATLAS_APPLET_ID}${location.pathname}`;
  return `${PRIVILEGED_ORIGIN}${path}${location.search}${location.hash}`;
}

function renderAuthAction() {
  const action = $('auth-mode-action');
  if (!action) return;
  action.hidden = false;
  if (IS_PUBLIC_READONLY) {
    action.textContent = 'Sign in to edit priorities →';
    action.href = privilegedCandidatesUrl();
    action.title = 'Open the authenticated Marina view (Cloudflare Access) to edit P0–P3 priorities.';
  } else {
    action.textContent = 'Privileged mode · editable';
    action.removeAttribute('href');
    action.setAttribute('aria-disabled', 'true');
    action.title = 'Authenticated Marina session — P0–P3 priority changes save directly to Atlas.';
  }
}

function originLabel(url) {
  if (!url) return null;
  try {
    const parsed = new URL(url);
    const path = parsed.pathname.replace(/^\/(datasets\/)?/, '').replace(/\/tree\/.*$/, '');
    return `${parsed.hostname.replace('www.', '')}/${path}`.replace(/\/$/, '');
  } catch {
    return url;
  }
}

function priorityRank(row) {
  return row.priority && row.priority in PRIORITY_RANK ? PRIORITY_RANK[row.priority] : PRIORITY_VALUES.length;
}

function sortRows() {
  state.rows.sort((left, right) =>
    priorityRank(left) - priorityRank(right) ||
    left.name.localeCompare(right.name, undefined, {sensitivity: 'base'}) ||
    left.candidate_id.localeCompare(right.candidate_id)
  );
}

function provenanceChips(row) {
  const holder = node('div', undefined, 'status-reasons');
  for (const item of row.provenance || []) {
    const details = node('details');
    const summary = node('summary', item.input, 'chip');
    summary.title = item.detail || item.input;
    const body = node('div', undefined, 'status-explanation');
    body.append(node('p', item.detail || 'No status detail is recorded for this input.'));
    details.append(summary, body);
    holder.append(details);
  }
  return holder;
}

async function savePriority(row, select) {
  const value = select.value || null;
  select.disabled = true;
  try {
    const response = await fetch(`api/untracked-candidates/${encodeURIComponent(row.candidate_id)}/priority`, {
      method: 'PATCH',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({priority: value}),
    });
    if (!response.ok) throw new Error(`Priority update failed (${response.status})`);
    const updated = await response.json();
    row.priority = updated.priority;
    $('message').textContent = '';
    $('message').classList.remove('error');
    render();
  } catch (error) {
    select.value = row.priority || '';
    select.disabled = false;
    $('message').textContent = error.message;
    $('message').classList.add('error');
  }
}

function priorityCell(row) {
  const cell = node('td');
  const select = node('select', undefined, 'priority-select');
  select.setAttribute('aria-label', `Priority for ${row.name}`);
  select.append(new Option('—', ''));
  for (const value of PRIORITY_VALUES) select.append(new Option(value, value));
  select.value = row.priority || '';
  if (IS_PUBLIC_READONLY) {
    select.disabled = true;
    select.title = 'Read-only on atlas.oa.dev — click "Sign in to edit priorities" to enter privileged mode.';
  } else {
    select.addEventListener('change', () => savePriority(row, select));
  }
  cell.append(select);
  return cell;
}

function candidateRow(row) {
  const tr = node('tr');
  tr.dataset.candidateId = row.candidate_id;
  const name = node('td');
  name.append(node('strong', row.name));
  if (row.source_key && row.source_key !== row.name) name.append(node('div', row.source_key, 'muted'));
  const origin = node('td');
  if (row.origin_url) {
    const anchor = node('a', originLabel(row.origin_url) || 'Origin', 'area-link');
    anchor.href = row.origin_url;
    anchor.rel = 'noopener';
    anchor.target = '_blank';
    origin.append(anchor);
  } else {
    origin.append(node('span', '—'));
  }
  const use = node('td');
  use.append(node('span', row.proposed_use, 'chip'));
  const why = node('td');
  why.append(provenanceChips(row), node('p', row.rationale, 'muted'));
  const declaration = node('td');
  const link = node('a', 'Step →', 'area-link');
  link.href = '#declaration-step';
  link.title = 'Atlas has no declaration write path; declare the source on main and run spec-sync.';
  declaration.append(link);
  tr.append(name, origin, use, priorityCell(row), why, declaration);
  return tr;
}

function matches(row) {
  if (state.input !== 'all' && !(row.provenance || []).some(item => item.input === state.input)) return false;
  if (state.use !== 'all' && row.proposed_use !== state.use) return false;
  if (state.priority !== 'all') {
    if (state.priority === 'none') {
      if (row.priority) return false;
    } else if (row.priority !== state.priority) {
      return false;
    }
  }
  if (!state.search) return true;
  const haystack = [row.name, row.source_key, originLabel(row.origin_url), ...(row.provenance || []).map(item => item.input)]
    .filter(Boolean)
    .join(' ')
    .toLowerCase();
  return haystack.includes(state.search);
}

function render() {
  sortRows();
  const rows = state.rows.filter(matches);
  $('rows').replaceChildren(...rows.map(candidateRow));
  $('empty').hidden = rows.length > 0 || !state.load;
  $('visible-count').textContent = `${number.format(rows.length)} of ${number.format(state.rows.length)} candidates`;
}

function renderCounts() {
  const totals = state.inputs.reduce((acc, item) => ({rows: acc.rows + item.rows, known: acc.known + item.already_in_atlas}), {rows: 0, known: 0});
  $('metric-candidates').textContent = number.format(state.rows.length);
  $('metric-candidates-detail').textContent = 'No Atlas row in any status';
  $('metric-inputs').textContent = `${number.format(totals.rows)} / ${number.format(totals.known)}`;
  $('metric-inputs-detail').textContent = `${number.format(totals.rows - totals.known)} input rows are candidates`;
  $('input-counts').replaceChildren(
    ...state.inputs.map(item =>
      node(
        'span',
        `${item.input}: ${number.format(item.candidates)} candidates · ${number.format(item.already_in_atlas)} of ${number.format(item.rows)} rows already in Atlas`,
        'chip'
      )
    )
  );
  $('metric-date').textContent = state.load?.created_at ? new Date(state.load.created_at).toISOString().slice(0, 10) : '—';
  if (state.load) {
    const atlas = state.load.atlas_load_id ? ` · Atlas load ${String(state.load.atlas_load_id).slice(0, 12)}` : '';
    $('snapshot-info').textContent = `Candidate snapshot ${String(state.load.load_id).slice(0, 12)}${atlas} · seeded ${new Date(state.load.created_at).toISOString()}`;
  }
}

function renderDeclaration() {
  const holder = $('declaration-body');
  const declaration = state.declaration;
  if (!declaration) return;
  const intro = node('p');
  intro.append(node('strong', 'Atlas has no declaration write path.'), node('span', ` ${declaration.reason || ''}`));
  holder.append(intro);
  const list = node('ol');
  for (const step of declaration.steps || []) list.append(node('li', step));
  holder.append(list);
  if (declaration.docs_url) {
    const link = node('a', 'Dataset declaration reference');
    link.href = declaration.docs_url;
    link.rel = 'noopener';
    link.target = '_blank';
    holder.append(link);
  }
}

async function load() {
  const payload = await json('api/untracked-candidates');
  state.rows = payload.candidates || [];
  state.inputs = payload.inputs || [];
  state.declaration = payload.declaration || null;
  state.load = payload.load || null;
  const useFilter = $('use-filter');
  for (const use of [...new Set(state.rows.map(row => row.proposed_use))].sort()) useFilter.append(new Option(use, use));
  const inputFilter = $('input-filter');
  for (const item of state.inputs) inputFilter.append(new Option(item.input, item.input));
  renderCounts();
  renderDeclaration();
  render();
  $('message').textContent = state.load
    ? ''
    : 'No candidate snapshot has been seeded yet. Run the seed command recorded in the app documentation.';
}

window.addEventListener('DOMContentLoaded', () => {
  renderAuthAction();
  load().catch(error => {
    $('message').textContent = error.message;
    $('message').classList.add('error');
  });
  $('search').addEventListener('input', event => {
    state.search = event.target.value.trim().toLowerCase();
    render();
  });
  $('input-filter').addEventListener('change', event => {
    state.input = event.target.value;
    render();
  });
  $('use-filter').addEventListener('change', event => {
    state.use = event.target.value;
    render();
  });
  $('priority-filter').addEventListener('change', event => {
    state.priority = event.target.value;
    render();
  });
  $('clear-filters').addEventListener('click', () => {
    state.search = '';
    state.input = 'all';
    state.use = 'all';
    state.priority = 'all';
    $('search').value = '';
    $('input-filter').value = 'all';
    $('use-filter').value = 'all';
    $('priority-filter').value = 'all';
    render();
  });
});
