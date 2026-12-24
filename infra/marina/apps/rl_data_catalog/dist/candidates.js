/* Copyright The Marin Authors. SPDX-License-Identifier: Apache-2.0 */

// The untracked-candidate view lists sources that no Atlas catalog row holds in
// any status. Every row names the ingest inputs that proposed it; the declared
// use and the declaration step come from the served payload, so the page keeps
// no policy of its own.
const state = {rows: [], inputs: [], declaration: null, load: null, search: '', input: 'all', use: 'all'};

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
  if (state.declaration?.supported) {
    const button = node('button', 'Declare as Pending', 'text-button');
    button.type = 'button';
    button.title = 'Atlas registers the declaration as Pending.';
    declaration.append(button);
  } else {
    const link = node('a', 'Step →', 'area-link');
    link.href = '#declaration-step';
    link.title = 'Atlas has no declaration write path; declare the source on main and run spec-sync.';
    declaration.append(link);
  }
  tr.append(name, origin, use, why, declaration);
  return tr;
}

function matches(row) {
  if (state.input !== 'all' && !(row.provenance || []).some(item => item.input === state.input)) return false;
  if (state.use !== 'all' && row.proposed_use !== state.use) return false;
  if (!state.search) return true;
  const haystack = [row.name, row.source_key, originLabel(row.origin_url), ...(row.provenance || []).map(item => item.input)]
    .filter(Boolean)
    .join(' ')
    .toLowerCase();
  return haystack.includes(state.search);
}

function render() {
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
  intro.append(
    node('strong', declaration.supported ? 'Atlas can register this candidate directly.' : 'Atlas has no declaration write path.'),
    node('span', ` ${declaration.reason || ''}`)
  );
  holder.append(intro);
  if (!declaration.supported) {
    const list = node('ol');
    for (const step of declaration.steps || []) list.append(node('li', step));
    holder.append(list);
  }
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
  $('clear-filters').addEventListener('click', () => {
    state.search = '';
    state.input = 'all';
    state.use = 'all';
    $('search').value = '';
    $('input-filter').value = 'all';
    $('use-filter').value = 'all';
    render();
  });
});
