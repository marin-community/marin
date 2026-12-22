/* Copyright The Marin Authors. SPDX-License-Identifier: Apache-2.0 */
const number = new Intl.NumberFormat('en-US');
const labels = {good: 'Good', some_issues: 'Some issues', bad: 'Bad', unknown: 'Unknown', unassessed: 'Not assessed'};
const daytonaLabels = {safe: 'Safe', unsafe: 'Unsafe'};
const useLabels = {train: 'Training', eval: 'Evaluation', unprocessed: 'Not processed'};
const oracleValidationLabels = {executed: 'Oracle executed', verifier_executed: 'Verifier executed', skipped: 'Skipped'};
const columns = [['display_name', 'Source'], ['examples', 'Examples'], ['use', 'Use'], ['quality', 'Quality'], ['independent', 'Independent QC'], ['daytona', 'Daytona safe'], ['area', 'Top curriculum area']];
const state = {sources: [], sort: 'examples', direction: -1, daytonaSnapshotLimit: null};
const expandedGroups = new Set();

function grade(row) {
  return row.assessment.status === 'complete' ? row.assessment.admitted.grade : 'unassessed';
}
function value(row, key) {
  if (key === 'examples') return row.coverage?.example_count;
  if (key === 'use') return row.coverage?.intended_use || 'unprocessed';
  if (key === 'quality') return grade(row);
  if (key === 'independent') return row.independent_qc?.verdict;
  if (key === 'daytona') return row.daytona_safety;
  if (key === 'area') return row.coverage?.top_area?.name;
  return row[key];
}
function filtered() {
  const search = $('search').value.trim().toLowerCase();
  return state.sources.filter(row => {
    const matches = ['origin', 'quality', 'use'].every(key => $(key).value === 'all' || $(key).value === value(row, key));
    const text = [row.display_name, row.name, row.dataset_id, row.family, ...(row.tags || [])].join(' ').toLowerCase();
    return matches && (!search || text.includes(search));
  }).sort((a, b) => {
    const x = value(a, state.sort), y = value(b, state.sort);
    if (x === null || x === undefined) return y === null || y === undefined ? a.id.localeCompare(b.id) : 1;
    if (y === null || y === undefined) return -1;
    const order = typeof x === 'number' ? x - y : String(x).localeCompare(String(y), undefined, {numeric: true});
    return order * state.direction || a.id.localeCompare(b.id);
  });
}
function curriculumLink(row, area) {
  const params = new URLSearchParams({source_id: row.id});
  if (area) { params.set('subject_id', area.subject_id); params.set('parent_id', area.node_id); }
  return `curriculum.html#${params}`;
}
// A source the duplicate map folded keeps its own row, nested under the canonical parent that covers it.
function folded(rows) {
  const byId = new Map(rows.map(row => [row.id, row]));
  const groups = new Map();
  for (const row of rows) {
    const group = row.duplicate_group;
    if (!group || !byId.has(group.canonical_source_id)) continue;
    if (!groups.has(group.group_id)) groups.set(group.group_id, {row: byId.get(group.canonical_source_id), members: []});
    if (row.id !== group.canonical_source_id) groups.get(group.group_id).members.push(row);
  }
  const grouped = new Map([...groups.values()].map(entry => [entry.row.id, entry]));
  for (const entry of grouped.values()) {
    entry.members.sort((a, b) => (overlap(b) ?? 0) - (overlap(a) ?? 0));
  }
  const nested = new Set([...grouped.values()].flatMap(entry => entry.members.map(member => member.id)));
  return rows.filter(row => !nested.has(row.id)).map(row => grouped.get(row.id) || {row, members: []});
}
function overlap(row) {
  return row.duplicate_group?.members.find(member => member.source_id === row.id)?.overlap_with_canonical;
}
function render() {
  const headings = columns.map(([key, title]) => {
    const th = node('th'), button = node('button', title);
    th.scope = 'col';
    th.setAttribute('aria-sort', state.sort === key ? state.direction === 1 ? 'ascending' : 'descending' : 'none');
    if (key === 'examples') th.className = 'num';
    if (state.sort === key) button.append(node('span', state.direction === 1 ? '↑' : '↓', 'sort-indicator'));
    button.addEventListener('click', () => {
      state.direction = state.sort === key ? -state.direction : key === 'examples' ? -1 : 1;
      state.sort = key; update();
    });
    th.append(button); return th;
  });
  $('headers').replaceChildren(...headings);
  const rows = filtered();
  const entries = folded(rows);
  let displayed = 0;
  $('rows').replaceChildren(...entries.flatMap(({row, members}) => {
    const groupId = row.duplicate_group?.group_id;
    const open = groupId && expandedGroups.has(groupId);
    displayed += 1 + (open ? members.length : 0);
    return [sourceRow(row, members), ...(open ? members.map(member => sourceRow(member, [], row)) : [])];
  }));
  $('empty').hidden = rows.length > 0;
  const nested = rows.length - entries.length;
  $('visible-count').textContent = `${number.format(displayed)} displayed sources` +
    (nested ? ` · ${number.format(nested)} duplicate/subset members folded` : '') +
    ` · ${number.format(state.sources.length)} in the catalog`;
}
function sourceRow(row, members = [], parent = null) {
    const tr = node('tr', undefined, parent ? 'duplicate-member' : ''); tr.dataset.sourceId = row.id;
    const name = node('td');
    if (members.length) {
      const groupId = row.duplicate_group.group_id, open = expandedGroups.has(groupId);
      const toggle = node('button', open ? '▾' : '▸', 'text-button duplicate-toggle');
      toggle.type = 'button';
      toggle.title = `${members.length} duplicate/subset member${members.length === 1 ? '' : 's'}`;
      toggle.setAttribute('aria-expanded', String(Boolean(open)));
      toggle.setAttribute('aria-label', `${open ? 'Collapse' : 'Expand'} duplicates and subsets of ${row.display_name}`);
      toggle.addEventListener('click', () => { if (open) expandedGroups.delete(groupId); else expandedGroups.add(groupId); render(); });
      name.append(toggle);
    }
    if (parent) name.append(node('span', '↳', 'duplicate-marker'));
    const open = node('button', row.display_name, 'source-name');
    open.title = row.display_name; open.addEventListener('click', () => details(row));
    name.append(open, node('span', parent ? `duplicate of ${parent.display_name}` : row.origin, 'source-subtitle'));
    const examples = node('td', row.coverage ? number.format(row.coverage.example_count) : '—', 'num');
    if (row.coverage && row.coverage.basis === 'declared') {
      examples.title = 'Declared examples in the pinned release; no curriculum placement';
    } else {
      examples.title = row.coverage ? 'Converted examples before curation admission' : 'No processed examples in this release';
    }
    const use = node('td', row.coverage && useLabels[row.coverage.intended_use] ? useLabels[row.coverage.intended_use] : '—', 'use-cell');
    const quality = node('td');
    const badge = node('span', labels[grade(row)], `chip quality-${grade(row)}`);
    if (row.assessment.status === 'complete') {
      const anchor = node('a'); anchor.href = `assessment.html?source=${encodeURIComponent(row.id)}`;
      anchor.title = row.assessment.admitted.grade_reason; anchor.append(badge);
      quality.append(anchor, node('span', `${number.format(row.assessment.admitted.reviewed)} reviewed`, 'source-subtitle'));
    } else quality.append(badge);
    const independent = node('td');
    if (row.independent_qc) {
      const qc = row.independent_qc;
      const chip = node('span', labels[qc.verdict], `chip quality-${qc.verdict}`);
      chip.title = qc.method;
      const subtitle = qc.admitted === null
        ? `${number.format(qc.reviewed)} reviewed`
        : `${number.format(qc.admitted)} of ${number.format(qc.reviewed)} reviewed`;
      independent.append(chip, node('span', subtitle, 'source-subtitle'));
    } else independent.append(node('span', '—', 'muted'));
    const daytona = node('td');
    const daytonaState = row.daytona_safety;
    if (!daytonaState || daytonaState === 'unassessed') {
      daytona.append(node('span', '—', 'muted'));
    } else {
      const safe = daytonaState === 'safe';
      const chip = node('span', daytonaLabels[daytonaState], `chip quality-${safe ? 'good' : 'bad'}`);
      const budget = `at most ${number.format(state.daytonaSnapshotLimit)} unique Daytona snapshots`;
      chip.title = safe ? `Running this source needs ${budget}` : `Running this source needs more than ${budget}`;
      daytona.append(chip);
    }
    const area = node('td');
    if (row.coverage?.top_area) {
      const anchor = node('a', row.coverage.top_area.name, 'area-link');
      anchor.href = curriculumLink(row, row.coverage.top_area);
      anchor.title = `${number.format(row.coverage.top_area.instances)} examples in this area`;
      area.append(anchor);
    } else area.append(node('span', '—', 'muted'));
    tr.append(name, examples, use, quality, independent, daytona, area); return tr;
}
function details(row) {
  $('detail-name').textContent = row.display_name; $('detail-notes').textContent = row.notes;
  const controls = row.curation?.verification;
  const fields = [
    ['Catalog', row.origin], ['Status', row.status], ['Oracle validation', row.oracle_validation && (oracleValidationLabels[row.oracle_validation] ?? row.oracle_validation)], ['Converted examples', row.coverage?.example_count],
    ['Use', useLabels[row.coverage?.intended_use]], ['Quality', labels[grade(row)]],
    ['Independent QC', row.independent_qc ? `${labels[row.independent_qc.verdict]}: ${row.independent_qc.admitted === null ? `${row.independent_qc.reviewed} reviewed` : `${row.independent_qc.admitted} of ${row.independent_qc.reviewed} reviewed`} — ${row.independent_qc.method}` : null],
    ['Daytona safe', daytonaLabels[row.daytona_safety]],
    ['Top curriculum area', row.coverage?.top_area?.name],
    ['Input rows', row.task_count ?? 'not measured'], ['Source ID', row.id], ['Dataset revision', row.dataset_revision],
    ['Duplicate group', row.duplicate_group && `${row.duplicate_group.group_id} · canonical ${row.duplicate_group.canonical_source_id}`],
    ['Pipeline', row.pipeline?.name], ['Curation', row.curation?.status],
    ['Assessment model', row.assessment.model?.model], ['Assessment note', row.assessment.reason],
    ['Admission counts', row.curation?.admission_counts], ['Control status', controls?.status], ['Control counts', controls?.counts],
  ];
  $('detail-fields').replaceChildren(...fields.filter(([, item]) => item !== null && item !== undefined).map(([title, item]) => {
    const field = node('dl', undefined, 'field');
    field.append(node('dt', title), node('dd', typeof item === 'object' ? JSON.stringify(item) : String(item)));
    return field;
  }));
  const links = [];
  if (row.coverage && row.coverage.basis !== 'declared') { const anchor = node('a', 'Curriculum coverage'); anchor.href = curriculumLink(row); links.push(anchor); }
  if (row.independent_qc) {
    const anchor = node('a', 'Independent QC evidence ↗'); anchor.href = row.independent_qc.evidence_url;
    anchor.rel = 'noopener'; anchor.target = '_blank'; links.push(anchor);
  }
  if (row.assessment.status === 'complete') {
    const anchor = node('a', 'Quality assessment'); anchor.href = `assessment.html?source=${encodeURIComponent(row.id)}`; links.push(anchor);
  }
  if (row.url?.startsWith('https://')) {
    const anchor = node('a', 'Original dataset ↗'); anchor.href = row.url; anchor.rel = 'noopener'; anchor.target = '_blank'; links.push(anchor);
  }
  $('detail-links').replaceChildren(...links); $('details').showModal();
}
async function load() {
  const data = await json('api/sources');
  state.sources = data.sources;
  state.daytonaSnapshotLimit = data.daytona_snapshot_limit;
  const processed = data.sources.filter(row => row.coverage && row.coverage.basis !== 'declared');
  const examples = processed.reduce((total, row) => total + row.coverage.example_count, 0);
  $('message').textContent = `${number.format(data.sources.length)} sources · ${number.format(examples)} examples · ${processed.length} sources processed`;
  $('snapshot-info').textContent = `Curation inventory dated ${new Date(data.created_at).toLocaleDateString()}.`;
  for (const origin of [...new Set(data.sources.map(row => row.origin))].sort()) {
    const option = node('option', origin); option.value = origin; $('origin').append(option);
  }
  readLocation();
  render();
}
function viewUrl() {
  const params = new URLSearchParams();
  for (const id of ['search', 'origin', 'quality', 'use']) {
    const item = $(id).value.trim();
    if (item && item !== 'all') params.set(id, item);
  }
  if (state.sort !== 'examples') params.set('sort', state.sort);
  if (state.direction !== -1) params.set('direction', state.direction);
  return location.pathname + (params.size ? `#${params}` : '');
}
function readLocation() {
  const params = new URLSearchParams(location.hash.slice(1));
  $('filters').reset();
  for (const id of ['search', 'origin', 'quality', 'use']) if (params.has(id)) $(id).value = params.get(id);
  state.sort = params.get('sort') || 'examples';
  state.direction = params.get('direction') === '1' ? 1 : -1;
}
function update(replace = false) {
  history[replace ? 'replaceState' : 'pushState'](null, '', viewUrl());
  render();
}
for (const id of ['origin', 'quality', 'use']) $(id).addEventListener('change', () => update());
$('filters').addEventListener('submit', event => event.preventDefault());
$('search').addEventListener('input', () => update(true));
$('close-details').addEventListener('click', () => $('details').close());
$('clear-filters').addEventListener('click', () => { $('filters').reset(); update(); });
window.addEventListener('popstate', () => { readLocation(); render(); });
$('export').addEventListener('click', () => {
  const quote = item => `"${String(item ?? '').replaceAll('"', '""')}"`;
  const csv = [columns.map(([, title]) => quote(title)).join(','), ...filtered().map(row => columns.map(([key]) => quote(value(row, key))).join(','))].join('\r\n');
  const url = URL.createObjectURL(new Blob([csv], {type: 'text/csv;charset=utf-8'}));
  const anchor = node('a'); anchor.href = url; anchor.download = 'rl-data-atlas.csv'; anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});
load().catch(error => { $('message').textContent = error.message; $('message').classList.add('error'); });
