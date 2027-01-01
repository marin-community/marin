/* Copyright The Marin Authors. SPDX-License-Identifier: Apache-2.0 */
const number = new Intl.NumberFormat('en-US');
const resultLabels = {GOOD: 'Good', SOME_ISSUES: 'Some issues', BAD: 'Bad', UNKNOWN: 'Unknown', none: 'Not assessed'};
const resultClasses = {GOOD: 'good', SOME_ISSUES: 'some_issues', BAD: 'bad', UNKNOWN: 'unknown', none: 'unassessed'};
let useLabels = {};
let statusLabels = {};
// Both maps fill from the served canonical taxonomy (/api/taxonomy) before
// the first render; the frontend defines no Use or Status label of its own.
const oracleValidationLabels = {executed: 'Oracle executed', verifier_executed: 'Verifier executed', skipped: 'Skipped'};
const columns = [
  ['display_name', 'Source'], ['tasks', 'Tasks'], ['examples', 'Retained examples'], ['filtration', 'Filtration'], ['use', 'Use'], ['type', 'Type'], ['method', 'Method'], ['quality', 'Quality'], ['result', 'Result'],
  ['contamination', 'Contamination'], ['backends', 'Backends'], ['grading', 'Grading'], ['grader_type', 'Grader'], ['area', 'Top curriculum area'], ['updated', 'Last updated'], ['evidence', 'Evidence'], ['difficulty', 'Difficulty'],
];
// The identity and evidence columns stay visible whatever the rows say; the
// rest hide when every displayed row carries the same value. The curriculum
// area is Unknown on most rows, so it starts behind the Columns menu.
const alwaysVisible = new Set(['display_name', 'evidence']);
const defaultHidden = new Set(['area']);
const qualityOrder = {QUICK: 0, SAMPLE: 1, FULL: 2};
const state = {sources: [], sort: 'display_name', direction: 1, origin: 'all', syncedAt: null, daytonaLimit: null, history: null, columnChoice: new Map()};
let catalogCounts = {};
let loadMeta = null;
const day = value => value ? new Date(value).toLocaleDateString('en-US', {month: 'short', day: '2-digit', year: 'numeric', timeZone: 'UTC'}) : '—';

function resultKey(row) { return row.result || 'none'; }
function resultChip(row) {
  const key = resultKey(row), provisional = row.result && row.result_provisional;
  return node('span', resultLabels[key] + (provisional ? ' · provisional' : ''), `chip quality-${resultClasses[key]}${provisional ? ' result-provisional' : ''}`);
}
function value(row, key) {
  if (key === 'tasks') return AtlasDashboardMetrics.committedTasks(row);
  if (key === 'examples') return row.filtration.example_count;
  if (key === 'filtration') return row.filtration.state;
  if (key === 'use') return AtlasDashboardMetrics.useOf(row);
  if (key === 'type') return row.type;
  if (key === 'method') return (row.method_tags || ['RL']).join(' / ');
  if (key === 'quality') return qualityOrder[row.quality];
  if (key === 'result') return resultKey(row);
  if (key === 'contamination') return row.contamination_status;
  if (key === 'backends') return backendLabels(row).map(item => item.label).join('; ');
  if (key === 'grading') return row.type === 'SFT' ? 'N/A' : Object.keys(row.grading_environment?.required_counts || {}).join('; ');
  if (key === 'grader_type') return row.type === 'SFT' ? 'N/A' : row.grader_type;
  if (key === 'area') return row.coverage?.top_area?.name;
  if (key === 'updated') return row.updated_at;
  if (key === 'difficulty') return AtlasDifficulty.selected(row.difficulty, $('difficulty-model').value)?.solve_rate;
  return row[key];
}
function statusOf(row) { return row.status; }
function statusText(row) {
  // Status renders only from the served taxonomy; the source projection refuses
  // out-of-enum values, so a miss here is a client/server contract break.
  return statusLabels[row.status]?.label ?? `Unknown status "${row.status}"`;
}
function statusChip(row) {
  const chip = node('span', statusText(row), 'chip');
  chip.title = statusLabels[row.status]?.meaning || '';
  return chip;
}
function shownByDefault(row) {
  // A Datakit SFT source carries its registration receipt as Independent QC instead
  // of a sampled assessment, so it is never hidden for lack of a QUICK grade.
  const reviewed = row.type === 'SFT' || row.quality !== 'QUICK';
  return reviewed && row.result !== 'BAD' && row.status !== 'Excluded' && row.status !== 'Pending';
}
function eligible(row) {
  // Excluded and Pending rows stay out of the default view; one Status-filter click brings each back.
  if ($('status').value === 'Excluded') return row.status === 'Excluded';
  if ($('status').value === 'Pending') return row.status === 'Pending';
  return $('show-all').checked || shownByDefault(row);
}
function matchesFilters(row) {
  const search = $('search').value.trim().toLowerCase();
  const corpus = $('corpus').value;
  if (corpus === 'sft' && row.type !== 'SFT') return false;
  if (corpus === 'rl' && row.type === 'SFT') return false;
  if (state.origin !== 'all' && originOf(row) !== state.origin) return false;
  if ($('use').value !== 'all' && value(row, 'use') !== $('use').value) return false;
  if ($('type').value !== 'all' && (row.type || '') !== $('type').value) return false;
  if ($('method').value !== 'all' && !(row.method_tags || ['rl']).includes($('method').value)) return false;
  if ($('status').value !== 'all' && statusOf(row) !== $('status').value) return false;
  if ($('grader').value !== 'all' && (row.type === 'SFT' ? 'na' : (row.grader_type || 'pending')) !== $('grader').value) return false;
  if ($('quality').value !== 'all' && row.quality !== $('quality').value) return false;
  if ($('result').value !== 'all' && resultKey(row) !== $('result').value) return false;
  const text = [row.display_name, row.dataset_id, row.family, ...(row.tags || [])].join(' ').toLowerCase();
  return !search || text.includes(search);
}
function filtered() {
  return state.sources.filter(row => eligible(row) && matchesFilters(row)).sort((a, b) => {
    const x = value(a, state.sort), y = value(b, state.sort);
    if (x === null || x === undefined) return y === null || y === undefined ? a.id.localeCompare(b.id) : 1;
    if (y === null || y === undefined) return -1;
    const order = typeof x === 'number' ? x - y : String(x).localeCompare(String(y), undefined, {numeric: true});
    return order * state.direction || a.id.localeCompare(b.id);
  });
}
// The backend survey serves reviewed groups with canonical source IDs and per-member overlap.
function sourceOverlap(row) {
  return row.duplicate_group.members.find(member => member.source_id === row.id).overlap_with_canonical;
}
function collapsed(rows) {
  const groups = new Map(), entries = [];
  for (const row of rows) {
    const group = row.duplicate_group;
    if (!group?.group_id) { entries.push({row, others: []}); continue; }
    if (!groups.has(group.group_id)) { const entry = {row: null, members: []}; groups.set(group.group_id, entry); entries.push(entry); }
    groups.get(group.group_id).members.push(row);
  }
  const projected = [];
  for (const entry of entries) {
    if (!entry.members) { projected.push(entry); continue; }
    const canonicalId = entry.members[0].duplicate_group.canonical_source_id;
    const canonical = entry.members.find(row => row.id === canonicalId);
    if (!canonical) {
      projected.push(...entry.members.map(row => ({row, others: []})));
      continue;
    }
    entry.row = canonical;
    entry.others = entry.members.filter(row => row !== canonical).sort((a, b) => (sourceOverlap(b) ?? 0) - (sourceOverlap(a) ?? 0));
    delete entry.members; projected.push(entry);
  }
  return projected.sort((a, b) => rows.indexOf(a.row) - rows.indexOf(b.row));
}
const expandedGroups = new Set();

function curriculumLink(row, area) {
  const params = new URLSearchParams({source_id: row.id});
  if (area) { params.set('subject_id', area.subject_id); params.set('parent_id', area.node_id); }
  return `curriculum.html#${params}`;
}
function evidenceLink(row) { return `source.html#${new URLSearchParams({source_id: row.id})}`; }
function contaminationText(row) {
  return row.contamination_status + (row.lexical_contamination ? `: ${number.format(row.lexical_contamination.contaminated_tasks)} / ${number.format(row.lexical_contamination.measured_tasks)} overlapping tasks` : '');
}
function contaminationCell(row) {
  const cell = node('td', undefined, 'contamination-cell');
  cell.append(contaminationChip(row.contamination_status));
  cell.title = contaminationText(row) + '. Open Evidence for the measured input, exclusions and current release pin.';
  return cell;
}

// One builder per column key, so the table can render any visible subset without
// losing a cell's content, link, title or chip styling.
const cellBuilders = {
  display_name(row, context) {
    const name = node('td'), open = node('button', row.display_name, 'source-name');
    open.title = row.display_name; open.addEventListener('click', () => details(row));
    name.append(open);
    const others = context.others || [];
    if (others.length) {
      const groupId = row.duplicate_group.group_id, expanded = expandedGroups.has(groupId);
      const toggle = node('button', expanded ? '▾' : '▸', 'text-button duplicate-toggle');
      toggle.title = `${others.length} duplicate/subset member${others.length === 1 ? '' : 's'}`;
      toggle.setAttribute('aria-label', `${expanded ? 'Collapse' : 'Expand'} duplicates/subsets for ${row.display_name}`);
      toggle.setAttribute('aria-expanded', String(expanded));
      toggle.addEventListener('click', () => { expanded ? expandedGroups.delete(groupId) : expandedGroups.add(groupId); update(); });
      name.prepend(toggle);
    }
    return name;
  },
  examples(row) {
    const unknownCountLabel = {unmeasured: 'Unmeasured', pending_oracle: 'Pending oracle filtration'}[row.filtration.state] ?? 'Pending';
    const cell = node('td', row.filtration.example_count == null ? unknownCountLabel : number.format(row.filtration.example_count), 'num');
    cell.title = `Retained examples after admission filtration. Not the committed task release; see Tasks. ${row.filtration.reason || ''}`.trim();
    return cell;
  },
  tasks(row) {
    const count = AtlasDashboardMetrics.committedTasks(row);
    const cell = node('td', count == null ? '—' : number.format(count), 'num tasks-cell');
    if (row.status !== 'Available') {
      cell.title = 'No committed task release: this source is not Available. Its input population is the Retained examples column.';
    } else if (row.parent_source_id) {
      cell.title = 'Child/subset member committed task release; the catalog total counts it separately from its top-level parent.';
    } else {
      cell.title = 'Committed task release (atlas_v2_load_sources.final_task_count). Child/subset members are counted separately in the catalog total.';
    }
    return cell;
  },
  filtration(row) {
    const cell = node('td', undefined, 'filtration-cell'); cell.append(filtrationChip(row.filtration)); return cell;
  },
  use(row) { return node('td', useLabels[value(row, 'use')] ?? '—', 'use-cell'); },
  method(row) { return node('td', value(row, 'method'), 'method-cell'); },
  quality(row) {
    const cell = node('td'); cell.append(qualityChip(row.quality, row.id, '', row.quality_explanation));
    if (row.quality_review_status) cell.firstElementChild.title = [cell.firstElementChild.title, row.quality_review_status].filter(Boolean).join('. ');
    return cell;
  },
  result(row) {
    const cell = node('td', undefined, 'result-cell');
    const trigger = node('button', undefined, 'result-trigger');
    trigger.type = 'button';
    trigger.append(resultChip(row));
    const parts = [resultLabels[resultKey(row)]];
    if (row.issue_rate != null && row.result) parts.push(`Issue rate ${(100 * row.issue_rate).toFixed(2)}%`);
    if (row.independent_qc?.reviewed != null) parts.push(`Independent QC: ${number.format(row.independent_qc.reviewed)} reviewed`);
    parts.push('Click for QC details');
    trigger.title = parts.join(' · ');
    trigger.setAttribute('aria-label', `${row.display_name}: ${parts.join(', ')}`);
    trigger.addEventListener('click', () => details(row));
    cell.append(trigger);
    return cell;
  },
  contamination(row) { return contaminationCell(row); },
  backends(row) { const cell = node('td', undefined, 'backends-cell'); cell.append(backendLink(row, state.daytonaLimit)); return cell; },
  grading(row) { const cell = node('td'); cell.append(gradingChips(row)); return cell; },
  grader_type(row) { const cell = node('td', undefined, 'grader-cell'); cell.append(graderChip(row)); return cell; },
  area(row) {
    const cell = node('td');
    if (row.coverage?.top_area) {
      const anchor = node('a', row.coverage.top_area.name, 'area-link');
      anchor.href = curriculumLink(row, row.coverage.top_area);
      anchor.title = `${number.format(row.coverage.top_area.instances)} placed examples in this subject`;
      cell.append(anchor);
    } else if (row.coverage?.unavailable_reason?.startsWith('Not yet computed for this pin')) {
      const stale = node('span', 'Unknown (stale pin)', 'muted stale-pin');
      stale.title = `${row.coverage.unavailable_reason}. The curriculum alignment awaits the re-pinned source's projection pass.`;
      cell.append(stale);
    } else {
      const gap = node('span', 'Unknown', 'muted'); gap.title = row.coverage?.unavailable_reason || 'No curriculum release covers this source'; cell.append(gap);
    }
    return cell;
  },
  type(row) {
    const cell = node('td', undefined, 'type-cell');
    const label = String(row.type || '').trim();
    const slug = label.toLowerCase();
    cell.append(node('span', label, `chip type-chip type-${slug}`));
    return cell;
  },
  updated(row) {
    const cell = node('td', day(row.updated_at), 'date-cell');
    cell.title = row.updated_at ? 'Load time of the selected catalog snapshot (UTC)' : 'Catalog load time unavailable';
    return cell;
  },
  evidence(row) {
    const cell = node('td'), link = node('a', 'Evidence →', 'evidence-link'); link.href = evidenceLink(row); cell.append(link);
    if (row.consumer_findings?.length) {
      const flag = node('span', ' ⚑', 'consumer-advisory');
      flag.setAttribute('aria-hidden', 'true'); link.append(flag);
      link.title = `Consumer advisory: ${row.consumer_findings.join(', ')}`;
      link.setAttribute('aria-label', 'Evidence: consumer advisory');
    }
    return cell;
  },
  difficulty(row) { const cell = node('td', undefined, 'difficulty-cell'); cell.append(AtlasDifficulty.inline(row.difficulty, row.id)); return cell; },
};

function cellsFor(row, context) {
  return new Map(columns.map(([key]) => [key, cellBuilders[key](row, context)]));
}

// A column hides by default when its displayed value repeats for four rows in
// five: beyond that the column carries little signal, and hiding it keeps the
// table inside a 1440 px window. Identity and Evidence stay visible, and every
// hidden column is one click away in the Columns menu.
const AUTO_HIDE_SHARE = 0.8;
const AUTO_HIDE_MINIMUM_ROWS = 10;

function columnShares(prepared) {
  const shares = new Map();
  if (prepared.length < AUTO_HIDE_MINIMUM_ROWS) return shares;
  for (const [key] of columns) {
    if (alwaysVisible.has(key)) continue;
    const counts = new Map();
    for (const entry of prepared) {
      const value = entry.cells.get(key).textContent.trim();
      counts.set(value, (counts.get(value) || 0) + 1);
    }
    shares.set(key, Math.max(...counts.values()) / prepared.length);
  }
  return shares;
}

function visibleColumns(prepared) {
  const shares = columnShares(prepared);
  return columns.filter(([key]) => {
    const choice = state.columnChoice.get(key);
    if (choice !== undefined) return choice;
    if (defaultHidden.has(key)) return false;
    return (shares.get(key) ?? 0) < AUTO_HIDE_SHARE;
  });
}

function renderColumnsMenu(prepared) {
  const shares = columnShares(prepared);
  $('columns-list').replaceChildren(...columns.map(([key, title]) => {
    const label = node('label', undefined, 'menu-item');
    const input = node('input');
    input.type = 'checkbox';
    const share = shares.get(key);
    const uniform = share !== undefined && share >= AUTO_HIDE_SHARE;
    const hidden = defaultHidden.has(key);
    input.checked = state.columnChoice.get(key) ?? !(uniform || hidden);
    input.disabled = alwaysVisible.has(key);
    input.addEventListener('change', () => {
      state.columnChoice.set(key, input.checked);
      update();
    });
    label.append(input, node('span', title + (uniform ? ` · ${Math.round(100 * share)}% of rows` : hidden ? ' · hidden by default' : '')));
    return label;
  }));
  const reset = node('button', 'Reset column widths', 'text-button menu-reset');
  reset.type = 'button';
  reset.addEventListener('click', () => AtlasColumns.reset(document.querySelector('.source-table'), visibleColumns(prepared)));
  $('columns-list').append(reset);
}

function render() {
  // The cards below read their first-available dates from the dashboard payload,
  // so the dashboard receives the render before the table and cards are built.
  AtlasDashboard.render({
    sources: state.sources,
    counts: catalogCounts,
    labels: statusLabels,
    history: state.history,
    loadMeta,
    buildDate: loadMeta?.created_at ? String(loadMeta.created_at).slice(0, 10) : '',
  });
  const rows = filtered();
  const entries = collapsed(rows);
  const displayed = entries.flatMap(({row, others}) => [row, ...(expandedGroups.has(row.duplicate_group?.group_id) ? others : [])]);
  const prepared = entries.flatMap(({row, others}) => {
    const groupId = row.duplicate_group?.group_id;
    const open = groupId && expandedGroups.has(groupId);
    return [{row, others, canonical: false}, ...(open ? others.map(other => ({row: other, others: [], canonical: true})) : [])];
  }).map(entry => ({...entry, cells: cellsFor(entry.row, entry)}));
  const visible = visibleColumns(prepared);

  $('headers').replaceChildren(...visible.map(([key, title]) => {
    const th = node('th'); th.scope = 'col'; th.setAttribute('aria-label', title);
    if (key === 'examples') th.className = 'num';
    if (['evidence', 'examples'].includes(key) || (key === 'difficulty' && $('difficulty-model').value === 'all')) {
      th.append(node('span', title, 'header-label')); return th;
    }
    const button = node('button', title);
    th.setAttribute('aria-sort', state.sort === key ? state.direction === 1 ? 'ascending' : 'descending' : 'none');
    if (state.sort === key) button.append(node('span', state.direction === 1 ? '↑' : '↓', 'sort-indicator'));
    button.addEventListener('click', () => {
      state.direction = state.sort === key ? -state.direction : ['quality', 'updated', 'difficulty'].includes(key) ? -1 : 1;
      state.sort = key; update();
    });
    th.append(button); return th;
  }));
  $('rows').replaceChildren(...prepared.map(entry => {
    const tr = node('tr', undefined, entry.canonical ? 'duplicate-member' : '');
    tr.dataset.sourceId = entry.row.id;
    tr.append(...visible.map(([key]) => entry.cells.get(key)));
    return tr;
  }));
  $('empty').hidden = displayed.length > 0;
  $('cards-empty').hidden = entries.length > 0;
  $('cards').replaceChildren(...entries.map(({row, others}) => sourceCard(row, others)));
  for (const [element, control] of secondaryFilters) element.classList.toggle('active', control.value !== 'all');
  renderColumnsMenu(prepared);
  AtlasColumns.attach(document.querySelector('.source-table'), visible);
  const scopeAvailable = rows.filter(row => AtlasDashboardMetrics.isAvailable(row) && AtlasDashboardMetrics.isTopLevel(row));
  const accounting = AtlasDashboardMetrics.tableAccounting(state.sources, scopeAvailable);
  renderFiltrationBar(rows, entries, accounting);
}
function renderFiltrationBar(rows, entries, accounting) {
  const host = $('filtration-bar');
  if (!host) return;
  const total = accounting.totalCanonical;
  const nonAvailableView = $('status').value === 'Excluded' || $('status').value === 'Pending';
  const segments = nonAvailableView
    ? [
        {key: 'shown', label: 'Shown', count: entries.length, cls: 'filtration-seg--shown'},
        {key: 'hidden', label: 'Other statuses', count: Math.max(0, state.sources.length - rows.length), cls: 'filtration-seg--hidden'},
      ]
    : [
        {key: 'shown', label: 'Shown', count: accounting.presented, cls: 'filtration-seg--shown'},
        {key: 'dupes', label: 'Duplicates folded', count: accounting.foldedDuplicates, cls: 'filtration-seg--dupes'},
        {key: 'hidden', label: 'Filtered out', count: accounting.hidden, cls: 'filtration-seg--hidden'},
      ];
  const denom = Math.max(1, nonAvailableView ? state.sources.length : total);
  const track = node('div', undefined, 'filtration-track');
  track.setAttribute('role', 'img');
  track.setAttribute('aria-label', segments.map(seg => `${seg.label}: ${number.format(seg.count)}`).join(', '));
  for (const seg of segments) {
    if (!seg.count) continue;
    const bar = node('span', undefined, `filtration-seg ${seg.cls}`);
    bar.style.width = `${(100 * seg.count) / denom}%`;
    bar.title = `${seg.label}: ${number.format(seg.count)} (${Math.round((100 * seg.count) / denom)}%)`;
    track.append(bar);
  }
  const legend = node('div', undefined, 'filtration-legend');
  for (const seg of segments) {
    const item = node('span', undefined, 'filtration-stat');
    item.append(node('span', undefined, `filtration-dot ${seg.cls}`), node('span', `${seg.label} ${number.format(seg.count)}`));
    legend.append(item);
  }
  if (!nonAvailableView && accounting.foldedChildren > 0) {
    const childItem = node('span', undefined, 'filtration-stat filtration-stat--muted');
    childItem.append(node('span', `Child subsets ${number.format(accounting.foldedChildren)}`));
    legend.append(childItem);
  }
  host.replaceChildren(track, legend);
}
function independentQcDetail(row) {
  const qc = row.independent_qc;
  if (!qc) return null;
  const wrap = node('div', undefined, 'independent-qc-detail');
  const verdictKey = String(qc.verdict || '').toUpperCase();
  const label = resultLabels[verdictKey] ?? resultLabels[qc.verdict] ?? qc.verdict;
  const cls = resultClasses[verdictKey] ?? resultClasses[qc.verdict] ?? 'unassessed';
  wrap.append(node('span', label, `chip quality-${cls}`));
  const reviewedText = qc.admitted === null || qc.admitted === undefined
    ? `${number.format(qc.reviewed)} reviewed`
    : `${number.format(qc.admitted)} admitted of ${number.format(qc.reviewed)} reviewed`;
  wrap.append(' ', node('span', reviewedText));
  if (qc.method) wrap.append(node('div', qc.method, 'muted'));
  if (qc.evidence_url) {
    const link = receiptLink(qc.evidence_url, 'QC receipt ↗');
    wrap.append(node('div', undefined, 'independent-qc-link'));
    wrap.lastElementChild.append(link);
  }
  return wrap;
}
function statusSlug(status) { return String(status || '').toLowerCase().replaceAll(' ', '-'); }
// Mobile carries two lines on the card face: the name with its status, then the
// task count, declared use, quality and sampled result as inline chips.
function sourceCard(row, others) {
  const card = node('details', undefined, 'source-card');
  const summary = node('summary');
  const name = node('span', row.display_name, 'card-name');
  name.title = row.display_name;
  const chip = node('span', statusText(row), `chip card-chip status-${statusSlug(row.status)}`);
  chip.title = statusLabels[row.status]?.meaning || '';
  const meta = node('div', undefined, 'card-meta');
  // The card reports the same committed task release the tiles, charts and
  // table Tasks column count; a source without a release shows none.
  const tasks = AtlasDashboardMetrics.committedTasks(row);
  const count = node('span', tasks == null ? 'No release' : `${number.format(tasks)} tasks`, 'card-chip card-count');
  count.title = tasks == null
    ? 'No committed task release: this source is not Available. Its input population is the Retained examples column.'
    : row.filtration.reason;
  const useName = {train: 'Train', eval: 'Eval'}[value(row, 'use')] ?? 'Eval';
  const use = node('span', useName, 'card-chip');
  use.title = useLabels[value(row, 'use')] ?? 'Eval';
  const quality = node('span', row.quality, `chip card-chip level level-${row.quality.toLowerCase()}`);
  quality.title = qualityExplanationText(row.quality_explanation);
  const result = resultChip(row);
  result.className += ' card-chip';
  result.title = result.textContent;
  result.textContent = resultLabels[resultKey(row)];
  meta.append(count, use, quality, result);
  const body = node('div', undefined, 'card-body');
  const field = (title, content) => {
    const dl = node('dl', undefined, 'card-field'), dd = node('dd');
    if (content instanceof Node) dd.append(content); else dd.textContent = content ?? '—';
    dl.append(node('dt', title), dd);
    body.append(dl);
  };
  field('Origin', originOf(row));
  const first = AtlasDashboard.firstAvailable().get(row.id);
  if (first) field('First available', first);
  field('Filtration', filtrationChip(row.filtration));
  field('Method', value(row, 'method'));
  field('Top area', row.coverage?.top_area?.name ?? 'Unknown');
  field('Last updated', day(row.updated_at));
  if (others.length) field('Duplicate group', `${others.length} folded duplicate/subset member${others.length === 1 ? '' : 's'}`);
  const actions = node('div', undefined, 'card-actions');
  const full = node('button', 'Full details', 'text-button');
  full.type = 'button'; full.addEventListener('click', () => details(row));
  const evidence = node('a', 'Evidence →', 'evidence-link'); evidence.href = evidenceLink(row);
  actions.append(full, evidence);
  body.append(actions);
  summary.append(name, chip, meta);
  card.append(summary, body);
  return card;
}
function details(row) {
  $('detail-name').textContent = row.display_name; $('detail-notes').textContent = row.notes;
  $('detail-difficulty-bars').replaceChildren(AtlasDifficulty.comparison(row.difficulty));
  const controls = row.curation?.verification;
  const fields = [
    ['Origin', originOf(row)], ['Build path', row.build_path], ['Status', statusChip(row)], ['Quality', row.quality],
    ['Result', resultLabels[resultKey(row)] + (row.result && row.result_provisional ? ' · provisional' : '')],
    ['Issue rate', row.issue_rate == null || !row.result ? null : `${(100 * row.issue_rate).toFixed(2)}%`],
    ['Independent QC', independentQcDetail(row)],
    ['First available', AtlasDashboard.firstAvailable().get(row.id)],
    ['Content review', row.quality_review_status],
    ['Consumer advisory', row.consumer_findings?.join(', ')],
    ['Consumer user ruling', row.consumer_decision?.user_ruling],
    ...filtrationRows(row), ['Use', useLabels[value(row, 'use')] ?? '—'], ['Method', value(row, 'method')],
    ['Coverage basis', row.coverage?.basis], ['Coverage gap', row.coverage?.unavailable_reason],
    ['Sampled grader qualification', row.oracle_validation && (oracleValidationLabels[row.oracle_validation] ?? row.oracle_validation)],
    ['Daytona', daytonaLabel(row.daytona)], ['Daytona evidence', row.daytona.reason || row.daytona.basis],
    ['Contamination', contaminationChip(row.contamination_status)], ['Lexical measurement', contaminationText(row)],
    ['Last updated', row.updated_at ? day(row.updated_at) : null], ['Input rows', row.task_count], ['Source ID', row.id],
    ['Dataset revision', row.dataset_revision], ['Pipeline', row.pipeline?.name], ['Curation', row.curation?.status],
    ['Control status', controls?.status], ['Control counts', controls?.counts],
    ['Duplicate group', row.duplicate_group && `${row.duplicate_group.group_id}; canonical ${row.duplicate_group.canonical_source_id}`],
    ['Cross-source overlap', overlapEvidence(row, state.sources)],
    ['Grading boundary required', gradingChips(row)], ['Grading census', row.grading_environment],
    ['Backend fit by role', backendDetails(row)],
    ['Lexical measurement method', row.lexical_contamination && `${row.lexical_contamination.ngram_length}-gram overlap`],
    ['Matched evaluation sets', row.lexical_contamination?.matched_evals],
  ];
  $('detail-fields').replaceChildren(...fields.filter(([, item]) => item !== null && item !== undefined).map(([title, item]) => {
    const field = node('dl', undefined, 'field');
    const value = node('dd');
    value.append(readableRecord(item));
    field.append(node('dt', title), value);
    return field;
  }));
  const links = [];
  const remediated = remediatedReleaseLink(row); if (remediated) links.push(remediated);
  if (row.lexical_contamination?.evidence_url) links.push(receiptLink(row.lexical_contamination.evidence_url, 'Lexical measurement receipt ↗'));
  if (row.oracle_inventory) links.push(receiptLink(row.oracle_inventory.evidence_url, 'Full-population oracle inventory ↗'));
  const evidence = node('a', 'All quality evidence'); evidence.href = evidenceLink(row); links.push(evidence);
  if (row.coverage?.top_area) { const anchor = node('a', 'Curriculum coverage'); anchor.href = curriculumLink(row); links.push(anchor); }
  if (row.assessment.status === 'complete') { const anchor = node('a', 'Sampled review'); anchor.href = `assessment.html?source=${encodeURIComponent(row.id)}`; links.push(anchor); }
  const datasets = datasetLinks(row);
  if (datasets) links.push(datasets);
  if (row.within_source_dedup?.drop_manifest_uri) {
    const anchor = node('a', 'Duplicate exclusions in Filer ↗');
    anchor.href = `https://filer.marina.oa.dev/#${encodeURIComponent(row.within_source_dedup.drop_manifest_uri)}`;
    links.push(anchor);
  }
  $('detail-links').replaceChildren(...links); $('details').showModal();
}
function renderOrigins() {
  const selected = state.origin;
  const origins = ['all', ...[...new Set(state.sources.map(originOf))].sort()];
  const control = $('origin');
  control.replaceChildren(...origins.map(origin => new Option(origin === 'all' ? 'All origins' : origin, origin)));
  control.value = origins.includes(selected) ? selected : 'all';
  state.origin = control.value;
}
async function load() {
  const [data, inventory, taxonomy, catalogHistory, meta] = await Promise.all([
    json('api/sources?projection=table'),
    json('measurements/oracle-inventory.json'),
    loadTaxonomy(),
    json('api/catalog-history').catch(error => ({error: error.message})),
    json('api/load-meta').catch(error => ({error: error.message})),
  ]);
  useLabels = Object.fromEntries(Object.entries(taxonomy.use).map(([value, entry]) => [value, entry.label]));
  statusLabels = Object.fromEntries(Object.entries(taxonomy.status).map(([value, entry]) => [value, entry]));
  const statusFilter = $('status');
  const selected = statusFilter.value;
  statusFilter.replaceChildren(new Option('All statuses', 'all'));
  for (const [value, entry] of Object.entries(taxonomy.status)) statusFilter.append(new Option(entry.label, value));
  if (![...statusFilter.options].some(option => option.value === selected)) statusFilter.value = 'all';
  state.sources = data.sources.map(source => ({...source, oracle_inventory: boundOracleInventory(source, inventory)}));
  catalogCounts = data.counts;
  state.history = catalogHistory;
  loadMeta = meta;
  state.syncedAt = data.synced_at;
  state.daytonaLimit = data.daytona_snapshot_limit;
  $('message').hidden = true;
  readLocation();
  renderOrigins();
  history.replaceState(null, '', viewUrl());
  render();
}
function viewUrl() {
  const params = new URLSearchParams();
  for (const id of ['search', 'corpus', 'status', 'use', 'type', 'method', 'quality', 'result', 'grader', 'difficulty-model']) {
    const item = $(id).value.trim();
    if (item && item !== 'all') params.set(id, item);
  }
  if (state.origin !== 'all') params.set('origin', state.origin);
  if ($('show-all').checked) params.set('all', '1');
  if (expandedGroups.size) params.set('expanded', [...expandedGroups].sort().join(','));
  if (state.columnChoice.size) params.set('cols', [...state.columnChoice].map(([key, shown]) => `${shown ? '+' : '-'}${key}`).join(','));
  if (state.sort !== 'display_name') params.set('sort', state.sort);
  if (state.direction !== 1) params.set('direction', state.direction);
  const chart = AtlasDashboard.chartParam();
  if (chart) for (const [key, item] of new URLSearchParams(chart)) params.set(key, item);
  return location.pathname + (params.size ? `#${params}` : '');
}
function readLocation() {
  const params = new URLSearchParams(location.hash.slice(1));
  $('filters').reset(); $('search').value = params.get('search') || '';
  for (const id of ['corpus', 'status', 'use', 'type', 'method', 'quality', 'result', 'grader']) if (params.has(id)) $(id).value = params.get(id);
  if (AtlasDifficulty.solvers.includes(params.get('difficulty-model'))) $('difficulty-model').value = params.get('difficulty-model');
  $('show-all').checked = params.get('all') === '1';
  expandedGroups.clear();
  for (const group of (params.get('expanded') || '').split(',').filter(Boolean)) expandedGroups.add(group);
  state.columnChoice.clear();
  for (const item of (params.get('cols') || '').split(',').filter(Boolean)) {
    state.columnChoice.set(item.slice(1), item.startsWith('+'));
  }
  state.origin = params.get('origin') === 'Task Trove' ? 'TaskTrove' : params.get('origin') || 'all';
  const sortable = columns.filter(([key]) => !['examples', 'evidence'].includes(key)).map(([key]) => key);
  state.sort = sortable.includes(params.get('sort')) ? params.get('sort') : 'display_name';
  state.direction = params.get('direction') === '-1' ? -1 : 1;
  AtlasDashboard.readChart(params);
}
function update(replace = false) {
  history[replace ? 'replaceState' : 'pushState'](null, '', viewUrl());
  render();
}
for (const id of ['corpus', 'status', 'use', 'type', 'method', 'quality', 'result', 'grader']) $(id).addEventListener('change', () => update());
$('origin').addEventListener('change', () => { state.origin = $('origin').value; update(); });
$('difficulty-model').addEventListener('change', () => {
  state.sort = $('difficulty-model').value === 'all' ? 'display_name' : 'difficulty';
  state.direction = state.sort === 'difficulty' ? -1 : 1;
  update();
});
$('show-all').addEventListener('change', () => update());
document.addEventListener('atlas-chart-change', () => update());
$('filters').addEventListener('submit', event => event.preventDefault());
// Secondary filters collapse on narrow screens; one control reveals them and
// any active filter stays visible.
const secondaryFilters = [...document.querySelectorAll('#filters [data-secondary]')]
  .map(element => [element, element.matches('button') ? null : element.querySelector('select, input')])
  .filter(([, control]) => control);
$('toggle-filters').addEventListener('click', () => {
  const form = $('filters');
  const expanded = form.dataset.expanded !== 'true';
  form.dataset.expanded = String(expanded);
  $('toggle-filters').setAttribute('aria-expanded', String(expanded));
  $('toggle-filters').textContent = expanded ? 'Fewer filters' : 'More filters';
});
// A control focused past a horizontal scroller's edge stays mostly offscreen: the browser's
// focus scroll reveals only its leading edge, so a keyboard user cannot see what they
// reached. Scroll the scroller until the focused control is fully inside it.
function revealInScroller(scroller, control) {
  const margin = 12;
  const box = scroller.getBoundingClientRect(), target = control.getBoundingClientRect();
  if (target.left < box.left + margin) scroller.scrollLeft -= box.left + margin - target.left;
  else if (target.right > box.right - margin) scroller.scrollLeft += target.right - (box.right - margin);
}
document.querySelector('.source-table').addEventListener('focusin', event => {
  const control = event.target.closest('#headers button, #headers .column-resize-handle');
  const scroller = control?.closest('.table-scroller');
  if (scroller) revealInScroller(scroller, control);
});
$('search').addEventListener('input', () => update(true));
// The catalog clips its children, so the Columns panel is fixed-positioned; it
// still has to open under its own button wherever the page is scrolled.
const columnsMenu = $('columns-menu');
columnsMenu.addEventListener('toggle', () => {
  if (!columnsMenu.open) return;
  const body = $('columns-list'), anchor = columnsMenu.querySelector('summary').getBoundingClientRect();
  body.style.top = `${Math.round(anchor.bottom + 6)}px`;
  body.style.right = `${Math.round(innerWidth - anchor.right)}px`;
  body.style.maxHeight = `${Math.max(160, Math.round(innerHeight - anchor.bottom - 24))}px`;
});
$('close-details').addEventListener('click', () => $('details').close());
function resetFilters() {
  $('filters').reset(); $('search').value = ''; state.origin = 'all'; $('origin').value = 'all';
  state.sort = 'display_name'; state.direction = 1; expandedGroups.clear(); state.columnChoice.clear();
}
$('clear-filters').addEventListener('click', () => { resetFilters(); update(); });
$('show-everything').addEventListener('click', () => {
  resetFilters(); $('show-all').checked = true;
  for (const row of state.sources) if (row.duplicate_group) expandedGroups.add(row.duplicate_group.group_id);
  update();
});
window.addEventListener('popstate', () => { readLocation(); renderOrigins(); render(); });
$('export').addEventListener('click', () => {
  const quote = item => `"${String(item ?? '').replaceAll('"', '""')}"`;
  const fields = columns.filter(([key]) => key !== 'evidence');
  const cell = (row, key) => key === 'quality' ? row.quality : value(row, key);
  const csv = [fields.map(([, title]) => quote(title)).join(','), ...filtered().map(row => fields.map(([key]) => quote(cell(row, key))).join(','))].join('\r\n');
  const url = URL.createObjectURL(new Blob([csv], {type: 'text/csv;charset=utf-8'}));
  const anchor = node('a'); anchor.href = url; anchor.download = 'rl-data-atlas.csv'; anchor.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
});
load().catch(error => { $('message').hidden = false; $('message').textContent = error.message; $('message').classList.add('error'); });
