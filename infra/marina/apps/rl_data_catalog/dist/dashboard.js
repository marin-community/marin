/* Copyright The Marin Authors. SPDX-License-Identifier: Apache-2.0 */
// The landing dashboard derives every figure from the catalog payload the page
// already loads plus the retained-load history; it holds no maintained numbers.
window.AtlasDashboard = (() => {
  const number = new Intl.NumberFormat('en-US');
  const compact = new Intl.NumberFormat('en-US', {notation: 'compact', maximumFractionDigits: 1});
  const day = value => value
    ? new Date(value).toLocaleDateString('en-US', {month: 'short', day: '2-digit', year: 'numeric', timeZone: 'UTC'})
    : '—';
  const PANELS = [
    ['population', 'Tasks by source'],
    ['use', 'Train / eval'],
    ['history', 'Ingest history'],
    ['revisions', 'Revisions'],
    ['origins', 'Origins'],
    ['status', 'Status'],
  ];
  const STATUS_ORDER = ['Available', 'Pending', 'Excluded', 'Deprecated', 'Drifted', 'Removed'];
  const USE_SEGMENTS = [
    ['train', 'Train', 'seg-train'],
    ['eval', 'Eval', 'seg-eval'],
    ['unknown', 'No declared use', 'seg-muted'],
  ];
  const state = {chart: PANELS[0][0], asTable: new Set(), data: null};

  const statusClass = status => `seg-status-${String(status).toLowerCase().replaceAll(' ', '-')}`;
  const SVG_NS = 'http://www.w3.org/2000/svg';
  const admitted = row => row.filtration?.admitted_count ?? 0;
  const useKey = row => (USE_SEGMENTS.some(([key]) => key === row.intended_use) ? row.intended_use : 'unknown');
  const total = segments => segments.reduce((sum, segment) => sum + segment.value, 0);

  function useSegments(counts) {
    return USE_SEGMENTS.map(([key, name, className]) => ({name, className, value: counts[key] || 0}));
  }

  // Every bar group carries one unit and its own scale, so a panel with tasks
  // beside sources reads as two charts instead of one mixed axis.
  function barGroup(title, unit, rows) {
    const max = Math.max(1, ...rows.map(row => row.total));
    return {title, unit, max, rows};
  }

  function populationGroups(sources) {
    const bySource = new Map();
    for (const row of sources) {
      const value = admitted(row);
      if (!value) continue;
      const key = row.display_name || row.id;
      const entry = bySource.get(key) || {label: key, source: row.id, train: 0, eval: 0, unknown: 0};
      entry[useKey(row)] += value;
      bySource.set(key, entry);
    }
    const sorted = [...bySource.values()].sort((a, b) => total(useSegments(b)) - total(useSegments(a)));
    const top = sorted.slice(0, 15), rest = sorted.slice(15);
    const rows = top.map(row => {
      const segments = useSegments(row);
      return {label: row.label, segments, total: total(segments)};
    });
    const remainder = rest.length
      ? `The other ${number.format(rest.length)} sources with admitted tasks hold ${number.format(rest.reduce((sum, row) => sum + total(useSegments(row)), 0))} tasks.`
      : '';
    return {groups: [barGroup('Admitted tasks', 'tasks', rows)], remainder};
  }

  function useGroups(sources) {
    const tasks = {train: 0, eval: 0, unknown: 0}, count = {train: 0, eval: 0, unknown: 0};
    for (const row of sources) {
      const key = useKey(row);
      tasks[key] += admitted(row);
      count[key] += 1;
    }
    const taskTotal = tasks.train + tasks.eval, sourceTotal = sources.length;
    const share = (value, whole) => (whole ? `${Math.round((100 * value) / whole)}%` : '0%');
    const rowsFor = (values, whole) => USE_SEGMENTS
      .filter(([key]) => values[key] > 0)
      .map(([key, name, className]) => ({
        label: name,
        detail: share(values[key], whole),
        segments: [{name, className, value: values[key]}],
        total: values[key],
      }));
    const taskRows = rowsFor(tasks, taskTotal), sourceRows = rowsFor(count, sourceTotal);
    return {groups: [
      barGroup('Admitted tasks', 'tasks', taskRows),
      barGroup('Sources', 'sources', sourceRows),
    ]};
  }

  const originOf = row => row.origin || 'Unknown';

  function originGroups(sources) {
    const byOrigin = new Map();
    for (const row of sources) {
      const key = originOf(row);
      const entry = byOrigin.get(key) || {sources: 0, tasks: 0};
      entry.sources += 1;
      entry.tasks += admitted(row);
      byOrigin.set(key, entry);
    }
    const sorted = [...byOrigin].sort((a, b) => b[1].sources - a[1].sources);
    const top = sorted.slice(0, 10), rest = sorted.slice(10);
    const rows = top.map(([label, entry]) => ({
      label,
      detail: `${number.format(entry.tasks)} admitted tasks`,
      segments: [{name: 'Sources', className: 'seg-source', value: entry.sources}],
      total: entry.sources,
    }));
    if (rest.length) {
      const count = rest.reduce((sum, [, entry]) => sum + entry.sources, 0);
      const tasks = rest.reduce((sum, [, entry]) => sum + entry.tasks, 0);
      rows.push({
        label: `Other (${rest.length} origins)`,
        detail: `${number.format(tasks)} admitted tasks`,
        segments: [{name: 'Sources', className: 'seg-source', value: count}],
        total: count,
      });
    }
    return {groups: [barGroup('Sources', 'sources', rows)]};
  }

  function statusGroups(sources, counts, labels) {
    const tasks = {};
    for (const row of sources) tasks[row.status] = (tasks[row.status] || 0) + admitted(row);
    const present = STATUS_ORDER.filter(status => (counts[status] || 0) > 0);
    const rows = (present.length ? present : STATUS_ORDER.slice(0, 4)).map(status => ({
      label: labels[status]?.label || status,
      detail: `${number.format(tasks[status] || 0)} admitted tasks`,
      meaning: labels[status]?.meaning || '',
      segments: [{name: status, className: statusClass(status), value: counts[status] || 0}],
      total: counts[status] || 0,
    }));
    return {groups: [barGroup('Sources', 'sources', rows)]};
  }

  function historyGroups(history) {
    if (!history || history.error || !history.loads?.length) return {groups: []};
    const loads = history.loads;
    return {groups: [
      barGroup('Admitted tasks at each frozen load', 'tasks', loads.map(load => ({
        label: day(load.created_at),
        detail: `${number.format(load.total_tasks)} tasks · ${number.format(load.available_sources)} available sources`,
        segments: [{name: 'Admitted tasks', className: 'seg-source', value: load.total_tasks}],
        total: load.total_tasks,
      }))),
    ]};
  }

  // Each retained catalog load is one revision of the source list on main. The
  // catalog stores no per-dataset revision history, so this histogram counts
  // how many retained revisions carried each source instead.
  function revisionGroups(history) {
    if (!history || history.error || !history.revision_counts?.length) return {groups: []};
    const rows = history.revision_counts.map(entry => ({
      label: `${number.format(entry.revisions)} ${entry.revisions === 1 ? 'revision' : 'revisions'}`,
      detail: `${number.format(entry.sources)} sources`,
      segments: [{name: 'Sources', className: 'seg-source', value: entry.sources}],
      total: entry.sources,
    }));
    return {groups: [barGroup('Sources', 'sources', rows)]};
  }

  function panelData() {
    const {sources, counts, labels, history} = state.data;
    if (state.chart === 'use') return useGroups(sources);
    if (state.chart === 'revisions') return revisionGroups(history);
    if (state.chart === 'origins') return originGroups(sources);
    if (state.chart === 'status') return statusGroups(sources, counts, labels);
    if (state.chart === 'history') return historyGroups(history);
    return populationGroups(sources);
  }

  function panelNote(remainder) {
    const aside = remainder ? ` ${remainder}` : '';
    if (state.chart === 'population') {
      return `Admitted tasks per source, largest fifteen. The catalog does not store per-source ingest dates, so this panel shows the current admitted population instead of a fabricated time series.${aside}`;
    }
    if (state.chart === 'use') return 'Train tasks train on these sources; eval tasks stay out of TRAIN selection. Each group carries its own axis.';
    if (state.chart === 'revisions') {
      const history = state.data.history;
      if (history?.error) return `Catalog history is unavailable: ${history.error}.`;
      if (!history?.revision_counts?.length) return 'The served catalog has no retained load history, so no revisions are counted.';
      return 'Each retained catalog load is one revision of the Atlas source list on main. Bars count how many retained revisions carried a source; the catalog stores no per-dataset revision history.';
    }
    if (state.chart === 'origins') return `Sources grouped by declared origin, top ten with the remainder grouped.${aside}`;
    if (state.chart === 'status') return 'Every catalog row carries one lifecycle status; hover for the admitted tasks it holds.';
    const history = state.data.history;
    if (history?.error) return `Catalog history is unavailable: ${history.error}.`;
    if (!history || !history.loads?.length) return 'The served catalog has no retained load history.';
    if (history.loads.length === 1) {
      return `One catalog load is retained (${day(history.loads[0].created_at)}); the curve appears once a second load freezes.`;
    }
    return `Totals the catalog froze at each retained load (${history.basis === 'atlas_v2_loads' ? 'Atlas v2 loads' : 'legacy loads'}).`;
  }

  const LEGEND_ORDER = ['seg-train', 'seg-eval', 'seg-muted', 'seg-status-available', 'seg-status-pending',
    'seg-status-excluded', 'seg-status-deprecated', 'seg-status-drifted', 'seg-status-removed', 'seg-source'];

  function legendFor(groups) {
    const seen = new Map();
    for (const group of groups) {
      for (const row of group.rows) {
        for (const segment of row.segments) {
          if (!segment.value || seen.has(segment.className)) continue;
          seen.set(segment.className, segment.name);
        }
      }
    }
    if (seen.size < 2) return null;
    const legend = node('div', undefined, 'chart-legend');
    const rank = className => (LEGEND_ORDER.includes(className) ? LEGEND_ORDER.indexOf(className) : LEGEND_ORDER.length);
    for (const [className, name] of [...seen].sort(([a], [b]) => rank(a) - rank(b))) {
      const item = node('span', undefined, 'legend-item');
      item.append(node('span', undefined, `legend-swatch ${className}`), node('span', name));
      legend.append(item);
    }
    return legend;
  }

  function barRows(group) {
    const body = node('div', undefined, 'bars');
    if (!group.rows.length) {
      body.append(node('p', 'No admitted tasks match this panel.', 'chart-empty'));
      return body;
    }
    for (const row of group.rows) {
      const item = node('div', undefined, 'bar-row');
      item.tabIndex = 0;
      const label = node('span', row.label, 'bar-label');
      label.title = row.label;
      const track = node('span', undefined, 'bar-track');
      for (const segment of row.segments) {
        if (!segment.value) continue;
        const fill = node('span', undefined, `bar-fill ${segment.className}`);
        fill.style.width = `${(100 * segment.value) / group.max}%`;
        fill.title = `${segment.name}: ${number.format(segment.value)} ${group.unit}`;
        track.append(fill);
      }
      const value = node('span', number.format(row.total), 'bar-value');
      const detail = [row.detail, row.meaning].filter(Boolean).join(' · ');
      item.title = `${row.label}: ${number.format(row.total)} ${group.unit}${detail ? ` · ${detail}` : ''}`;
      item.setAttribute('aria-label', item.title);
      item.append(label, track, value);
      body.append(item);
    }
    return body;
  }

  function chartTable(groups) {
    const holder = node('div', undefined, 'chart-tables');
    for (const group of groups) {
      const wrap = node('div', undefined, 'table-wrap');
      const table = node('table', undefined, 'chart-table');
      const names = [];
      for (const row of group.rows) {
        for (const segment of row.segments) if (!names.includes(segment.name)) names.push(segment.name);
      }
      const head = node('thead'), headings = node('tr');
      headings.append(node('th', 'Item'));
      for (const name of names) headings.append(node('th', `${name} (${group.unit})`, 'num'));
      headings.append(node('th', `Total (${group.unit})`, 'num'));
      head.append(headings);
      const body = node('tbody');
      for (const row of group.rows) {
        const tr = node('tr');
        tr.append(node('td', row.label));
        for (const name of names) {
          const value = row.segments.find(segment => segment.name === name)?.value ?? 0;
          tr.append(node('td', number.format(value), 'num'));
        }
        tr.append(node('td', number.format(row.total), 'num'));
        body.append(tr);
      }
      table.append(head, body);
      wrap.append(table);
      holder.append(wrap);
    }
    return holder;
  }

  // The history panel reads as a Grafana-style step area: one axis in tasks,
  // retained loads along the time axis, and the source totals in the tooltip.
  function historyChart() {
    const loads = state.data.history.loads;
    const width = Math.max(320, Math.round($('chart').clientWidth || 720));
    const height = 220, left = 56, right = 16, top = 16, bottom = 34;
    const plotWidth = width - left - right, plotHeight = height - top - bottom;
    const max = Math.max(1, ...loads.map(load => load.total_tasks));
    const x = index => loads.length === 1 ? left + plotWidth / 2 : left + (plotWidth * index) / (loads.length - 1);
    const y = value => top + plotHeight * (1 - value / max);
    const svg = document.createElementNS(SVG_NS, 'svg');
    svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
    svg.setAttribute('width', '100%');
    svg.setAttribute('height', String(height));
    svg.setAttribute('role', 'img');
    svg.setAttribute('aria-label', `Admitted tasks at each of ${loads.length} retained catalog loads`);
    const line = document.createElementNS(SVG_NS, 'line');
    const text = document.createElementNS(SVG_NS, 'text');
    for (const [fraction, value] of [[0, max], [0.5, max / 2], [1, 0]]) {
      const rule = line.cloneNode();
      const label = y(value);
      rule.setAttribute('x1', left - 6); rule.setAttribute('x2', left + plotWidth);
      rule.setAttribute('y1', label); rule.setAttribute('y2', label);
      rule.setAttribute('class', 'chart-grid');
      svg.append(rule);
      const tick = text.cloneNode();
      tick.setAttribute('x', left - 10); tick.setAttribute('y', label + 4);
      tick.setAttribute('text-anchor', 'end'); tick.setAttribute('class', 'chart-tick');
      tick.textContent = compact.format(value);
      svg.append(tick);
    }
    const points = loads.map((load, index) => `${x(index)},${y(load.total_tasks)}`).join(' ');
    const area = document.createElementNS(SVG_NS, 'polygon');
    area.setAttribute('points', `${left},${top + plotHeight} ${points} ${loads.length > 1 ? x(loads.length - 1) : x(0)},${top + plotHeight}`);
    area.setAttribute('class', 'chart-area');
    svg.append(area);
    const path = document.createElementNS(SVG_NS, 'polyline');
    path.setAttribute('points', points);
    path.setAttribute('class', 'chart-line');
    svg.append(path);
    for (const [index, load] of loads.entries()) {
      const dot = document.createElementNS(SVG_NS, 'circle');
      dot.setAttribute('cx', x(index)); dot.setAttribute('cy', y(load.total_tasks)); dot.setAttribute('r', 4);
      dot.setAttribute('class', 'chart-dot');
      const tooltip = document.createElementNS(SVG_NS, 'title');
      tooltip.textContent = `${day(load.created_at)} · ${number.format(load.total_tasks)} tasks · ${number.format(load.available_sources)} available, ${number.format(load.pending_sources)} pending, ${number.format(load.excluded_sources)} excluded`;
      dot.append(tooltip);
      svg.append(dot);
    }
    const first = text.cloneNode();
    first.setAttribute('x', left); first.setAttribute('y', height - 10);
    first.setAttribute('class', 'chart-tick');
    first.textContent = day(loads[0].created_at);
    svg.append(first);
    if (loads.length > 1) {
      const last = text.cloneNode();
      last.setAttribute('x', left + plotWidth); last.setAttribute('y', height - 10);
      last.setAttribute('text-anchor', 'end'); last.setAttribute('class', 'chart-tick');
      last.textContent = day(loads[loads.length - 1].created_at);
      svg.append(last);
    }
    return svg;
  }

  function renderChart() {
    const holder = $('chart');
    const data = panelData();
    const groups = data.groups;
    const asTable = state.asTable.has(state.chart);
    holder.replaceChildren();
    $('chart-note').textContent = panelNote(data.remainder);
    $('chart-table-toggle').textContent = asTable ? 'Show as chart' : 'Show as table';
    $('chart-table-toggle').setAttribute('aria-pressed', String(asTable));
    if (asTable && groups.length) {
      holder.append(chartTable(groups));
      return;
    }
    if (state.chart === 'history') {
      if (state.data.history?.loads?.length) {
        holder.append(historyChart());
      } else {
        holder.append(node('p', 'No retained catalog loads are available.', 'chart-empty'));
      }
      return;
    }
    if (!groups.length) {
      const message = state.chart === 'revisions'
        ? 'The catalog reports no retained revisions.'
        : 'No catalog data is loaded.';
      holder.append(node('p', message, 'chart-empty'));
      return;
    }
    const body = node('div', undefined, 'chart-body');
    const legend = legendFor(groups);
    if (legend) body.append(legend);
    for (const group of groups) {
      const section = node('section', undefined, 'bar-group');
      const heading = node('h3', group.title, 'bar-group-title');
      heading.append(node('span', ` ${group.unit}`, 'bar-group-unit'));
      section.append(heading, barRows(group));
      body.append(section);
    }
    holder.append(body);
  }

  function renderSwitcher() {
    const holder = $('chart-switch');
    holder.replaceChildren(...PANELS.map(([id, label]) => {
      const button = node('button', label, 'segment');
      button.type = 'button';
      button.setAttribute('role', 'tab');
      button.setAttribute('aria-selected', String(state.chart === id));
      if (state.chart === id) button.classList.add('selected');
      button.addEventListener('click', () => selectChart(id));
      return button;
    }));
  }

  // The page owns the URL and the table, so it re-renders from the change event.
  function selectChart(id) {
    if (!PANELS.some(([panel]) => panel === id) || state.chart === id) return;
    state.chart = id;
    document.dispatchEvent(new CustomEvent('atlas-chart-change'));
  }

  function tile(label, value, note, attrs = {}) {
    const item = node(attrs.status ? 'button' : 'div', undefined, `tile${attrs.status ? ' tile-action' : ''}`);
    if (attrs.status) item.type = 'button';
    item.append(node('span', label, 'tile-label'), node('strong', value, 'tile-value'));
    if (note) item.append(node('span', note, 'tile-note'));
    if (attrs.title) item.title = attrs.title;
    if (attrs.status) {
      item.dataset.status = attrs.status;
      item.setAttribute('aria-label', `${label}: ${value}. Filter the table by this status.`);
      item.addEventListener('click', () => {
        $('status').value = attrs.status;
        $('status').dispatchEvent(new Event('change'));
        document.querySelector('.catalog')?.scrollIntoView({block: 'start', behavior: 'smooth'});
      });
    }
    return item;
  }

  function renderTiles() {
    const {counts, totals, loadMeta} = state.data;
    const sourceTotal = Object.values(counts).reduce((sum, value) => sum + value, 0);
    const share = value => (sourceTotal ? `${Math.round((100 * value) / sourceTotal)}% of ${number.format(sourceTotal)} sources` : '');
    const tasks = totals.train + totals.eval;
    const taskShare = value => (tasks ? `${Math.round((100 * value) / tasks)}% of ${number.format(tasks)} tasks` : '');
    const load = loadMeta?.error ? {} : loadMeta || {};
    const revision = (location.pathname.match(/\/v\/(\d+)(?:\/|$)/) || [])[1];
    const catalogNote = loadMeta?.error
      ? 'catalog metadata unavailable'
      : `build ${state.data.buildDate}${loadMeta?.created_at ? ` · catalog loaded ${day(loadMeta.created_at)}` : ''}`;
    $('dash-tiles').replaceChildren(
      tile('SOURCES AVAILABLE', number.format(counts.Available || 0), share(counts.Available || 0), {
        status: 'Available', title: 'Catalog rows whose current admission evidence is Available',
      }),
      tile('TASKS AVAILABLE', number.format(tasks), 'admitted after filtration', {
        title: 'Admitted tasks across Available sources; train and eval together',
      }),
      tile('TRAIN TASKS', number.format(totals.train), taskShare(totals.train), {
        title: 'Admitted tasks in sources declared for training',
      }),
      tile('EVAL TASKS', number.format(totals.eval), taskShare(totals.eval), {
        title: 'Admitted tasks in sources declared for evaluation; never selected for TRAIN',
      }),
      tile('SOURCES PENDING', number.format(counts.Pending || 0), share(counts.Pending || 0), {
        status: 'Pending', title: 'Catalog rows waiting on an admission stage',
      }),
      tile('SOURCES EXCLUDED', number.format(counts.Excluded || 0), share(counts.Excluded || 0), {
        status: 'Excluded', title: 'Catalog rows with a typed exclusion and its evidence',
      }),
      tile('ATLAS REVISION', revision ? `rev ${revision}` : '—', catalogNote, {
        title: 'The Atlas app revision serving this page, and the build date',
      }),
    );
  }

  function render(data) {
    state.data = data;
    renderTiles();
    renderSwitcher();
    renderChart();
  }

  function chartParam() {
    return state.chart === PANELS[0][0] ? null : state.chart;
  }

  function readChart(params) {
    const value = params.get('chart');
    state.chart = PANELS.some(([panel]) => panel === value) ? value : PANELS[0][0];
  }

  function init() {
    $('chart-switch').addEventListener('keydown', event => {
      if (!['ArrowLeft', 'ArrowRight'].includes(event.key)) return;
      const ids = PANELS.map(([id]) => id);
      const offset = event.key === 'ArrowRight' ? 1 : -1;
      const next = ids[(ids.indexOf(state.chart) + offset + ids.length) % ids.length];
      selectChart(next);
      $('chart-switch').querySelector('.selected')?.focus();
    });
    $('chart-table-toggle').addEventListener('click', () => {
      if (state.asTable.has(state.chart)) state.asTable.delete(state.chart);
      else state.asTable.add(state.chart);
      renderChart();
    });
    window.addEventListener('resize', () => {
      if (state.data && state.chart === 'history' && !state.asTable.has('history')) renderChart();
    });
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();

  return {render, chartParam, readChart, selectChart};
})();
