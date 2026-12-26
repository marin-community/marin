/* Copyright The Marin Authors. SPDX-License-Identifier: Apache-2.0 */
// The landing dashboard derives every figure from the catalog payload the page
// already loads plus the released-catalog history; it holds no maintained numbers.
window.AtlasDashboard = (() => {
  const number = new Intl.NumberFormat('en-US');
  const compact = new Intl.NumberFormat('en-US', {notation: 'compact', maximumFractionDigits: 1});
  const day = value => value
    ? new Date(value).toLocaleDateString('en-US', {month: 'short', day: '2-digit', year: 'numeric', timeZone: 'UTC'})
    : '—';
  const shortDay = value => value
    ? new Date(value).toLocaleDateString('en-US', {month: 'short', day: '2-digit', timeZone: 'UTC'})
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
  const GROUPS = [
    ['source', 'Source'],
    ['origin', 'Origin'],
    ['domain', 'Domain'],
  ];
  const state = {chart: PANELS[0][0], groupBy: 'source', asTable: new Set(), data: null, names: new Map()};
  const firstAvailableCache = {history: null, dates: new Map()};

  const statusClass = status => `seg-status-${String(status).toLowerCase().replaceAll(' ', '-')}`;
  const SVG_NS = 'http://www.w3.org/2000/svg';
  const admitted = row => row.filtration?.admitted_count ?? 0;
  const useKey = row => (USE_SEGMENTS.some(([key]) => key === row.intended_use) ? row.intended_use : 'unknown');
  const total = segments => segments.reduce((sum, segment) => sum + segment.value, 0);
  const history = () => state.data?.history || {};

  function useSegments(counts) {
    return USE_SEGMENTS.map(([key, name, className]) => ({name, className, value: counts[key] || 0}));
  }

  // The full source name for a chart label: the served display name when the
  // source is in the catalog, else its catalogue "@org:dataset" identifier.
  function sourceName(sourceId) {
    return state.names.get(sourceId) || sourceId.replace(':', ' · ');
  }

  // Every bar group carries one unit and its own scale, so a panel with tasks
  // beside sources reads as two charts instead of one mixed axis.
  function barGroup(title, unit, rows) {
    const max = Math.max(1, ...rows.map(row => row.total));
    return {title, unit, max, rows};
  }

  const groupKey = row => {
    if (state.groupBy === 'origin') return row.origin || 'Unknown';
    if (state.groupBy === 'domain') return row.coverage?.top_area?.name || 'No curriculum area';
    return row.display_name || row.id;
  };

  function populationGroups(sources) {
    const byGroup = new Map();
    for (const row of sources) {
      const key = groupKey(row);
      const entry = byGroup.get(key) || {label: key, train: 0, eval: 0, unknown: 0, sources: 0};
      entry[useKey(row)] += admitted(row);
      entry.sources += 1;
      byGroup.set(key, entry);
    }
    const sorted = [...byGroup.values()]
      .filter(entry => total(useSegments(entry)) > 0)
      .sort((a, b) => total(useSegments(b)) - total(useSegments(a)));
    const limit = state.groupBy === 'source' ? 15 : 12;
    const rows = sorted.slice(0, limit).map(entry => {
      const segments = useSegments(entry);
      return {
        label: entry.label,
        detail: state.groupBy === 'source' ? '' : `${number.format(entry.sources)} sources`,
        segments,
        total: total(segments),
      };
    });
    const rest = sorted.slice(limit);
    if (rest.length) {
      const merged = {train: 0, eval: 0, unknown: 0};
      for (const entry of rest) for (const key of Object.keys(merged)) merged[key] += entry[key];
      const segments = useSegments(merged);
      rows.push({
        label: `Other (${number.format(rest.length)} ${state.groupBy === 'source' ? 'sources' : 'groups'})`,
        detail: `${number.format(rest.reduce((sum, entry) => sum + entry.sources, 0))} sources`,
        segments,
        total: total(segments),
      });
    }
    const title = {source: 'Admitted tasks per source', origin: 'Admitted tasks per origin', domain: 'Admitted tasks per domain'};
    return {groups: [barGroup(title[state.groupBy], 'tasks', rows)]};
  }

  function useGroups(sources) {
    const tasks = {train: 0, eval: 0, unknown: 0}, count = {train: 0, eval: 0, unknown: 0};
    for (const row of sources) {
      const key = useKey(row);
      tasks[key] += admitted(row);
      count[key] += 1;
    }
    const taskTotal = tasks.train + tasks.eval + tasks.unknown, sourceTotal = sources.length;
    const share = (value, whole) => (whole ? `${Math.round((100 * value) / whole)}%` : '0%');
    const rowsFor = (values, whole) => USE_SEGMENTS
      .filter(([key]) => values[key] > 0)
      .map(([key, name, className]) => ({
        label: name,
        detail: share(values[key], whole),
        segments: [{name, className, value: values[key]}],
        total: values[key],
      }));
    return {groups: [
      barGroup('Admitted tasks', 'tasks', rowsFor(tasks, taskTotal)),
      barGroup('Sources', 'sources', rowsFor(count, sourceTotal)),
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

  // Revisions are the distinct dataset pins published for a source: the
  // archived upstream revision plus the published task-release hash.
  function revisionGroups() {
    const data = history();
    const groups = [];
    const top = data.revision_top || [];
    if (top.length) {
      groups.push(barGroup('Most revised sources', 'pins', top.map(entry => ({
        label: sourceName(entry.source_id),
        source: entry.source_id,
        segments: [{name: 'Dataset pins', className: 'seg-source', value: entry.revisions}],
        total: entry.revisions,
      }))));
    }
    const histogram = data.revision_histogram || [];
    if (histogram.length) {
      groups.push(barGroup('Sources by pin count', 'sources', histogram.map(entry => ({
        label: `${number.format(entry.revisions)} ${entry.revisions === 1 ? 'pin' : 'pins'}`,
        detail: `${number.format(entry.revisions * entry.sources)} pins in total`,
        segments: [{name: 'Sources', className: 'seg-source', value: entry.sources}],
        total: entry.sources,
      }))));
    }
    return {groups};
  }

  function panelData() {
    const {sources, counts, labels} = state.data;
    if (state.chart === 'use') return useGroups(sources);
    if (state.chart === 'revisions') return revisionGroups();
    if (state.chart === 'origins') return originGroups(sources);
    if (state.chart === 'status') return statusGroups(sources, counts, labels);
    return populationGroups(sources);
  }

  function panelNote() {
    const releases = history().releases || [];
    if (state.chart === 'population') {
      const by = {source: 'source', origin: 'origin', domain: 'curriculum domain'}[state.groupBy];
      const limit = state.groupBy === 'source' ? 15 : 12;
      return `Admitted tasks by ${by}, largest ${limit} with the remainder grouped.`;
    }
    if (state.chart === 'use') return 'Admitted tasks and declared sources by use; each group carries its own axis.';
    if (state.chart === 'revisions') {
      const pins = (history().revision_histogram || []).reduce((sum, entry) => sum + entry.sources, 0);
      return pins
        ? 'Distinct dataset pins per source: archived upstream revisions plus published task releases.'
        : 'No published dataset pins are recorded for the served catalog.';
    }
    if (state.chart === 'origins') return 'Sources by declared origin, largest ten with the remainder grouped.';
    if (state.chart === 'status') return 'Catalog rows by lifecycle status.';
    if (!releases.length) return 'No released catalog history is retained.';
    return `Released catalog totals: ${number.format(releases.length)} releases since ${shortDay(releases[0].released_at)}.`;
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

  function chartTable(groups, unitLabel = group => group.unit) {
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
      for (const name of names) headings.append(node('th', `${name} (${unitLabel(group)})`, 'num'));
      headings.append(node('th', `Total (${unitLabel(group)})`, 'num'));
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

  function releaseTable(releases) {
    const holder = node('div', undefined, 'chart-tables');
    const wrap = node('div', undefined, 'table-wrap');
    const table = node('table', undefined, 'chart-table release-table');
    const head = node('thead'), headings = node('tr');
    for (const [title, className] of [['Released', ''], ['Available sources', 'num'], ['Train tasks', 'num'],
      ['Eval tasks', 'num'], ['Total tasks', 'num']]) {
      headings.append(node('th', title, className));
    }
    head.append(headings);
    const body = node('tbody');
    for (const release of [...releases].reverse()) {
      const tr = node('tr');
      tr.append(node('td', day(release.released_at)));
      tr.append(node('td', number.format(release.available_sources), 'num'));
      tr.append(node('td', number.format(release.train_tasks), 'num'));
      tr.append(node('td', number.format(release.eval_tasks), 'num'));
      tr.append(node('td', number.format(release.total_tasks), 'num'));
      body.append(tr);
    }
    table.append(head, body);
    wrap.append(table);
    holder.append(wrap);
    return holder;
  }

  // The release history reads as a Grafana-style pair of time series: stacked
  // train/eval tasks and available sources, both plotted against release time.
  function historyCharts() {
    const releases = history().releases || [];
    const host = node('div', undefined, 'history-charts');
    const legend = node('div', undefined, 'chart-legend');
    for (const [className, name] of [['seg-train', 'Train tasks'], ['seg-eval', 'Eval tasks'], ['seg-source', 'Available sources']]) {
      const item = node('span', undefined, 'legend-item');
      item.append(node('span', undefined, `legend-swatch ${className}`), node('span', name));
      legend.append(item);
    }
    host.append(legend, historySvg(releases, 'tasks'), historySvg(releases, 'sources'));
    return host;
  }

  function timeScale(releases, width, left, right) {
    const stamps = releases.map(release => Date.parse(release.released_at));
    const first = stamps[0], last = stamps[stamps.length - 1];
    const span = last - first;
    return {
      stamps,
      x: stamp => (span ? left + ((width - left - right) * (stamp - first)) / span : left + (width - left - right) / 2),
    };
  }

  function svgEl(tag, attrs = {}) {
    const element = document.createElementNS(SVG_NS, tag);
    for (const [key, value] of Object.entries(attrs)) element.setAttribute(key, value);
    return element;
  }

  function historySvg(releases, mode) {
    const width = Math.max(300, Math.round($('chart').clientWidth || 720));
    const height = mode === 'tasks' ? 190 : 112;
    const left = 54, right = 14, top = 12, bottom = 26;
    const plotWidth = width - left - right, plotHeight = height - top - bottom;
    const values = mode === 'tasks'
      ? releases.map(release => release.train_tasks + release.eval_tasks)
      : releases.map(release => release.available_sources);
    const max = Math.max(1, ...values);
    const scale = timeScale(releases, width, left, right);
    const y = value => top + plotHeight * (1 - value / max);
    const svg = svgEl('svg', {
      viewBox: `0 0 ${width} ${height}`, width: '100%', height: String(height), role: 'img',
      'aria-label': mode === 'tasks'
        ? `Admitted tasks at each of ${releases.length} released catalog loads`
        : `Available sources at each of ${releases.length} released catalog loads`,
    });
    for (const value of [max, max / 2, 0]) {
      svg.append(svgEl('line', {
        x1: left - 6, x2: left + plotWidth, y1: y(value), y2: y(value), class: 'chart-grid',
      }));
      const tick = svgEl('text', {x: left - 10, y: y(value) + 4, 'text-anchor': 'end', class: 'chart-tick'});
      tick.textContent = compact.format(value);
      svg.append(tick);
    }
    const points = releases.map((release, index) => [scale.x(scale.stamps[index]), release]);
    if (mode === 'tasks') {
      const baseline = top + plotHeight;
      const train = points.map(([x, release]) => `${x},${y(release.train_tasks)}`);
      const evalTop = points.map(([x, release]) => `${x},${y(release.train_tasks + release.eval_tasks)}`);
      const evalArea = svgEl('polygon', {
        points: `${evalTop.join(' ')} ${points[points.length - 1][0]},${baseline} ${points[0][0]},${baseline}`,
        class: 'chart-area seg-eval-area',
      });
      const evalLine = svgEl('polyline', {points: evalTop.join(' '), class: 'chart-line chart-line-eval'});
      const trainArea = svgEl('polygon', {
        points: `${train.join(' ')} ${points[points.length - 1][0]},${baseline} ${points[0][0]},${baseline}`,
        class: 'chart-area chart-area-train',
      });
      svg.append(evalArea, evalLine, trainArea);
    } else {
      const line = points.map(([x, release]) => `${x},${y(release.available_sources)}`);
      svg.append(svgEl('polygon', {
        points: `${line.join(' ')} ${points[points.length - 1][0]},${top + plotHeight} ${points[0][0]},${top + plotHeight}`,
        class: 'chart-area',
      }), svgEl('polyline', {points: line.join(' '), class: 'chart-line'}));
    }
    // One hover target per release keeps the tooltip attached to the point,
    // however tightly the recent releases cluster.
    const xs = points.map(([x]) => x);
    for (const [index, [x, release]] of points.entries()) {
      const start = index === 0 ? x - 6 : (xs[index - 1] + x) / 2;
      const end = index === xs.length - 1 ? x + 6 : (x + xs[index + 1]) / 2;
      const hit = svgEl('rect', {
        x: Math.max(left, start), y: top, width: Math.max(1.5, end - start), height: plotHeight,
        class: 'chart-hit',
      });
      const tooltip = svgEl('title');
      tooltip.textContent = mode === 'tasks'
        ? `${day(release.released_at)} · ${number.format(release.train_tasks)} train, ${number.format(release.eval_tasks)} eval tasks · ${number.format(release.available_sources)} available, ${number.format(release.pending_sources)} pending, ${number.format(release.excluded_sources)} excluded sources`
        : `${day(release.released_at)} · ${number.format(release.available_sources)} available sources · ${number.format(release.total_tasks)} admitted tasks`;
      hit.append(tooltip);
      svg.append(hit);
      if (mode === 'tasks' ? index === releases.length - 1 : releases.length <= 40) {
        svg.append(svgEl('circle', {
          cx: x, cy: y(mode === 'tasks' ? release.train_tasks + release.eval_tasks : release.available_sources),
          r: 2.5, class: 'chart-dot',
        }));
      }
    }
    // Ticks sit on equal time steps, so a fortnight of dense releases cannot
    // stack their labels on top of each other.
    const tickCount = Math.min(width < 520 ? 4 : 8, Math.max(1, releases.length));
    const firstStamp = scale.stamps[0], lastStamp = scale.stamps[scale.stamps.length - 1];
    for (let index = 0; index < tickCount; index += 1) {
      const stamp = firstStamp + ((lastStamp - firstStamp) * index) / Math.max(1, tickCount - 1);
      const label = svgEl('text', {
        x: scale.x(stamp), y: height - 8, class: 'chart-tick',
        'text-anchor': index === 0 ? 'start' : index === tickCount - 1 ? 'end' : 'middle',
      });
      label.textContent = shortDay(new Date(stamp).toISOString());
      svg.append(label);
    }
    return svg;
  }

  function renderGroupOptions() {
    const holder = $('chart-options');
    holder.replaceChildren();
    if (state.chart !== 'population') return;
    const label = node('span', 'Group by', 'panel-option-label');
    const control = node('div', undefined, 'segmented segmented-small');
    control.setAttribute('role', 'group');
    control.setAttribute('aria-label', 'Group tasks by');
    for (const [id, name] of GROUPS) {
      const button = node('button', name, 'segment');
      button.type = 'button';
      button.setAttribute('aria-pressed', String(state.groupBy === id));
      if (state.groupBy === id) button.classList.add('selected');
      button.addEventListener('click', () => {
        if (state.groupBy === id) return;
        state.groupBy = id;
        renderChart();
      });
      control.append(button);
    }
    holder.append(label, control);
  }

  function renderChart() {
    const holder = $('chart');
    const asTable = state.asTable.has(state.chart);
    holder.replaceChildren();
    $('chart-note').textContent = panelNote();
    $('chart-table-toggle').textContent = asTable ? 'Show as chart' : 'Show as table';
    $('chart-table-toggle').setAttribute('aria-pressed', String(asTable));
    renderGroupOptions();
    if (state.chart === 'history') {
      const releases = history().releases || [];
      if (!releases.length) {
        holder.append(node('p', 'No released catalog history is retained.', 'chart-empty'));
        return;
      }
      holder.append(asTable ? releaseTable(releases) : historyCharts());
      return;
    }
    const groups = panelData().groups;
    if (!groups.length) {
      holder.append(node('p', state.chart === 'revisions'
        ? 'The catalog records no published dataset pins.'
        : 'No catalog data is loaded.', 'chart-empty'));
      return;
    }
    if (asTable) {
      holder.append(chartTable(groups));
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
    const revisions = [state.data.buildDate];
    const releases = history().releases || [];
    if (releases.length) revisions.push(`release ${shortDay(releases[releases.length - 1].released_at)}`);
    const loaded = loadMeta?.error ? '' : `catalog loaded ${shortDay(loadMeta?.created_at)}`;
    const served = (location.pathname.match(/\/v\/(\d+)(?:\/|$)/) || [])[1];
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
      tile('ATLAS RELEASE', served ? `rev ${served}` : '—', revisions.join(' · '), {
        title: `The Atlas release revision serving this page, its build date and the latest release${loaded ? ` · ${loaded}` : ''}`,
      }),
    );
  }

  function render(data) {
    state.data = data;
    state.names = new Map((data.sources || []).map(row => [row.id, row.display_name || row.id]));
    renderTiles();
    renderSwitcher();
    renderChart();
  }

  // Cards and the drawer ask per source, so the lookup is built once per payload.
  function firstAvailable() {
    const source = history();
    if (firstAvailableCache.history !== source) {
      firstAvailableCache.history = source;
      firstAvailableCache.dates = new Map((source.first_available || []).map(entry => [entry.source_id, entry.first_available]));
    }
    return firstAvailableCache.dates;
  }

  function chartParam() {
    const params = new URLSearchParams();
    if (state.chart !== PANELS[0][0]) params.set('chart', state.chart);
    if (state.groupBy !== GROUPS[0][0]) params.set('group', state.groupBy);
    return params.size ? params.toString() : null;
  }

  function readChart(params) {
    const value = params.get('chart');
    state.chart = PANELS.some(([panel]) => panel === value) ? value : PANELS[0][0];
    const group = params.get('group');
    state.groupBy = GROUPS.some(([id]) => id === group) ? group : GROUPS[0][0];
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

  return {render, chartParam, readChart, selectChart, firstAvailable};
})();
