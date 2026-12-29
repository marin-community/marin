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
  // Every task and source carries one of the catalog's two uses; a source that
  // declares none is served as Eval, so a third segment never exists.
  const USE_SEGMENTS = [
    ['train', 'Train', 'seg-train'],
    ['eval', 'Eval', 'seg-eval'],
  ];
  const GROUPS = [
    ['source', 'Source'],
    ['origin', 'Origin'],
    ['domain', 'Domain'],
  ];
  const MAX_BARS = {origin: 12, domain: 12};
  const SUGGESTION_LIMIT = 8;
  const RESET_LABEL = 'Reset to top 15';
  const Metrics = window.AtlasDashboardMetrics;
  const state = {chart: PANELS[0][0], groupBy: 'source', asTable: new Set(), data: null, names: new Map(), chips: null, choices: []};
  const firstAvailableCache = {history: null, dates: new Map()};

  const statusClass = status => `seg-status-${String(status).toLowerCase().replaceAll(' ', '-')}`;
  const SVG_NS = 'http://www.w3.org/2000/svg';
  // Every task figure counts the committed task release (final_task_count,
  // served as task_count) and folds subset children into their top-level
  // source. dashboard-metrics.js owns that arithmetic so the reconciliation
  // test exercises exactly what the page renders.
  const total = segments => segments.reduce((sum, segment) => sum + segment.value, 0);
  const history = () => state.data?.history || {};
  const availableSources = () => Metrics.canonicalSources(state.data?.sources || []);
  const catalogCounts = () => Metrics.statusCounts(state.data || {});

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
    return {kind: 'bars', title, unit, max, rows};
  }

  // The plot draws exactly the chipped datasets, one row each, largest first.
  // The rest of the population and the child/subset rows a parent folds stay in
  // the totals and in dashboard-metrics.js, never as chart rows of their own.
  function populationGroups() {
    const sources = state.data?.sources || [];
    const entries = state.groupBy === 'source'
      ? Metrics.selectedSourceChoices(sources, state.chips || [])
      : Metrics.populationGroups(sources, state.groupBy, MAX_BARS[state.groupBy]).rows;
    const rows = entries.map(entry => {
      const segments = useSegments(entry);
      return {
        label: entry.label,
        detail: state.groupBy === 'source' ? '' : `${number.format(entry.sources)} sources`,
        segments,
        total: total(segments),
      };
    });
    const title = {source: 'Committed tasks per source', origin: 'Committed tasks per origin', domain: 'Committed tasks per domain'};
    return {groups: [barGroup(title[state.groupBy], 'tasks', rows)]};
  }

  function useGroups(sources, allSources) {
    const totals = Metrics.taskTotals(allSources);
    const whole = totals.available;
    const share = (value, base) => (base ? `${Math.round((100 * value) / base)}%` : '0%');
    const taskRows = USE_SEGMENTS
      .map(([key, name, className]) => ({
        key,
        label: name,
        detail: share(totals[key], whole),
        segments: [{name, className, value: totals[key]}],
        total: totals[key],
      }))
      .filter(row => row.total > 0);
    const partition = Metrics.usePartition(sources);
    const sourceRows = USE_SEGMENTS
      .map(([key, name, className]) => ({
        key,
        label: name,
        detail: share(partition[key], sources.length),
        segments: [{name, className, value: partition[key]}],
        total: partition[key],
      }))
      .filter(row => row.total > 0);
    return {groups: [
      barGroup('Committed tasks', 'tasks', taskRows),
      barGroup('Top-level Available sources', 'sources', sourceRows),
    ]};
  }

  function originGroups(sources) {
    const population = Metrics.populationGroups(sources, 'origin', MAX_BARS.origin);
    const rows = population.rows.map(entry => ({
      label: entry.label,
      detail: `${number.format(entry.total)} top-level tasks`,
      segments: [{name: 'Sources', className: 'seg-source', value: entry.sources}],
      total: entry.sources,
    }));
    return {groups: [barGroup('Sources', 'sources', rows)]};
  }

  function statusGroups(sources, counts, labels) {
    const admitted = Metrics.taskTotals(state.data?.sources || []).available;
    const present = STATUS_ORDER.filter(status => (counts[status] || 0) > 0);
    const rows = (present.length ? present : STATUS_ORDER.slice(0, 4)).map(status => ({
      label: labels[status]?.label || status,
      detail: status === 'Available' ? `${number.format(admitted)} committed tasks` : 'no committed task release',
      meaning: labels[status]?.meaning || '',
      segments: [{name: status, className: statusClass(status), value: counts[status] || 0}],
      total: counts[status] || 0,
    }));
    return {groups: [barGroup('Catalog rows', 'sources', rows)]};
  }

  function releasesPerDay(releases, limit = 10) {
    const days = new Map();
    for (const release of releases) {
      const key = String(release.released_at).slice(0, 10);
      days.set(key, (days.get(key) || 0) + 1);
    }
    return [...days].sort(([a], [b]) => (a < b ? -1 : 1)).slice(-limit).map(([stamp, count]) => ({
      label: shortDay(`${stamp}T00:00:00Z`),
      segments: [{name: 'Releases', className: 'seg-source', value: count}],
      total: count,
    }));
  }

  // What the revision panel reports: how often the catalog releases, which
  // sources changed in the last releases, and how many dataset pins each source
  // has accumulated.
  function revisionGroups() {
    const groups = [];
    const releases = history().releases || [];
    const days = releasesPerDay(releases);
    if (days.length) groups.push(barGroup('Catalog releases per day', 'releases', days));
    const changes = history().recent_changes || [];
    if (changes.length) {
      groups.push({
        kind: 'changes',
        title: 'Recently changed sources',
        unit: 'changes',
        rows: changes.map(change => ({
          label: sourceName(change.source_id),
          date: change.released_at,
          detail: change.change,
        })),
      });
    }
    const histogram = history().revision_histogram || [];
    if (histogram.length) {
      groups.push(barGroup('Sources by dataset pins', 'sources', histogram.map(entry => ({
        label: `${number.format(entry.revisions)} ${entry.revisions === 1 ? 'pin' : 'pins'}`,
        detail: `${number.format(entry.revisions * entry.sources)} pins in total`,
        segments: [{name: 'Sources', className: 'seg-source', value: entry.sources}],
        total: entry.sources,
      }))));
    }
    return {groups};
  }

  function panelData() {
    const {labels} = state.data;
    const sources = availableSources();
    const allSources = state.data?.sources || [];
    if (state.chart === 'use') return useGroups(sources, allSources);
    if (state.chart === 'revisions') return revisionGroups();
    if (state.chart === 'origins') return originGroups(allSources);
    if (state.chart === 'status') return statusGroups(sources, catalogCounts(), labels);
    return populationGroups();
  }

  function driftRuns(releases) {
    const runs = [];
    let current = null;
    for (const release of releases) {
      const drifted = release.drifted_sources || 0;
      if (drifted > 0) {
        if (!current) {
          current = {
            start: release.released_at,
            end: release.released_at,
            peak: 0,
            detected_at: release.drift_detected_at || null,
          };
          runs.push(current);
        }
        current.end = release.released_at;
        current.peak = Math.max(current.peak, drifted);
      } else if (current) {
        current.recovered = release.released_at;
        current = null;
      }
    }
    return runs;
  }

  function driftWindow(run) {
    const start = shortDay(run.start), end = shortDay(run.end);
    return start === end ? start : `${start}–${end}`;
  }

  // The band names the exact event the drift detector recorded, not the day the
  // next release happened to carry it.
  function eventStamp(run) {
    const value = run.detected_at || run.start;
    if (!value) return driftWindow(run);
    const stamp = new Date(value);
    if (Number.isNaN(stamp.valueOf())) return driftWindow(run);
    const parts = stamp.toLocaleString('en-US', {
      month: 'short', day: '2-digit', hour: '2-digit', minute: '2-digit', hour12: false, timeZone: 'UTC',
    }).split(', ');
    return `${parts[0]}, ${parts.slice(1).join(', ')} UTC`;
  }

  function driftLabel(run) {
    const recovered = run.recovered ? `; all re-pinned by ${shortDay(run.recovered)}` : '';
    return `${eventStamp(run)} · ${number.format(run.peak)} sources marked Drifted${recovered}`;
  }

  const LEGEND_ORDER = ['seg-train', 'seg-eval', 'seg-status-available', 'seg-status-pending',
    'seg-status-excluded', 'seg-status-deprecated', 'seg-status-drifted', 'seg-status-removed', 'seg-source'];

  function legendFor(groups) {
    const seen = new Map();
    for (const group of groups) {
      for (const row of group.rows) {
        for (const segment of row.segments || []) {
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

  function changeRows(group) {
    const body = node('div', undefined, 'changes');
    for (const row of group.rows) {
      const item = node('div', undefined, 'change-row');
      item.title = `${row.label} · ${day(row.date)} · ${row.detail}`;
      item.append(
        node('span', shortDay(row.date), 'change-date'),
        node('span', row.label, 'change-name'),
        node('span', row.detail, 'change-detail'),
      );
      body.append(item);
    }
    return body;
  }

  function chartTable(groups, unitLabel = group => group.unit) {
    const holder = node('div', undefined, 'chart-tables');
    for (const group of groups) {
      const wrap = node('div', undefined, 'table-wrap');
      const table = node('table', undefined, 'chart-table');
      const head = node('thead'), headings = node('tr'), body = node('tbody');
      if (group.kind === 'changes') {
        for (const [title, className] of [['Released', ''], ['Source', ''], ['Change', '']]) headings.append(node('th', title, className));
        for (const row of group.rows) {
          const tr = node('tr');
          tr.append(node('td', day(row.date)), node('td', row.label), node('td', row.detail));
          body.append(tr);
        }
      } else {
        const names = [];
        for (const row of group.rows) {
          for (const segment of row.segments) if (!names.includes(segment.name)) names.push(segment.name);
        }
        headings.append(node('th', 'Item'));
        for (const name of names) headings.append(node('th', `${name} (${unitLabel(group)})`, 'num'));
        headings.append(node('th', `Total (${unitLabel(group)})`, 'num'));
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
      }
      head.append(headings);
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
  // A drift window gets a marker because a wave of Drifted sources lowers the
  // Available line without the catalog losing any source.
  function historyCharts() {
    const releases = history().releases || [];
    const host = node('div', undefined, 'history-charts');
    const legend = node('div', undefined, 'chart-legend');
    for (const [className, name] of [['seg-train', 'Train tasks'], ['seg-eval', 'Eval tasks'],
      ['seg-source', 'Available sources']]) {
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
    const runs = driftRuns(releases);
    for (const run of runs) {
      const start = scale.x(Date.parse(run.start)), end = scale.x(Date.parse(run.end));
      const band = svgEl('rect', {
        x: Math.max(left, start - 3), y: top, width: Math.max(4, end - start + 6), height: plotHeight,
        class: 'chart-drift-band',
      });
      const label = svgEl('title');
      label.textContent = driftLabel(run);
      band.append(label);
      svg.append(band);
    }
    const points = releases.map((release, index) => [scale.x(scale.stamps[index]), release]);
    if (mode === 'tasks') {
      const baseline = top + plotHeight;
      const train = points.map(([x, release]) => `${x},${y(release.train_tasks)}`);
      const evalTop = points.map(([x, release]) => `${x},${y(release.train_tasks + release.eval_tasks)}`);
      const evalArea = svgEl('polygon', {
        points: `${evalTop.join(' ')} ${points[points.length - 1][0]},${baseline} ${points[0][0]},${baseline}`,
        class: 'chart-area chart-area-eval',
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
    for (const run of runs) {
      const runStart = scale.x(Date.parse(run.start));
      const marker = svgEl('circle', {cx: runStart, cy: top + 3, r: 3.2, class: 'chart-drift-marker'});
      const markerLabel = svgEl('title');
      markerLabel.textContent = driftLabel(run);
      marker.append(markerLabel);
      svg.append(marker);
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
      const drift = release.drifted_sources
        ? ` · ${number.format(release.drifted_sources)} drifted${release.drift_reason ? ` (${release.drift_reason})` : ''}`
        : '';
      tooltip.textContent = mode === 'tasks'
        ? `${day(release.released_at)} · ${number.format(release.train_tasks)} train, ${number.format(release.eval_tasks)} eval tasks · ${number.format(release.available_sources)} available, ${number.format(release.pending_sources)} pending, ${number.format(release.excluded_sources)} excluded sources${drift}`
        : `${day(release.released_at)} · ${number.format(release.available_sources)} available sources · ${number.format(release.total_tasks)} admitted tasks${drift}`;
      hit.append(tooltip);
      svg.append(hit);
      if (mode === 'tasks' ? index === releases.length - 1 : releases.length <= 40) {
        svg.append(svgEl('circle', {
          cx: x, cy: y(mode === 'tasks'
            ? release.train_tasks + release.eval_tasks
            : release.available_sources),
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

  // The token input above the plot. Each chip is one dataset on the chart; the
  // box typeaheads over every Available source by display name or source id.
  const picker = {field: null, chips: null, input: null, suggestions: null, reset: null, active: 0};

  // A selected chip is a button, so it is reachable by Tab and Enter removes it.
  function chipFor(id) {
    const name = state.names.get(id) || id.replace(':', ' · ');
    const chip = node('button', undefined, 'dataset-chip');
    chip.type = 'button';
    chip.dataset.id = id;
    chip.title = `${name} · ${id}`;
    chip.setAttribute('aria-label', `Remove ${name} from the chart`);
    chip.append(node('span', name, 'dataset-chip-name'), node('span', '×', 'dataset-chip-remove'));
    chip.addEventListener('click', () => removeChip(id));
    return chip;
  }

  function closeSuggestions() {
    picker.suggestions.hidden = true;
    picker.suggestions.replaceChildren();
    picker.input.setAttribute('aria-expanded', 'false');
    picker.input.removeAttribute('aria-activedescendant');
  }

  function pickerMatches() {
    const query = picker.input.value.trim().toLowerCase();
    if (!query) return [];
    const chosen = new Set(state.chips || []);
    return state.choices
      .filter(choice => !chosen.has(choice.id))
      .filter(choice => choice.name.toLowerCase().includes(query) || choice.id.toLowerCase().includes(query))
      .slice(0, SUGGESTION_LIMIT);
  }

  function renderSuggestions() {
    const matches = pickerMatches();
    if (!matches.length) {
      closeSuggestions();
      return;
    }
    picker.active = Math.min(Math.max(picker.active, 0), matches.length - 1);
    picker.suggestions.replaceChildren(...matches.map((choice, index) => {
      const item = node('li', undefined, 'dataset-suggestion');
      item.id = `dataset-suggestion-${index}`;
      item.setAttribute('role', 'option');
      item.setAttribute('aria-selected', String(index === picker.active));
      item.title = `${choice.name} · ${choice.id} · ${number.format(choice.total)} committed tasks`;
      item.append(node('span', choice.name, 'dataset-suggestion-name'), node('span', number.format(choice.total), 'dataset-suggestion-tasks'));
      item.addEventListener('click', () => addChip(choice.id));
      return item;
    }));
    picker.suggestions.hidden = false;
    picker.input.setAttribute('aria-expanded', 'true');
    picker.input.setAttribute('aria-activedescendant', `dataset-suggestion-${picker.active}`);
  }

  function onPickerKey(event) {
    const matches = pickerMatches();
    if (event.key === 'ArrowDown' && matches.length) {
      event.preventDefault();
      picker.active = (picker.active + 1) % matches.length;
      renderSuggestions();
      return;
    }
    if (event.key === 'ArrowUp' && matches.length) {
      event.preventDefault();
      picker.active = (picker.active - 1 + matches.length) % matches.length;
      renderSuggestions();
      return;
    }
    if (event.key === 'Enter' && matches.length) {
      event.preventDefault();
      addChip(matches[picker.active].id);
      return;
    }
    if (event.key === 'Backspace' && !picker.input.value) {
      event.preventDefault();
      removeChip((state.chips || [])[(state.chips || []).length - 1]);
      return;
    }
    if (event.key === 'Escape') {
      event.preventDefault();
      closeSuggestions();
    }
  }

  function buildPicker() {
    picker.field = node('div', undefined, 'dataset-token-field');
    picker.chips = node('div', undefined, 'dataset-chips');
    picker.chips.setAttribute('role', 'group');
    picker.chips.setAttribute('aria-label', 'Datasets on the chart');
    picker.input = node('input', undefined, 'dataset-input');
    picker.input.type = 'text';
    picker.input.id = 'dataset-search';
    picker.input.autocomplete = 'off';
    picker.input.placeholder = 'Add a dataset…';
    picker.input.setAttribute('role', 'combobox');
    picker.input.setAttribute('aria-label', 'Add a dataset to the chart');
    picker.input.setAttribute('aria-autocomplete', 'list');
    picker.input.setAttribute('aria-expanded', 'false');
    picker.input.setAttribute('aria-controls', 'dataset-suggestions');
    picker.input.addEventListener('input', () => {
      picker.active = 0;
      renderSuggestions();
    });
    picker.input.addEventListener('keydown', onPickerKey);
    picker.suggestions = node('ul', undefined, 'dataset-suggestions');
    picker.suggestions.id = 'dataset-suggestions';
    picker.suggestions.setAttribute('role', 'listbox');
    picker.suggestions.setAttribute('aria-label', 'Matching datasets');
    picker.suggestions.hidden = true;
    picker.reset = node('button', RESET_LABEL, 'text-button dataset-reset');
    picker.reset.type = 'button';
    picker.reset.setAttribute('aria-label', 'Reset the chart to the top 15 datasets');
    picker.reset.addEventListener('click', resetChips);
    picker.field.append(picker.chips, picker.input);
    $('dataset-picker').append(picker.field, picker.suggestions, picker.reset);
  }

  function renderPicker() {
    const holder = $('dataset-picker');
    const shown = state.chart === 'population' && state.groupBy === 'source';
    holder.hidden = !shown;
    if (!picker.input) buildPicker();
    if (!shown) {
      closeSuggestions();
      return;
    }
    picker.chips.replaceChildren(...(state.chips || []).map(chipFor));
    renderSuggestions();
  }

  function commitChips() {
    picker.input.value = '';
    picker.active = 0;
    renderChart();
  }

  function addChip(id) {
    if (!id || !state.choices.some(choice => choice.id === id) || (state.chips || []).includes(id)) return;
    state.chips = [...(state.chips || []), id];
    commitChips();
    picker.input.focus();
  }

  function removeChip(id) {
    if (!id) return;
    state.chips = (state.chips || []).filter(choice => choice !== id);
    commitChips();
    // The chip that held focus is gone, so the box keeps the keyboard flow.
    if (!$('dataset-picker').hidden) picker.input.focus();
  }

  function resetChips() {
    state.chips = Metrics.defaultSourceIds(state.data?.sources || []);
    commitChips();
  }

  function renderChart() {
    const holder = $('chart');
    const asTable = state.asTable.has(state.chart);
    holder.replaceChildren();
    $('chart-table-toggle').textContent = asTable ? 'Show as chart' : 'Show as table';
    $('chart-table-toggle').setAttribute('aria-pressed', String(asTable));
    renderGroupOptions();
    renderPicker();
    if (state.chart === 'history') {
      const releases = history().releases || [];
      if (!releases.length) {
        holder.append(node('p', 'No released catalog history is retained.', 'chart-empty'));
        return;
      }
      holder.append(asTable ? releaseTable(releases) : historyCharts());
      return;
    }
    if (state.chart === 'population' && state.groupBy === 'source' && !(state.chips || []).length) {
      holder.append(node('p', 'No dataset is on the chart. Add one above, or reset to the top 15.', 'chart-empty'));
      return;
    }
    const groups = panelData().groups;
    if (!groups.length) {
      holder.append(node('p', state.chart === 'revisions'
        ? 'The catalog records no releases or dataset pins.'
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
      section.append(node('h3', group.title, 'bar-group-title'), group.kind === 'changes' ? changeRows(group) : barRows(group));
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

  // A tile states its label and its number and nothing else: no subtitle, no
  // share, no explanatory line. The tooltip carries the definition.
  function tile(label, value, attrs = {}) {
    const item = node(attrs.status ? 'button' : 'div', undefined, `tile${attrs.status ? ' tile-action' : ''}`);
    if (attrs.status) item.type = 'button';
    item.append(node('span', label, 'tile-label'), node('strong', value, 'tile-value'));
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
    const {loadMeta} = state.data;
    const tiles = Metrics.tileValues(state.data);
    const releases = history().releases || [];
    const released = releases.length ? shortDay(releases[releases.length - 1].released_at) : null;
    const loaded = loadMeta?.error ? '' : `catalog loaded ${shortDay(loadMeta?.created_at)}`;
    const served = (location.pathname.match(/\/v\/(\d+)(?:\/|$)/) || [])[1];
    const revisionTitle = [
      `Serving Atlas revision${served ? ` ${served}` : ''}`,
      `built ${state.data.buildDate}`,
      released ? `latest release ${released}` : '',
      loaded,
    ].filter(Boolean).join(' · ');
    $('dash-tiles').replaceChildren(
      tile('SOURCES AVAILABLE', number.format(tiles.sourcesAvailable), {
        status: 'Available', title: `Top-level Available sources (parent_source_id null) out of ${number.format(tiles.topLevelSources)} top-level catalog rows; the same set the Status tab and Curriculum use`,
      }),
      tile('TASKS AVAILABLE', number.format(tiles.tasksAvailable), {
        title: `Committed task releases across all served Available rows, including the ${number.format(tiles.childSources)} child/subset members counted alongside their ${number.format(tiles.sourcesAvailable)} top-level parents; Train and Eval together`,
      }),
      tile('TRAIN TASKS', number.format(tiles.trainTasks), {
        title: 'Committed tasks in top-level Available sources declared for training',
      }),
      tile('EVAL TASKS', number.format(tiles.evalTasks), {
        title: 'Committed tasks in top-level Available sources declared for evaluation, including sources that declare no training use; never selected for TRAIN',
      }),
      tile('SOURCES PENDING', number.format(tiles.sourcesPending), {
        status: 'Pending', title: 'Catalog rows waiting on an admission stage',
      }),
      tile('SOURCES EXCLUDED', number.format(tiles.sourcesExcluded), {
        status: 'Excluded', title: 'Catalog rows with a typed exclusion and its evidence',
      }),
      tile('ATLAS RELEASE', served ? `rev ${served}` : '—', {
        title: revisionTitle,
      }),
    );
  }

  function render(data) {
    state.data = data;
    state.names = new Map((data.sources || []).map(row => [row.id, row.display_name || row.id]));
    // The picker offers every dataset with a committed task release; a new
    // payload drops chips whose dataset left the catalog and keeps a reader's
    // selection otherwise, including an emptied one.
    state.choices = Metrics.sourceChoices(data.sources || []);
    const known = new Set(state.choices.map(choice => choice.id));
    state.chips = state.chips === null
      ? Metrics.defaultSourceIds(data.sources || [])
      : state.chips.filter(id => known.has(id));
    // Every tile, chart and table cell reads the same canonical arithmetic; a
    // served payload that disagrees with itself is reported instead of drawn.
    const errors = Metrics.reconcile(data);
    if (errors.length) {
      document.body.dataset.reconcileErrors = errors.join(' | ');
      console.error(`Atlas dashboard reconciliation failed: ${errors.join(' | ')}`);
    } else {
      delete document.body.dataset.reconcileErrors;
    }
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

  return {render, chartParam, readChart, selectChart, firstAvailable, reconcile: data => Metrics.reconcile(data)};
})();
