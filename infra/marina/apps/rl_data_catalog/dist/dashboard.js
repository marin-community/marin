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
  const USE_PARTITION = [
    ['train', 'Train only', 'seg-train'],
    ['eval', 'Eval only', 'seg-eval'],
    ['both', 'Both', 'seg-both'],
    ['none', 'No declared use', 'seg-muted'],
  ];
  const GROUPS = [
    ['source', 'Source'],
    ['origin', 'Origin'],
    ['domain', 'Domain'],
  ];
  const MAX_BARS = {source: 15, origin: 12, domain: 12};
  const state = {chart: PANELS[0][0], groupBy: 'source', asTable: new Set(), data: null, names: new Map()};
  const firstAvailableCache = {history: null, dates: new Map()};

  const statusClass = status => `seg-status-${String(status).toLowerCase().replaceAll(' ', '-')}`;
  const SVG_NS = 'http://www.w3.org/2000/svg';
  // Every task figure counts committed task releases: atlas_v2_load_sources'
  // final_task_count, served as task_count. The tiles, the charts and the release
  // history then report one series instead of three near-equal ones.
  const tasks = row => row.task_count || 0;
  const useKey = row => (USE_SEGMENTS.some(([key]) => key === row.intended_use) ? row.intended_use : 'unknown');
  const total = segments => segments.reduce((sum, segment) => sum + segment.value, 0);
  const history = () => state.data?.history || {};

  // The dashboard counts the Available sources the table serves. The payload's
  // counts.Available is the load row's snapshot-time top-level count, which folds
  // duplicate children under a rule the served duplicate groups no longer match.
  function availableSources() {
    return (state.data?.sources || []).filter(row => row.status === 'Available');
  }

  function catalogCounts() {
    const counts = state.data?.counts || {};
    return {...counts, Available: availableSources().length};
  }

  function taskTotals(rows) {
    const totals = {available: 0, train: 0, eval: 0, undeclared: 0};
    for (const row of rows) {
      const count = tasks(row);
      totals.available += count;
      if (row.intended_use === 'train') totals.train += count;
      else if (row.intended_use === 'eval') totals.eval += count;
      else totals.undeclared += count;
    }
    return totals;
  }

  // A served source states one declared use; reading a list keeps the partition
  // correct if a row ever declares both.
  function declaredUses(row) {
    const value = row.intended_use;
    return Array.isArray(value) ? value : value ? [value] : [];
  }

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
  function barGroup(title, unit, rows, summary = null) {
    const max = Math.max(1, ...rows.map(row => row.total));
    return {kind: 'bars', title, unit, max, rows, summary};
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
      entry[useKey(row)] += tasks(row);
      entry.sources += 1;
      byGroup.set(key, entry);
    }
    const sorted = [...byGroup.values()]
      .filter(entry => total(useSegments(entry)) > 0)
      .sort((a, b) => total(useSegments(b)) - total(useSegments(a)));
    const limit = MAX_BARS[state.groupBy];
    const whole = sorted.reduce((sum, entry) => sum + total(useSegments(entry)), 0);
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
    let summary = null;
    if (rest.length) {
      const restTasks = rest.reduce((sum, entry) => sum + total(useSegments(entry)), 0);
      const restSources = rest.reduce((sum, entry) => sum + entry.sources, 0);
      const share = whole ? `${Math.round((100 * restTasks) / whole)}%` : '0%';
      const counts = state.groupBy === 'source'
        ? `${number.format(rest.length)} sources`
        : `${number.format(rest.length)} groups · ${number.format(restSources)} sources`;
      summary = `Other ${counts} · ${number.format(restTasks)} tasks (${share} of ${number.format(whole)})`;
    }
    const title = {source: 'Admitted tasks per source', origin: 'Admitted tasks per origin', domain: 'Admitted tasks per domain'};
    return {groups: [barGroup(title[state.groupBy], 'tasks', rows, summary)]};
  }

  function useGroups(sources) {
    const totals = taskTotals(sources);
    const whole = totals.available;
    const share = (value, base) => (base ? `${Math.round((100 * value) / base)}%` : '0%');
    const taskRows = USE_SEGMENTS
      .map(([key, name, className]) => ({
        key,
        label: name,
        detail: share(totals[key === 'unknown' ? 'undeclared' : key], whole),
        segments: [{name, className, value: totals[key === 'unknown' ? 'undeclared' : key]}],
        total: totals[key === 'unknown' ? 'undeclared' : key],
      }))
      .filter(row => row.total > 0);
    const partition = {train: 0, eval: 0, both: 0, none: 0};
    for (const row of sources) {
      const uses = declaredUses(row);
      const train = uses.includes('train'), evaluate = uses.includes('eval');
      if (train && evaluate) partition.both += 1;
      else if (train) partition.train += 1;
      else if (evaluate) partition.eval += 1;
      else partition.none += 1;
    }
    const sourceRows = USE_PARTITION
      .map(([key, name, className]) => ({
        key,
        label: name,
        detail: share(partition[key], sources.length),
        segments: [{name, className, value: partition[key]}],
        total: partition[key],
      }))
      .filter(row => row.total > 0);
    return {groups: [
      barGroup('Admitted tasks', 'tasks', taskRows),
      barGroup('Available sources', 'sources', sourceRows),
    ]};
  }

  const originOf = row => row.origin || 'Unknown';

  function originGroups(sources) {
    const byOrigin = new Map();
    for (const row of sources) {
      const key = originOf(row);
      const entry = byOrigin.get(key) || {sources: 0, tasks: 0};
      entry.sources += 1;
      entry.tasks += tasks(row);
      byOrigin.set(key, entry);
    }
    const sorted = [...byOrigin].sort((a, b) => b[1].sources - a[1].sources);
    const top = sorted.slice(0, 10), rest = sorted.slice(10);
    const rows = top.map(([label, entry]) => ({
      label,
      detail: `${number.format(entry.tasks)} tasks`,
      segments: [{name: 'Sources', className: 'seg-source', value: entry.sources}],
      total: entry.sources,
    }));
    let summary = null;
    if (rest.length) {
      const count = rest.reduce((sum, [, entry]) => sum + entry.sources, 0);
      const restTasks = rest.reduce((sum, [, entry]) => sum + entry.tasks, 0);
      const share = sources.length ? `${Math.round((100 * count) / sources.length)}%` : '0%';
      summary = `Other ${number.format(rest.length)} origins · ${number.format(restTasks)} tasks · ` +
        `${number.format(count)} sources (${share} of ${number.format(sources.length)})`;
    }
    return {groups: [barGroup('Sources', 'sources', rows, summary)]};
  }

  function statusGroups(sources, counts, labels) {
    const skew = new Map();
    for (const row of sources) skew.set(row.status, (skew.get(row.status) || 0) + tasks(row));
    const present = STATUS_ORDER.filter(status => (counts[status] || 0) > 0);
    const rows = (present.length ? present : STATUS_ORDER.slice(0, 4)).map(status => ({
      label: labels[status]?.label || status,
      detail: `${number.format(skew.get(status) || 0)} admitted tasks`,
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
    if (state.chart === 'use') return useGroups(sources);
    if (state.chart === 'revisions') return revisionGroups();
    if (state.chart === 'origins') return originGroups(sources);
    if (state.chart === 'status') return statusGroups(sources, catalogCounts(), labels);
    return populationGroups(sources);
  }

  function driftRuns(releases) {
    const runs = [];
    let current = null;
    for (const release of releases) {
      const drifted = release.drifted_sources || 0;
      if (drifted > 0) {
        if (!current) {
          current = {start: release.released_at, end: release.released_at, peak: 0, reason: null};
          runs.push(current);
        }
        current.end = release.released_at;
        current.peak = Math.max(current.peak, drifted);
        current.reason = current.reason || release.drift_reason;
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

  function driftLabel(run) {
    const reason = run.reason ? ` (${run.reason.split(/[;,]/)[0].trim()})` : '';
    const recovered = run.recovered ? `; all re-pinned by ${shortDay(run.recovered)}` : '';
    return `${driftWindow(run)} · ${number.format(run.peak)} sources marked Drifted${reason}${recovered}`;
  }

  function panelNote() {
    const releases = history().releases || [];
    if (state.chart === 'population') {
      const by = {source: 'source', origin: 'origin', domain: 'curriculum domain'}[state.groupBy];
      return `Admitted tasks by ${by}, largest ${MAX_BARS[state.groupBy]} bars; the remainder is the summary line.`;
    }
    if (state.chart === 'use') {
      return 'Admitted tasks and Available sources by declared use; each served source declares one use, so Train only, Eval only and No declared use are the whole partition (no source is both).';
    }
    if (state.chart === 'revisions') {
      return releases.length
        ? 'Catalog releases per day, the last ten changes to already-released sources, and dataset pins per source.'
        : 'No released catalog history is retained.';
    }
    if (state.chart === 'origins') return 'Sources by declared origin, largest ten with the remainder in the summary line.';
    if (state.chart === 'status') return 'Catalog rows by lifecycle status; Available counts the sources this page serves.';
    if (!releases.length) return 'No released catalog history is retained.';
    const runs = driftRuns(releases);
    const drift = runs.length
      ? ` Drift markers: ${runs.map(run => `${driftWindow(run)} ${number.format(run.peak)} sources`).join(' · ')}.`
      : '';
    return `Released catalog totals: ${number.format(releases.length)} releases since ${shortDay(releases[0].released_at)}.` + drift;
  }

  const LEGEND_ORDER = ['seg-train', 'seg-eval', 'seg-both', 'seg-muted', 'seg-status-available', 'seg-status-pending',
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
      ['Eval tasks', 'num'], ['No use tasks', 'num'], ['Total tasks', 'num']]) {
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
      tr.append(node('td', number.format(release.undeclared_tasks), 'num'));
      tr.append(node('td', number.format(release.total_tasks), 'num'));
      body.append(tr);
    }
    table.append(head, body);
    wrap.append(table);
    holder.append(wrap);
    return holder;
  }

  // The release history reads as a Grafana-style pair of time series: stacked
  // train/eval/undeclared tasks and available sources, both plotted against
  // release time. A drift window gets a marker because a wave of Drifted sources
  // lowers the Available line without the catalog losing any source.
  function historyCharts() {
    const releases = history().releases || [];
    const host = node('div', undefined, 'history-charts');
    const legend = node('div', undefined, 'chart-legend');
    for (const [className, name] of [['seg-train', 'Train tasks'], ['seg-eval', 'Eval tasks'],
      ['seg-muted', 'No declared use'], ['seg-source', 'Available sources']]) {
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
      ? releases.map(release => release.train_tasks + release.eval_tasks + release.undeclared_tasks)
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
      const fullTop = points.map(([x, release]) =>
        `${x},${y(release.train_tasks + release.eval_tasks + release.undeclared_tasks)}`);
      const undeclaredArea = svgEl('polygon', {
        points: `${fullTop.join(' ')} ${[...evalTop].reverse().join(' ')}`,
        class: 'chart-area chart-area-undeclared',
      });
      const evalArea = svgEl('polygon', {
        points: `${evalTop.join(' ')} ${points[points.length - 1][0]},${baseline} ${points[0][0]},${baseline}`,
        class: 'chart-area seg-eval-area',
      });
      const evalLine = svgEl('polyline', {points: evalTop.join(' '), class: 'chart-line chart-line-eval'});
      const trainArea = svgEl('polygon', {
        points: `${train.join(' ')} ${points[points.length - 1][0]},${baseline} ${points[0][0]},${baseline}`,
        class: 'chart-area chart-area-train',
      });
      svg.append(undeclaredArea, evalArea, evalLine, trainArea);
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
        ? `${day(release.released_at)} · ${number.format(release.train_tasks)} train, ${number.format(release.eval_tasks)} eval, ${number.format(release.undeclared_tasks)} undeclared tasks · ${number.format(release.available_sources)} available, ${number.format(release.pending_sources)} pending, ${number.format(release.excluded_sources)} excluded sources${drift}`
        : `${day(release.released_at)} · ${number.format(release.available_sources)} available sources · ${number.format(release.total_tasks)} admitted tasks${drift}`;
      hit.append(tooltip);
      svg.append(hit);
      if (mode === 'tasks' ? index === releases.length - 1 : releases.length <= 40) {
        svg.append(svgEl('circle', {
          cx: x, cy: y(mode === 'tasks'
            ? release.train_tasks + release.eval_tasks + release.undeclared_tasks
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
      const heading = node('h3', group.title, 'bar-group-title');
      heading.append(node('span', ` ${group.unit}`, 'bar-group-unit'));
      section.append(heading, group.kind === 'changes' ? changeRows(group) : barRows(group));
      if (group.summary) section.append(node('p', group.summary, 'bars-summary'));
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
    const {loadMeta} = state.data;
    const counts = catalogCounts();
    const rows = availableSources();
    const totals = taskTotals(rows);
    const sourceTotal = Object.values(counts).reduce((sum, value) => sum + value, 0);
    const share = value => (sourceTotal ? `${Math.round((100 * value) / sourceTotal)}% of ${number.format(sourceTotal)} rows` : '');
    const taskShare = value => (totals.available ? `${Math.round((100 * value) / totals.available)}% of ${number.format(totals.available)} tasks` : '');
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
      tile('SOURCES AVAILABLE', number.format(counts.Available || 0), share(counts.Available || 0), {
        status: 'Available', title: 'Available sources this page serves; the other tiles count the catalog rows in every other status',
      }),
      tile('TASKS AVAILABLE', number.format(totals.available), 'committed task releases', {
        title: 'Admitted tasks across Available sources; train, eval and undeclared tasks together',
      }),
      tile('TRAIN TASKS', number.format(totals.train), taskShare(totals.train), {
        title: 'Admitted tasks in Available sources declared for training',
      }),
      tile('EVAL TASKS', number.format(totals.eval), taskShare(totals.eval), {
        title: 'Admitted tasks in Available sources declared for evaluation; never selected for TRAIN',
      }),
      tile('NO DECLARED USE', number.format(totals.undeclared), taskShare(totals.undeclared), {
        title: 'Admitted tasks in Available sources that declare no training or evaluation use',
      }),
      tile('SOURCES PENDING', number.format(counts.Pending || 0), share(counts.Pending || 0), {
        status: 'Pending', title: 'Catalog rows waiting on an admission stage',
      }),
      tile('SOURCES EXCLUDED', number.format(counts.Excluded || 0), share(counts.Excluded || 0), {
        status: 'Excluded', title: 'Catalog rows with a typed exclusion and its evidence',
      }),
      tile('ATLAS RELEASE', served ? `rev ${served}` : '—', `built ${shortDay(state.data.buildDate)}`, {
        title: revisionTitle,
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
