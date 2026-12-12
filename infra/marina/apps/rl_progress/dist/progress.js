const SVG = 'http://www.w3.org/2000/svg';
const IDLE_SHARE = 'inference_idle_share';
const time = (run) => Date.parse(run.completed_at ?? run.started_at ?? run.run_date);
const tooltipPoints = new WeakMap();
const isControl = (run) => run.is_control === true && run.dirty === false
  && run.status === 'succeeded' && Number.isFinite(time(run));
export const attemptKey = ({ run_id, attempt_id }) => JSON.stringify([run_id, attempt_id]);
export const series = (run) => run.series ?? run.label;
const digits = (maximumFractionDigits) => {
  const format = new Intl.NumberFormat('en-US', { maximumFractionDigits }).format;
  return (value) => Number.isFinite(value) ? format(value) : '—';
};
const stamp = new Intl.DateTimeFormat('en-US', { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit', hourCycle: 'h23', timeZone: 'UTC' });
const dayStamp = new Intl.DateTimeFormat('en-US', { month: 'short', day: 'numeric', timeZone: 'UTC' });
export const fmt = {
  number: digits(2), score: digits(4), oneDecimal: digits(1), int: digits(0),
  pct: (value) => Number.isFinite(value) ? `${(100 * value).toFixed(1)}%` : '—',
  seconds: (value) => `${fmt.number(value)} s`,
  date(value) {
    const date = new Date(value ?? NaN);
    return Number.isFinite(+date) ? `${stamp.format(date).replace(',', '')} UTC` : null;
  },
};
export const idleShare = (activity) => activity?.ready_seconds > 0 ? activity.idle_seconds / activity.ready_seconds : null;
export function metricDescriptor(key) {
  const efficiency = { group: 'efficiency', lowerIsBetter: true };
  if (key === 'trainer_seconds') return { label: 'Trainer seconds per optimizer update', format: fmt.seconds, ...efficiency };
  if (key === IDLE_SHARE) return { label: 'Inference idle share', format: fmt.pct, ...efficiency };
  if (key.startsWith('step_seconds/')) return { label: `Step time · ${key.split('/')[1]}`, format: fmt.seconds, ...efficiency };
  return { label: key.replaceAll('/', ' · ').replaceAll('_', ' '), format: fmt.pct, lowerIsBetter: false };
}

export let gb200H100Equivalent;
export function setGb200H100Equivalent(ratio) { gb200H100Equivalent = ratio; }

export function h100Hours(compute, hours) {
  if (!Number.isFinite(hours)) return null;
  if (compute.accelerator === 'H100') return hours;
  if (compute.accelerator === 'GB200') return hours * gb200H100Equivalent;
  return null;
}

export function element(tag, text, attrs = {}) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  return node;
}

export const external = (label, href) => element('a', label, { href, target: '_blank', rel: 'noopener noreferrer' });
export function statusLabel(run) {
  return element('span', (run.status ?? 'unknown').replace(/^./, (first) => first.toUpperCase()),
    { class: 'chip', 'data-status': run.status ?? 'unknown' });
}

export function tableRow(tag, values, columns = []) {
  const row = element('tr');
  for (const [index, value] of values.entries()) {
    const cell = element(tag, null, columns.includes(index) ? { class: 'num' } : {});
    cell.append(value ?? '—');
    row.append(cell);
  }
  return row;
}

export function table(headers, rows, { columns, className = '', regionClass = '', widths = [] } = {}) {
  columns ??= headers.flatMap((_, index) => rows.length && rows.every((row) =>
    /^[+-]?(?:[\d,.]+%?|—)$/.test(row[index]?.textContent ?? row[index] ?? '—')) ? [index] : []);
  const region = element('div', null, { class: `table-scroll ${regionClass}` });
  const node = element('table', null, { class: className });
  if (widths.length) {
    const cols = element('colgroup');
    cols.append(...widths.map((name) => element('col', null, { class: name })));
    node.append(cols);
  }
  node.createTHead().append(tableRow('th', headers, columns));
  node.createTBody().append(...rows.map((row) => tableRow('td', row, columns)));
  region.append(node);
  return region;
}

export function themePreference() {
  const storageKey = 'rl-progress-theme';
  const picker = document.getElementById('theme');
  let stored;
  try { stored = localStorage.getItem(storageKey); }
  catch (error) { if (error.name !== 'SecurityError') throw error; }
  picker.value = ['dark', 'auto'].includes(stored) ? stored : 'light';
  const apply = () => { document.documentElement.dataset.theme = picker.value; };
  apply();
  picker.onchange = () => {
    apply();
    try { localStorage.setItem(storageKey, picker.value); }
    catch (error) { if (!['SecurityError', 'QuotaExceededError'].includes(error.name)) throw error; }
  };
}

export function formatBytes(bytes) {
  if (!Number.isFinite(bytes)) return '—';
  const magnitude = bytes < 1 ? 0 : Math.min(4, Math.floor(Math.log(bytes) / Math.log(1024)));
  return `${fmt.oneDecimal(bytes / 1024 ** magnitude)} ${['B', 'KiB', 'MiB', 'GiB', 'TiB'][magnitude]}`;
}

const percent = (value) => value == null ? 'unavailable' : `${fmt.number(value)}%`;
export const comparison = (row) => `${row.metric}: ${fmt.score(row.control)} → ${fmt.score(row.run)}, Δ ${percent(row.delta_percent)}, noise ±${percent(row.noise_percent)}${row.passes == null ? '' : row.passes ? ' · PASS' : ' · FAIL'}`;
export const invariant = (row) => `r${row.replicate} ${row.name}: ${row.value} ${row.comparator ?? '(comparator unknown)'} ${row.limit} · ${row.holds ? 'PASS' : 'FAIL'}`;
export const failureReason = (run) => (run.diagnostics?.failure
  ?? (run.failed_facts?.[0] === 'native_attempt' ? null : run.failed_facts?.[0]))?.replaceAll('_', ' ');

export function computeLabel(compute) {
  if (!compute) return '—';
  const format = (hours) => {
    const native = `${fmt.oneDecimal(hours)} ${compute.accelerator}-h`;
    return compute.accelerator === 'GB200' ? `${native} (${fmt.oneDecimal(h100Hours(compute, hours))} H100-h)` : native;
  };
  return [
    Number.isFinite(compute.training_gpu_hours) && `${format(compute.training_gpu_hours)} training`,
    Number.isFinite(compute.reserved_gpu_hours) && `${format(compute.reserved_gpu_hours)} reserved`,
    `${compute.devices}×${compute.accelerator}`,
  ].filter(Boolean).join(' · ');
}

export function controlHistory(runs) {
  const branches = new Map();
  for (const run of runs.filter(isControl).sort((a, b) => time(b) - time(a))) {
    if (!run.branch || run.branch === 'main' && !run.is_main_control) continue;
    if (!branches.has(run.branch)) branches.set(run.branch, new Map());
    const outputs = branches.get(run.branch);
    const key = run.branch === 'main' ? attemptKey(run) : run.artifact_uri;
    if (!outputs.has(key)) outputs.set(key, run);
  }
  return new Map([...branches].map(([branch, outputs]) => [
    branch, [...outputs.values()].reverse().filter(hasProgress),
  ]).filter(([, controls]) => controls.length));
}

const hasProgress = (run) => Object.keys(run.points ?? {}).length > 0;

function comparable(previous, next) {
  return previous.comparability != null && previous.comparability === next.comparability;
}

const provenance = (run) => `${run.branch ?? 'unknown branch'} · commit ${run.commit ?? 'unknown'} · preset ${run.preset_version ?? 'unknown'}`;

export function svg(tag, attributes, label) {
  const node = document.createElementNS(SVG, tag);
  for (const [key, value] of Object.entries(attributes)) node.setAttribute(key, value);
  if (label != null) node.textContent = label;
  return node;
}

function niceTicks(low, high) {
  const span = (high - low) || Math.max(Math.abs(high) * .2, .1);
  const power = 10 ** Math.floor(Math.log10(span / 4));
  const step = power * ([1, 2, 5, 10].find((factor) => factor >= span / (4 * power)) ?? 10);
  const first = Math.floor(low / step), last = Math.max(first + 1, Math.ceil(high / step));
  return Array.from({ length: last - first + 1 }, (_, index) => (first + index) * step);
}

export function plotFrame(width, label, coordinates, values, format, xLabel, ticks, scaledX = false) {
  const left = 56, right = width - 16, top = 20, bottom = 158;
  const chart = svg('svg', { viewBox: `0 0 ${width} 200`, width, height: 200, role: 'group', 'aria-label': label, class: 'progress-chart' });
  const low = Math.min(...values), high = Math.max(...values), pad = Math.max(.01, (high - low) * .08);
  const levels = niceTicks(low - pad, high + pad);
  const y = (value) => bottom - (bottom - top) * (value - levels[0]) / (levels.at(-1) - levels[0]);
  if (scaledX) ticks = niceTicks(Math.min(...coordinates), Math.max(...coordinates)).map((value) => [value, fmt.oneDecimal(value)]);
  const positions = scaledX ? ticks.map(([value]) => value) : coordinates;
  const min = Math.min(...positions), max = Math.max(...positions);
  const x = (value) => min === max ? (left + right) / 2 : left + (right - left) * (value - min) / (max - min);
  for (const value of levels) chart.append(
    svg('line', { x1: left, x2: right, y1: y(value), y2: y(value), class: 'history-grid' }),
    svg('text', { x: left - 6, y: y(value) + 4, 'text-anchor': 'end' }, format(value)),
  );
  for (const [value, text, hint] of ticks) {
    const tick = svg('text', { x: x(value), y: 178, 'text-anchor': value === min ? 'start' : value === max ? 'end' : 'middle' }, text);
    if (hint) tick.append(svg('tspan', { x: x(value), dy: 15 }, hint));
    chart.append(tick);
  }
  if (xLabel) chart.append(svg('text', { x: (left + right) / 2, y: 196, 'text-anchor': 'middle' }, xLabel));
  return { chart, x, y, left, right, top, bottom };
}

export function chartTooltips(tip) {
  const point = (event) => event.target.closest?.('[data-tooltip], .progress-chart a');
  const hide = () => { tip.hidden = true; };
  const show = (node) => {
    (node.closest('dialog') ?? document.body).append(tip);
    tip.textContent = node.dataset.tooltip ?? pointTooltip(node, tooltipPoints.get(node));
    tip.hidden = false;
    const bounds = node.getBoundingClientRect();
    tip.style.left = `${Math.max(8, Math.min(bounds.left, innerWidth - tip.offsetWidth - 8))}px`;
    tip.style.top = `${Math.min(innerHeight - tip.offsetHeight - 8,
      bounds.top > tip.offsetHeight + 8 ? bounds.top - tip.offsetHeight - 8 : bounds.bottom + 8)}px`;
  };
  for (const event of ['pointerover', 'focusin']) document.addEventListener(event, (e) => { if (point(e)) show(point(e)); });
  for (const event of ['pointerout', 'focusout']) document.addEventListener(event, (e) => { if (point(e)) hide(); });
  document.addEventListener('keydown', (event) => { if (event.key === 'Escape') hide(); });
  let tapped;
  document.addEventListener('click', (event) => {
    const node = point(event);
    if (event.pointerType !== 'touch' || !node || node === tapped && !tip.hidden) return;
    event.preventDefault();
    event.stopPropagation();
    tapped = node;
    show(node);
  }, true);
}

function pointTooltip(node, [{ run, time, facts = {} }, lowerIsBetter]) {
  return [node.getAttribute('aria-label'), `${fmt.date(time)} · ${run.attempt_id}`, provenance(run),
    run.compute && computeLabel(run.compute),
    facts.band && `${facts.band[2]} controls, ${lowerIsBetter ? 'lower' : 'higher'} is better`,
    facts.noise != null && `${fmt.number(Math.abs(facts.noise))} SD ${facts.noise >= 0 ? 'above' : 'below'} the control mean`,
    [facts.gain != null && `${(100 * facts.gain).toFixed(1)} points over step 0`,
      facts.truncation != null && `${fmt.pct(facts.truncation)} truncated replies at evaluation`].filter(Boolean).join(' · '),
  ].filter(Boolean).join('\n');
}

function plot(metric, controls, branches, options, width) {
  const { computeAxis, openVersion } = options;
  const { label: metricLabel, format, lowerIsBetter } = metricDescriptor(metric);
  const points = [...controls, ...branches].sort((a, b) => a.time - b.time);
  const values = points.flatMap(({ value, facts }) => [
    value,
    ...(facts?.band ? [facts.band[0] - facts.band[1], facts.band[0] + facts.band[1]] : []),
    ...(facts?.initial != null ? [facts.initial] : []),
  ]);
  const coordinates = points.map((point, index) => {
    point.position = computeAxis ? point.hours : index;
    return point.position;
  });
  const dates = width < 460 || points.length > 5 ? [points[0], points.at(-1)] : points;
  const byDay = new Map();
  if (!computeAxis) for (const point of dates) byDay.set(dayStamp.format(point.time), point.position);
  const ticks = [...byDay].map(([label, position]) => [position, label]);
  const { chart, x: xPosition, y, left, right, top, bottom } = plotFrame(width,
    lowerIsBetter ? metricLabel : metric, coordinates, values, format,
    computeAxis ? 'Training H100-hours' : 'Attempts by recorded time (UTC)', ticks, computeAxis);
  const x = (point) => xPosition(point.position);
  const mark = (at, label, title = label, attrs = {}) => {
    const marker = svg('line', { x1: at, y1: top, x2: at, y2: bottom, class: 'history-marker', 'aria-label': label,
      'data-tooltip': `${label}\n${title}`, ...attrs });
    chart.append(marker);
    return marker;
  };

  if (points.some((point) => point.facts?.band)) {
    const ordered = computeAxis ? [...points].sort((a, b) => a.hours - b.hours) : points;
    for (const [index, point] of ordered.entries()) {
      if (!point.facts?.band) continue;
      const [mean, spread, count] = point.facts.band;
      const x1 = index === 0 ? x(point) - 6 : (x(ordered[index - 1]) + x(point)) / 2;
      const x2 = index === ordered.length - 1 ? x(point) + 6 : (x(point) + x(ordered[index + 1])) / 2;
      chart.append(svg('rect', { x: x1, y: y(mean + spread), width: x2 - x1,
        height: Math.max(1, y(mean - spread) - y(mean + spread)), class: 'control-band',
        'aria-label': `Control mean ± one SD · ${count} attempts` }));
    }
  }
  const starting = points.filter((point) => point.facts?.initial != null);
  if (starting.length) {
      const coords = starting.map((point) => `${x(point)},${y(point.facts.initial)}`);
      if (starting.length === 1) {
        const point = starting[0], v = y(point.facts.initial);
        coords.splice(0, 1, `${x(point) - 8},${v}`, `${x(point) + 8},${v}`);
      }
      chart.append(svg('polyline', { points: coords.join(' '), class: 'start-line', 'aria-label': 'Starting score' }));
  }
  if (!computeAxis) {
    const all = [], same = [], transitions = [];
    for (let index = 1; index < controls.length; index++) {
      const previous = controls[index - 1], point = controls[index];
      const segment = `M${x(previous)} ${y(previous.value)}L${x(point)} ${y(point.value)}`;
      all.push(segment);
      if (comparable(previous, point)) same.push(segment);
      else if (!point.versionChange) transitions.push([previous, point]);
    }
    if (all.length) chart.append(svg('path', { d: all.join(' '), class: 'history-global' }));
    if (same.length) chart.append(svg('path', { d: same.join(' '), class: 'history-chain' }));
    for (const [previous, point] of transitions)
      mark(x(point), lowerIsBetter ? 'Measurement comparability changed' : 'Evaluation comparability changed',
        `${provenance(previous.run)} → ${provenance(point.run)}`, { class: 'history-marker comparability-marker', 'data-attempt': point.run.attempt_id, tabindex: '0' });
  }
  if (options.markers.length) {
    const plotted = new Map(points.map((point) => [point.run, point]));
    const grouped = new Map();
    for (const [run, change] of options.markers) {
      const point = plotted.get(run);
      const later = point || computeAxis ? -1 : points.findIndex((item) => item.time >= time(run));
      const location = point ? x(point) : computeAxis ? null : xPosition(later < 0 ? points.length - .6 : later - .35);
      if (location == null) continue;
      const key = Math.max(left, Math.min(right, location)).toFixed(2);
      if (!grouped.has(key)) grouped.set(key, []);
      grouped.get(key).push([run, change]);
    }
    for (const [location, changes] of grouped) {
      changes.sort(([a], [b]) => time(a) - time(b));
      const label = `Preset version changed · ${changes.map(([run]) => run.preset_version).join(', ')}`;
      const marker = mark(location, label, changes.map(([run]) => provenance(run)).join('\n'), {
        class: 'history-marker version-marker', tabindex: '0', role: 'button', 'aria-pressed': 'false', 'data-attempt': changes[0][0].attempt_id,
      });
      marker.onclick = () => openVersion(changes, marker);
      marker.onkeydown = (event) => {
        if (event.key === 'Enter' || event.key === ' ') {
          event.preventDefault();
          marker.onclick();
        }
      };
    }
  }
  for (const [rows, className] of [[controls, 'history-chain'], [branches, 'history-branch']]) {
    for (const point of rows) {
      const label = `${point.run.label} · ${format(point.value)}`;
      const link = svg('a', { href: point.href, 'aria-label': label });
      tooltipPoints.set(link, [point, lowerIsBetter]);
      link.append(svg('circle', { cx: x(point), cy: y(point.value), r: 3.5, class: className }));
      chart.append(link);
    }
  }
  return chart;
}

export function showProgress(container, runs, controls, showBranches, route, axis, options) {
  const computeAxis = axis === 'compute';
  const project = (run) => ({ run, time: time(run), detail: options.trend?.get(run), href: route(run),
    hours: computeAxis ? h100Hours(run.compute, run.compute?.training_gpu_hours) : null });
  const controlRows = controls.map(project);
  const branchRows = showBranches ? runs.filter((run) => run.branch && run.branch !== 'main' && run.is_control !== true)
    .map(project).filter((row) => Number.isFinite(row.time)) : [];
  const rows = [...controlRows, ...branchRows];
  const markers = options.trend ? runs.flatMap((run) => {
    const change = options.trend.get(run)?.marker;
    const selected = run.is_control ? run.branch === options.controlBranch : showBranches && run.branch !== 'main';
    return change && selected && Number.isFinite(time(run)) ? [[run, change]] : [];
  }) : [];
  const familyOf = (metric) => metric.match(/\/family\/([^/]+)\/mean$/)?.[1] ?? '';
  const allMetrics = [...new Set(rows.flatMap(({ run, detail }) => Object.keys(detail?.points ?? run.points ?? {})))];
  const families = [...new Set(allMetrics.map(familyOf).filter(Boolean))].sort();
  const family = families.includes(options.family) ? options.family : '';
  const order = (metric) => metric === IDLE_SHARE ? 3 : metric.startsWith('step_seconds/') ? 2
    : metricDescriptor(metric).group === 'efficiency' ? 1 : 0;
  const selected = allMetrics.filter((metric) => !familyOf(metric) || familyOf(metric) === family)
    .filter((metric) => !family || familyOf(metric) || metricDescriptor(metric).group === 'efficiency')
    .sort((a, b) => order(a) - order(b) || a.localeCompare(b));
  const points = (rows, metric) => rows.flatMap(({ run, time, hours, detail, href }) => {
    const facts = detail?.points?.[metric];
    const value = facts ? facts.value : run.points?.[metric]?.[0];
    return Number.isFinite(value) && (!computeAxis || hours != null)
      ? [{ run, time, hours, href, facts, value, versionChange: detail?.marker,
        comparability: facts ? facts.comparability : run.points?.[metric]?.[1] }] : [];
  });
  const initialOnly = runs.some((run) => run.planned_updates === 0)
    && runs.every((run) => run.planned_updates == null || run.planned_updates === 0);
  const figures = [];
  for (const metric of selected) {
    const controlPoints = points(controlRows, metric), branchPoints = points(branchRows, metric);
    if (!controlPoints.length && !branchPoints.length) continue;
    const figure = element('figure');
    figure.append(element('figcaption', metricDescriptor(metric).label + (initialOnly ? ' · initializer inference' : '')));
    figures.push({ figure, metric, controlPoints, branchPoints });
    if (options.summary) break;
  }
  container.replaceChildren(...figures.map(({ figure }) => figure));
  const widths = figures.map(({ figure }) => Math.max(220, figure.clientWidth));
  const frame = { ...options, computeAxis, markers };
  for (const [index, { figure, metric, controlPoints, branchPoints }] of figures.entries())
    figure.append(plot(metric, controlPoints, branchPoints, frame, widths[index]));
  return {
    hasMeasurements: container.childElementCount > 0,
    families,
    missing: computeAxis ? rows.filter(({ run, hours }) => hours == null && hasProgress(run)).length : 0,
  };
}
