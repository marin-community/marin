const SVG = 'http://www.w3.org/2000/svg';
const score = (value) => `${(100 * value).toFixed(1)}%`;
const trainerTime = 'Trainer seconds per optimizer update';
const time = (run) => Date.parse(run.completed_at ?? run.started_at ?? run.run_date);
const isControl = (run) => run.is_control === true && run.dirty === false
  && run.status === 'succeeded' && Number.isFinite(time(run));

export let gb200H100Equivalent;
export function setGb200H100Equivalent(ratio) { gb200H100Equivalent = ratio; }

export function h100Hours(compute, hours) {
  if (!Number.isFinite(hours)) return null;
  if (compute.accelerator === 'H100') return hours;
  if (compute.accelerator === 'GB200') return hours * gb200H100Equivalent;
  return null;
}

const hoursLabel = new Intl.NumberFormat('en-US', { maximumFractionDigits: 1 }).format;

export function element(tag, text, attrs = {}) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  return node;
}

export function formatBytes(bytes) {
  if (!Number.isFinite(bytes)) return '—';
  const magnitude = bytes < 1 ? 0 : Math.min(4, Math.floor(Math.log(bytes) / Math.log(1024)));
  return `${hoursLabel(bytes / 1024 ** magnitude)} ${['B', 'KiB', 'MiB', 'GiB', 'TiB'][magnitude]}`;
}

export const number = (value, digits = 4) => Number.isFinite(value) ? value.toFixed(digits) : '—';
const percent = (value) => value == null ? 'unavailable' : `${number(value, 2)}%`;
export const comparison = (row) => `${row.metric}: ${number(row.control)} → ${number(row.run)}, Δ ${percent(row.delta_percent)}, noise ±${percent(row.noise_percent)}${row.passes == null ? '' : row.passes ? ' · PASS' : ' · FAIL'}`;
export const invariant = (row) => `r${row.replicate} ${row.name}: ${row.value} ${row.comparator ?? '(comparator unknown)'} ${row.limit} · ${row.holds ? 'PASS' : 'FAIL'}`;
export const failureReason = (run) => run.failure_reason ?? run.diagnostics?.failure
  ?? (run.failed_facts?.[0] === 'native_attempt' ? null : run.failed_facts?.[0]);

export function computeLabel(compute) {
  if (!compute) return '—';
  const format = (hours) => {
    const native = `${hoursLabel(hours)} ${compute.accelerator}-h`;
    return compute.accelerator === 'GB200' ? `${native} (${hoursLabel(h100Hours(compute, hours))} H100-h)` : native;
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
    const key = run.branch === 'main' ? JSON.stringify([run.run_id, run.attempt_id]) : run.artifact_uri;
    if (!outputs.has(key)) outputs.set(key, run);
  }
  return new Map([...branches].map(([branch, outputs]) => [
    branch, [...outputs.values()].reverse().filter(hasProgress),
  ]).filter(([, controls]) => controls.length));
}

function scores(run) {
  const scores = new Map();
  for (const row of run.evaluations ?? []) {
    const coordinate = row.evaluation_score;
    if (!Number.isFinite(row.run)) continue;
    scores.set(`${coordinate.profile}/${coordinate.statistic}`, {
      value: row.run, comparability: coordinate.comparability,
    });
  }
  return scores;
}

function timing(run) {
  const elapsed = run.elapsed_excluding_eval_seconds, updates = run.optimizer_steps;
  if (run.status !== 'succeeded' || !Number.isFinite(elapsed) || elapsed <= 0 || !Number.isInteger(updates) || updates <= 0) return null;
  return {
    value: elapsed / updates,
    comparability: run.preset_version && run.timing_scope
      ? JSON.stringify([run.preset_version, run.timing_scope, updates]) : null,
  };
}

const hasProgress = (run) => scores(run).size > 0 || timing(run) != null;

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

function plot(metric, controls, branches, route, options) {
  const { computeAxis, openVersion } = options;
  const isTiming = metric === trainerTime || metric.startsWith('Step time · ');
  const chart = svg('svg', { viewBox: '0 0 680 200', role: 'group', 'aria-label': metric, class: 'progress-chart' });
  const points = [...controls, ...branches].sort((a, b) => a.time - b.time);
  const values = points.flatMap(({ value, facts }) => [
    value,
    ...(facts?.band ? [facts.band[0] - facts.band[1], facts.band[0] + facts.band[1]] : []),
    ...(facts?.initial != null ? [facts.initial] : []),
  ]);
  const low = Math.min(...values), high = Math.max(...values), padding = Math.max(.025, (high - low) * .12);
  const timingDigits = high === low ? 1 : Math.max(1, Math.min(4, 1 - Math.floor(Math.log10(high - low))));
  const format = isTiming ? (value) => `${value.toFixed(timingDigits)} s` : score;
  const y = (value) => 160 - 130 * (value - low + padding) / (high - low + 2 * padding);
  const positions = new Map(points.map((point, index) => [point, index]));
  const coordinates = points.map((point) => computeAxis ? point.hours : positions.get(point));
  const start = Math.min(...coordinates), end = Math.max(...coordinates);
  const xPosition = (value) => start === end ? 346 : 68 + 555 * (value - start) / (end - start);
  const x = (point) => xPosition(computeAxis ? point.hours : positions.get(point));
  const line = (a, b, className) => chart.append(svg('line', {
    x1: x(a), y1: y(a.value), x2: x(b), y2: y(b.value), class: className,
    'data-from-attempt': a.run.attempt_id, 'data-to-attempt': b.run.attempt_id,
  }));
  const mark = (at, label, title = label, attrs = {}) => {
    const marker = svg('line', { x1: at, y1: 20, x2: at, y2: 165, class: 'history-marker', 'aria-label': label, ...attrs });
    marker.append(svg('title', {}, title));
    chart.append(marker);
    return marker;
  };

  for (const value of new Set([low, (low + high) / 2, high])) {
    chart.append(svg('line', { x1: 55, x2: 650, y1: y(value), y2: y(value), class: 'history-grid' }),
      svg('text', { x: 50, y: y(value) + 3, 'text-anchor': 'end' }, format(value)));
  }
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
  for (const [index, point] of (computeAxis ? [] : controls).entries()) {
    const previous = controls[index - 1];
    if (!previous) continue;
    line(previous, point, 'history-global');
    if (comparable(previous, point)) {
      line(previous, point, 'history-chain');
    } else if (!point.versionChange) {
      mark(x(point), isTiming ? 'Timing comparability changed' : 'Evaluation comparability changed',
        `${provenance(previous.run)} → ${provenance(point.run)}`, { 'data-attempt': point.run.attempt_id });
    }
  }
  if (options.markers.length) {
    const plotted = new Map(points.map((point) => [point.run, point]));
    const grouped = new Map();
    for (const [run, change] of options.markers) {
      const point = plotted.get(run);
      const later = point || computeAxis ? -1 : points.findIndex((item) => item.time >= time(run));
      const location = point ? x(point) : computeAxis ? null : xPosition(later < 0 ? points.length - .6 : later - .35);
      if (location == null) continue;
      const key = location.toFixed(2);
      if (!grouped.has(key)) grouped.set(key, []);
      grouped.get(key).push([run, change]);
    }
    for (const [location, changes] of grouped) {
      changes.sort(([a], [b]) => time(a) - time(b));
      const label = `Preset version changed · ${changes.map(([run]) => run.preset_version).join(', ')}`;
      const marker = mark(location, label, changes.map(([run]) => provenance(run)).join('\n'), {
        tabindex: '0', role: 'button', 'data-attempt': changes[0][0].attempt_id,
      });
      marker.onclick = () => openVersion(changes);
      marker.onkeydown = (event) => {
        if (event.key === 'Enter' || event.key === ' ') {
          event.preventDefault();
          openVersion(changes);
        }
      };
    }
  }
  for (const [rows, className] of [[controls, 'history-chain'], [branches, 'history-branch']]) {
    for (const point of rows) {
      const label = `${point.run.label} · ${format(point.value)}`;
      const link = svg('a', { href: route(point.run), 'aria-label': label });
      const facts = point.facts ?? {};
      const title = svg('title', {}, `${label} · ${provenance(point.run)} · ${new Date(point.time).toISOString()} · ${point.run.attempt_id}`
          + (point.run.compute ? ` · ${computeLabel(point.run.compute)}` : '')
          + (facts.band ? ` · ${facts.band[2]} controls, ${isTiming ? 'lower' : 'higher'} is better` : '')
          + (facts.noise != null ? ` · ${Math.abs(facts.noise).toFixed(2)} SD ${facts.noise >= 0 ? 'above' : 'below'} the control mean` : '')
          + (facts.gain != null ? ` · ${(100 * facts.gain).toFixed(1)} points over step 0` : '')
          + (facts.truncation != null ? ` · ${score(facts.truncation)} truncated replies at evaluation` : ''));
      link.append(svg('circle', { cx: x(point), cy: y(point.value), r: 4.5, class: className }), title);
      chart.append(link);
    }
  }
  if (computeAxis) {
    for (const value of new Set([start, (start + end) / 2, end])) {
      chart.append(svg('text', { x: xPosition(value), y: 181, 'text-anchor': 'middle' }, hoursLabel(value)));
    }
    chart.append(svg('text', { x: 346, y: 198, 'text-anchor': 'middle' }, 'Training H100-hours'));
    return chart;
  }
  const ticks = points.length <= 6 ? points : [points[0], points.at(-1)];
  const dates = new Map(ticks.map((point) => [point, new Date(point.time).toISOString()]));
  const sameDay = dates.get(ticks[0]).slice(0, 10) === dates.get(ticks.at(-1)).slice(0, 10);
  const labels = new Map();
  for (const [point, date] of dates) {
    const label = sameDay ? date.slice(11, 19) : date.slice(5, 16).replace('T', ' ');
    if (!labels.has(label)) labels.set(label, []);
    labels.get(label).push(x(point));
  }
  for (const [label, columns] of labels) {
    chart.append(svg('text', { x: (columns[0] + columns.at(-1)) / 2, y: 181, 'text-anchor': 'middle' }, label));
  }
  chart.append(svg('text', { x: 346, y: 198, 'text-anchor': 'middle' }, 'Attempts by recorded time (UTC)'));
  return chart;
}

export function showProgress(container, runs, controls, showBranches, route, axis, options) {
  const computeAxis = axis === 'compute';
  const branches = showBranches
    ? runs.filter((run) => run.branch && run.branch !== 'main' && run.is_control !== true && Number.isFinite(time(run))) : [];
  const rows = [...controls, ...branches];
  const hours = new Map(rows.map((run) => [run, h100Hours(run.compute, run.compute?.training_gpu_hours)]));
  const recorded = (run) => options.trend?.get(JSON.stringify([run.run_id, run.attempt_id]));
  const markers = options.trend ? runs.flatMap((run) => {
    const change = recorded(run)?.marker;
    const selected = run.is_control ? run.branch === options.controlBranch : showBranches && run.branch !== 'main';
    return change && selected && Number.isFinite(time(run)) ? [[run, change]] : [];
  }) : [];
  const evaluations = new Map(rows.map((run) => [run, scores(run)]));
  if (options.trend) {
    for (const run of rows) {
      for (const [metric, point] of Object.entries(recorded(run)?.points ?? {})) {
        if (Number.isFinite(point.value)) evaluations.get(run).set(metric, point);
      }
    }
  }
  const familyOf = (metric) => metric.match(/\/family\/([^/]+)\/mean$/)?.[1] ?? '';
  const allMetrics = [...new Set(rows.flatMap((run) => [...evaluations.get(run).keys()]))];
  const families = [...new Set(allMetrics.map(familyOf).filter(Boolean))].sort();
  const family = families.includes(options.family) ? options.family : '';
  const selected = allMetrics.filter((metric) => familyOf(metric) === family)
    .sort((a, b) => a.split('/').length - b.split('/').length || a.localeCompare(b));
  if (rows.some((run) => !evaluations.get(run).size && timing(run) != null)) selected.push(trainerTime);
  const speedPhases = [...new Set(rows.flatMap((run) => Object.keys(recorded(run)?.timing ?? {})))];
  selected.push(...speedPhases.map((phase) => `Step time · ${phase}`));
  const points = (rows, metric) => rows.flatMap((run) => {
    const record = recorded(run);
    const phase = metric.startsWith('Step time · ') ? metric.slice(12) : null;
    const phaseSeconds = phase && record?.timing?.[phase];
    const measurement = phase ? Number.isFinite(phaseSeconds) && { value: phaseSeconds, comparability: timing(run)?.comparability }
      : metric === trainerTime ? timing(run) : evaluations.get(run).get(metric);
    const trainingHours = hours.get(run);
    return measurement && (!computeAxis || trainingHours != null)
      ? [{ run, time: time(run), hours: trainingHours, facts: record?.points?.[metric],
        versionChange: record?.marker, ...measurement }] : [];
  });
  const initialOnly = runs.some((run) => run.planned_updates === 0)
    && runs.every((run) => run.planned_updates == null || run.planned_updates === 0);
  container.replaceChildren();
  for (const metric of options.summary ? selected.slice(0, 1) : selected) {
    const controlPoints = points(controls, metric), branchPoints = points(branches, metric);
    if (!controlPoints.length && !branchPoints.length) continue;
    const figure = document.createElement('figure');
    const label = document.createElement('figcaption');
    label.textContent = metric.replaceAll('/', ' · ').replaceAll('_', ' ');
    if (initialOnly) label.textContent += ' · initializer inference';
    figure.append(label, plot(metric, controlPoints, branchPoints, route, { ...options, computeAxis, markers }));
    container.append(figure);
  }
  return {
    hasMeasurements: container.childElementCount > 0,
    families,
    missing: computeAxis ? rows.filter((run) => hours.get(run) == null && hasProgress(run)).length : 0,
  };
}
