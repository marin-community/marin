const SVG = 'http://www.w3.org/2000/svg';
const score = (value) => `${(100 * value).toFixed(1)}%`;
const trainerTime = 'Trainer seconds per optimizer update';
const time = (run) => Date.parse(run.completed_at ?? run.started_at ?? run.run_date);
const isControl = (run) => run.is_control === true && run.dirty === false
  && run.status === 'succeeded' && Number.isFinite(time(run));

// NVIDIA peak dense BF16 per GPU: 2,500 TFLOP/s on GB200 and 989 TFLOP/s on H100.
export const GB200_H100_EQUIVALENT = 2.5;

export function h100Hours(compute, hours) {
  if (!Number.isFinite(hours)) return null;
  if (compute.accelerator === 'H100') return hours;
  if (compute.accelerator === 'GB200') return hours * GB200_H100_EQUIVALENT;
  return null;
}

const hoursLabel = new Intl.NumberFormat('en-US', { maximumFractionDigits: 1 }).format;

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

function plot(metric, controls, branches, route, computeAxis) {
  const isTiming = metric === trainerTime;
  const chart = svg('svg', { viewBox: '0 0 680 200', role: 'group', 'aria-label': metric, class: 'progress-chart' });
  const points = [...controls, ...branches].sort((a, b) => a.time - b.time);
  const values = points.map((row) => row.value);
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

  for (const value of new Set([low, (low + high) / 2, high])) {
    chart.append(svg('line', { x1: 55, x2: 650, y1: y(value), y2: y(value), class: 'history-grid' }),
      svg('text', { x: 50, y: y(value) + 3, 'text-anchor': 'end' }, format(value)));
  }
  for (const [index, point] of (computeAxis ? [] : controls).entries()) {
    const previous = controls[index - 1];
    if (!previous) continue;
    line(previous, point, 'history-global');
    if (comparable(previous, point)) {
      line(previous, point, 'history-chain');
    } else {
      const marker = svg('line', { x1: x(point), y1: 20, x2: x(point), y2: 165,
        class: 'history-marker', 'aria-label': isTiming ? 'Timing comparability changed' : 'Evaluation comparability changed',
        'data-attempt': point.run.attempt_id });
      const reason = isTiming ? 'Timing comparability' : 'Evaluation comparability';
      marker.append(svg('title', {}, `${reason}: ${provenance(previous.run)} → ${provenance(point.run)}`));
      const commit = point.run.commit?.slice(0, 8) ?? 'unknown';
      chart.append(svg('text', { x: x(point), y: 13, 'text-anchor': 'middle' }, `${commit} · ${point.run.preset_version ?? 'unknown'}`));
      chart.append(marker);
    }
  }
  for (const [rows, className] of [[controls, 'history-chain'], [branches, 'history-branch']]) {
    for (const point of rows) {
      const label = `${point.run.label} · ${format(point.value)}`;
      const link = svg('a', { href: route(point.run), 'aria-label': label });
      link.append(svg('circle', { cx: x(point), cy: y(point.value), r: 4.5, class: className }),
        svg('title', {}, `${label} · ${provenance(point.run)} · ${new Date(point.time).toISOString()} · ${point.run.attempt_id}`
          + (point.run.compute ? ` · ${computeLabel(point.run.compute)}` : '')));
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

export function showProgress(container, runs, controls, showBranches, route, axis) {
  const computeAxis = axis === 'compute';
  const branches = showBranches
    ? runs.filter((run) => run.branch && run.branch !== 'main' && run.is_control !== true && Number.isFinite(time(run))) : [];
  const rows = [...controls, ...branches];
  const hours = new Map(rows.map((run) => [run, h100Hours(run.compute, run.compute?.training_gpu_hours)]));
  const evaluations = new Map(rows.map((run) => [run, scores(run)]));
  const selected = [...new Set(rows.flatMap((run) => [...evaluations.get(run).keys()]))]
    .sort((a, b) => a.split('/').length - b.split('/').length || a.localeCompare(b));
  if (rows.some((run) => !evaluations.get(run).size && timing(run) != null)) selected.push(trainerTime);
  const points = (rows, metric) => rows.flatMap((run) => {
    const measurement = metric === trainerTime ? timing(run) : evaluations.get(run).get(metric);
    const trainingHours = hours.get(run);
    return measurement && (!computeAxis || trainingHours != null)
      ? [{ run, time: time(run), hours: trainingHours, ...measurement }] : [];
  });
  const initialOnly = runs.some((run) => run.planned_updates === 0)
    && runs.every((run) => run.planned_updates == null || run.planned_updates === 0);
  container.replaceChildren();
  for (const metric of selected) {
    const controlPoints = points(controls, metric), branchPoints = points(branches, metric);
    if (!controlPoints.length && !branchPoints.length) continue;
    const figure = document.createElement('figure');
    const label = document.createElement('figcaption');
    label.textContent = metric.replaceAll('/', ' · ').replaceAll('_', ' ');
    if (initialOnly) label.textContent += ' · initializer inference';
    figure.append(label, plot(metric, controlPoints, branchPoints, route, computeAxis));
    container.append(figure);
  }
  return {
    hasMeasurements: container.childElementCount > 0,
    missing: computeAxis ? rows.filter((run) => hours.get(run) == null && hasProgress(run)).length : 0,
  };
}
