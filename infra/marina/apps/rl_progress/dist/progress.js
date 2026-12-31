const SVG = 'http://www.w3.org/2000/svg';
const IDLE_SHARE = 'inference_idle_share';
export const PHASES = ['rollout', 'training', 'weight sync', 'waiting'];
export const EVALDASH_RUNS = 'https://marina.oa.dev/evaldash/runs';
export const phaseClass = (phase) => 'phase-' + phase.replaceAll(' ', '-');
const time = (run) => Date.parse(run.completed_at ?? run.started_at ?? run.run_date);
const tooltipPoints = new WeakMap();
const isControl = (run) => run.is_control === true && run.dirty === false && run.status === 'succeeded';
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
  if (key === 'generate/tokens_per_second_per_gpu') return { label: 'Tokens per second per GPU', format: fmt.number };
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

export function reservedH100Hours({ compute, status, started_at }, now = Date.now()) {
  const elapsed = now - Date.parse(started_at);
  const hours = status === 'running' ? elapsed * (compute?.devices ?? NaN) / 3600000 : compute?.reserved_gpu_hours;
  if (status === 'running' && !(elapsed >= 0)) return null;
  return h100Hours(compute, hours);
}

export function trainingSteps({ training_steps, resumed_from, through_step }) {
  return (training_steps ?? []).filter(({ step }) => step > (resumed_from?.step ?? 0) && step <= (through_step ?? Infinity));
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

export function resultMetric(run) {
  const points = run.points ?? {}, objective = run.gate_result?.objective;
  const keys = Object.keys(points);
  return points[objective] ? objective
    : keys.find((key) => key.endsWith('/family_mean'))
    ?? keys.find((key) => key !== IDLE_SHARE && key !== 'trainer_seconds')
    ?? (points.trainer_seconds && 'trainer_seconds');
}

export function meter(value, max, text, danger = false) {
  const share = max > 0 && Number.isFinite(value) ? Math.min(100, 100 * Math.abs(value) / max) : 0;
  return element('span', text, { class: `meter${danger ? ' danger' : ''}`, style: `--share:${share}%` });
}

export function stackedBar(parts, max, format) {
  const bar = element('span', null, { class: 'stacked-bar' });
  for (const [kind, value, label] of parts) {
    if (value > 0 && max > 0) bar.append(element('span', null, { class: kind, style: `width:${100 * value / max}%`,
      'data-tooltip': `${label} · ${format(value)}`, 'aria-label': `${label} · ${format(value)}`, tabindex: 0 }));
  }
  return bar;
}

export function deviation(value, lowerIsBetter) {
  if (!Number.isFinite(value)) return '—';
  const position = 100 * (Math.max(-3, Math.min(3, value)) + 3) / 6;
  const text = `${value > 0 ? '+' : ''}${fmt.number(value)} SD`;
  return element('span', text, { class: `deviation${(lowerIsBetter ? value : -value) > 2 ? ' warning' : ''}`,
    style: `--position:${position}%` });
}

export function tile(label, value, extra) {
  const box = element('div', null, { class: 'tile' });
  const headline = element('strong');
  if (value != null) headline.append(value);
  box.append(element('span', label, { class: 'note' }), headline);
  if (extra) box.append(extra);
  return box;
}

export function controlHistory(runs) {
  const branches = new Map();
  const controls = runs.filter(isControl).map((run) => [time(run), run]).filter(([when]) => Number.isFinite(when));
  controls.sort(([a], [b]) => b - a);
  for (const [, run] of controls) {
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
  return previous.run.preset_version === next.run.preset_version
    && previous.comparability != null && previous.comparability === next.comparability;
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

export function grid(chart, left, right, top, bottom, values, format, zero = false) {
  const low = values.length ? Math.min(...values) : 0, high = values.length ? Math.max(...values) : 1;
  const pad = Math.max(.01, (high - low) * .08);
  const levels = niceTicks(zero ? 0 : low - pad, high + pad);
  const y = (value) => bottom - (bottom - top) * (value - levels[0]) / (levels.at(-1) - levels[0]);
  chart.append(svg('path', { class: 'history-grid',
    d: `M${left} ${top}V${bottom} ` + levels.map((value) => `M${left} ${y(value)}H${right}`).join(' ') }));
  for (const value of levels)
    chart.append(svg('text', { x: left - 6, y: y(value) + 4, 'text-anchor': 'end' }, format(value)));
  return y;
}

export function plotFrame(width, label, coordinates, values, format, xLabel, ticks, scaledX = false, dims = [20, 158, 200]) {
  const left = 56, right = width - 16, [top, bottom, height] = dims;
  const chart = svg('svg', { viewBox: `0 0 ${width} ${height}`, width, height, role: 'group', 'aria-label': label, class: 'progress-chart' });
  if (scaledX) ticks = niceTicks(Math.min(...coordinates), Math.max(...coordinates)).map((value) => [value, fmt.oneDecimal(value)]);
  const positions = scaledX ? ticks.map(([value]) => value) : coordinates;
  const min = Math.min(...positions), max = Math.max(...positions);
  const x = (value) => min === max ? (left + right) / 2 : left + (right - left) * (value - min) / (max - min);
  const y = grid(chart, left, right, top, bottom, values, format);
  for (const [value, text, hint] of ticks) {
    const tick = svg('text', { x: x(value), y: height - 22, 'text-anchor': value === min ? 'start' : value === max ? 'end' : 'middle' }, text);
    if (hint) tick.append(svg('tspan', { x: x(value), dy: 15 }, hint));
    chart.append(tick);
  }
  if (xLabel) chart.append(svg('text', { x: (left + right) / 2, y: height - 4, 'text-anchor': 'middle' }, xLabel));
  return { chart, x, y, left, right, top, bottom };
}

export function showTooltip(node, text, x, y) {
  const tip = document.getElementById('chart-tip'), bounds = node.getBoundingClientRect();
  (node.closest('dialog') ?? document.body).append(tip);
  tip.textContent = text;
  tip.hidden = false;
  const width = tip.offsetWidth, height = tip.offsetHeight, anchorY = y ?? bounds.top;
  tip.style.left = `${Math.max(8, Math.min(x ?? bounds.left, innerWidth - width - 8))}px`;
  tip.style.top = `${Math.min(innerHeight - height - 8,
    anchorY > height + 8 ? anchorY - height - 8 : (y ?? bounds.bottom) + 8)}px`;
}

export function chartTooltips(tip) {
  const point = (event) => event.target.closest?.('[data-tooltip], .progress-chart a');
  const hide = () => { tip.hidden = true; };
  const show = (node) => showTooltip(node, node.dataset.tooltip ?? pointTooltip(node.getAttribute('aria-label'), ...tooltipPoints.get(node)));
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

function pointTooltip(label, { run, time, facts = {} }, lowerIsBetter) {
  return [label, `${fmt.date(time)} · ${run.attempt_id}`, provenance(run),
    run.compute && `${fmt.number(h100Hours(run.compute, run.compute.training_gpu_hours))} training · ${fmt.number(h100Hours(run.compute, run.compute.reserved_gpu_hours))} reserved H100-h`,
    Number.isFinite(run.points?.trainer_seconds?.[0]) && fmt.seconds(run.points.trainer_seconds[0]) + ' / update',
    idleShare(run.diagnostics?.inference_activity) != null && fmt.pct(idleShare(run.diagnostics.inference_activity)) + ' inference idle',
    run.diagnostics?.storage_bytes != null && formatBytes(run.diagnostics.storage_bytes) + ' kept',
    failureReason(run),
    facts.band && `${facts.band[2]} controls, ${lowerIsBetter ? 'lower' : 'higher'} is better`,
    facts.noise != null && `${fmt.number(Math.abs(facts.noise))} SD ${facts.noise >= 0 ? 'above' : 'below'} the control mean`,
    [facts.gain != null && `${(100 * facts.gain).toFixed(1)} points over step 0`,
      facts.truncation != null && `${fmt.pct(facts.truncation)} truncated replies at evaluation`].filter(Boolean).join(' · '),
  ].filter(Boolean).join('\n');
}

function panelBars(parent, rows, x, y, width, values) {
  const paths = new Map();
  for (const row of rows) for (const [className, low, high] of values(row)) {
    if (!Number.isFinite(high)) continue;
    const left = x(row.position) - width / 2, bottom = y(low);
    const command = `M${left} ${bottom}V${y(high)}h${width}V${bottom}Z`;
    if (!paths.has(className)) paths.set(className, []);
    paths.get(className).push(command);
  }
  for (const [className, parts] of paths) parent.append(svg('path', { class: `plot-fill ${className}`, d: parts.join(' ') }));
}

function drawProgress(rows, metric, width, axis, options, initialOnly) {
  const scatter = axis === 'reserved' || axis === 'training', detailed = !options.summary && !scatter;
  const { label, format, lowerIsBetter } = metricDescriptor(metric);
  const panelHeight = 112, panelGap = 64, top = detailed ? 43 : 20, bottom = top + 138;
  const points = rows.filter((row) => Number.isFinite(row.value));
  const latest = scatter ? points.reduce((current, row) => row.control && row.time > (current?.time ?? -Infinity) ? row : current, null) : null;
  const currentBand = latest?.facts?.band, currentStart = latest?.facts?.initial;
  const hasIdle = detailed && rows.some(({ idle }) => idle != null);
  const panels = [{ top, bottom }], frames = [];
  const height = bottom + (detailed ? (panelHeight + panelGap) * (hasIdle ? 3 : 2) : 0) + 42;
  const extent = points.flatMap(({ value, facts }) => [value,
    ...(facts?.band ? [facts.band[0] - facts.band[1], facts.band[0] + facts.band[1]] : []),
    ...(facts?.initial != null ? [facts.initial] : [])]);
  const ticks = [rows[0], ...(width > 420 && rows.length > 4 ? [rows[Math.floor(rows.length / 2)]] : []), rows.at(-1)];
  const { chart, x, y, left, right } = plotFrame(width, lowerIsBetter ? label : metric || 'Result',
    rows.map(({ position }) => position), extent, format,
    scatter ? `${axis === 'reserved' ? 'Reserved' : 'Training'} H100-equivalent hours` : 'Recorded time (UTC)',
    [...new Map(ticks.map(({ position, time }) => [position, dayStamp.format(time)]))], scatter, [top, bottom, height]);
  const frame = (parent, top, bottom) => {
    const bounds = { x: left - 7, y: top - 4, width: right - left + 14, height: bottom - top + 8 };
    frames.push(bounds);
    parent.prepend(svg('rect', { ...bounds, class: 'plot-frame' }));
  };
  const caption = (parent, at, title, meaning) => {
    parent.append(svg('text', { x: left, y: at - 27, class: 'plot-title' }, title),
      svg('text', { x: left, y: at - 10 }, meaning));
  };
  if (detailed) {
    frame(chart, top, bottom);
    caption(chart, top, 'Result', `${label || 'Gate measure'} · ${lowerIsBetter ? 'lower' : 'higher'} is better`);
  }
  else chart.append(svg('text', { x: left, y: 12 }, label || 'Result'));
  const at = (row) => x(row.position);
  const line = (a, b, av = a.value, bv = b.value) => `M${at(a)} ${y(av)}L${at(b)} ${y(bv)}`;
  const band = (leftEdge, rightEdge, [mean, spread, count]) => chart.append(svg('rect', {
    x: leftEdge, y: y(mean + spread), width: Math.max(1, rightEdge - leftEdge),
    height: Math.max(1, y(mean - spread) - y(mean + spread)), class: 'control-band',
    'aria-label': `Control mean ± one SD · ${count} attempts`,
  }));
  if (scatter && currentBand) {
    band(left, right, currentBand);
    chart.append(svg('text', { x: left + 4, y: y(currentBand[0] + currentBand[1]) - 4, class: 'control-band' },
      `Control mean ± 1 SD · ${latest.run.preset_version}`));
  }
  if (!scatter) points.forEach((row, index) => {
    if (row.facts?.band) band(index ? (at(points[index - 1]) + at(row)) / 2 : at(row) - 6,
      index < points.length - 1 ? (at(row) + at(points[index + 1])) / 2 : at(row) + 6, row.facts.band);
  });
  const starts = points.filter((row) => row.facts?.initial != null);
  if (scatter ? currentStart != null : starts.length) {
    const d = scatter ? `M${left} ${y(currentStart)}H${right}`
      : starts.length === 1 ? `M${at(starts[0]) - 8} ${y(starts[0].facts.initial)}h16`
      : starts.slice(1).map((row, i) => line(starts[i], row, starts[i].facts.initial, row.facts.initial)).join(' ');
    chart.append(svg('path', { d, class: 'start-line', 'aria-label': 'Starting score' }));
  }
  if (detailed) {
    const barWidth = Math.min(12, Math.max(2, (right - left) / rows.length * .62));
    for (const [title, meaning, maximum, bars] of [
      ['Speed', initialOnly ? 'Job minutes · lower is better' : 'Seconds per update · lower is better',
        (row) => initialOnly ? row.wall : row.seconds, (row) => {
          if (initialOnly || !row.phases.some(Number.isFinite)) return [['training-bar', 0, initialOnly ? row.wall : row.seconds]];
          let total = 0;
          const measured = row.phases.flatMap((seconds, index) => Number.isFinite(seconds) ? [[phaseClass(PHASES[index]), total, total += seconds]] : []);
          if (row.seconds > total) measured.push(['phase-unattributed', total, row.seconds]);
          return measured;
        }],
      ['Compute', 'H100-equivalent hours · training within reserved', (row) => Math.max(row.reserved ?? 0, row.training ?? 0),
        (row) => [[row.run.status === 'failed' ? 'failed-bar' : 'reserved-bar', 0, row.reserved],
          [row.run.status === 'failed' ? 'failed-bar' : 'training-bar', 0, row.training]]],
      ...(hasIdle ? [['Inference idle share', 'Percent of ready engine time · lower is better', (row) => row.idle, null]] : []),
    ]) {
      const start = panels.at(-1).bottom + panelGap, end = start + panelHeight;
      const panel = svg('g', { role: 'group', 'aria-label': title, 'data-panel': title.toLowerCase() });
      frame(panel, start, end);
      caption(panel, start, title, meaning);
      const data = rows.map(maximum).filter(Number.isFinite);
      if (title === 'Speed' && !initialOnly) for (const row of rows) data.push(row.phases.reduce((sum, value) => sum + (value ?? 0), 0));
      const scale = grid(panel, left, right, start, end, data, bars ? fmt.number : fmt.pct, true);
      if (bars) panelBars(panel, rows, x, scale, barWidth, bars);
      else rows.filter((row) => row.idle != null).forEach((row) =>
        panel.append(svg('circle', { cx: at(row), cy: scale(row.idle), r: 3, class: 'history-chain' })));
      panels.push({ top: start, bottom: end });
      chart.append(panel);
    }
  }
  const belowMarks = chart.children.length;
  const across = (where) => panels.map(({ top, bottom }) => `M${where} ${top}V${bottom}`).join(' ');
  if (!scatter) {
    const controls = points.filter((row) => row.control), all = [], same = [];
    controls.slice(1).forEach((row, index) => {
      const previous = controls[index], segment = line(previous, row);
      all.push(segment);
      if (comparable(previous, row)) same.push(segment);
      else if (!row.marker) chart.append(svg('path', {
        d: across(at(row)), class: 'history-marker comparability-marker', tabindex: 0, 'data-attempt': row.run.attempt_id,
        'data-tooltip': `${lowerIsBetter ? 'Measurement' : 'Evaluation'} comparability changed\n${provenance(previous.run)} → ${provenance(row.run)}`,
      }));
    });
    for (const [parts, className] of [[all, 'history-global'], [same, 'history-chain']])
      if (parts.length) chart.append(svg('path', { class: className, d: parts.join(' ') }));
    const changes = new Map();
    for (const row of rows.filter((row) => row.marker)) {
      const position = at(row).toFixed(2);
      if (!changes.has(position)) changes.set(position, []);
      changes.get(position).push([row.run, row.marker]);
    }
    for (const [position, versions] of changes) {
      const label = 'Preset version changed · ' + versions.map(([run]) => run.preset_version).join(', ');
      const marker = svg('path', { d: across(position), class: 'history-marker version-marker', role: 'button', tabindex: 0,
        'aria-label': label, 'aria-pressed': 'false', 'data-attempt': versions[0][0].attempt_id,
        'data-tooltip': label + '\n' + versions.map(([run]) => provenance(run)).join('\n') });
      marker.onclick = () => options.openVersion(versions, marker);
      marker.onkeydown = (event) => { if (['Enter', ' '].includes(event.key)) { event.preventDefault(); marker.onclick(); } };
      chart.append(marker);
    }
  }
  for (const row of rows) {
    const failed = row.run.status === 'failed';
    if ((scatter && failed) || (!Number.isFinite(row.value) && !(failed && detailed))) continue;
    const label = `${row.run.label} · ${failed ? 'Failed' : format(row.value)}`;
    const link = svg('a', { href: options.route(row.run), 'aria-label': label });
    const cx = at(row), cy = failed ? bottom - 5 : y(row.value);
    const mark = failed ? svg('path', {
      d: `M${cx - 3} ${cy - 3}l6 6m-6 0l6 -6`, class: 'failure-mark',
    }) : svg('circle', { cx, cy, r: 3.5, class: row.control ? 'history-chain' : 'history-branch' });
    tooltipPoints.set(link, [row, lowerIsBetter]);
    link.append(mark);
    chart.append(link);
  }
  if (detailed) {
    const cross = svg('path', { class: 'crosshair', visibility: 'hidden' });
    const overlay = svg('path', { class: 'plot-target', d: frames.map(({ x, y, width, height }) =>
      `M${x} ${y}h${width}v${height}h${-width}Z`).join(' ') });
    chart.insertBefore(overlay, chart.children[belowMarks] ?? null);
    chart.append(cross);
    let active = 0;
    const nearest = (event) => {
      const bounds = chart.getBoundingClientRect(), pixel = (event.clientX - bounds.left) * width / bounds.width;
      let low = 0, high = rows.length - 1;
      while (low < high) {
        const middle = (low + high) >>> 1;
        if (pixel > (at(rows[middle]) + at(rows[middle + 1])) / 2) low = middle + 1;
        else high = middle;
      }
      return low;
    };
    const focus = (index, event) => {
      const row = rows[active = index];
      cross.setAttribute('d', across(at(row)));
      cross.setAttribute('visibility', 'visible');
      showTooltip(chart, pointTooltip(`${row.run.label} · ${format(row.value)}`, row, lowerIsBetter), event?.clientX, event?.clientY);
    };
    overlay.onpointermove = (event) => focus(nearest(event), event);
    overlay.onclick = (event) => options.pick(rows[nearest(event)].run);
    chart.setAttribute('tabindex', 0);
    chart.onpointerleave = overlay.onpointerleave = chart.onblur = () => {
      cross.setAttribute('visibility', 'hidden');
      document.getElementById('chart-tip').hidden = true;
    };
    chart.onkeydown = (event) => {
      if (event.target !== chart) return;
      if (event.key === 'Enter') options.pick(rows[active].run);
      else if (['ArrowLeft', 'ArrowRight'].includes(event.key)) {
        event.preventDefault();
        focus(Math.min(rows.length - 1, Math.max(0, active + (event.key === 'ArrowLeft' ? -1 : 1))));
      }
    };
  }
  return chart;
}

export function showProgress(container, width, runs, controls, axis, options) {
  const included = new Set(controls), families = new Set(), ordered = [], selected = [];
  const scatter = axis === 'reserved' || axis === 'training';
  const familyMetrics = new Set();
  for (const run of runs) {
    const control = included.has(run);
    if (!control && !(run.is_control
      ? !options.summary && run.branch === options.controlBranch && run.status === 'failed'
      : options.showBranches && run.branch && run.branch !== 'main')) continue;
    selected.push(run);
    const detail = options.trend?.get(attemptKey(run)), when = time(run);
    for (const key of Object.keys(detail?.points ?? {})) {
      const family = key.match(/\/family\/([^/]+)\/mean$/)?.[1];
      if (family) families.add(family);
      if (family && family === options.family) familyMetrics.add(key);
    }
    if (Number.isFinite(when)) ordered.push({ run, control, time: when, detail });
  }
  ordered.sort((a, b) => a.time - b.time);
  // Smaller spacing overlaps the 7 px score markers.
  const omitted = scatter || options.showAll ? 0 : Math.max(0, ordered.length - Math.floor((width - 72) / 7));
  let primary;
  for (const run of controls.length ? controls : selected) {
    const metric = resultMetric(run);
    if (metric) primary = metric;
    if (primary && primary !== 'trainer_seconds') break;
  }
  const preferred = `${primary?.split('/')[0]}/`, choices = [...familyMetrics];
  const metric = choices.find((key) => key.startsWith(preferred)) ?? choices[0] ?? primary ?? '';
  const rows = ordered.slice(omitted).map(({ run, control, time, detail }, index) => {
    const facts = detail?.points?.[metric], point = run.points?.[metric];
    const row = { run, time, control, facts, marker: detail?.marker, value: facts?.value ?? point?.[0],
      comparability: facts?.comparability ?? point?.[1], position: axis === 'date' ? time : index };
    if (options.summary) return row;
    const training = h100Hours(run.compute, run.compute?.training_gpu_hours);
    const reserved = h100Hours(run.compute, run.compute?.reserved_gpu_hours);
    if (scatter) return { ...row, position: axis === 'reserved' ? reserved : training };
    return { ...row, training, reserved, seconds: detail?.points?.trainer_seconds?.value ?? run.points?.trainer_seconds?.[0],
      wall: (Date.parse(run.completed_at) - Date.parse(run.started_at)) / 60000,
      phases: PHASES.map((phase) => detail?.points?.[`step_seconds/${phase}`]?.value), idle: idleShare(run.diagnostics?.inference_activity) };
  }).filter((row) => Number.isFinite(row.position));
  if (scatter) rows.sort((a, b) => a.position - b.position);
  const initialOnly = !options.summary && !scatter
    && runs.some((run) => run.planned_updates === 0) && runs.every((run) => !run.planned_updates);
  container.replaceChildren(...(rows.length ? [drawProgress(rows, metric, width, axis, options, initialOnly)] : []));
  return { hasPlot: rows.length > 0, families: [...families].sort(), missing: scatter ? ordered.length - rows.length : 0, omitted };
}
