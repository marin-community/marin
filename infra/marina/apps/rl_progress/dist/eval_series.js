import { EVALDASH_RUNS, element, fmt, grid, h100Hours, plotFrame, reservedH100Hours, showTooltip, statusLabel, svg, table, tile, trainingSteps } from './progress.js';

const LABELS = { step: 'Step', time: 'Training time', h100: 'H100-h' };
const rawScore = (value) => value < 0 || value > 1;
const signedPoints = new Intl.NumberFormat('en-US', { minimumFractionDigits: 1, maximumFractionDigits: 1, signDisplay: 'exceptZero' });
const change = (value) => Number.isFinite(value) ? `${signedPoints.format(100 * value)} pp` : '—';
const pooled = (point) => !point.benchmark;
const lowCoverage = (point, minimum = .8) => point?.n_expected > 0 && point.n_scored != null && point.n_scored < point.n_expected * minimum;
const complete = (point) => Number.isFinite(point.value) && (point.eligible ?? !lowCoverage(point, pooled(point) ? 1 : .8));
const seriesKey = (point) => [point.suite, point.panel, point.benchmark, point.metric].join('/');
const final = (point) => point.panel === 'final';
const version = (point) => /^\d{4}[.-]\d{2}[.-]\d{2}/.test(point.suite) ? point.suite : null;
const suiteDetail = (point) => version(point) ? `Suite version ${version(point)}`
  : point.suite === 'eval_lite_100' ? point.attempt.evaluation_data_identity : null;
function miniName(point) {
  const pool = pooled(point) ? point : point.attempt?.evals.find((row) => pooled(row) && row.suite === point.suite && row.panel === point.panel);
  return ['Full mini', 'Mini-lite'].includes(pool?.suite_name) ? `${pool.suite_name} (${pool.n_expected})` : null;
}
const suiteName = (point) => miniName(point)
  ?? (point.suite === 'eval_lite_100' ? 'EvalLite 100' : version(point) ? 'Checkpoint evaluation' : point.suite);
const chartLabel = (point) => [suiteName(point), point.benchmark ?? (point.metric === 'benchmark_mean' ? null : point.metric.replaceAll('_', ' ')),
  final(point) && !miniName(point)?.startsWith('Full mini') ? 'Final' : null].filter(Boolean).join(' · ');
const groupBy = (rows, key) => {
  const groups = new Map();
  for (const row of rows) {
    const id = key(row);
    if (!groups.has(id)) groups.set(id, []);
    groups.get(id).push(row);
  }
  return groups;
};
const linkEvals = (attempt, step) => `${EVALDASH_RUNS}?` + new URLSearchParams({ view: 'runs',
  rl_run: attempt.native_run_id ?? attempt.run_id, rl_attempt: attempt.attempt_id, ...(step == null ? {} : { rl_step: step }) });
const TRAINING = [['reward', 'Mean raw reward', fmt.score], ['update_seconds', 'Seconds per update', fmt.oneDecimal]];

function project(chains, axis, benchmark, expanded) {
  return chains.map((attempts, index) => {
    let previous = 0;
    return attempts.slice().reverse().map((attempt) => {
      const compute = attempt.compute, offset = previous;
      const elapsed = (hours) => axis === 'h100' ? h100Hours(compute, hours) : hours * 60 / compute?.devices;
      const total = compute?.training_gpu_hours ?? Math.max(...Object.values(compute?.step_gpu_hours ?? {}));
      previous += Number.isFinite(total) ? elapsed(total) ?? NaN : NaN;
      const position = (step) => {
        if (axis === 'step') return step;
        const hours = step === 0 || step === attempt.resumed_from?.step ? 0 : compute?.step_gpu_hours?.[step];
        if (!Number.isFinite(hours)) return null;
        return hours === 0 ? offset : offset + (elapsed(hours) ?? NaN);
      };
      const adapt = (point) => ({ ...point, attempt, chainIndex: index, x: position(point.step),
        abandoned: attempt.through_step != null && point.step > attempt.through_step });
      const points = (attempt.evals ?? []).filter((point) => pooled(point)
        || !index && benchmark && seriesKey(point) === seriesKey(benchmark));
      const training = expanded ? trainingSteps(attempt).map(adapt).filter((step) => Number.isFinite(step.x)) : [];
      return { index, attempt, position, points: points.map(adapt), training };
    });
  }).flat();
}

function lastPerStep(points) {
  return [...new Map(points.filter((point) => !point.abandoned).map((point) => [point.step, point])).values()]
    .sort((left, right) => left.step - right.step);
}

function plotLines(chart, points, x, y, top, bottom, color, spark = false) {
  const position = (point) => x(spark ? point.step : point.x);
  for (const [identity, group] of spark ? [['', points]] : groupBy(points, seriesKey)) {
    let commands = [], protocol;
    const style = ['history-chain', group[0].panel === 'final' ? 'eval-final' : ''].join(' ');
    const paint = color ? { style: `--series-color: ${color}` } : {};
    const flush = () => {
      if (commands.length) chart.append(svg('path', { d: commands.join(' '), class: style, 'data-eval-line': identity, ...paint }));
      commands = [];
    };
    for (const point of lastPerStep(group)) {
      if (!complete(point)) continue;
      if (commands.length && point.comparability !== protocol) {
        flush();
        if (!spark) chart.append(svg('path', { d: `M${position(point)} ${top}V${bottom}`, class: 'comparability-marker history-marker',
          'data-tooltip': 'Comparability changed' }));
      }
      protocol = point.comparability;
      commands.push(`${commands.length ? 'L' : 'M'}${position(point).toFixed(1)} ${y(point.value).toFixed(1)}`);
    }
    flush();
    const marked = group.filter((point) => !point.abandoned && (!spark || group.length === 1 || !complete(point)));
    for (const [mark, rows] of groupBy(marked, (point) => complete(point) ? 'complete' : 'eval-hollow')) {
      const rings = rows.map((point) => {
        const left = position(point) - 3, cy = Number.isFinite(point.value) ? y(point.value) : bottom - 4;
        return `M${left.toFixed(1)} ${cy.toFixed(1)}a3 3 0 1 0 6 0a3 3 0 1 0-6 0`;
      });
      chart.append(svg('path', { class: `eval-points ${style} ${mark}`, d: rings.join(' '), 'data-eval-marks': mark, ...paint }));
    }
  }
}

function benchmarks(container, points, selected, columns, redraw) {
  const head = columns.map(([label, measure]) => {
    if (!measure) return label;
    const button = element('button', label, { class: 'text-link' });
    button.onclick = () => redraw(button.textContent);
    return button;
  });
  const rows = points.map((entries) => {
    entries.sort((a, b) => a.step - b.step);
    const current = entries.find((row) => row.step === selected.step && row.attempt === selected.attempt && !row.abandoned);
    const protocol = (current ?? entries.at(-1)).comparability;
    const comparable = entries.filter((row) => !row.abandoned && complete(row) && row.comparability === protocol);
    const first = comparable[0], best = comparable.reduce((a, b) => !a || b.value > a.value ? b : a, null);
    return { entries, first, best, current, delta: current?.value != null && first ? current.value - first.value : null };
  });
  const order = columns.find(([label]) => label === redraw.sort)?.[1] ?? columns[0][1];
  rows.sort((a, b) => {
    const left = order(a), right = order(b);
    if (left == null || right == null) return Number(left == null) - Number(right == null);
    return redraw.direction * (typeof left === 'number' ? left - right : left.localeCompare(right));
  });
  const sparklines = [];
  container.replaceChildren(table(head, rows.map(({ entries, first, best, current, delta }) => {
    const raw = entries.some(({ value }) => rawScore(value)), format = raw ? fmt.score : fmt.pct;
    const label = element('button', entries[0].benchmark, { class: 'text-link' });
    label.onclick = () => redraw(entries[0]);
    const spark = svg('svg', { class: 'progress-chart sparkline', viewBox: '0 0 90 26', preserveAspectRatio: 'none', role: 'img', 'aria-label': 'Score history' });
    sparklines.push(() => {
      if (!spark.isConnected) return;
      const measured = entries.map(({ value }) => value).filter(Number.isFinite);
      const lo = Math.min(...measured), hi = Math.max(...measured);
      const x = (step) => 3 + 84 * (step - entries[0].step) / (entries.at(-1).step - entries[0].step || 1);
      const y = (value) => 23 - 20 * (value - lo) / (hi - lo || 1);
      plotLines(spark, entries, x, y, 3, 23, null, true);
    });
    const result = current?.record ? element('a', format(current.value), { href: `${EVALDASH_RUNS}/${encodeURIComponent(current.record)}` }) : format(current?.value);
    const coverage = current?.n_expected ? `${current.n_scored ?? '—'}/${current.n_expected}` : '—';
    return [label, result, spark, raw ? fmt.score(delta) : change(delta),
      lowCoverage(current) ? element('span', coverage, { class: 'coverage-low', title: 'Below 80% coverage' }) : coverage,
      format(first?.value), format(best?.value), fmt.pct(current?.truncated)];
  }), { className: 'evaluation-table', columns: [1, 3, 4, 5, 6, 7] }));
  let next = 0;
  requestAnimationFrame(function drawSparklines() {
    const start = performance.now();
    while (next < sparklines.length && performance.now() - start < 6) sparklines[next++]();
    if (next < sparklines.length) requestAnimationFrame(drawSparklines);
  });
}

function runTiles(segments, summary) {
  const rounds = [...groupBy(summary, seriesKey).values()].map(lastPerStep).filter((points) => points.length);
  const full = rounds.find(([point]) => point.suite_name === 'Full mini');
  const interim = rounds.find(([point]) => point.suite_name === 'Mini-lite' && !final(point))
    ?? rounds.find(([point]) => point.suite_name === 'Mini-lite');
  const hasMini = Boolean(full || interim);
  const main = hasMini ? interim : rounds.find(([point]) => point.metric === 'family_mean')
    ?? rounds.find(([point]) => !final(point)) ?? rounds[0];
  const mainLabel = hasMini ? 'mini-lite' : 'score';
  const finished = main?.filter(complete), latest = finished?.at(-1);
  const comparable = finished?.filter((point) => point.comparability === latest?.comparability) ?? [];
  const best = comparable.reduce((a, b) => a == null || b.value > a.value ? b : a, null);
  const raw = main?.some(({ value }) => rawScore(value)), format = raw ? fmt.score : fmt.pct;
  const fullLatest = full?.filter(complete).at(-1);
  const step = (point) => point ? `Step ${point.step}` : 'No complete round';
  const reservations = segments.map(({ attempt }) => reservedH100Hours(attempt));
  const reserved = reservations.filter(Number.isFinite);
  const running = segments.some(({ attempt }, index) => attempt.status === 'running' && Number.isFinite(reservations[index]));
  const count = (points) => new Set(points.map((point) => point.step)).size;
  return [
    ...(hasMini || main ? [tile(`Latest ${mainLabel}`, format(latest?.value), latest
      ? `${step(latest)} · ${(raw ? fmt.score : change)(latest.value - comparable[0].value)}` : step(latest)),
    tile(`Best ${mainLabel}`, format(best?.value), step(best))] : []),
    ...(hasMini ? [tile('Latest full mini', fmt.pct(fullLatest?.value), step(fullLatest))] : []),
    tile('Compute', fmt.number(reserved.length ? reserved.reduce((a, b) => a + b) : null),
      `Reserved H100-h${running ? ' · includes elapsed' : ''}`),
    tile('Evaluated steps', String(count(rounds.flat())), `${count(rounds.flat().filter((point) => !complete(point)))} incomplete`),
  ];
}

function paintTraining(chart, segments, panels, frame, move) {
  const { x, left, right } = frame;
  for (const { key, label, format, top, bottom } of panels) {
    const group = svg('g', { role: 'group', 'aria-label': label, class: 'training-panel' });
    const bounds = { x: left, y: top, width: right - left, height: bottom - top };
    group.append(svg('rect', { ...bounds, class: 'plot-frame' }), svg('text', { x: left, y: top - 12, class: 'plot-label' }, label));
    const rows = segments.flatMap(({ training }) => training).filter((row) => Number.isFinite(row[key]));
    if (rows.length) {
      const y = grid(group, left, right, top, bottom, rows.map((row) => row[key]), format);
      for (const attempts of groupBy(rows, (row) => row.attempt).values()) {
        const positions = attempts.map((row) => `${x(row.x).toFixed(1)} ${y(row[key]).toFixed(1)}`);
        group.append(svg('path', { d: `M${positions.join('L')}${positions.length === 1 ? 'h0.1' : ''}`, class: `training-line ${key}` }));
      }
      const hit = svg('rect', { ...bounds, class: 'plot-target' });
      hit.onpointermove = (event) => {
        const rect = chart.getBoundingClientRect();
        const px = (event.clientX - rect.left) * frame.width / rect.width;
        const point = rows.reduce((a, b) => Math.abs(x(a.x) - px) <= Math.abs(x(b.x) - px) ? a : b);
        move(point.x);
        showTooltip(chart, `Step ${point.step} · ${label} ${format(point[key])}`, event.clientX, event.clientY);
      };
      group.append(hit);
    } else group.append(svg('text', { x: left + 10, y: top + 24 }, 'No measurements recorded for this axis.'));
    chart.append(group);
  }
}

const STEP_COLORS = ['var(--accent)', 'var(--series-branch)', 'var(--series-reference)', 'var(--phase-rollout)'];
const stepColor = (index) => STEP_COLORS[index] ??
  `light-dark(hsl(${index * 137.508 % 360} 65% 34%), hsl(${index * 137.508 % 360} 70% 71%))`;

function stepRunLabel(chain) {
  const first = chain.at(-1), head = chain[0];
  const steps = chain.flatMap((attempt) => attempt.evals.filter(({ step }) =>
    attempt.through_step == null || step <= attempt.through_step).map(({ step }) => step));
  const bounds = steps.length ? `Steps ${Math.min(...steps)}–${Math.max(...steps)}` : 'No scored steps';
  return [head.label, (first.started_at ?? first.run_date)?.slice(0, 10) ?? 'Date unavailable', bounds,
    chain.length > 1 ? `${chain.length} segments` : null].filter(Boolean).join(' · ');
}

function stepRunControls(options) {
  const count = options.stepRuns.filter((run) => run.selected).length;
  const picker = element('details', null, { class: 'step-run-picker' });
  picker.open = Boolean(options.open);
  const choices = element('div', null, { class: 'step-run-choices' });
  const legend = element('div', null, { class: 'actions note eval-legend', role: 'group', 'aria-label': 'Step chart runs' });
  for (const run of options.stepRuns) {
    const text = stepRunLabel(run.chain), head = run.chain[0];
    const label = element('label', null);
    const checkbox = element('input', null, { type: 'checkbox' });
    checkbox.checked = run.selected;
    checkbox.onchange = () => options.toggleStepRun(run.key);
    label.append(checkbox, element('span', text), statusLabel(head));
    const link = element('a', 'Open run', { href: options.runLink(head), 'aria-label': `Open ${head.label}` });
    const choice = element('div', null, { class: 'step-run-choice' });
    choice.append(label, link);
    choices.append(choice);
    if (!run.selected) continue;
    const button = element('button', text, { class: 'eval-key step-run-toggle', 'aria-pressed': 'true',
      style: `--series-color: ${stepColor(run.index)}` });
    button.append(statusLabel(head));
    button.onclick = () => options.toggleStepRun(run.key);
    legend.append(button);
  }
  picker.append(element('summary', `Runs · ${count} of ${options.stepRuns.length}`), choices);
  return [picker, legend];
}

export function drawSeries(container, chains, options = {}) {
  const panel = element('div', null, { class: 'eval-series' });
  const controls = element('div', null, { class: 'segments', role: 'group', 'aria-label': 'Score x axis' });
  const figures = element('div'), benchmarkView = element('div'), tiles = element('div', null, { class: 'tiles' });
  container.replaceChildren(panel);
  let axis = Object.hasOwn(LABELS, options.axis) ? options.axis : 'step', selected, benchmark, sort, direction = 1;
  let pending = options.pending, showBenchmarks;
  for (const [key, label] of Object.entries(LABELS)) {
    const button = element('button', label, { 'data-score-axis': key });
    button.onclick = () => { axis = key; options.changeAxis?.(key); render(); };
    controls.append(button);
  }
  if (options.axes) panel.append(controls);
  if (options.expanded) panel.append(tiles);
  if (options.stepRuns) panel.append(...stepRunControls(options));
  panel.append(figures);
  render();
  return (full) => {
    const byAttempt = new Map(full.map((attempt) => [attempt.attempt_id, attempt]));
    const changed = chains[0].length !== full.length
      || chains[0].some((attempt) => byAttempt.get(attempt.attempt_id)?.revision !== attempt.revision);
    pending = false;
    if (changed) {
      chains = [full];
      render();
    } else {
      for (const attempt of chains[0]) attempt.evals = byAttempt.get(attempt.attempt_id).evals;
      showBenchmarks?.();
    }
  };

  function render() {
    const width = Math.max(240, container.clientWidth || 480);
    for (const button of controls.children) button.ariaPressed = String(button.dataset.scoreAxis === axis);
    const segments = project(chains, axis, benchmark, options.expanded);
    const primary = segments.filter((segment) => !segment.index);
    const summary = primary.flatMap(({ points }) => points.filter(pooled));
    const displayed = segments.flatMap(({ points }) => points.filter((point) => !point.abandoned && Number.isFinite(point.x)));
    const updates = primary.flatMap(({ training }) => training);
    const labels = new Set(options.stepRuns ? displayed.map(chartLabel) : []);
    const metric = labels.size === 1 ? labels.values().next().value : 'Evaluation score';
    const heading = options.stepRuns && element('h3', `${metric} by training step · ${chains.length} of ${options.stepRuns.length} runs`);
    if (options.expanded) tiles.replaceChildren(...runTiles(primary, summary));
    if (!displayed.length && !updates.length) {
      figures.replaceChildren(...(heading ? [heading] : []), element('p', 'No evaluation scores recorded for this axis.', { class: 'note' }));
      return;
    }
    if (options.expanded && displayed.length && !benchmarkView.isConnected) panel.append(element('h3', 'Benchmarks'), benchmarkView);
    const primaryDrawn = [...groupBy(displayed.filter((point) => pooled(point) && !point.chainIndex), seriesKey).values()].flatMap(lastPerStep);
    const rawSeries = new Set(displayed.filter(({ value }) => rawScore(value)).map(seriesKey));
    const marks = [...displayed, ...updates].map(({ x }) => x);
    const lo = Math.min(...marks), hi = Math.max(...marks);
    const ticks = [...new Set([lo, hi])].map((value) => [value, axis === 'time' ? `${fmt.oneDecimal(value)} min` : `${LABELS[axis]} ${fmt.oneDecimal(value)}`]);
    const bottom = displayed.length ? 180 : 52;
    const panels = updates.length ? TRAINING.map(([key, label, format], index) => ({
      key, label, format, top: bottom + 45 + 130 * index, bottom: bottom + 130 * (index + 1),
    })) : [];
    const end = panels.at(-1)?.bottom ?? bottom;
    const { chart, x, y, left, right, top } = plotFrame(width, 'Evaluation scores across steps', marks,
      displayed.map(({ value }) => value).filter(Number.isFinite), rawSeries.size ? fmt.score : fmt.pct, null, ticks, false, [22, bottom, end + 52]);
    const overlay = svg('rect', { x: left, y: top, width: right - left, height: bottom - top, class: 'plot-target' });
    const legend = element('div', null, { class: 'actions note eval-legend' });
    for (const [index, group] of groupBy(displayed, (point) => point.chainIndex)) {
      const run = options.stepRuns?.find(({ chain }) => chain === chains[index]);
      const layer = run ? svg('g', { 'data-step-run': run.key, role: 'group', 'aria-label': run.chain[0].label }) : chart;
      plotLines(layer, group, x, y, top, bottom, run ? stepColor(run.index) : null);
      if (run) chart.append(layer);
      if (!options.stepRuns && !index) for (const rows of groupBy(group, seriesKey).values()) {
        const point = rows[0], detail = suiteDetail(point);
        const label = element(options.expanded ? 'button' : 'span', chartLabel(point),
          { class: `eval-key${options.expanded ? ' text-link' : ''}${final(point) ? ' eval-final' : ''}`,
            ...(detail && { 'data-tooltip': detail }) });
        if (options.expanded) label.onclick = () => select(lastPerStep(rows).at(-1));
        legend.append(label);
      }
    }
    const vertical = (at) => [{ top, bottom }, ...panels].map((frame) => `M${at} ${frame.top}V${frame.bottom}`).join('');
    const cross = svg('path', { class: 'crosshair', visibility: 'hidden' });
    const move = (at) => {
      cross.setAttribute('d', vertical(x(at)));
      cross.setAttribute('visibility', 'visible');
    };
    paintTraining(chart, primary, panels, { x, left, right, width }, move);
    for (const { attempt, position, points, training } of primary) {
      const parent = attempt.resumed_from, at = parent && position(parent.step);
      if (Number.isFinite(at)) {
        const prior = primary.find((segment) => segment.attempt.attempt_id === parent.attempt_id)?.attempt;
        const pause = (Date.parse(attempt.started_at) - Date.parse(prior?.completed_at)) / 60000;
        chart.append(svg('path', { d: vertical(x(at)), class: 'history-marker resume-mark', tabindex: 0,
          'data-tooltip': `Resumed from step ${parent.step} · attempt ${parent.attempt_id}${pause >= 0 ? ` · ${fmt.oneDecimal(pause)} min paused` : ''}` }));
      }
      if (options.expanded) {
        const positions = [...points, ...training].filter((point) => !point.abandoned && Number.isFinite(point.x)).map(({ x }) => x);
        const start = x(Math.min(...positions)), end = x(Math.max(...positions));
        if (Number.isFinite(start) && Number.isFinite(end)) {
          const tooltip = `Attempt ${attempt.attempt_id} · ${attempt.diagnostics?.failure ?? attempt.status}`;
          const link = svg('a', { href: options.attemptLink(attempt), 'aria-label': tooltip, 'data-tooltip': tooltip });
          link.onclick = (event) => { event.preventDefault(); options.openAttempt(attempt); };
          link.append(svg('rect', { x: start, y: (panels.at(-1)?.bottom ?? bottom) + 6, width: Math.max(3, end - start), height: 8,
            class: `attempt-strip outcome-${attempt.status}` }));
          chart.append(link);
        }
      }
    }
    chart.prepend(svg('rect', { class: 'plot-frame', x: left, y: top, width: right - left, height: bottom - top }), overlay);
    if (!displayed.length) chart.append(svg('text', { x: left + 10, y: top + 19 }, 'No evaluation scores recorded.'));
    chart.append(cross);
    const ordered = (options.stepRuns ? displayed : [...primaryDrawn]).sort((a, b) => a.x - b.x);
    const locations = options.stepRuns && ordered.map((point) => [point, x(point.x), Number.isFinite(point.value) ? y(point.value) : bottom - 4]);
    overlay.onpointermove = overlay.onclick = (event) => {
      const rect = chart.getBoundingClientRect(), scale = width / rect.width;
      const pixel = (event.clientX - rect.left) * scale;
      if (locations?.length) {
        const height = (event.clientY - rect.top) * scale;
        const distance = ([, px, py]) => (px - pixel) ** 2 + (py - height) ** 2;
        focus(locations.reduce((a, b) => distance(a) <= distance(b) ? a : b)[0], event);
        return;
      }
      let lower = 0, upper = ordered.length - 1;
      while (lower < upper) {
        const mid = (lower + upper) >>> 1;
        if (pixel > (x(ordered[mid].x) + x(ordered[mid + 1].x)) / 2) lower = mid + 1;
        else upper = mid;
      }
      focus(ordered[lower], event);
    };
    chart.setAttribute('tabindex', 0);
    chart.onkeydown = (event) => {
      if (!['ArrowLeft', 'ArrowRight', 'Enter'].includes(event.key)) return;
      event.preventDefault();
      const offset = event.key === 'ArrowRight' ? 1 : event.key === 'ArrowLeft' ? -1 : 0;
      focus(ordered[Math.max(0, Math.min(ordered.length - 1, ordered.indexOf(selected) + offset))], event);
    };
    chart.onpointerleave = chart.onblur = () => {
      cross.setAttribute('visibility', 'hidden');
      document.getElementById('chart-tip').hidden = true;
    };
    const action = element('a', 'Evaluations for selected step');
    if (options.expanded && displayed.length) legend.append(action);
    figures.replaceChildren(...(heading ? [heading] : []), chart);
    if (!options.stepRuns) figures.append(legend);
    function focus(point, event) {
      if (!point) return;
      move(point.x);
      const group = options.stepRuns ? displayed.filter((row) => row.chainIndex === point.chainIndex) : summary;
      const first = group.find((row) => seriesKey(row) === seriesKey(point) && row.comparability === point.comparability
        && !row.abandoned && complete(row));
      const raw = rawSeries.has(seriesKey(point)), format = raw ? fmt.score : fmt.pct;
      const gain = first && complete(point) ? ` · Change ${(raw ? fmt.score : change)(point.value - first.value)}` : '';
      const units = point.n_expected != null ? `\n${point.n_scored ?? '—'} of ${point.n_expected} ${point.metric === 'benchmark_mean' ? 'benchmarks' : 'graded'}` : '';
      const detail = suiteDetail(point);
      const run = chains[point.chainIndex][0];
      const name = options.stepRuns ? `${run.label} · ` : '';
      showTooltip(chart, `${name}Step ${point.step} · ${chartLabel(point)} · ${format(point.value)}${gain}${units}${complete(point) ? '' : ' · Incomplete'}${detail ? `\n${detail}` : ''}`,
        event.clientX, event.clientY);
      if (options.stepRuns) selected = point;
      if (options.runLink && (event.type === 'click' || event.key === 'Enter')) location.hash = options.runLink(run);
      else if (!options.stepRuns && (event.type === 'click' || event.type === 'keydown')) select(point);
    }
    function select(point) {
      if (!point) return;
      selected = point;
      if (!options.expanded) return;
      action.href = linkEvals(point.attempt, point.step);
      if (!pending) requestAnimationFrame(() => setTimeout(() => renderBenchmarks(point), 0));
    }
    function renderBenchmarks(point) {
      if (!panel.isConnected || selected !== point) return;
      const rows = primary.flatMap(({ attempt }) => attempt.evals.filter((row) => row.benchmark && row.suite === point.suite
        && row.panel === point.panel && (attempt.through_step == null || row.step <= attempt.through_step))
        .map((row) => ({ ...row, attempt })));
      if (!rows.length) {
        benchmarkView.replaceChildren(element('p', 'No benchmark scores recorded for this series.', { class: 'note' }));
        return;
      }
      const columns = [['Benchmark', (row) => row.entries[0].benchmark], ['Selected step', (row) => row.current?.value],
        ['Trend'], ['Change', (row) => row.delta],
        ['Coverage', (row) => row.current?.n_expected ? (row.current.n_scored ?? 0) / row.current.n_expected : null],
        ['First', (row) => row.first?.value], ['Highest', (row) => row.best?.value], ['Truncation', (row) => row.current?.truncated]];
      const redraw = (choice) => {
        if (typeof choice === 'object') { benchmark = choice; render(); return; }
        direction = sort === choice ? -direction : 1;
        sort = choice;
        renderBenchmarks(point);
      };
      redraw.sort = sort;
      redraw.direction = direction;
      benchmarks(benchmarkView, [...groupBy(rows, (row) => row.benchmark).values()], point,
        columns, redraw);
    }
    if (options.expanded && displayed.length) {
      select(ordered.find((point) => selected && seriesKey(point) === seriesKey(selected) && point.step === selected.step)
        ?? ordered.at(-1) ?? displayed.at(-1));
      showBenchmarks = () => select(selected);
    }
  }
}
