import { element, fmt, h100Hours, plotFrame, showTooltip, svg, table, tile } from './progress.js';

const LABELS = { step: 'Step', time: 'Training time', h100: 'H100-h' };
const EDASH = '/evaldash/runs';
const score = (value) => Number.isFinite(value) && value >= 0 && value <= 1 ? fmt.pct(value) : fmt.score(value);
const pooled = (point) => !point.benchmark;
const complete = (point) => Number.isFinite(point.value) && (!point.n_expected || point.n_scored == null
  || point.n_scored >= point.n_expected * (pooled(point) ? 1 : .8));
const seriesKey = (point) => [point.suite, point.panel, point.benchmark, point.metric].join('/');
const chartLabel = (point) => [point.suite, point.benchmark ?? (point.n_expected && point.metric === 'benchmark_mean'
  ? `${point.n_expected} benchmarks` : point.metric.replaceAll('_', ' ')), point.panel === 'final' ? 'Final' : null].filter(Boolean).join(' · ');
const groupBy = (rows, key) => {
  const groups = new Map();
  for (const row of rows) {
    const id = key(row);
    if (!groups.has(id)) groups.set(id, []);
    groups.get(id).push(row);
  }
  return groups;
};
const linkEvals = (attempt, step) => `${EDASH}?` + new URLSearchParams({ view: 'runs',
  rl_run: attempt.native_run_id ?? attempt.run_id, rl_attempt: attempt.attempt_id, ...(step == null ? {} : { rl_step: step }) });

function project(chains, axis, benchmark) {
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
      return { index, attempt, position, points: points.map(adapt) };
    });
  }).flat();
}

function lastPerStep(points) {
  return [...new Map(points.filter((point) => !point.abandoned).map((point) => [point.step, point])).values()]
    .sort((left, right) => left.step - right.step);
}

function plotLines(chart, points, x, y, bottom, faded = false, spark = false) {
  const position = (point) => x(spark ? point.step : point.x);
  for (const [identity, group] of spark ? [['', points]] : groupBy(points, seriesKey)) {
    let commands = [], protocol;
    const style = ['history-chain', faded ? 'eval-faded' : '', group[0].panel === 'final' ? 'eval-final' : ''].join(' ');
    const flush = () => {
      if (commands.length) chart.append(svg('path', { d: commands.join(' '), class: style, 'data-eval-line': identity }));
      commands = [];
    };
    for (const point of lastPerStep(group)) {
      if (!complete(point)) continue;
      if (commands.length && point.comparability !== protocol) {
        flush();
        if (!spark) chart.append(svg('path', { d: `M${position(point)} ${bottom - 158}v158`, class: 'comparability-marker history-marker',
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
      chart.append(svg('path', { class: `eval-points ${style} ${mark}`, d: rings.join(' '), 'data-eval-marks': mark }));
    }
  }
}

function benchmarks(container, points, selected, columns, redraw, width) {
  const head = columns.map(([label, measure]) => {
    if (!measure) return label;
    const button = element('button', label, { class: 'text-link' });
    button.onclick = () => redraw(button.textContent);
    return button;
  });
  const rows = points.map((entries) => {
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
    const label = element('button', entries[0].benchmark, { class: 'text-link' });
    label.onclick = () => redraw(entries[0]);
    const spark = svg('svg', { class: 'progress-chart', viewBox: '0 0 90 26', width: Math.min(90, width / 5), role: 'img', 'aria-label': 'Score history' });
    sparklines.push(() => {
      if (!spark.isConnected) return;
      const measured = entries.map(({ value }) => value).filter(Number.isFinite);
      const lo = Math.min(...measured), hi = Math.max(...measured);
      const x = (step) => 3 + 84 * (step - entries[0].step) / (entries.at(-1).step - entries[0].step || 1);
      const y = (value) => 23 - 20 * (value - lo) / (hi - lo || 1);
      plotLines(spark, entries, x, y, 23, false, true);
    });
    const result = current?.record ? element('a', fmt.score(current.value), { href: `${EDASH}/${encodeURIComponent(current.record)}` }) : fmt.score(current?.value);
    return [label, spark, fmt.score(first?.value), fmt.score(best?.value), result, fmt.score(delta),
      current?.n_expected ? `${current.n_scored ?? '—'}/${current.n_expected}` : '—', fmt.pct(current?.truncated)];
  }), { className: 'evaluation-table' }));
  let next = 0;
  requestAnimationFrame(function drawSparklines() {
    const start = performance.now();
    while (next < sparklines.length && performance.now() - start < 6) sparklines[next++]();
    if (next < sparklines.length) requestAnimationFrame(drawSparklines);
  });
}

export function drawSeries(container, chains, options = {}) {
  const width = Math.max(240, container.clientWidth || 480);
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
  panel.append(figures);
  if (options.expanded) panel.append(element('h3', 'Benchmarks'), benchmarkView);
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
    for (const button of controls.children) button.ariaPressed = String(button.dataset.scoreAxis === axis);
    const segments = project(chains, axis, benchmark);
    const primary = segments.filter((segment) => !segment.index);
    const summary = primary.flatMap(({ points }) => points.filter(pooled));
    const displayed = segments.flatMap(({ points }) => points.filter((point) => !point.abandoned && Number.isFinite(point.x)));
    if (!displayed.length) {
      figures.replaceChildren(element('p', 'No evaluation scores recorded for this axis.', { class: 'note' }));
      return;
    }
    const primaryDrawn = [...groupBy(displayed.filter((point) => pooled(point) && !point.chainIndex), seriesKey).values()].flatMap(lastPerStep);
    const marks = displayed.map(({ x }) => x);
    const lo = Math.min(...marks), hi = Math.max(...marks);
    const ticks = [...new Set([lo, hi])].map((value) => [value, axis === 'time' ? `${fmt.oneDecimal(value)} min` : `${LABELS[axis]} ${fmt.oneDecimal(value)}`]);
    const { chart, x, y, left, right, top, bottom } = plotFrame(width, 'Evaluation scores across steps', marks,
      displayed.map(({ value }) => value).filter(Number.isFinite), score, null, ticks, false, [22, 180, 232]);
    const overlay = svg('rect', { x: left, y: top, width: right - left, height: bottom - top, class: 'plot-target' });
    const legend = element('div', null, { class: 'actions note' });
    for (const [index, group] of groupBy(displayed, (point) => point.chainIndex)) {
      plotLines(chart, group, x, y, bottom, Boolean(index));
      if (!index) for (const rows of groupBy(group, seriesKey).values()) {
        const label = element(options.expanded ? 'button' : 'span', chartLabel(rows[0]),
          { class: rows[0].panel === 'final' ? 'text-link eval-final' : 'text-link' });
        if (options.expanded) label.onclick = () => select(lastPerStep(rows).at(-1));
        legend.append(label);
      }
    }
    const vertical = (at) => `M${at} ${top}V${bottom}`;
    for (const { attempt, position, points } of primary) {
      const parent = attempt.resumed_from, at = parent && position(parent.step);
      if (Number.isFinite(at)) {
        const prior = primary.find((segment) => segment.attempt.attempt_id === parent.attempt_id)?.attempt;
        const pause = (Date.parse(attempt.started_at) - Date.parse(prior?.completed_at)) / 60000;
        chart.append(svg('path', { d: vertical(x(at)), class: 'history-marker resume-mark', tabindex: 0,
          'data-tooltip': `Resumed from step ${parent.step} · attempt ${parent.attempt_id}${pause >= 0 ? ` · ${fmt.oneDecimal(pause)} min paused` : ''}` }));
      }
      if (options.expanded && points.length) {
        const positions = points.filter((point) => !point.abandoned && Number.isFinite(point.x)).map(({ x }) => x);
        const start = x(Math.min(...positions)), end = x(Math.max(...positions));
        if (Number.isFinite(start) && Number.isFinite(end)) {
          const tooltip = `Attempt ${attempt.attempt_id} · ${attempt.diagnostics?.failure ?? attempt.status}`;
          const link = svg('a', { href: options.attemptLink(attempt), 'aria-label': tooltip, 'data-tooltip': tooltip });
          link.onclick = (event) => { event.preventDefault(); options.openAttempt(attempt); };
          link.append(svg('rect', { x: start, y: bottom + 6, width: Math.max(3, end - start), height: 8,
            class: `attempt-strip outcome-${attempt.status}` }));
          chart.append(link);
        }
      }
    }
    const cross = svg('path', { class: 'crosshair', visibility: 'hidden' });
    chart.prepend(svg('rect', { class: 'plot-frame', x: left, y: top, width: right - left, height: bottom - top }), overlay);
    chart.append(cross);
    const ordered = [...primaryDrawn].sort((a, b) => a.x - b.x);
    overlay.onpointermove = overlay.onclick = (event) => {
      const pixel = (event.clientX - chart.getBoundingClientRect().left) / chart.clientWidth * width;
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
    if (options.runLink) legend.append(element('span', primary.at(-1).attempt.label));
    if (options.expanded || options.runLink) legend.append(element('a', options.expanded ? 'Evaluations for selected step' : 'Open run page'));
    if (options.runLink) legend.lastChild.href = options.runLink(primary.at(-1).attempt);
    figures.replaceChildren(chart, legend);
    function focus(point, event) {
      if (!point) return;
      cross.setAttribute('d', vertical(x(point.x)));
      cross.setAttribute('visibility', 'visible');
      const first = summary.find((row) => seriesKey(row) === seriesKey(point) && row.comparability === point.comparability
        && !row.abandoned && complete(row));
      const gain = first && complete(point) ? ` · Gain ${fmt.pct(point.value - first.value)}` : '';
      const units = point.n_expected != null ? `\n${point.n_scored ?? '—'} of ${point.n_expected} ${point.metric === 'benchmark_mean' ? 'benchmarks' : 'graded'}` : '';
      showTooltip(chart, `Step ${point.step} · ${chartLabel(point)} · ${score(point.value)}${gain}${units}${complete(point) ? '' : ' · Incomplete'}`,
        event.clientX, event.clientY);
      if (event.type === 'click' || event.type === 'keydown') select(point);
    }
    function select(point) {
      if (!point) return;
      selected = point;
      if (!options.expanded) return;
      legend.lastChild.href = linkEvals(point.attempt, point.step);
      if (!pending) requestAnimationFrame(() => setTimeout(() => renderBenchmarks(point), 0));
    }
    function renderBenchmarks(point) {
      if (!panel.isConnected || selected !== point) return;
      const rows = primary.flatMap(({ attempt }) => attempt.evals.filter((row) => row.benchmark && row.suite === point.suite
        && row.panel === point.panel && (attempt.through_step == null || row.step <= attempt.through_step))
        .map((row) => ({ ...row, attempt })));
      const columns = [['Benchmark', (row) => row.entries[0].benchmark], ['Trend'], ['First', (row) => row.first?.value],
        ['Highest', (row) => row.best?.value], ['Selected step', (row) => row.current?.value], ['Change', (row) => row.delta],
        ['Coverage', (row) => row.current?.n_expected ? (row.current.n_scored ?? 0) / row.current.n_expected : null],
        ['Truncation', (row) => row.current?.truncated]];
      const redraw = (choice) => {
        if (typeof choice === 'object') { benchmark = choice; render(); return; }
        direction = sort === choice ? -direction : 1;
        sort = choice;
        renderBenchmarks(point);
      };
      redraw.sort = sort;
      redraw.direction = direction;
      benchmarks(benchmarkView, [...groupBy(rows, (row) => row.benchmark).values()], point,
        columns.filter(([label]) => label !== 'Trend' || rows.length), redraw, width);
    }
    if (options.expanded && summary.length) {
      const summaries = [...groupBy(summary, seriesKey).values()].map(lastPerStep);
      const scoreTiles = summaries.flatMap((points) => {
        const finished = points.filter(complete);
        if (!finished.length) return [];
        const latest = finished.at(-1), comparable = finished.filter((point) => point.comparability === latest.comparability);
        const best = comparable.reduce((a, b) => a.value >= b.value ? a : b);
        return [tile(`Latest complete · ${chartLabel(latest)}`, score(latest.value),
          `Step ${latest.step} · Δ ${fmt.score(latest.value - comparable[0].value)}`),
        tile(`Highest complete pooled score · ${chartLabel(best)}`, score(best.value), `Step ${best.step}`)];
      });
      const reserved = primary.map(({ attempt }) => h100Hours(attempt.compute, attempt.compute?.reserved_gpu_hours)).filter(Number.isFinite);
      tiles.replaceChildren(...scoreTiles,
        tile('Reserved H100-h', fmt.number(reserved.length ? reserved.reduce((a, b) => a + b) : null)),
        tile('Evaluated steps', String(new Set(summary.filter((point) => !point.abandoned).map(({ step }) => step)).size),
          `${summaries.flat().filter((point) => !complete(point)).length} incomplete rounds`));
      select(ordered.find((point) => selected && seriesKey(point) === seriesKey(selected) && point.step === selected.step)
        ?? ordered.at(-1) ?? displayed.at(-1));
      showBenchmarks = () => select(selected);
    }
  }
}
