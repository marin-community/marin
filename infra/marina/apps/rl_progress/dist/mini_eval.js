import { attemptKey, element, fmt, h100Hours, plotFrame, resultMetric, svg } from './progress.js';

const EVALDASH = '/a/04ce4ca4-6904-4de8-8a78-e7e86f8de615/api/runs';
const MINI_VERSION = 'marin-2026-11-30-mini';
const AXES = [['step', 'Step'], ['time', 'Time'], ['h100', 'H100-h']];
const savedAxis = () => {
  const axis = new URLSearchParams(location.hash.slice(1)).get('rx');
  return AXES.some(([key]) => key === axis) ? axis : 'step';
};

function draw(mini, gate, label, attempt, width, axis, band) {
  const nativeHours = (row) => row.rl_attempt_id !== attempt.attempt_id ? null : row.rl_step === 0
    ? 0 : attempt.compute?.step_gpu_hours?.[row.rl_step];
  const hours = (row) => nativeHours(row) === 0 ? 0 : h100Hours(attempt.compute, nativeHours(row));
  const coordinate = (row) => axis === 'step' ? row.rl_step : axis === 'h100' ? hours(row)
    : nativeHours(row) != null ? nativeHours(row) * 60 / (attempt.compute?.devices ?? 1) : null;
  const series = [mini, gate].map((rows) => rows.filter((row) => Number.isFinite(coordinate(row))).sort((a, b) => a.rl_step - b.rl_step));
  const all = series.flat();
  if (!all.length) return element('p', 'No recorded measurements for this axis.', { class: 'note' });
  const positions = all.map(coordinate), scores = all.map((row) => row.score);
  if (band) scores.push(band[0] - band[1], band[0] + band[1]);
  const endpoints = [all.find((row) => coordinate(row) === Math.min(...positions)), all.find((row) => coordinate(row) === Math.max(...positions))];
  const ticks = [...new Set(endpoints)].map((row) => [coordinate(row), axis === 'step' ? `Step ${row.rl_step}` : fmt.oneDecimal(coordinate(row)),
    axis === 'step' && hours(row) > 0 ? `${fmt.oneDecimal(hours(row))} H100-h` : null]);
  const { chart, x, y, right } = plotFrame(width, `${label} by ${axis === 'step' ? 'training step' : AXES.find(([key]) => key === axis)[1]}`,
    positions, scores, fmt.pct, axis === 'time' ? 'Training minutes' : axis === 'h100' ? 'Training H100-equivalent hours' : null, ticks);
  if (band) chart.append(svg('path', { class: 'control-bracket', 'aria-label': 'Control mean ± one SD',
    d: `M${right - 6} ${y(band[0] + band[1])}h6V${y(band[0] - band[1])}h-6` }));
  for (const [index, rows] of series.entries()) {
    if (!rows.length) continue;
    const className = index ? 'score-gate' : 'history-chain';
    const lines = new Map();
    for (const row of rows) {
      if (row.rl_attempt_id) {
        const commands = lines.get(row.rl_attempt_id) ?? [];
        commands.push(`${commands.length ? 'L' : 'M'}${x(coordinate(row))} ${y(row.score)}`);
        lines.set(row.rl_attempt_id, commands);
      }
      const compute = hours(row) > 0 ? ` · ${fmt.oneDecimal(hours(row))} H100-h` : '';
      const other = row.rl_attempt_id && row.rl_attempt_id !== attempt.attempt_id;
      const tip = `Step ${row.rl_step}${compute}\n${fmt.pct(row.score)}${row.count ? ` · ${row.count} evaluation${row.count === 1 ? '' : 's'}` : ''}`
        + (other ? ` · attempt ${row.rl_attempt_id}` : '');
      chart.append(svg('circle', { cx: x(coordinate(row)), cy: y(row.score), r: 3.5, class: className,
        tabindex: 0, 'aria-label': tip, 'data-tooltip': tip }));
    }
    if (lines.size) chart.append(svg('path', { d: [...lines.values()].flat().join(' '), class: className, 'pointer-events': 'none' }));
  }
  return chart;
}

export async function loadMiniEval(run, container, signal, storedAttempt, comparison) {
  const section = element('section', null, { 'aria-busy': 'true' });
  const status = element('p', 'Loading checkpoint scores…', { class: 'note loading' });
  section.append(element('h3', 'Evaluation scores'), status);
  container.append(section);
  let mini = [];
  try {
    const id = run.native_run_id || (await storedAttempt).native_run_id;
    if (id) {
      const query = new URLSearchParams({ rl_run: id, version: MINI_VERSION, status: 'succeeded', limit: '500' });
      const response = await fetch(`${EVALDASH}?${query}`, { signal });
      if (!response.ok) throw new Error(`EvalDash returned ${response.status}`);
      mini = (await response.json()).filter((row) => Number.isFinite(row.score));
    }
    status.textContent = mini.length ? '' : 'No mini-eval scores recorded.';
  } catch (error) {
    if (!signal.aborted) status.textContent = 'Mini-eval scores are unavailable.';
  }
  const [attempt, facts] = await Promise.all([storedAttempt, comparison]);
  if (signal.aborted) return;
  section.setAttribute('aria-busy', 'false');
  status.classList.remove('loading');
  const metric = resultMetric(run);
  const gate = (attempt.evaluations ?? []).flatMap(({ evaluation_score: score, run }) =>
    score && `${score.profile}/${score.statistic}` === metric && Number.isFinite(run)
      ? [{ rl_step: score.step, score: run, rl_attempt_id: attempt.attempt_id }] : []);
  const report = attempt.gate_result?.comparisons?.find((row) => row.metric === metric && row.sd > 0 && Number.isFinite(row.control));
  const trendBand = facts?.trend?.get(attemptKey(run))?.points?.[metric]?.band;
  const band = gate.length ? trendBand ?? (report && [report.control, report.sd]) : null;
  const byEvaluation = new Map(), steps = new Set(), unknown = element('ul');
  for (const row of mini) {
    if (!Number.isInteger(row.rl_step)) {
      unknown.append(element('li', `${row.eval_name} · Unknown step · ${row.score.toFixed(4)}`));
      continue;
    }
    if (!byEvaluation.has(row.eval_name)) byEvaluation.set(row.eval_name, new Map());
    const series = byEvaluation.get(row.eval_name);
    if (!series.has(row.rl_step) || row.rl_attempt_id === attempt.attempt_id) series.set(row.rl_step, row);
    steps.add(row.rl_step);
  }
  if (steps.size || gate.length) {
    const shared = [...byEvaluation.values()].filter((series) => series.size === steps.size);
    const pooled = shared.length ? [...steps].map((rl_step) => {
      const rows = shared.map((series) => series.get(rl_step)), owner = rows[0].rl_attempt_id;
      return { rl_step, rl_attempt_id: rows.every((row) => row.rl_attempt_id === owner) ? owner : null,
        score: rows.reduce((sum, row) => sum + row.score, 0) / rows.length, count: rows.length };
    }) : [];
    const picker = element('select', null, { 'aria-label': 'Mini-eval series' }), figure = element('div');
    if (pooled.length) picker.add(new Option('Pooled mean of shared evaluations', ''));
    else if (steps.size) status.textContent = 'No evaluation covers every recorded step.';
    for (const evaluation of [...byEvaluation.keys()].sort()) picker.add(new Option(evaluation, evaluation));
    const controls = element('div', null, { class: 'segments', role: 'group', 'aria-label': 'Score x axis' });
    let axis = savedAxis();
    const render = () => {
      for (const button of controls.children) button.setAttribute('aria-pressed', String(button.dataset.scoreAxis === axis));
      if (figure.clientWidth) figure.replaceChildren(draw(picker.value ? [...byEvaluation.get(picker.value).values()] : pooled,
        gate, picker.selectedOptions[0]?.text ?? 'Gate evaluations', attempt, figure.clientWidth, axis, band));
    };
    for (const [key, text] of AXES) {
      const button = element('button', text, { 'data-score-axis': key });
      button.onclick = () => {
        axis = key;
        const params = new URLSearchParams(location.hash.slice(1));
        params.set('rx', axis);
        history.replaceState(null, '', '#' + params);
        render();
      };
      controls.append(button);
    }
    if (gate.length && steps.size) section.append(element('p', 'Gate evaluations and mini-eval checkpoints', { class: 'note' }));
    if (steps.size) section.append(picker);
    section.append(controls, figure);
    picker.onchange = render;
    const observer = new ResizeObserver(render);
    observer.observe(figure);
    signal.addEventListener('abort', () => observer.disconnect(), { once: true });
    window.addEventListener('hashchange', () => {
      axis = savedAxis();
      render();
    }, { signal });
    render();
  }
  if (unknown.childElementCount) section.append(unknown);
}
