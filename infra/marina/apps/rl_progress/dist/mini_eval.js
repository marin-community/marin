import { h100Hours, svg } from './progress.js';

const EVALDASH = '/a/04ce4ca4-6904-4de8-8a78-e7e86f8de615/api/runs';
const MINI_VERSION = 'marin-2026-11-30-mini';

function chart(rows, label, attempt) {
  const ordered = [...rows].sort((a, b) => a.rl_step - b.rl_step);
  const steps = ordered.map((row) => row.rl_step);
  const values = ordered.map((row) => row.score);
  const low = Math.min(...values), high = Math.max(...values);
  const x = (step) => steps[0] === steps.at(-1) ? 260 : 55 + 410 * (step - steps[0]) / (steps.at(-1) - steps[0]);
  const y = (value) => 123 - 93 * (value - low + .02) / (high - low + .04);
  const stepHours = (row) => {
    if (!attempt?.compute || row.rl_attempt_id !== attempt.attempt_id) return null;
    const hours = h100Hours(attempt.compute, attempt.compute.step_gpu_hours?.[row.rl_step]);
    return hours == null ? null : `${hours.toFixed(1)} H100-h`;
  };
  const plot = svg('svg', { viewBox: '0 0 520 165', role: 'img', 'aria-label': `${label} by training step`, class: 'progress-chart' });
  plot.append(svg('polyline', { points: ordered.map((row) => `${x(row.rl_step)},${y(row.score)}`).join(' '), class: 'history-chain', fill: 'none', stroke: 'var(--series-color)' }));
  for (const row of ordered) {
    const point = svg('circle', { cx: x(row.rl_step), cy: y(row.score), r: 4, class: 'history-chain' });
    const hours = stepHours(row);
    point.append(svg('title', {}, `Step ${row.rl_step}${hours ? ` · ${hours}` : ''} · ${row.score.toFixed(4)}${row.count ? ` · ${row.count} evaluation${row.count === 1 ? '' : 's'}` : ''}`));
    plot.append(point);
  }
  for (const value of new Set([low, high])) {
    plot.append(svg('text', { x: 50, y: y(value) + 4, 'text-anchor': 'end' }, value.toFixed(3)));
  }
  for (const row of new Set([ordered[0], ordered.at(-1)])) {
    const step = row.rl_step, hours = stepHours(row);
    const tick = svg('text', { x: x(step), y: 144, 'text-anchor': 'middle' }, `Step ${step}`);
    if (hours) tick.append(svg('tspan', { x: x(step), dy: 14 }, hours));
    plot.append(tick);
  }
  return plot;
}

export async function loadMiniEval(runId, container, signal, stepCompute) {
  const section = document.createElement('section'), heading = document.createElement('h3');
  const status = document.createElement('p');
  heading.textContent = 'Mini-eval checkpoints';
  status.textContent = 'Loading mini-eval scores…';
  section.append(heading, status);
  container.append(section);
  try {
    const query = new URLSearchParams({ rl_run: runId, version: MINI_VERSION, status: 'succeeded', limit: '500' });
    const response = await fetch(`${EVALDASH}?${query}`, { signal });
    if (!response.ok) throw new Error(`EvalDash returned ${response.status}`);
    const rows = (await response.json()).filter((row) => Number.isFinite(row.score));
    const attempt = await stepCompute;
    const byEvaluation = new Map(), steps = new Set();
    const unknown = document.createElement('ul');
    for (const row of rows) {
      if (!Number.isInteger(row.rl_step)) {
        const item = document.createElement('li');
        item.textContent = `${row.eval_name} · Unknown step · ${row.score.toFixed(4)}`;
        unknown.append(item);
        continue;
      }
      if (!byEvaluation.has(row.eval_name)) byEvaluation.set(row.eval_name, new Map());
      const series = byEvaluation.get(row.eval_name);
      if (series.has(row.rl_step)) continue;
      series.set(row.rl_step, row);
      steps.add(row.rl_step);
    }
    status.textContent = rows.length ? '' : 'No mini-eval scores recorded.';
    if (steps.size) {
      const shared = [...byEvaluation.values()].filter((series) => series.size === steps.size);
      const pooled = shared.length ? [...steps].map((rl_step) => {
        const rowsAtStep = shared.map((series) => series.get(rl_step));
        const owner = rowsAtStep[0].rl_attempt_id;
        return {
          rl_step,
          rl_attempt_id: rowsAtStep.every((row) => row.rl_attempt_id === owner) ? owner : null,
          score: rowsAtStep.reduce((sum, row) => sum + row.score, 0) / rowsAtStep.length,
          count: rowsAtStep.length,
        };
      }) : [];
      const picker = document.createElement('select'), figure = document.createElement('figure');
      picker.setAttribute('aria-label', 'Mini-eval series');
      if (pooled.length) picker.add(new Option('Pooled mean of shared evaluations', ''));
      else status.textContent = 'No evaluation covers every recorded step.';
      for (const evaluation of [...byEvaluation.keys()].sort()) picker.add(new Option(evaluation, evaluation));
      picker.onchange = () => figure.replaceChildren(chart(
        picker.value ? [...byEvaluation.get(picker.value).values()] : pooled, picker.selectedOptions[0].text, attempt,
      ));
      picker.onchange();
      section.append(picker, figure);
    }
    if (unknown.childElementCount) section.append(unknown);
  } catch (error) {
    if (!signal.aborted) status.textContent = 'Mini-eval scores are unavailable.';
  }
}
