import { fmt, h100Hours, plotFrame, svg } from './progress.js';

const EVALDASH = '/a/04ce4ca4-6904-4de8-8a78-e7e86f8de615/api/runs';
const MINI_VERSION = 'marin-2026-11-30-mini';

function chart(rows, label, attempt, width) {
  const ordered = [...rows].sort((a, b) => a.rl_step - b.rl_step);
  const steps = ordered.map((row) => row.rl_step);
  const stepHours = (row) => {
    if (!attempt?.compute || row.rl_attempt_id !== attempt.attempt_id) return null;
    const hours = h100Hours(attempt.compute, attempt.compute.step_gpu_hours?.[row.rl_step]);
    return hours == null ? null : `${fmt.oneDecimal(hours)} H100-h`;
  };
  const ticks = [...new Set([ordered[0], ordered.at(-1)])].map((row) => [row.rl_step, `Step ${row.rl_step}`, stepHours(row)]);
  const { chart: plot, x, y } = plotFrame(width, `${label} by training step`, steps, ordered.map((row) => row.score), fmt.pct, null, ticks);
  plot.append(svg('polyline', { points: ordered.map((row) => `${x(row.rl_step)},${y(row.score)}`).join(' '), class: 'history-chain', fill: 'none' }));
  for (const row of ordered) {
    const hours = stepHours(row);
    const tip = `Step ${row.rl_step}${hours ? ` · ${hours}` : ''}\n${fmt.pct(row.score)}${row.count ? ` · ${row.count} evaluation${row.count === 1 ? '' : 's'}` : ''}`;
    plot.append(svg('circle', { cx: x(row.rl_step), cy: y(row.score), r: 3.5, class: 'history-chain',
      tabindex: 0, 'aria-label': tip, 'data-tooltip': tip }));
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
      section.append(picker, figure);
      const draw = () => {
        if (!figure.clientWidth) return;
        figure.replaceChildren(chart(picker.value ? [...byEvaluation.get(picker.value).values()] : pooled,
          picker.selectedOptions[0].text, attempt, figure.clientWidth));
      };
      picker.onchange = draw;
      const observer = new ResizeObserver(draw);
      observer.observe(figure);
      signal.addEventListener('abort', () => observer.disconnect(), { once: true });
      draw();
    }
    if (unknown.childElementCount) section.append(unknown);
  } catch (error) {
    if (!signal.aborted) status.textContent = 'Mini-eval scores are unavailable.';
  }
}
