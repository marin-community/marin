import { element as el, external, failureReason, fmt, formatBytes, gb200H100Equivalent, h100Hours, idleShare,
  statusLabel, table, tableRow } from './progress.js';

const outcomes = ['succeeded', 'failed', 'preempted', 'cancelled'];
const presetLabel = (model, preset) => [model, preset].filter(Boolean).join(' · ') || 'Unlabelled preset';

export async function readView(path, options) {
  const response = await fetch(`./api/${path}`, options);
  if (!response.ok) throw new Error(`Could not load ${path.split('?')[0]} (${response.status}).`);
  return response.json();
}

export function showHealth(container, rows, route, presetRoute) {
  container.replaceChildren(el('h2', 'Main controls'));
  if (!rows.length) {
    container.append(el('p', 'No main control records available.', { class: 'note' }));
    return;
  }
  container.append(table(['Preset', 'Version', 'Completed', 'Last nightly', 'Unpublished control jobs', 'Overdue'], rows.map((row) => {
    const stale = el('span');
    for (const [label, run_id, attempt_id] of row.stale) stale.append(el('a', label, { href: route({ run_id, attempt_id }) }), ' ');
    return [
      el('a', presetLabel(row.model, row.preset), { href: presetRoute(row.model, row.preset) }), el('code', row.version, { class: 'mono' }),
      el('span', `${row.succeeded}/${row.target}${row.failed ? ` · ${row.failed} failed` : ''}`, { class: row.failed ? 'warning' : '' }),
      row.nightly_at ? `${row.nightly_result} · ${row.nightly_at.slice(0, 10)} UTC` : '—',
      row.pending == null ? '—' : String(row.pending), row.stale.length ? stale : '0',
    ];
  })));
}

const totalHours = (row) => outcomes.reduce((sum, outcome) => sum + (row.outcomes[outcome]?.[1] ?? 0), 0);
function weeklyValues(row, hasIdle) {
  const hours = outcomes.map((outcome) => row.outcomes[outcome]?.[1]);
  const measured = hours.some(Number.isFinite);
  const failed = outcomes.slice(1).reduce((sum, outcome) => sum + (row.outcomes[outcome]?.[0] ?? 0), 0);
  return [
    ...hours.map((value) => !measured ? '—' : !value ? el('span', '0', { class: 'note' }) : fmt.number(value >= 10 ? Math.round(value) : value)),
    fmt.pct(failed / (failed + (row.outcomes.succeeded?.[0] ?? 0))), fmt.int(row.measured_runs),
    ...(hasIdle ? [fmt.pct(idleShare(row.inference_activity))] : []),
  ];
}

export function showCompute(container, records) {
  const search = el('input', null, { type: 'search', 'aria-label': 'Filter compute by model or preset', placeholder: 'Model or preset' });
  const detail = el('div'), more = el('button', 'Show more');
  function render() {
    const terms = search.value.trim().toLowerCase().split(/\s+/);
    const matched = records.filter(([model, preset]) => terms.every((term) => presetLabel(model, preset).toLowerCase().includes(term)));
    if (!matched.length) { detail.replaceChildren(el('p', 'No presets match.', { class: 'empty' })); return; }
    const weeks = new Map();
    for (const [model, preset, data] of matched) for (const [week, row] of Object.entries(data.weeks)) {
      if (!weeks.has(week)) weeks.set(week, []);
      weeks.get(week).push([presetLabel(model, preset), row]);
    }
    const hasIdle = [...weeks.values()].some((rows) => rows.some(([, row]) => idleShare(row.inference_activity) != null));
    const weekly = [...weeks.keys()].sort().reverse().flatMap((week) => {
      const rows = weeks.get(week), total = { outcomes: {}, measured_runs: 0, inference_activity: { idle_seconds: 0, ready_seconds: 0 } };
      rows.sort(([labelA, a], [labelB, b]) => totalHours(b) - totalHours(a) || labelA.localeCompare(labelB));
      for (const [, row] of rows) {
        for (const [key, [runs, hours]] of Object.entries(row.outcomes)) {
          const value = total.outcomes[key] ??= [0, null];
          value[0] += runs;
          if (hours != null) value[1] = (value[1] ?? 0) + hours;
        }
        total.measured_runs += row.measured_runs;
        for (const key of Object.keys(total.inference_activity)) total.inference_activity[key] += row.inference_activity?.[key] ?? 0;
      }
      return [[week, 'Week total', ...weeklyValues(total, hasIdle)], ...rows.map(([label, row]) => ['', label, ...weeklyValues(row, hasIdle)])];
    });
    const storage = matched.filter(([, , data]) => data.kept_bytes != null || idleShare(data.inference_activity) != null)
      .sort((a, b) => (b[2].kept_bytes ?? -1) - (a[2].kept_bytes ?? -1));
    let shown = 0;
    const columns = [2, 3, 4, 5, 6, 7, 8];
    const history = table(['Week of', 'Preset', ...outcomes.map((value) => `${value[0].toUpperCase() + value.slice(1)} (H100-eq h)`),
      'Failure rate', 'Runs measured', ...(hasIdle ? ['Inference idle'] : [])], [], { columns, regionClass: 'sticky-table' });
    more.onclick = () => {
      const next = weekly.slice(shown, shown + 40);
      history.querySelector('tbody').append(...next.map((row) => {
        const node = tableRow('td', row, columns);
        if (row[0]) node.className = 'total';
        return node;
      }));
      shown += next.length;
      more.hidden = weekly.length <= shown;
    };
    more.onclick();
    detail.replaceChildren(history, more, el('h3', hasIdle ? 'Preset resources' : 'Artifacts kept at completion'), storage.length
      ? table(['Preset', 'Stored runs measured', 'Kept at completion', ...(hasIdle ? ['Inference idle'] : [])], storage.map(([model, preset, data]) =>
        [presetLabel(model, preset), fmt.int(data.listed_roots), formatBytes(data.kept_bytes), ...(hasIdle ? [fmt.pct(idleShare(data.inference_activity))] : [])]))
      : el('p', 'Storage has not been measured for these attempts.', { class: 'note' }));
  }
  search.oninput = render;
  const heading = el('div', null, { class: 'panel-heading' });
  heading.append(el('h2', 'Compute and storage'), search);
  container.replaceChildren(heading, el('p',
    `Reserved hours are split across UTC weeks. 1 GB200-hour = ${gb200H100Equivalent} H100-hours. Failure rate and measured runs count attempts in the week they ended.`,
    { class: 'note' }), detail);
  render();
}

const scoreRows = (run) => new Map((run.evaluations ?? []).flatMap(({ evaluation_score: score, run: value }) =>
  score?.final && score.statistic.startsWith('family/') ? [[`${score.profile} · ${score.statistic.split('/')[1].replaceAll('_', ' ')}`, value]] : []));
const lastTruncation = (run) => Object.values(run.diagnostics?.truncation ?? {}).at(-1);

export function showComparison(container, { attempts, configuration_changes: changes }, compareLink) {
  const values = (label, transform) => [label, ...attempts.map(transform), '—'];
  const numeric = (label, [a, b], format = fmt.number, factor = 1, comparable = true) => {
    const diff = comparable && Number.isFinite(a) && Number.isFinite(b) ? (b - a) * factor : null;
    return [label, format(a), format(b), diff == null ? '—' : `${diff > 0 ? '+' : ''}${fmt.number(diff)}`];
  };
  const [left, right] = attempts;
  const comparableTiming = Boolean(left.timing_scope && left.preset_version && left.optimizer_steps
    && ['timing_scope', 'preset_version', 'optimizer_steps'].every((key) => left[key] === right[key]));
  const scores = attempts.map(scoreRows);
  const metrics = new Set(scores.flatMap((rows) => [...rows.keys()]));
  const rows = [
    values('Preset', (run) => presetLabel(run.model, run.series)),
    values('Version', (run) => run.preset_version && el('code', run.preset_version, { class: 'mono' })),
    values('Commit', (run) => run.commit && el('code', run.commit, { class: 'mono' })),
    values('Outcome', (run) => { const chip = statusLabel(run); chip.append(...[failureReason(run), run.gate_result?.verdict].filter(Boolean)); return chip; }),
    numeric('Truncated replies', attempts.map(lastTruncation), fmt.pct, 100),
    numeric('Trainer seconds per update', attempts.map((run) => run.optimizer_steps && run.elapsed_excluding_eval_seconds != null
      ? run.elapsed_excluding_eval_seconds / run.optimizer_steps : null), fmt.number, 1, comparableTiming),
    ...['Training', 'Reserved'].map((label) => numeric(`${label} H100-hours`, attempts.map((run) =>
      h100Hours(run.compute, run.compute?.[`${label.toLowerCase()}_gpu_hours`])))),
    ...[...metrics].sort().map((metric) => numeric(metric, scores.map((row) => row.get(metric)), fmt.pct, 100)),
  ];
  const link = compareLink(...attempts.map((run) => run.commit));
  const label = attempts.map((run, index) => `${index === 0 ? 'A' : 'B'} · ${run.attempt_id}`);
  const comparison = table(['Measurement', ...label, 'Δ'], rows,
    { className: 'compare-table', widths: ['setting', 'value', 'value', 'delta'] });
  for (const row of comparison.querySelectorAll('tbody tr')) {
    const [, a, b] = row.cells;
    if (a.textContent === b.textContent) row.className = 'equal';
  }
  container.replaceChildren(comparison, el('h3', 'Configuration differences'));
  if (link) container.prepend(external('Compare commits on GitHub', link));
  container.append(configurationTable(changes, label, true));
}

export function configurationTable(changes, labels = ['Before', 'After'], compare = false) {
  const display = (path, value, present) => {
    if (!present) return '—';
    const text = /_bytes$/.test(path) && Number.isFinite(value) ? formatBytes(value)
      : typeof value === 'string' && value ? value : JSON.stringify(value);
    return el('code', text.length > 180 ? `${text.slice(0, 130)}…${text.slice(-45)}` : text, { class: 'mono', title: text });
  };
  return changes?.length
    ? table(['Setting', ...labels, ...(compare ? [''] : [])], changes.map(([path, before, after, left, right]) =>
      [el('code', path, { class: 'mono' }), display(path, before, left), display(path, after, right), ...(compare ? [''] : [])]),
      { className: 'settings-table', widths: ['setting', 'value', 'value', ...(compare ? ['delta'] : [])] })
    : el('p', changes ? 'No differences in the comparable settings.' : 'A composed configuration is unavailable.', { class: 'note' });
}
