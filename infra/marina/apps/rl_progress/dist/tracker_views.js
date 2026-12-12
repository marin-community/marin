import { element as el, failureReason, formatBytes, gb200H100Equivalent, h100Hours } from './progress.js';

const outcomes = ['succeeded', 'failed', 'preempted', 'cancelled'];
const decimal = new Intl.NumberFormat('en-US', { maximumFractionDigits: 2 }).format;
const number = (value) => Number.isFinite(value) ? decimal(value) : '—';
const ratio = (value) => Number.isFinite(value) ? `${(value * 100).toFixed(1)}%` : '—';
const presetLabel = (model, preset) => [model, preset].filter(Boolean).join(' · ') || 'Unlabelled preset';

export async function readView(path) {
  const response = await fetch(`./api/${path}`);
  if (!response.ok) throw new Error(`Could not load ${path.split('?')[0]} (${response.status}).`);
  return response.json();
}

function tableRow(tag, values) {
  const row = el('tr');
  for (const value of values) {
    const cell = el(tag);
    cell.append(value ?? '—');
    row.append(cell);
  }
  return row;
}

function table(headers, rows) {
  const node = el('table');
  const thead = el('thead'), body = el('tbody'), region = el('div', null, { class: 'table-scroll' });
  thead.append(tableRow('th', headers));
  for (const row of rows) body.append(tableRow('td', row));
  node.append(thead, body);
  region.append(node);
  return region;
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
      el('a', presetLabel(row.model, row.preset), { href: presetRoute(row.model, row.preset) }), row.version,
      el('span', `${row.succeeded}/${row.target}${row.failed ? ` · ${row.failed} failed` : ''}`, { class: row.failed ? 'warning' : '' }),
      row.nightly_at ? `${row.nightly_result} · ${row.nightly_at.slice(0, 10)} UTC` : '—',
      row.pending == null ? '—' : String(row.pending), row.stale.length ? stale : '0',
    ];
  })));
}

const totalHours = (row) => outcomes.reduce((sum, outcome) => sum + (row[outcome + ' hours'] ?? 0), 0);
function weeklyValues(row) {
  const hours = outcomes.map((outcome) => row[outcome + ' hours']);
  const failed = (row['failed runs'] ?? 0) + (row['preempted runs'] ?? 0) + (row['cancelled runs'] ?? 0);
  return [
    ...hours.map((value = 0) => hours.some(Number.isFinite) ? number(value >= 10 ? Math.round(value) : value) : '—'),
    ratio(failed / (failed + (row['succeeded runs'] ?? 0))), String(row['measured runs'] ?? 0),
  ];
}

export function showCompute(container, records) {
  const search = el('input', null, { type: 'search', 'aria-label': 'Filter compute by model or preset', placeholder: 'Model or preset' });
  const detail = el('div'), more = el('button', 'Show more');
  function render() {
    const terms = search.value.trim().toLowerCase().split(/\s+/);
    const matched = records.filter(([model, preset]) => terms.every((term) => presetLabel(model, preset).toLowerCase().includes(term)));
    const weeks = new Map();
    for (const [model, preset, data] of matched) for (const [week, row] of Object.entries(data.weeks)) {
      if (!weeks.has(week)) weeks.set(week, []);
      weeks.get(week).push([presetLabel(model, preset), row]);
    }
    const weekly = [...weeks.keys()].sort().reverse().flatMap((week) => {
      const rows = weeks.get(week), total = {};
      rows.sort(([labelA, a], [labelB, b]) => totalHours(b) - totalHours(a) || labelA.localeCompare(labelB));
      for (const [, row] of rows) for (const [key, value] of Object.entries(row)) total[key] = (total[key] ?? 0) + value;
      return [[week, el('strong', 'Week total'), ...weeklyValues(total)], ...rows.map(([label, row]) => ['', label, ...weeklyValues(row)])];
    });
    const storage = matched.filter(([, , data]) => data.kept_bytes != null).sort((a, b) => b[2].kept_bytes - a[2].kept_bytes);
    let shown = 0;
    const history = table(['Week of', 'Preset', ...outcomes.map((value) => `${value} (H100-eq h)`), 'Failure rate', 'Runs measured'], []);
    more.onclick = () => {
      const next = weekly.slice(shown, shown + 40);
      history.querySelector('tbody').append(...next.map((row) => tableRow('td', row)));
      shown += next.length;
      more.hidden = weekly.length <= shown;
    };
    more.onclick();
    detail.replaceChildren(history, more, el('h3', 'Artifacts kept at completion'), storage.length
      ? table(['Preset', 'Runs measured', 'Kept'], storage.map(([model, preset, data]) =>
        [presetLabel(model, preset), String(data.listed_roots), formatBytes(data.kept_bytes)]))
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
  const values = (label, transform) => [label, ...attempts.map(transform)];
  const scores = attempts.map(scoreRows);
  const metrics = new Set(scores.flatMap((rows) => [...rows.keys()]));
  const rows = [
    values('Preset', (run) => presetLabel(run.model, run.series)),
    values('Version', (run) => run.preset_version),
    values('Commit', (run) => run.commit),
    values('Outcome', (run) => [run.status, failureReason(run), run.gate_result?.verdict].filter(Boolean).join(' · ')),
    values('Truncated replies', (run) => ratio(lastTruncation(run))),
    values('Trainer seconds per update', (run) => number(run.optimizer_steps && run.elapsed_excluding_eval_seconds != null
      ? run.elapsed_excluding_eval_seconds / run.optimizer_steps : null)),
    values('Training H100-hours', (run) => number(h100Hours(run.compute, run.compute?.training_gpu_hours))),
    values('Reserved H100-hours', (run) => number(h100Hours(run.compute, run.compute?.reserved_gpu_hours))),
    ...[...metrics].sort().map((metric) => [metric, ...scores.map((row) => ratio(row.get(metric)))]),
  ];
  const link = compareLink(...attempts.map((run) => run.commit));
  const label = attempts.map((run, index) => `${index === 0 ? 'A' : 'B'} · ${run.attempt_id}`);
  container.replaceChildren(table(['Measurement', ...label], rows), el('h3', 'Configuration differences'));
  if (link) container.prepend(el('a', 'Compare commits on GitHub', { href: link, target: '_blank', rel: 'noopener noreferrer' }));
  container.append(configurationTable(changes, label));
}

export function configurationTable(changes, labels = ['Before', 'After']) {
  const display = (value, present) => {
    if (!present) return '—';
    const text = JSON.stringify(value);
    return text.length > 180 ? el('span', `${text.slice(0, 130)}…${text.slice(-45)}`, { title: text }) : text;
  };
  return changes?.length
    ? table(['Setting', ...labels], changes.map(([path, before, after, left, right]) =>
      [path, display(before, left), display(after, right)]))
    : el('p', changes ? 'No differences in the comparable settings.' : 'A composed configuration is unavailable.', { class: 'note' });
}
