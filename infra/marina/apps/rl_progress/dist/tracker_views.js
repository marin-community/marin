import { element as el, formatBytes, h100Hours } from './progress.js';

const outcomes = ['succeeded', 'failed', 'preempted', 'cancelled'];
const decimal = new Intl.NumberFormat('en-US', { maximumFractionDigits: 2 }).format;
const number = (value) => Number.isFinite(value) ? decimal(value) : '—';
const ratio = (value) => Number.isFinite(value) ? `${decimal(value * 100)}%` : '—';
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

export function showHealth(container, rows, route) {
  const content = el('details', null, { open: '' });
  content.append(el('summary', 'Main controls'));
  if (!rows.length) {
    content.append(el('p', 'No main control records available.', { class: 'note' }));
  } else {
    content.append(table(['Preset', 'Version', 'Completed', 'Last nightly', 'Pending handoffs', 'Overdue'], rows.map((row) => {
      const stale = el('span');
      for (const [label, run_id, attempt_id] of row.stale) {
        stale.append(el('a', label, { href: route({ run_id, attempt_id }) }), ' ');
      }
      return [
        presetLabel(row.model, row.preset), row.version, `${Math.min(row.succeeded, 5)}/5`,
        row.nightly_at ? `${row.nightly_result} · ${row.nightly_at.slice(0, 10)} UTC` : '—',
        row.pending == null ? '—' : String(row.pending), row.stale.length ? stale : '0',
      ];
    })));
  }
  container.replaceChildren(content);
}

export function showCompute(container, records, presetRoute) {
  const selected = el('select', null, { 'aria-label': 'Compute preset' });
  const detail = el('div');
  const older = el('button', 'Show older weeks');
  const pageSize = 40;
  const available = records.filter(([, , resources]) => Object.keys(resources.weeks).length || resources.kept_bytes != null);
  selected.append(el('option', 'All presets', { value: '' }));
  for (const [index, [model, preset]] of available.entries()) {
    selected.append(el('option', presetLabel(model, preset), { value: index }));
  }
  function render() {
    const groups = selected.value === '' ? available : [available[Number(selected.value)]];
    const weekly = groups.flatMap(([model, preset, resources]) => Object.entries(resources.weeks).map(([week, row]) => [
      week, presetLabel(model, preset), ...outcomes.map((outcome) =>
        row['measured runs'] ? number(row[outcome + ' hours'] ?? 0) : '—'),
      ratio(((row['failed runs'] ?? 0) + (row['preempted runs'] ?? 0) + (row['cancelled runs'] ?? 0)) /
        outcomes.reduce((count, outcome) => count + (row[outcome + ' runs'] ?? 0), 0)),
      row['observed seconds'] ? ratio(row['idle seconds'] / row['observed seconds']) : '—',
      String(row['measured runs'] ?? 0),
    ]));
    weekly.sort((a, b) => b[0].localeCompare(a[0]) || a[1].localeCompare(b[1]));
    const byStorage = groups.filter(([, , data]) => data.kept_bytes != null)
      .sort((a, b) => b[2].kept_bytes - a[2].kept_bytes);
    const speed = groups.filter(([, preset]) => preset.startsWith('speed-'));
    let shown = pageSize;
    const history = table(['Week of', 'Preset', ...outcomes, 'Failure rate', 'Inference idle share', 'Measured attempts'],
      weekly.slice(0, shown));
    older.hidden = weekly.length <= shown;
    older.onclick = () => {
      const next = weekly.slice(shown, shown + pageSize);
      history.querySelector('tbody').append(...next.map((row) => tableRow('td', row)));
      shown += next.length;
      older.hidden = weekly.length <= shown;
    };
    detail.replaceChildren(
      el('p', 'Reserved H100-equivalent hours are split across UTC weeks. Failure rate counts failures, preemptions and cancellations in the terminal week.', { class: 'note' }),
      history,
      older,
      el('h3', 'Artifacts kept'),
      byStorage.length ? table(['Preset', 'Listed output roots', 'Bytes kept'], byStorage.map(([model, preset, data]) =>
        [presetLabel(model, preset), String(data.listed_roots), formatBytes(data.kept_bytes)]))
        : el('p', 'Storage has not been measured for these attempts.', { class: 'note' }),
    );
    if (speed.length) {
      const links = el('div', null, { class: 'links' });
      for (const [model, preset] of speed) links.append(el('a', presetLabel(model, preset), { href: presetRoute(model, preset) }));
      detail.append(el('h3', 'Speed breakdown by preset'), links);
    }
  }
  selected.onchange = render;
  const heading = el('div', null, { class: 'panel-heading' });
  heading.append(el('h2', 'Compute and storage'), selected);
  container.replaceChildren(heading, detail);
  render();
}

const scoreRows = (run) => new Map((run.evaluations ?? []).flatMap(({ evaluation_score: score, run: value }) =>
  score?.final && score.statistic.startsWith('family/') ? [[`${score.profile} · ${score.statistic.split('/')[1]}`, value]] : []));
const lastTruncation = (run) => Object.values(run.diagnostics?.truncation ?? {}).at(-1);

export function showComparison(container, { attempts, configuration_changes: changes }, compareLink) {
  const values = (label, transform) => [label, ...attempts.map(transform)];
  const scores = attempts.map(scoreRows);
  const metrics = new Set(scores.flatMap((rows) => [...rows.keys()]));
  const rows = [
    values('Preset', (run) => presetLabel(run.model, run.series)),
    values('Version', (run) => run.preset_version),
    values('Commit', (run) => run.commit),
    values('Outcome', (run) => [run.status, run.diagnostics?.failure, run.gate_result?.verdict].filter(Boolean).join(' · ')),
    values('Truncated replies', (run) => ratio(lastTruncation(run))),
    values('Trainer seconds per update', (run) => number(run.optimizer_steps && run.elapsed_excluding_eval_seconds != null
      ? run.elapsed_excluding_eval_seconds / run.optimizer_steps : null)),
    values('Training H100-hours', (run) => number(h100Hours(run.compute, run.compute?.training_gpu_hours))),
    values('Reserved H100-hours', (run) => number(h100Hours(run.compute, run.compute?.reserved_gpu_hours))),
    ...[...metrics].sort().map((metric) => [metric, ...scores.map((row) => ratio(row.get(metric)))]),
  ];
  const link = compareLink(...attempts.map((run) => run.commit));
  const label = attempts.map((run) => `${run.label} · ${run.attempt_id}`);
  container.replaceChildren(table(['Measurement', ...label], rows), el('h3', 'Configuration differences'));
  if (link) container.prepend(el('a', 'Compare commits on GitHub', { href: link, target: '_blank', rel: 'noopener noreferrer' }));
  const configValue = (value, present) => present ? JSON.stringify(value) : '—';
  container.append(changes?.length
    ? table(['Setting', ...label], changes.map(([path, before, after, left, right]) =>
      [path, configValue(before, left), configValue(after, right)]))
    : el('p', changes ? 'Both attempts recorded the same configuration.' : 'A composed configuration is unavailable.', { class: 'note' }));
}
