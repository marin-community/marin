import { element as el, external, failureReason, fmt, formatBytes, gb200H100Equivalent, h100Hours, idleShare,
  stackedBar, statusLabel, table, tile } from './progress.js';

const outcomes = ['succeeded', 'failed', 'preempted', 'cancelled'];
const presetLabel = (model, preset) => [model, preset].filter(Boolean).join(' · ') || 'Unlabelled preset';

export function presetName(model, preset, href, description) {
  return el('a', presetLabel(model, preset), { href, class: 'preset-name', ...(description && { 'data-tooltip': description }) });
}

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
    const stale = el('span'), heading = el('div');
    for (const [label, run_id, attempt_id] of row.stale) stale.append(el('a', label, { href: route({ run_id, attempt_id }) }), ' ');
    heading.append(presetName(row.model, row.preset, presetRoute(row.model, row.preset), row.description));
    const kind = /^(speed|learning|data|train|eval)-(short|medium|long)/i.exec(row.preset);
    if (kind) heading.append(el('span', kind[1] + ' · ' + kind[2], { class: 'chip preset-kind' }));
    if (row.summary) heading.append(el('small', row.summary, {
      class: 'preset-summary note', tabindex: '0', 'data-tooltip': row.summary,
    }));
    return [
      heading, el('code', row.version, { class: 'mono' }),
      controlCount(row),
      row.nightly_at ? `${row.nightly_result} · ${row.nightly_at.slice(0, 10)} UTC` : '—',
      row.pending == null ? '—' : String(row.pending), row.stale.length ? stale : '0',
    ];
  })));
}

function controlCount(row) {
  const badge = el('span', null, { class: 'gate-count' });
  const pips = el('span', null, { class: 'pips', 'aria-hidden': 'true' });
  for (let index = 0; index < row.target; index++) pips.append(el('i', null, { class: index < row.succeeded ? 'complete' : '' }));
  badge.append(pips, `${row.succeeded}/${row.target}${row.failed ? ` · ${row.failed} failed` : ''}`);
  return badge;
}

export function showPreset(container, model, preset, health, resources) {
  const summary = resources?.summary ?? {}, tiles = el('div', null, { class: 'tiles' });
  const title = el('h2', presetLabel(model, preset));
  const description = el('p', health?.description ?? 'No description recorded.', { class: 'note' });
  const sameVersion = resources?.control_version === health?.version;
  const succeeded = (sameVersion ? resources?.control_count : null) ?? health?.succeeded;
  if (health) tiles.append(tile(`Main controls · ${health.version.slice(0, 8)}`,
    controlCount({ ...health, succeeded })));
  const missing = !resources ? 'Control measurements unavailable.'
    : succeeded === 0 ? 'No completed main controls on this version.'
    : health && resources.control_version !== health.version ? 'Control measurements are for a different version.'
    : null;
  for (const [key, label, measurement] of [
    ['trainer_seconds', 'Median control seconds / update', 'update times'],
    ['reserved_gpu_hours', 'Median control reserved H100-h', 'reserved hours'],
  ]) {
    const value = missing ? null : summary[key];
    const caption = value == null ? missing ?? `No ${measurement} recorded for completed main controls.`
      : key === 'reserved_gpu_hours' && summary.training_gpu_hours != null ? `${fmt.number(summary.training_gpu_hours)} training` : '';
    tiles.append(tile(label, fmt.number(value), caption ? el('span', caption, { class: 'note' }) : null));
  }
  if (resources?.kept_bytes != null) tiles.append(tile('Kept at completion', formatBytes(resources.kept_bytes)));
  if (idleShare(resources?.inference_activity) != null) tiles.append(tile('Inference idle', fmt.pct(idleShare(resources.inference_activity))));
  if (summary.failed_reserved_share != null) tiles.append(tile('Reserved hours on failed runs', fmt.pct(summary.failed_reserved_share)));
  container.replaceChildren(title, description, tiles);
}

const totalHours = (row) => outcomes.reduce((sum, outcome) => sum + (row.outcomes[outcome]?.[1] ?? 0), 0);
const sum = (values) => values.reduce((total, value) => total + value, 0);
const failureRate = ([succeeded, ...unsuccessful]) => fmt.pct(sum(unsuccessful) / (succeeded + sum(unsuccessful)));

function weekValues(row) {
  const hours = outcomes.map((outcome) => row.outcomes[outcome]?.[1] ?? 0);
  const counts = outcomes.map((outcome) => row.outcomes[outcome]?.[0] ?? 0);
  return [hours, failureRate(counts)];
}

export function showWeekly(container, records, link) {
  const weeks = new Map();
  for (const [model, preset, resources] of records) for (const [week, row] of Object.entries(resources.weeks ?? {})) {
    if (!weeks.has(week)) weeks.set(week, []);
    weeks.get(week).push({ model, preset, row });
  }
  container.replaceChildren(el('h2', 'Compute by week'), el('p',
    `Reserved H100-equivalent hours by outcome · 1 GB200-hour = ${gb200H100Equivalent} H100-hours`, { class: 'note' }));
  if (!weeks.size) { container.append(el('p', 'No weekly reservations recorded.', { class: 'note' })); return; }
  const scale = Math.max(...[...weeks.values()].map((rows) => rows.reduce((total, { row }) => total + totalHours(row), 0)), 1);
  const legend = el('div', null, { class: 'actions note' });
  function rowBar(values) {
    return stackedBar(values.map((value, index) => [`outcome-${outcomes[index]}`, value, outcomes[index]]), scale, fmt.number);
  }
  for (const outcome of outcomes) legend.append(el('span', outcome, { class: `week-key outcome-${outcome}` }));
  container.append(legend);
  for (const [week, rows] of [...weeks].sort(([left], [right]) => right.localeCompare(left))) {
    const total = [0, 0, 0, 0], counts = [0, 0, 0, 0];
    for (const { row } of rows) outcomes.forEach((name, index) => {
      const [count, hours] = row.outcomes[name] ?? [];
      total[index] += hours ?? 0;
      counts[index] += count ?? 0;
    });
    const details = el('details'), summary = el('summary');
    const hasHours = rows.some(({ row }) => Object.values(row.outcomes).some(([, hours]) => hours != null));
    const spent = hasHours ? `${fmt.number(sum(total))} h` : 'No measured hours';
    summary.append(el('time', week), rowBar(total), el('span', `${spent} · ${failureRate(counts)} failure rate`));
    details.append(summary);
    details.ontoggle = () => {
      if (!details.open || details.childElementCount > 1) return;
      details.append(table(['Preset', 'Reserved hours', 'Failure rate', 'Measured runs', 'Inference idle'],
        rows.sort((a, b) => totalHours(b.row) - totalHours(a.row)).map(({ model, preset, row }) => {
          const [hours, failures] = weekValues(row);
          return [model ? link(model, preset) : 'This preset', rowBar(hours), failures, fmt.int(row.measured_runs), fmt.pct(idleShare(row.inference_activity))];
        })));
    };
    container.append(details);
  }
}

const scoreRows = (run) => new Map((run.evals ?? []).flatMap(({ suite, benchmark, step, value }) =>
  step === run.result_step && benchmark?.startsWith('family/') ? [[`${suite} · ${benchmark.split('/')[1].replaceAll('_', ' ')}`, value]] : []));
const lastTruncation = (run) => run.evals?.find((point) => point.step === run.result_step && point.truncated != null)?.truncated;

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
    const text = /_bytes$/.test(path) && Number.isFinite(value) ? formatBytes(value) : JSON.stringify(value);
    return el('code', text.length > 180 ? `${text.slice(0, 130)}…${text.slice(-45)}` : text, { class: 'mono', title: text });
  };
  return changes?.length
    ? table(['Setting', ...labels, ...(compare ? [''] : [])], changes.map(([path, before, after, left, right]) =>
      [el('code', path, { class: 'mono' }), display(path, before, left), display(path, after, right), ...(compare ? [''] : [])]),
      { className: 'settings-table', widths: ['setting', 'value', 'value', ...(compare ? ['delta'] : [])] })
    : el('p', changes ? 'No differences in the comparable settings.' : 'A composed configuration is unavailable.', { class: 'note' });
}
