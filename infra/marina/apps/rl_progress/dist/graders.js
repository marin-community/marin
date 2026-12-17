import { element, fmt, table, themePreference } from './progress.js';

const params = new URLSearchParams(location.search);
const run = params.get('run');
const attempt = params.get('attempt');
const status = document.getElementById('status');
const results = document.getElementById('results');
const successColumns = [
  ['Attempted', (row) => row.attempted],
  ['Verified', (row) => row.verified],
  ['Coverage', (row) => row.verification_coverage == null ? null : fmt.pct(row.verification_coverage)],
  ['Success rate', (row) => row.success_rate == null ? null : fmt.pct(row.success_rate)],
];

const subset = (row) => row.subset_id ?? row.data_source ?? row.environment;
const source = (row) => row.data_sources?.join(', ') || row.data_source;
const sourceColumn = ['Task source', source];
const subsetColumns = [
  ['Subset', (row) => { const id = subset(row); return id && element('span', id.split('/').at(-1), { title: id }); }],
  sourceColumn,
  ...successColumns,
  ['Grader failures', (row) => counts(row.grading_failures)],
  ['Rollout failures', (row) => counts(row.rollout_failures)],
  ['Mean (s)', (row) => latency(row, 'mean')],
  ['p95 (s)', (row) => latency(row, 'p95')],
  ['Max (s)', (row) => latency(row, 'max')],
];

const taskColumns = [
  ['Task ID', (row) => row.task_id],
  ['Subset', (row) => row.subset_ids.join(', ')],
  ...successColumns,
];

function counts(values) {
  const entries = Object.entries(values ?? {});
  return entries.length ? entries.map(([reason, count]) => `${reason.replaceAll('_', ' ')} (${count})`).join(', ') : '0';
}

function latency(row, key) {
  const value = row.grading_latency_seconds?.[key];
  return value == null ? null : fmt.number(value);
}

const failureCount = (row) => Object.values(row.grading_failures ?? {}).reduce((total, value) => total + value, 0);

function resultsTable(rows, columns) {
  const selected = rows.some((row) => source(row) !== subset(row)) ? columns : columns.filter((column) => column !== sourceColumn);
  return table(selected.map(([label]) => label), rows.map((row) => selected.map(([, value]) => value(row))),
    { className: 'grader-table' });
}

function section(title, rows, tasks) {
  const panel = element('section');
  panel.className = 'panel';
  panel.append(element('h2', title));
  if (!rows.length) {
    panel.append(element('p', 'No samples were recorded.'));
    return panel;
  }
  const sorted = [...rows].sort((a, b) => failureCount(b) - failureCount(a)
    || (b.grading_latency_seconds?.p95 ?? 0) - (a.grading_latency_seconds?.p95 ?? 0));
  panel.append(resultsTable(sorted, subsetColumns));
  if (tasks?.length) {
    const details = element('details');
    details.append(element('summary', `Individual tasks (${tasks.length})`));
    function renderTasks() {
      if (!details.open) return;
      details.append(resultsTable(tasks, taskColumns));
      details.removeEventListener('toggle', renderTasks);
    }
    details.addEventListener('toggle', renderTasks);
    panel.append(details);
  }
  return panel;
}

async function load() {
  if (!run || !attempt) {
    status.textContent = 'Choose a run from RL iteration progress.';
    return;
  }
  const link = document.getElementById('run-details');
  link.href = './#' + new URLSearchParams({ run, attempt });
  link.hidden = false;
  try {
    const query = new URLSearchParams({ run_id: run, attempt_id: attempt });
    const response = await fetch('./api/graders?' + query);
    if (!response.ok) throw new Error(`Could not load grader stats (${response.status}).`);
    const { label, report } = await response.json();
    document.getElementById('run-label').textContent = label;
    if (!report) {
      status.textContent = 'This attempt has no grader report.';
      return;
    }
    status.textContent = 'Success rate uses verified responses. Latency covers attempts that entered grading.';
    for (const [key, rows] of Object.entries(report.evaluation ?? {})) {
      const separator = key.lastIndexOf('/');
      const evaluation = separator < 0 ? 'Evaluation' : key.slice(0, separator);
      const step = key.slice(separator + 1);
      const title = step === 'eval_only' ? evaluation : `${evaluation} · step ${step}`;
      results.append(section(title, rows, report.evaluation_tasks?.[key]));
    }
    for (const [execution, rows] of Object.entries(report.training ?? {})) {
      results.append(section(`Training · ${execution}`, rows, report.training_tasks?.[execution]));
    }
  } catch (error) {
    status.textContent = error.message;
  }
}

themePreference();
load();
