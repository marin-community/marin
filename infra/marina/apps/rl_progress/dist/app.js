import { GB200_H100_EQUIVALENT, computeLabel, controlHistory, showProgress } from './progress.js';
import { loadMiniEval } from './mini_eval.js';

const $ = (id) => document.getElementById(id);
const CONTROL_MODELS = 'control-models';
const REPOSITORY = 'https://github.com/marin-community/marin';
const PAGE_SIZE = 50;
const FILTERS = {
  model: 'model-filter', kind: 'kind-filter', status: 'status-filter', user: 'user-filter',
  q: 'search-filter', issue: 'issue-filter', within: 'age-filter',
};
let runs = [];
let trackerEtag;
let controlModels = new Set();
let visibleLimit = PAGE_SIZE;
let detailRequest;
const selectedAttempts = new Map();

function element(tag, text, attrs = {}) {
  const node = document.createElement(tag);
  if (text != null) node.textContent = text;
  for (const [key, value] of Object.entries(attrs)) node.setAttribute(key, value);
  return node;
}
const series = (run) => run.series ?? run.label;
const number = (value, digits = 4) => Number.isFinite(value) ? value.toFixed(digits) : '—';
const percent = (value) => value == null ? 'unavailable' : `${number(value, 2)}%`;
const comparison = (row) => `${row.metric}: ${number(row.control)} → ${number(row.run)}, Δ ${percent(row.delta_percent)}, noise ±${percent(row.noise_percent)}${row.passes == null ? '' : row.passes ? ' · PASS' : ' · FAIL'}`;
const invariant = (row) => `r${row.replicate} ${row.name}: ${row.value} ${row.comparator ?? '(comparator unknown)'} ${row.limit} · ${row.holds ? 'PASS' : 'FAIL'}`;
const hours = (run) => run.elapsed_seconds == null ? null : run.elapsed_seconds / 3600;
const attemptTime = (run) => Date.parse(run.started_at ?? run.run_date ?? run.completed_at) || 0;
function groupedRuns(records = runs) {
  const groups = new Map();
  for (const run of records) {
    if (!groups.has(run.run_id)) groups.set(run.run_id, []);
    groups.get(run.run_id).push(run);
  }
  for (const attempts of groups.values()) attempts.sort((a, b) => attemptTime(b) - attemptTime(a) || b.attempt_id.localeCompare(a.attempt_id));
  return groups;
}
function visibleRuns(groups) {
  return [...groups.values()].map((attempts) => attempts.find((run) => run.attempt_id === selectedAttempts.get(run.run_id)) ?? attempts[0]);
}
const hashParams = () => new URLSearchParams(location.hash.slice(1));
const attemptParams = (run) => new URLSearchParams({ run: run.run_id, attempt: run.attempt_id });
function route(run) {
  const params = attemptParams(run), current = hashParams();
  for (const key of [...Object.keys(FILTERS), 'axis']) if (current.has(key)) params.set(key, current.get(key));
  return '#' + params;
}
function replaceHash(params) {
  history.replaceState(null, '', location.pathname + location.search + (params.size ? `#${params}` : ''));
}
function selectedFromHash() {
  const params = hashParams();
  const runId = params.get('run');
  if (!runId) return null;
  const attempts = groupedRuns().get(runId) ?? [];
  const aliases = runs.filter((run) => run.native_run_id === runId);
  const attemptId = params.get('attempt');
  if (attemptId != null) return [...attempts, ...aliases].find((run) => run.attempt_id === attemptId) ?? null;
  return attempts[0] ?? aliases.sort((a, b) => attemptTime(b) - attemptTime(a))[0] ?? null;
}

function addField(list, title, value) {
  list.append(element('dt', title), element('dd', value ?? 'Not recorded'));
}
function configuration(run) {
  const details = element('details');
  const content = element('pre');
  details.append(element('summary', 'Composed launch configuration'), content);
  details.addEventListener('toggle', async () => {
    if (!details.open || content.textContent) return;
    content.textContent = 'Loading configuration…';
    const query = new URLSearchParams({ run_id: run.run_id, attempt_id: run.attempt_id });
    try {
      const response = await fetch(`./api/configuration?${query}`);
      if (response.status === 404) {
        content.textContent = 'No configuration recorded for this attempt.';
      } else if (response.ok) {
        content.textContent = JSON.stringify(await response.json(), null, 2);
      } else {
        throw new Error(`Could not load configuration (${response.status}).`);
      }
    } catch (error) {
      content.textContent = error.message;
    }
  });
  return details;
}
function attemptLinks(run, { detail = false, config } = {}) {
  const links = element('div', null, { class: 'links' });
  const external = (label, href) => links.append(element('a', label, { href, target: '_blank', rel: 'noopener noreferrer' }));
  if (/^[0-9a-f]{7,40}$/i.test(run.commit ?? '')) external(detail ? 'Source commit' : 'Commit', `${REPOSITORY}/commit/${run.commit}`);
  if (detail) {
    if (Number.isInteger(run.pr_number)) external(`PR #${run.pr_number}`, `${REPOSITORY}/pull/${run.pr_number}`);
    else if (run.branch) external(run.branch, `${REPOSITORY}/tree/${encodeURIComponent(run.branch)}`);
  }
  if (/^https:\/\/wandb\.ai\//.test(run.wandb_url ?? '')) external('W&B', run.wandb_url);
  if (/^https:\/\/grafana\.oa\.dev\//.test(run.grafana_url ?? '')) external('Grafana', run.grafana_url);
  const irisJob = run.iris_job_id?.startsWith('/') ? run.iris_job_id : null;
  const hublotRun = run.native_run_id || irisJob;
  if (hublotRun) {
    const query = new URLSearchParams({ run: hublotRun });
    const started = Date.parse(run.started_at ?? '');
    if (Number.isFinite(started)) query.set('date', new Date(started).toISOString().slice(0, 10));
    external('Hublot', `/hublot/?${query}`);
  }
  if (Number.isInteger(run.issue)) external(detail ? `Experiment #${run.issue}` : `Issue #${run.issue}`, `https://github.com/marin-community/marin/issues/${run.issue}`);
  if (irisJob) external('Iris', `https://iris.oa.dev/#/job/${encodeURIComponent(irisJob)}`);
  if (config) {
    const button = element('button', 'Config');
    button.onclick = () => { config.open = true; config.scrollIntoView({ block: 'nearest' }); };
    links.append(button);
  }
  if (detail && run.has_grader_report) links.append(element('a', 'Grader stats', { href: './graders.html?' + attemptParams(run) }));
  if (detail) links.append(element('a', 'Link to this run', { href: route(run) }));
  return links;
}
function renderDetails(run, body) {
  body.replaceChildren();
  const fields = element('dl', null, { class: 'detail-grid' });
  const facts = [
    ['Model', run.model], ['Preset', series(run)], ['Preset version', run.preset_version],
    ['Base version', run.base_preset_version], ['Main base', run.base_commit], ['Evaluation set', run.evaluation_data_identity],
    ['User', run.user], ['Branch', run.branch], ['Commit', run.commit], ['Uncommitted changes', run.dirty == null ? null : run.dirty ? 'Yes' : 'No'],
    ['PR', run.pr_number], ['Cluster', run.cluster], ['Issue', run.issue],
    ['Run ID', run.run_id], ['Attempt ID', run.attempt_id], ['Iris job', run.iris_job_id],
    ['Verdict', run.gate_result?.verdict], ['Effect', run.gate_result?.effect], ['Gate', run.gate], ['Failed invariants', (run.failed_facts ?? []).join(', ') || null],
    ['Status', `${run.status} · ${run.optimizer_steps ?? 'Unknown'} optimizer updates`],
    ['Planned updates', run.planned_updates], ['Measured updates', run.measured_updates?.join(', ')],
    ['Elapsed', `${number(hours(run), 2)} hours (${number(run.elapsed_seconds, 1)} seconds)`],
    ['Elapsed excluding evaluation', run.elapsed_excluding_eval_seconds == null ? null : `${number(run.elapsed_excluding_eval_seconds, 1)} seconds`],
    ['Timing scope', run.timing_scope], ['Run date', run.run_date], ['Started', run.started_at], ['Completed', run.completed_at],
    ['Source', run.source_revision], ['Training data', run.data_identity], ['Initializer', run.initializer_identity],
    ['Artifact location', run.artifact_uri],
    ['Explicit settings', run.settings?.join(', ') || 'None recorded'],
    ['Engine facts', run.engine == null ? null : JSON.stringify(run.engine)],
  ];
  for (const [title, value] of facts) addField(fields, title, value);
  body.append(fields);
  if (run.gate_result) {
    body.append(element('h3', `Gate report · ${run.gate_result.replicates} replicate(s)`));
    for (const row of run.gate_result.comparisons) body.append(element('p', comparison(row)));
    for (const row of run.gate_result.invariants) body.append(element('p', invariant(row), { class: row.holds ? 'note' : 'warning' }));
    if (run.gate_result.reason) body.append(element('p', run.gate_result.reason));
  }
  if (run.evaluations?.length) {
    body.append(element('h3', 'Evaluations'));
    for (const row of run.evaluations) body.append(element('p', `${row.metric}: ${number(row.run)}${row.tasks == null ? '' : ` · ${row.tasks} tasks`}`));
  }
  body.append(element('h3', 'Evidence and caveats'));
  const evidence = element('ul', null, { class: 'evidence' });
  for (const text of run.evidence ?? []) evidence.append(element('li', text));
  body.append(evidence);
}
async function showDetails(run) {
  detailRequest?.abort();
  const request = new AbortController();
  detailRequest = request;
  $('detail-title').textContent = run.label;
  const body = $('detail-body');
  const details = element('div');
  const config = run.has_launch_config ? configuration(run) : null;
  body.replaceChildren(attemptLinks(run, { detail: true, config }));
  if (config) body.append(config);
  details.append(element('p', 'Loading details…', { class: 'note' }));
  body.append(details);
  const dialog = $('run-detail');
  dialog.dataset.runId = run.run_id;
  if (!dialog.open) dialog.showModal();
  dialog.querySelector('.dialog-scroll').scrollTop = 0;
  const miniEval = element('div');
  const params = new URLSearchParams({ run_id: run.run_id, attempt_id: run.attempt_id });
  const attempt = fetch(`./api/attempt?${params}`, { signal: request.signal }).then((response) => {
    if (!response.ok) throw new Error(`Could not load details (${response.status}).`);
    return response.json();
  });
  const stepCompute = attempt.then(({ attempt_id, compute }) => ({ attempt_id, compute }), () => null);
  if (run.native_run_id) loadMiniEval(run.native_run_id, miniEval, request.signal, stepCompute);
  try {
    const record = await attempt;
    if (!request.signal.aborted) {
      renderDetails(record, details);
      if (record.native_run_id && record.native_run_id === run.native_run_id) details.append(miniEval);
      else if (record.native_run_id) loadMiniEval(record.native_run_id, details, request.signal, stepCompute);
    }
  } catch (error) {
    if (!request.signal.aborted) details.replaceChildren(element('p', error.message, { role: 'alert' }));
  }
}
function followHash() {
  const params = hashParams();
  $('progress-axis').value = params.get('axis') === 'compute' ? 'compute' : 'time';
  for (const [key, id] of Object.entries(FILTERS)) {
    const input = $(id), before = input.value;
    input.value = params.get(key) ?? (key === 'model' ? CONTROL_MODELS : '');
    if (input instanceof HTMLSelectElement && input.selectedIndex === -1) input.selectedIndex = 0;
    if (input.value !== before) visibleLimit = PAGE_SIZE;
  }
  const run = selectedFromHash();
  if (run) selectedAttempts.set(run.run_id, run.attempt_id);
  render();
  if (run) showDetails(run);
  else if ($('run-detail').open) closeDetails();
}

const expectsGate = (run) => run.gate || run.gate_result || run.failed_facts?.includes('required_gate_report');
function runKind(run) {
  if (run.is_control) return 'control';
  return run.branch && run.branch !== 'main' && expectsGate(run) ? 'gated' : 'other';
}
function render() {
  const model = $('model-filter').value;
  const modelRuns = model === CONTROL_MODELS ? runs.filter((run) => controlModels.has(run.model))
    : model ? runs.filter((run) => run.model === model) : runs;
  const kind = $('kind-filter').value, status = $('status-filter').value, user = $('user-filter').value;
  const search = $('search-filter').value.trim().toLowerCase(), issue = $('issue-filter').value;
  const age = $('age-filter').value;
  const earliest = Date.now() - Number(age) * 86400000;
  const matching = modelRuns.filter((run) => (!kind || runKind(run) === kind)
    && (!status || run.status === status) && (!user || run.user === user)
    && (!search || [run.label, series(run)].some((value) => value.toLowerCase().includes(search)))
    && (!issue || String(run.issue) === issue) && (!age || Date.parse(run.started_at) >= earliest));
  const groups = groupedRuns(matching), selected = visibleRuns(groups);
  const preset = $('progress-preset'), previous = preset.value;
  const choices = new Map(modelRuns.filter((run) => run.model && run.series
    && (run.is_main_control || runKind(run) === 'gated'))
    .map((run) => [JSON.stringify([run.model, run.series]), `${run.model} · ${run.series}`]));
  preset.replaceChildren(...[...choices].sort((a, b) => a[1].localeCompare(b[1]))
    .map(([value, label]) => element('option', label, { value })));
  if (choices.has(previous)) preset.value = previous;
  $('progress-panel').hidden = !choices.size;
  const history = modelRuns.filter((run) => JSON.stringify([run.model, run.series]) === preset.value);
  const controls = controlHistory(history);
  const branch = $('control-branch'), selectedBranch = branch.value;
  const availableBranches = ['main', ...[...controls.keys()].filter((name) => name !== 'main').sort()];
  branch.replaceChildren(...availableBranches.map((value) => element('option', value, { value })));
  if (availableBranches.includes(selectedBranch)) branch.value = selectedBranch;
  $('control-branch-label').hidden = availableBranches.length === 1;
  const axis = $('progress-axis').value;
  const computeAxis = axis === 'compute';
  const { hasMeasurements, missing } = showProgress($('progress-charts'), history, controls.get(branch.value) ?? [],
    $('show-branches').checked, route, axis);
  $('compute-caption').hidden = !computeAxis;
  $('control-legend').textContent = computeAxis ? 'Controls' : 'Comparable controls';
  $('global-legend').hidden = computeAxis;
  const empty = $('progress-empty');
  empty.hidden = hasMeasurements && !missing;
  empty.textContent = missing ? `${missing} attempt${missing === 1 ? '' : 's'} without recorded training H100-hours.`
    : 'No measurements for the selected preset and branches.';
  const shown = selected.sort((a, b) => attemptTime(groups.get(b.run_id)[0]) - attemptTime(groups.get(a.run_id)[0]))
    .slice(0, visibleLimit);
  $('count').textContent = `${shown.length} of ${selected.length} runs · ${matching.length} recorded attempts`;
  $('show-more').hidden = shown.length === selected.length;
  $('attempts').replaceChildren(...shown.map((run) => {
    const tr = element('tr', null, { tabindex: '0', 'data-run-id': run.run_id });
    const open = () => { location.hash = route(run); };
    tr.onclick = (event) => { if (!event.target.closest('a, button, select')) open(); };
    tr.onkeydown = (event) => { if (event.target === tr && event.key === 'Enter') open(); };
    const name = element('td'), button = element('button', 'Details', { 'aria-label': `Details for ${run.label}` });
    button.onclick = open;
    name.append(element('strong', run.label, { class: 'run-name' }), button);
    const attempts = element('select', null, { 'aria-label': `Attempt for ${run.label}` });
    for (const attempt of groups.get(run.run_id)) {
      const option = element('option', `${attempt.started_at ?? attempt.run_date ?? attempt.completed_at ?? 'Time unavailable'} · ${attempt.attempt_id} · ${attempt.status}`, { value: attempt.attempt_id });
      option.selected = attempt.attempt_id === run.attempt_id;
      attempts.append(option);
    }
    attempts.onchange = () => { location.hash = route(groups.get(run.run_id).find((attempt) => attempt.attempt_id === attempts.value)); };
    name.append(attempts, element('span', run.status, { class: run.status === 'failed' ? 'warning' : 'note' }));
    const links = attemptLinks(run);
    if (links.childElementCount) name.append(links);
    const report = run.gate_result;
    tr.append(name, element('td', run.model ?? 'Not recorded'), element('td', computeLabel(run.compute), { class: 'attempt-compute' }));
    if (!report) {
      const qualifier = run.is_control ? ' (control)' : expectsGate(run) ? '' : ' (ungated)';
      tr.append(element('td', `No gate report${qualifier}`, { colspan: '3', class: 'note' }));
      return tr;
    }
    const objectives = element('td'), constraints = element('td'), verdict = element('td');
    for (const row of report.comparisons) {
      const cell = row.role === 'objective' ? objectives : constraints;
      cell.append(element('p', comparison(row), { class: row.passes === false ? 'warning' : '' }));
    }
    for (const row of report.invariants) constraints.append(element('p', invariant(row), { class: row.holds ? 'note' : 'warning' }));
    objectives.append(element('span', `Report across ${report.replicates} replicate(s)`, { class: 'note' }));
    verdict.append(element('strong', `${report.verdict}${report.effect ? ` · ${report.effect}` : ''}`));
    if (report.reason) verdict.append(element('p', report.reason));
    tr.append(objectives, constraints, verdict);
    return tr;
  }));
}
async function refresh() {
  $('refresh').disabled = true; $('error').hidden = true;
  try {
    const response = await fetch('./api/runs?tracker=true', trackerEtag
      ? { cache: 'no-store', headers: { 'If-None-Match': trackerEtag } }
      : { mode: 'cors', credentials: 'same-origin' });
    if (response.status === 304) return;
    if (!response.ok) throw new Error(`Could not load runs (${response.status}).`);
    const etag = response.headers.get('ETag');
    if (etag && etag === trackerEtag) return;
    const data = await response.json(); runs = data.runs;
    trackerEtag = etag;
    controlModels = new Set(runs.filter((run) => run.model && run.is_main_control).map((run) => run.model));
    $('model-filter').replaceChildren(element('option', 'Main control models', { value: CONTROL_MODELS }),
      element('option', 'All models', { value: '' }), ...[...controlModels].sort().map((model) => element('option', model, { value: model })));
    const users = [...new Set(runs.map((run) => run.user).filter(Boolean))].sort();
    $('user-filter').replaceChildren(element('option', 'All users', { value: '' }),
      ...users.map((value) => element('option', value, { value })));
    $('warnings').hidden = !(data.skipped_records?.length);
    $('warnings').textContent = (data.skipped_records ?? []).map((record) => `Skipped malformed record ${record.run_id}/${record.attempt_id}: ${record.error}`).join('\n');
    followHash();
  } catch (error) { $('error').textContent = error.message; $('error').hidden = false; }
  finally { $('refresh').disabled = false; }
}
$('refresh').onclick = refresh;
$('show-more').onclick = () => { visibleLimit += PAGE_SIZE; render(); };
for (const [key, id] of Object.entries(FILTERS)) {
  const input = $(id);
  input.addEventListener(input instanceof HTMLInputElement ? 'input' : 'change', () => {
    const params = hashParams();
    if (input.value === (key === 'model' ? CONTROL_MODELS : '')) params.delete(key);
    else params.set(key, input.value);
    replaceHash(params);
    visibleLimit = PAGE_SIZE;
    render();
  });
}
$('progress-axis').onchange = () => {
  const params = hashParams();
  if ($('progress-axis').value === 'compute') params.set('axis', 'compute');
  else params.delete('axis');
  replaceHash(params);
  render();
};
$('progress-preset').onchange = render;
$('control-branch').onchange = render;
$('show-branches').onchange = render;
function closeDetails() {
  const params = hashParams();
  params.delete('run');
  params.delete('attempt');
  replaceHash(params);
  detailRequest?.abort();
  const dialog = $('run-detail');
  dialog.close();
  $('attempts').querySelector(`tr[data-run-id="${CSS.escape(dialog.dataset.runId)}"]`)?.focus();
}
$('close-detail').onclick = closeDetails;
$('run-detail').addEventListener('cancel', (event) => { event.preventDefault(); closeDetails(); });
$('run-detail').addEventListener('click', (event) => {
  const dialog = $('run-detail');
  if (event.target !== dialog) return;
  const bounds = dialog.getBoundingClientRect();
  if (event.clientX < bounds.left || event.clientX > bounds.right || event.clientY < bounds.top || event.clientY > bounds.bottom) closeDetails();
});
window.addEventListener('hashchange', followHash);
$('compute-caption').textContent = `H100-equivalent hours. 1 GB200-hour = ${GB200_H100_EQUIVALENT} H100-hours (peak BF16 ratio). `
  + 'Training time excludes evaluation and the Iris startup and teardown outside the trainer.';
refresh();
