import { EVALDASH_RUNS, attemptKey, chartTooltips, controlHistory, element, external, failureReason, fmt, formatBytes,
  deviation, h100Hours, idleShare, meter, metricDescriptor, phaseClass, PHASES, resultMetric, series, setGb200H100Equivalent,
  reservedH100Hours, showProgress, statusLabel, table, themePreference, trainingSteps } from './progress.js';
import { configurationTable, presetName, readView, showComparison, showHealth, showPreset, showWeekly } from './tracker_views.js';

const $ = (id) => document.getElementById(id);
const CONTROL_MODELS = 'control-models';
const REPOSITORY = 'https://github.com/marin-community/marin';
const HUBLOT = 'https://marina.oa.dev/hublot/';
const PAGE_SIZE = 25;
const FIRST_PAINT_ROWS = 10;
const URL_CONTROLS = {
  model: ['model-filter', CONTROL_MODELS], kind: ['kind-filter'], status: ['status-filter'], user: ['user-filter'],
  q: ['search-filter'], issue: ['issue-filter'], within: ['age-filter'],
  p: ['progress-preset'], family: ['family-filter'],
  band: ['control-band', '0'], initial: ['start-line', '0'], branches: ['show-branches', '1'],
};
const RUN_COLUMNS = [
  ['result', 'Result', (run, result) => run.points?.[result]?.[0],
    (value, result) => metricDescriptor(result).format(value)],
  ['seconds', 's / update', (run) => run.points?.trainer_seconds?.[0], fmt.number],
  ['training', 'Training H100-h', (run) => h100Hours(run.compute, run.compute?.training_gpu_hours), fmt.number],
  ['reserved', 'Reserved H100-h', (run) => h100Hours(run.compute, run.compute?.reserved_gpu_hours), fmt.number],
  ['idle', 'Idle %', (run) => idleShare(run.diagnostics?.inference_activity), fmt.pct, true],
  ['storage', 'Kept at completion', (run) => run.diagnostics?.storage_bytes, formatBytes],
];
let health = null;
let fleetResources;
let shownWeekly;
let runs = [], sortedRuns, runsByModel, measures, modelSelections;
let trackerEtag;
let controlModels = new Set();
let visibleLimit = PAGE_SIZE;
let detailRequest;
let detailRun;
const splitDrawer = matchMedia('(min-width: 1280px)');
const selectedAttempts = new Map();
const viewData = new Map();
let comparisons = null;
let generation = 0;
let activeView = 'overview';
let plotted;
let chartWidth;
let histories;
let registeredPresets = new Set();
let tableRendered;
let tableSelection;
let trendRequest;
let logicalRun;
let landingPreset;
let reachedPresetTable = false;
let selectionVersion = 0;
const sameValues = (left, right) => left?.length === right.length && left.every((value, index) => value === right[index]);
const afterPaint = (work) => requestAnimationFrame(() => setTimeout(work, 0));
const whenIdle = (work) => window.requestIdleCallback ? requestIdleCallback(work, { timeout: 150 }) : afterPaint(work);
const fetchView = (path, project = (data) => data) => {
  if (path.startsWith('trend?')) {
    for (const key of viewData.keys()) if (key.startsWith('trend?') && key !== path) viewData.delete(key);
  }
  if (!viewData.has(path)) {
    const pending = readView(path).then(project).catch((error) => {
      if (viewData.get(path) === pending) viewData.delete(path);
      throw error;
    });
    viewData.set(path, pending);
  }
  return viewData.get(path);
};
const attemptTime = (run) => Date.parse(run.started_at ?? run.run_date ?? run.completed_at) || 0;
const newestFirst = (records) => records.map((run) => [attemptTime(run), run])
  .sort(([a, left], [b, right]) => b - a || right.attempt_id.localeCompare(left.attempt_id)).map(([, run]) => run);
const orderedRuns = () => sortedRuns ??= newestFirst(runs);
function modelRuns(model) {
  if (!runsByModel) {
    runsByModel = new Map([['', orderedRuns()], [CONTROL_MODELS, []]]);
    for (const run of sortedRuns) {
      if (!controlModels.has(run.model)) continue;
      runsByModel.get(CONTROL_MODELS).push(run);
      if (!runsByModel.has(run.model)) runsByModel.set(run.model, []);
      runsByModel.get(run.model).push(run);
    }
  }
  return runsByModel.get(model) ?? [];
}
function modelSelection(candidates) {
  if (!modelSelections.has(candidates)) modelSelections.set(candidates, measureSelection(candidates));
  return modelSelections.get(candidates);
}
const hashParams = () => new URLSearchParams(location.hash.slice(1));
const presetKey = (model, preset) => [model, preset].map(encodeURIComponent).join('/');
const presetParts = (key) => key.split('/').map(decodeURIComponent);
const presetChoices = (pairs) => pairs.map(([model, name]) => [presetKey(model, name), `${model} · ${name}`])
  .sort((a, b) => Number(b[0] === landingPreset) - Number(a[0] === landingPreset) || a[1].localeCompare(b[1]));
const attemptParams = (run) => new URLSearchParams({ run: run.run_id, attempt: run.attempt_id });
const commitHash = (value) => /^[0-9a-f]{7,40}$/i.test(value ?? '');
const compareCommits = (a, b) => commitHash(a) && commitHash(b) && a !== b ? `${REPOSITORY}/compare/${a}...${b}` : null;
function changeRoute(values, params = hashParams()) {
  for (const [key, value] of Object.entries(values)) {
    if (value != null) params.set(key, value);
    else params.delete(key);
  }
  return params;
}
const viewRoute = (view, preset = hashParams().get('p')) => '#' + changeRoute({ view, p: preset, run: null, attempt: null,
  ...(preset !== hashParams().get('p') && { step_run: null }) });
const route = (run, state = hashParams()) => `#${attemptParams(run)}&` + changeRoute({
  view: activeView === 'run' ? 'runs' : state.get('view') ?? activeView, run: null, attempt: null,
}, new URLSearchParams(state));
const runPageLink = (run) => '#' + new URLSearchParams({ view: 'run', run: run.run_id, attempt: run.attempt_id });
const readEvals = (run, signal, { ancestors = false, pooled = false, training = true } = {}) => readView(`evals?${new URLSearchParams({
  run_id: run.run_id, attempt_id: run.attempt_id, ...(training ? {} : { training }), ancestors, pooled,
})}`, { signal });
function updateRoute(values) {
  replaceHash(changeRoute(values));
  followHash();
}
const readAttempt = (run, signal) => readView(`attempt?${new URLSearchParams({ run_id: run.run_id, attempt_id: run.attempt_id })}`, { signal });
const readSettings = (left, right, signal) => readView(`compare?${new URLSearchParams({
  left_run: left.run_id, left_attempt: left.attempt_id, right_run: right.run_id, right_attempt: right.attempt_id,
})}`, { signal });
function replaceHash(params) {
  history.replaceState(null, '', location.pathname + location.search + (params.size ? `#${params}` : ''));
}
function selectedFromHash() {
  const params = hashParams();
  const runId = params.get('run');
  if (!runId) return null;
  const attemptId = params.get('attempt');
  const matches = (run) => attemptId == null || run.attempt_id === attemptId;
  const choices = attemptId == null ? orderedRuns() : runs;
  return choices.find((run) => run.run_id === runId && matches(run))
    ?? choices.find((run) => run.native_run_id === runId && matches(run));
}

function disclosure(title, read, display) {
  const details = element('details');
  details.append(element('summary', title));
  details.ontoggle = async () => {
    if (!details.open || details.childElementCount > 1) return;
    const status = element('p', 'Loading…', { role: 'status' });
    details.append(status);
    try { status.replaceWith(display(await read())); }
    catch (error) { status.textContent = error.message; }
  };
  return details;
}

function runPreset(run) {
  const key = presetKey(run.model, run.series);
  if (!registeredPresets.has(key)) return element('span', series(run));
  const link = presetName(run.model, run.series, viewRoute('preset', key), health?.get(key)?.description);
  link.dataset.presetKey = key;
  return link;
}

function configuration(run, signal) {
  const query = new URLSearchParams({ run_id: run.run_id, attempt_id: run.attempt_id });
  const details = disclosure('Composed launch configuration', () => readView(`configuration?${query}`, { signal }),
    (config) => element('pre', JSON.stringify(config, null, 2)));
  details.id = 'attempt-configuration';
  return details;
}
function attemptLinks(run, { detail = false, config } = {}) {
  const links = element('div', null, { class: 'links' });
  const link = (label, href) => links.append(external(label, href));
  if (commitHash(run.commit)) link(detail ? 'Source commit' : 'Commit', `${REPOSITORY}/commit/${run.commit}`);
  if (detail) {
    if (Number.isInteger(run.pr_number)) link(`PR #${run.pr_number}`, `${REPOSITORY}/pull/${run.pr_number}`);
    else if (run.branch) link(run.branch, `${REPOSITORY}/tree/${encodeURIComponent(run.branch)}`);
  }
  if (/^https:\/\/wandb\.ai\//.test(run.wandb_url ?? '')) link('W&B', run.wandb_url);
  if (/^https:\/\/grafana\.oa\.dev\//.test(run.grafana_url ?? '')) link('Grafana', run.grafana_url);
  const irisJob = run.iris_job_id?.startsWith('/') ? run.iris_job_id : null;
  const hublotRun = run.native_run_id || irisJob;
  if (hublotRun) {
    const query = new URLSearchParams({ run: hublotRun });
    const started = Date.parse(run.started_at ?? '');
    if (Number.isFinite(started)) query.set('date', new Date(started).toISOString().slice(0, 10));
    link('Hublot', `${HUBLOT}?${query}`);
    if (run.diagnostics?.rollout_archive) {
      if (irisJob) query.set('run', irisJob);
      query.set('view', 'rollouts');
      link('Rollouts', `${HUBLOT}?${query}`);
    }
  }
  if (run.status === 'running' && run.hublot_url) link('Live Hublot', run.hublot_url);
  if (Number.isInteger(run.issue)) link(detail ? `Experiment #${run.issue}` : `Issue #${run.issue}`, `${REPOSITORY}/issues/${run.issue}`);
  if (irisJob) link('Iris', `https://iris.oa.dev/#/job/${encodeURIComponent(irisJob)}`);
  if (config) {
    const toggle = element('a', 'Config', { href: `#${config.id}` });
    toggle.onclick = (event) => {
      event.preventDefault();
      config.open = true;
      config.scrollIntoView({ block: 'nearest' });
      config.querySelector('summary').focus();
    };
    links.append(toggle);
  }
  if (detail && run.has_grader_report) links.append(element('a', 'Grader stats', { href: './graders.html?' + attemptParams(run) }));
  if (detail && run.native_run_id) links.append(element('a', 'EvalDash', { href: `${EVALDASH_RUNS}?` + new URLSearchParams({
    view: 'runs', rl_run: run.native_run_id, rl_attempt: run.attempt_id,
  }) }));
  if (detail) links.append(element('a', 'Link to this run', { href: route(run) }));
  return links;
}
async function showDetails(run) {
  const dialog = $('run-detail');
  if (dialog.open && detailRun === run) return;
  detailRun = run;
  detailRequest?.abort();
  const request = new AbortController();
  detailRequest = request;
  $('detail-title').textContent = run.label;
  $('detail-preset').replaceChildren(runPreset(run));
  const body = $('detail-body');
  const details = element('div', null, { 'aria-busy': 'true' });
  const config = run.has_launch_config ? configuration(run, request.signal) : null;
  body.replaceChildren(attemptLinks(run, { detail: true, config }));
  const key = presetKey(run.model, run.series);
  const known = plotted?.preset === key ? plotted : null;
  const newest = (known?.controls ?? controlHistory(histories?.get(key) ?? [])).get('main')?.at(-1);
  const actions = element('div', null, { class: 'actions' });
  const seen = new Set([run.attempt_id]);
  let head = run;
  const resumed = runs.filter((attempt) => attempt.resumed_from);
  const parents = new Set(resumed.map((attempt) => attempt.resumed_from.attempt_id));
  const counts = new Map();
  for (const attempt of runs) if (parents.has(attempt.attempt_id))
    counts.set(attempt.attempt_id, (counts.get(attempt.attempt_id) ?? 0) + 1);
  for (const row of newestFirst(resumed).reverse()) {
    const parent = row.resumed_from.attempt_id;
    if (seen.has(parent) && counts.get(parent) === 1) { seen.add(row.attempt_id); head = row; }
  }
  actions.append(element('a', 'Open run page', { href: runPageLink(head) }));
  const compareWith = element('button', 'Compare with…');
  compareWith.onclick = () => {
    closeDetails();
    if (activeView === 'overview') location.hash = viewRoute('preset', key);
    setComparison(true);
    void pickAttempt(run);
  };
  actions.append(compareWith);
  let settings;
  if (newest && newest !== run) {
    const compareMain = element('button', 'Compare with newest main control');
    compareMain.onclick = () => { setComparison(true); void pickAttempt(run); void pickAttempt(newest); };
    actions.append(compareMain);
    settings = disclosure('Settings vs newest main control', () => readSettings(newest, run, request.signal),
      (data) => configurationTable(data.configuration_changes));
  }
  body.append(actions);
  details.append(element('p', 'Loading details…', { class: 'note loading', role: 'status' }));
  body.append(details);
  if (settings) body.append(settings);
  if (config) body.append(config);
  dialog.dataset.runId = run.run_id;
  if (!dialog.open) splitDrawer.matches ? dialog.show() : dialog.showModal();
  dialog.querySelector('.dialog-scroll').scrollTop = 0;
  const evalSeries = element('div');
  const comparison = known?.trend ? known : histories?.has(key) && presetFacts(key).catch((error) => ({ error }));
  const attempt = readAttempt(run, request.signal);
  const renderer = import('./details.js');
  void Promise.all([readEvals(run, request.signal), import('./eval_series.js')]).then(([{ attempts }, { drawSeries }]) => {
    if (!request.signal.aborted && attempts[0].evals.length) drawSeries(evalSeries, [[attempts[0]]], scoreAxes());
  }).catch((error) => {
    if (!request.signal.aborted) evalSeries.append(element('p', error.message, { role: 'alert' }));
  });
  try {
    const [record, { renderDetails }] = await Promise.all([attempt, renderer]);
    if (!request.signal.aborted) {
      const showMeasurements = renderDetails({ ...run, ...record }, details, evalSeries);
      const show = (facts) => {
        showMeasurements(facts?.trend?.get(attemptKey(run)), facts?.resources?.summary);
        if (facts?.error) details.prepend(element('p', 'Preset comparison is unavailable.', { role: 'status' }));
      };
      show(known);
      body.firstElementChild.replaceWith(attemptLinks({ ...run, ...record }, { detail: true, config }));
      details.ariaBusy = 'false';
      if (comparison && !known?.trend) {
        const facts = await comparison;
        if (!request.signal.aborted) show(facts);
      }
    }
  } catch (error) {
    if (!request.signal.aborted) details.replaceChildren(element('p', error.message, { role: 'alert' }));
  } finally {
    details.setAttribute('aria-busy', 'false');
  }
}

const scoreAxes = () => ({ axes: true, axis: hashParams().get('rx') ?? 'step', changeAxis: (rx) => replaceHash(changeRoute({ rx })) });

const lastStep = (attempt) => attempt.through_step ?? attempt.optimizer_steps ?? Math.max(attempt.resumed_from?.step ?? 0,
  ...attempt.evals.map(({ step }) => step), ...trainingSteps(attempt).map(({ step }) => step));

function recordedAttempts(attempts, openAttempt, compact) {
  const now = Date.now();
  return table(['Attempt', 'Steps', 'Status', 's/update', 'Reserved H100-h'], attempts.map((attempt) => {
    const link = element('a', attempt.label ?? attempt.attempt_id, { href: route(attempt), class: 'run-name',
      title: attempt.attempt_id, 'aria-label': `Details for ${attempt.label ?? attempt.attempt_id}` });
    link.onclick = (event) => {
      if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
      event.preventDefault();
      openAttempt(attempt);
    };
    const name = element('span');
    name.append(link);
    if (attempts.length > 1) name.append(' ', comparePick(attempt));
    const start = attempt.resumed_from?.step ?? 0;
    const end = lastStep(attempt);
    const times = trainingSteps(attempt).map(({ update_seconds }) => update_seconds).filter(Number.isFinite).sort((a, b) => a - b);
    const median = times.length ? (times[Math.floor((times.length - 1) / 2)] + times[Math.floor(times.length / 2)]) / 2 : null;
    const mean = !attempt.resumed_from && end === attempt.optimizer_steps
      ? (attempt.points ?? compact.get(attemptKey(attempt))?.points)?.trainer_seconds?.[0] : null;
    const rate = element('span', fmt.oneDecimal(median ?? mean),
      Number.isFinite(median ?? mean) ? { title: median == null ? 'Recorded mean' : 'Median of recorded updates' } : {});
    const hours = reservedH100Hours(attempt, now);
    const reserved = element('span', fmt.number(hours));
    if (attempt.status === 'running' && Number.isFinite(hours)) reserved.append(element('span', ' elapsed so far', { class: 'note' }));
    return [name, `${start}–${end}`, statusLabel(attempt), rate, reserved];
  }), { className: 'recorded-attempts', columns: [3, 4] });
}

function showRunPage(run) {
  const target = $('logical-run');
  if (run && logicalRun?.run === run) return;
  logicalRun?.request.abort();
  logicalRun = null;
  if (!run) {
    target.replaceChildren(element('p', 'Run not found.', { role: 'status' }));
    return;
  }
  const request = new AbortController();
  logicalRun = { run, request };
  const config = run.has_launch_config ? configuration(run, request.signal) : null;
  target.replaceChildren(element('h2', run.label), runPreset(run), attemptLinks(run, { detail: true, config }),
    ...(config ? [config] : []), element('p', 'Loading evaluation series…', { role: 'status' }));
  void Promise.all([readEvals(run, request.signal, { ancestors: true, pooled: true }), import('./eval_series.js')]).then(async ([{ attempts }, { drawSeries }]) => {
    if (request.signal.aborted) return;
    const figure = element('div');
    const recorded = element('section', null, { 'aria-label': 'Recorded runs', class: 'recorded-runs' });
    const summary = element('p', null, { class: 'note' });
    const loading = element('p', 'Loading benchmarks…', { role: 'status' });
    target.lastChild.replaceWith(summary, figure, loading, recorded);
    const compact = new Map(runs.map((row) => [attemptKey(row), row]));
    const openAttempt = (attempt) => showDetails(compact.get(attemptKey(attempt)) ?? attempt);
    const showRecorded = (rows) => {
      const head = rows[0], heading = element('div', null, { class: 'actions' });
      summary.textContent = `${rows.length} attempts · ${statusLabel(head).textContent} · Step ${lastStep(head)} of ${head.planned_updates ?? '—'}`;
      heading.append(element('h3', 'Recorded runs'));
      if (rows.length > 1) {
        const compare = element('button', 'Compare', { 'data-compare-action': '', 'aria-pressed': String(Boolean(comparisons)) });
        compare.onclick = () => setComparison(!comparisons);
        heading.append(compare);
      }
      recorded.replaceChildren(heading, recordedAttempts(rows, openAttempt, compact));
    };
    showRecorded(attempts);
    const showBenchmarks = drawSeries(figure, [attempts], {
      ...scoreAxes(), expanded: true, pending: true, attemptLink: (attempt) => route(attempt), openAttempt,
    });
    await new Promise(afterPaint);
    if (request.signal.aborted) return;
    const { attempts: details } = await readEvals(run, request.signal, { ancestors: true, training: false });
    if (request.signal.aborted) return;
    const revised = details.length !== attempts.length || details.some((row, index) => row.revision !== attempts[index]?.revision);
    const full = revised ? (await readEvals(run, request.signal, { ancestors: true })).attempts : details;
    if (request.signal.aborted) return;
    if (!revised) for (const [index, row] of full.entries()) row.training_steps = attempts[index].training_steps;
    loading.remove();
    if (revised || full.some((row, index) => lastStep(row) !== lastStep(attempts[index]))) showRecorded(full);
    showBenchmarks(full);
  }).catch((error) => { if (!request.signal.aborted) showError(error); });
}
function followHash() {
  if (!histories) return;
  const params = hashParams();
  const oldCompute = params.get('view') === 'compute';
  if (oldCompute) params.set('view', 'overview');
  if (params.has('preset')) {
    try {
      const [model, name] = JSON.parse(params.get('preset'));
      if (histories.has(presetKey(model, name))) params.set('p', presetKey(model, name));
    } catch (error) {
      if (!(error instanceof SyntaxError || error instanceof TypeError)) throw error;
    }
    params.delete('preset');
    replaceHash(params);
  }
  if (params.get('view') === 'presets') params.set('view', 'preset');
  if (params.get('axis') === 'compute') {
    params.set('view', 'preset');
    params.set('hours', 'training');
    params.delete('axis');
    $('scatter-panel').open = true;
    replaceHash(params);
  }
  if (!params.has('view') && params.has('run')) params.set('view', 'runs');
  if (params.toString() !== hashParams().toString()) replaceHash(params);
  const view = params.get('view') ?? (Object.entries(URL_CONTROLS).some(([key, [id]]) => params.has(key) && $(id).closest('#run-filters')) ? 'runs' : 'overview');
  if (view === 'runs' && !params.has('view')) { params.set('view', view); replaceHash(params); }
  if (view !== activeView) {
    if (activeView === 'run' && comparisons) setComparison(false);
    activeView = ['preset', 'runs', 'run'].includes(view) ? view : 'overview';
    if (activeView !== 'run') {
      logicalRun?.request.abort();
      logicalRun = null;
      $('logical-run').replaceChildren();
    }
    reachedPresetTable = false;
    tableObserver.unobserve($('runs-panel'));
    if (activeView === 'preset') tableObserver.observe($('runs-panel'));
  }
  if (comparisons && !['preset', 'runs', 'run'].includes(activeView)) setComparison(false);
  for (const button of document.querySelectorAll('.tracker-nav button[data-view]')) {
    const current = button.dataset.view === activeView;
    if (current !== button.hasAttribute('aria-current')) button.ariaCurrent = current ? 'page' : null;
  }
  for (const [key, [id, defaultValue = '']] of Object.entries(URL_CONTROLS)) {
    const input = $(id), before = input.value;
    const value = params.get(key) ?? defaultValue;
    if (input.type === 'checkbox') { input.checked = value === '1'; continue; }
    if (input.value !== value) input.value = value;
    if (input instanceof HTMLSelectElement && input.selectedIndex === -1) input.selectedIndex = 0;
    if (input.value !== before && input.closest('#run-filters')) visibleLimit = PAGE_SIZE;
  }
  const run = selectedFromHash();
  if (run && selectedAttempts.get(run.run_id) !== run.attempt_id) {
    selectedAttempts.set(run.run_id, run.attempt_id);
    selectionVersion += 1;
  }
  loadView();
  render();
  if (oldCompute) $('weekly').scrollIntoView();
  if (activeView === 'run') {
    if ($('run-detail').open && logicalRun?.run !== run) closeDetails();
    showRunPage(run);
  } else if (run) showDetails(run);
  else if ($('run-detail').open) closeDetails();
}

const expectsGate = (run) => run.gate || run.gate_result || run.failed_facts?.includes('required_gate_report');
function runKind(run) {
  if (run.is_control) return 'control';
  return run.branch && run.branch !== 'main' && expectsGate(run) ? 'gated' : 'other';
}
function render() {
  const detailed = activeView === 'preset', preset = $('progress-preset').value;
  for (const panel of document.querySelectorAll('[data-views]')) {
    const hide = !panel.dataset.views.split(' ').includes(activeView);
    if (panel.hidden !== hide) panel.hidden = hide;
  }
  if (activeView === 'run') return;
  if (activeView !== 'runs') {
    if (preset) renderPlots(histories.get(preset));
    else {
      $('progress-charts').replaceChildren();
      $('progress-empty').hidden = false;
      $('progress-empty').textContent = 'No measurements recorded.';
    }
    renderWeekly(detailed ? plotted?.resources : fleetResources);
  }
  if (activeView === 'overview' || detailed && !reachedPresetTable) return;
  renderRunTable();
}

function renderRunTable() {
  const detailed = activeView === 'preset', preset = $('progress-preset').value;
  const model = $('model-filter').value;
  const kind = $('kind-filter').value, status = $('status-filter').value, user = $('user-filter').value;
  const search = $('search-filter').value.trim().toLowerCase(), issue = $('issue-filter').value;
  const age = $('age-filter').value;
  const earliest = Date.now() - Number(age) * 86400000;
  const sort = hashParams().get('sort') ?? '';
  const trend = detailed ? plotted?.trend : null;
  const filter = detailed ? [preset, trend] : [model, kind, status, user, search, issue, age, age ? Math.floor(earliest / 60000) : null];
  if (!sameValues(tableSelection?.filter, filter)) {
    const candidates = detailed ? newestFirst(histories.get(preset) ?? []) : modelRuns(model);
    const narrowed = !detailed && (kind || status || user || search || issue || age);
    const matching = narrowed ? candidates.filter((run) =>
      (!kind || runKind(run) === kind) && (!status || run.status === status) && (!user || run.user === user)
      && (!search || run.label.toLowerCase().includes(search) || series(run).toLowerCase().includes(search))
      && (!issue || String(run.issue) === issue) && (!age || Date.parse(run.started_at) >= earliest)) : candidates;
    tableSelection = { filter, ...(detailed || narrowed ? measureSelection(matching, detailed, trend) : modelSelection(matching)) };
  }
  const key = [tableSelection, selectionVersion, visibleLimit, sort];
  if (!sameValues(tableRendered?.key, key)) {
    const prior = tableRendered?.rows;
    tableRendered = { key, rows: renderRows(tableSelection, sort, key, prior ?? new Map()) };
  }
}
function openVersion(transitions, marker) {
  const view = $('version-detail');
  for (const button of $('progress-charts').querySelectorAll('.history-marker[aria-pressed]'))
    button.setAttribute('aria-pressed', String(button === marker));
  view.replaceChildren(...transitions.map(([run, marker]) => {
    const section = element('section');
    const links = element('div', null, { class: 'links' });
    links.append(element('a', `First recorded attempt · ${(run.started_at ?? run.run_date ?? '').slice(0, 10)} · ${run.attempt_id}`, { href: route(run) }));
    const link = compareCommits(marker.previous, run.commit);
    if (link) links.append(external('Compare commits on GitHub', link));
    section.append(element('h3', `Preset version ${run.preset_version}`), links, configurationTable(marker.changes));
    return section;
  }));
  view.scrollIntoView({ block: 'nearest' });
}
function renderPlots(history) {
  const params = hashParams(), picker = $('progress-preset'), preset = picker.value;
  const root = $('progress-charts'), branch = $('control-branch');
  const [model, name] = presetParts(preset);
  if (plotted?.history !== history) {
    const controls = controlHistory(history), branches = ['main', ...[...controls.keys()].filter((key) => key !== 'main').sort()];
    const previous = branch.value;
    branch.replaceChildren(...branches.map((key) => new Option(key)));
    if (branches.includes(previous)) branch.value = previous;
    plotted = { history, preset, controls, charts: new Map() };
    root.replaceChildren();
  }
  const { controls, charts, trend, resources, series: chains } = plotted;
  const detailed = activeView === 'preset', showAll = params.get('all') === '1';
  const defaultStep = !detailed && chains?.some((chain) => chain.length > 1 || new Set(chain[0].evals.map(({ step }) => step)).size > 2);
  const axis = detailed && params.get('axis') === 'step' ? 'order' : params.get('axis') ?? (defaultStep ? 'step' : 'order');
  const hours = params.get('hours') === 'training' ? 'training' : 'reserved';
  const family = detailed ? params.get('family') ?? '' : '', showBranches = $('show-branches').checked;
  const healthRow = health?.get(preset), heading = [detailed, healthRow, resources];
  if (!sameValues(plotted.heading, heading)) {
    plotted.heading = heading;
    if (detailed) showPreset($('preset-heading'), model, name, healthRow, resources);
    else $('preset-link').replaceChildren(presetName(model, name, viewRoute('preset', preset), healthRow?.description));
  }
  for (const [key, value] of Object.entries({ axis, hours }))
    document.querySelectorAll(`[data-${key}]`).forEach((button) => { button.ariaPressed = String(button.dataset[key] === value); });
  $('progress-panel').querySelector('[data-axis=step]').hidden = detailed;
  $('show-branches').closest('label').hidden = axis === 'step';
  $('control-branch-label').hidden = axis === 'step' || branch.options.length < 2;
  const selected = controls.get(branch.value) ?? [];
  const stepRunKeys = params.getAll('step_run');
  const selectedStepRuns = new Set(stepRunKeys.map((key) => chains?.find((chain) => attemptKey(chain[0]) === key)
    ?? chains?.find((chain) => chain.some((attempt) => attemptKey(attempt) === key))));
  const stepRuns = chains?.map((chain, index) => ({ chain, index, key: attemptKey(chain[0]),
    selected: stepRunKeys.length ? selectedStepRuns.has(chain) : index < 3 }));
  function toggleStepRun(key) {
    const next = stepRuns.filter((run) => run.selected !== (run.key === key)).map((run) => run.key);
    params.delete('step_run');
    for (const value of next.length ? next : ['']) params.append('step_run', value);
    replaceHash(params);
    followHash();
  }
  const options = { family, trend: detailed ? trend : null, openVersion, controlBranch: branch.value, showAll, showBranches,
    route: (run) => route(run, params),
    summary: !detailed || !trend, pick: (run) => { if (comparisons) void pickAttempt(run); else location.hash = route(run); } };
  plotted.width = chartWidth ?? root.clientWidth;
  const key = [branch.value, family, showBranches, options.trend, plotted.width, showAll,
    ...(axis === 'step' ? [chains, ...stepRunKeys] : [])];
  function draw(id, coordinate, container) {
    const cacheKey = [...key, coordinate], cached = charts.get(id);
    if (sameValues(cached?.key, cacheKey)) return cached;
    if (id !== 'scatter') {
      container = element('div', null, { class: 'progress-group' });
      if (cached) cached.container.replaceWith(container);
      else root.append(container);
      $('version-detail').replaceChildren();
    }
    const width = Math.max(220, id === 'scatter' ? container.clientWidth : plotted.width);
    const step = coordinate === 'step' && chains?.length;
    const plot = { key: cacheKey, container, ...(step ? { hasPlot: true, families: [], omitted: 0 }
      : showProgress(container, width, history, selected, coordinate === 'step' ? 'order' : coordinate, options)) };
    if (step) {
      const open = cached?.container.querySelector('.step-run-picker')?.open;
      void import('./eval_series.js').then(({ drawSeries }) => {
        if (container.isConnected) drawSeries(container, stepRuns.filter((run) => run.selected).map(({ chain }) => chain), {
          runLink: runPageLink, stepRuns, toggleStepRun, open,
        });
      }).catch(showError);
    }
    charts.set(id, plot);
    return plot;
  }
  const reusable = charts.get('overview');
  const chart = detailed && !trend && sameValues(reusable?.key, [...key, axis]) ? reusable : draw(activeView, axis);
  for (const { container } of charts.values()) if (container.parentElement === root) container.hidden = container !== chart.container;
  const has = (selector) => Boolean(chart.container.querySelector(selector));
  for (const [id, visible] of [['compare-plot', 'svg a[href]'], ['start-line', '.start-line'], ['control-band', '.control-band']])
    (id === 'compare-plot' ? $(id) : $(id).parentElement).hidden = !has(visible);
  if (detailed) {
    const picker = $('family-filter'), values = ['', ...chart.families];
    if (!sameValues([...picker.options].map((option) => option.value), values))
      picker.replaceChildren(...values.map((value) => new Option(value || 'All tasks', value)));
    picker.value = chart.families.includes(family) ? family : '';
    picker.parentElement.hidden = !chart.families.length;
  }
  const flags = { 'control-band': $('control-band').checked, 'start-line': $('start-line').checked };
  for (const [name, on] of Object.entries(flags)) document.body.classList.toggle('show-' + name, on);
  for (const item of $('progress-legend').children) {
    const kind = item.dataset.series;
    item.hidden = flags[kind] === false || !has('.' + kind);
  }
  $('plot-all').hidden = !chart.omitted && !showAll;
  $('plot-all').textContent = showAll ? 'Show newest runs' : `Show ${chart.omitted} earlier runs`;
  if (detailed && trend && $('scatter-panel').open) {
    const { missing } = draw('scatter', hours, $('scatter-chart'));
    $('scatter-missing').textContent = missing ? `${missing} attempts without these measured hours.` : '';
  }
  $('progress-empty').hidden = chart.hasPlot;
  $('progress-empty').textContent = 'No measurements for the selected preset and branches.';
}
function measureSelection(matching, detailed, trend) {
  const groups = new Map(), maxResult = new Map();
  const maxima = RUN_COLUMNS.map(() => null);
  const noise = (run, result) => trend?.get(attemptKey(run))?.points?.[result]?.noise;
  for (const run of matching) {
    const group = run.run_id;
    if (!groups.has(group)) groups.set(group, []);
    groups.get(group).push(run);
    if (!measures.has(run)) {
      const result = resultMetric(run) ?? '';
      measures.set(run, { result, values: RUN_COLUMNS.map(([, , value]) => value(run, result)) });
    }
    const { result, values } = measures.get(run);
    if (Number.isFinite(values[0])) maxResult.set(result, Math.max(maxResult.get(result) ?? 0, Math.abs(values[0])));
    for (let i = 1; i < values.length; i++) {
      if (Number.isFinite(values[i])) maxima[i] = Math.max(maxima[i] ?? 0, Math.abs(values[i]));
    }
  }
  const metrics = RUN_COLUMNS.map(([key, label, , format, optional], index) => ({ key, label, format, optional,
    max: maxima[index], value: (run) => measures.get(run).values[index] })).filter(({ max, optional }) => !optional || max != null);
  if (detailed) metrics.splice(1, 0, { key: 'sd', label: 'vs controls (SD)', format: fmt.number,
    value: (run) => noise(run, measures.get(run).result) });
  const storage = [...groups.values()].filter((attempts) => attempts.some((run) => Number.isFinite(run.diagnostics?.storage_bytes)));
  return { groups, maxResult, metrics, storage, count: matching.length };
}

function listedAttempts(selection, sort, column, direction) {
  const { groups, maxResult } = selection;
  const picked = (attempts) => {
    const id = selectedAttempts.get(attempts[0].run_id);
    return id ? attempts.find((run) => run.attempt_id === id) : null;
  };
  if (!column) {
    const shown = [];
    for (const attempts of groups.values()) {
      shown.push(picked(attempts) ?? attempts[0]);
      if (shown.length === visibleLimit) break;
    }
    return shown;
  }
  if (selection.order?.sort !== sort || selection.order.version !== selectionVersion
    || selection.order.rows.length < Math.min(visibleLimit, groups.size)) {
    const scored = [], missing = [];
    const candidates = column.key === 'storage' && !selectedAttempts.size && selection.storage.length >= visibleLimit
      ? selection.storage : groups.values();
    for (const attempts of candidates) {
      const chosen = picked(attempts);
      let run = chosen ?? attempts[0], score = column.value(run) ?? -Infinity;
      if (!chosen) for (let i = 1; i < attempts.length; i++) {
        const other = attempts[i];
        const value = column.value(other) ?? -Infinity;
        if (value > score) { run = other; score = value; }
      }
      if (score === -Infinity) missing.push(run);
      else scored.push({ run, score, result: measures.get(run).result });
    }
    scored.sort((left, right) => column.key === 'result' && maxResult.size > 1 && left.result !== right.result
      ? (left.result < right.result ? -1 : 1) : direction * (left.score - right.score));
    selection.order = { sort, version: selectionVersion, rows: scored.map(({ run }) => run).concat(missing) };
  }
  return selection.order.rows.slice(0, visibleLimit);
}

function renderRows(selection, sort, key, prior) {
  const { groups, maxResult, metrics, count } = selection;
  const ascending = sort.endsWith('-asc'), sortKey = sort.replace(/-asc$/, '');
  const shown = listedAttempts(selection, sort, metrics.find(({ key }) => key === sortKey), ascending ? 1 : -1);
  const headings = $('run-columns'), existing = [...headings.querySelectorAll('[data-column]')];
  if (!sameValues(existing.map((head) => head.dataset.column), metrics.map(({ key }) => key))) {
    existing.forEach((head) => head.remove());
    for (const {key, label} of metrics) {
      const header = element('th', null, { class: 'num', 'data-column': key });
      const button = element('button', label, { class: 'text-link' });
      button.onclick = () => {
        visibleLimit = PAGE_SIZE;
        const params = hashParams();
        params.set('sort', params.get('sort') === key ? key + '-asc' : key);
        replaceHash(params);
        renderRunTable();
      };
      header.append(button);
      headings.append(header);
    }
  }
  for (const head of headings.querySelectorAll('[data-column]')) {
    if (head.dataset.column === sortKey) head.setAttribute('aria-sort', ascending ? 'ascending' : 'descending');
    else head.removeAttribute('aria-sort');
  }
  $('count').textContent = `${shown.length} of ${groups.size} runs · ${count} recorded attempts`;
  $('show-more').hidden = shown.length === groups.size;
  $('compare-runs').hidden = !count;
  $('runs-empty').hidden = !!count;
  $('run-table').hidden = !count;
  const params = hashParams(), body = $('attempts'), visibleRows = new Map();
  const renderRow = (run) => {
    const history = groups.get(run.run_id), existing = prior.get(run);
    const tr = sameValues(existing?.history, history) ? existing.tr : runRow(run, history, params);
    if (existing?.tr === tr) {
      tr.querySelector('.run-name').href = route(run, params);
      const preset = tr.querySelector('[data-preset-key]');
      if (preset) preset.href = viewRoute('preset', preset.dataset.presetKey);
    }
    visibleRows.set(run, { history, tr, selection });
    if (existing?.tr === tr && existing.selection === selection) return tr;
    const metric = measures.get(run).result;
    for (const old of [...tr.cells].slice(2)) old.remove();
    tr.append(...metrics.map(({ key, max, value, format }) => {
      const measured = value(run);
      const cell = element('td', null, { class: 'num' });
      if (!Number.isFinite(measured)) cell.textContent = '—';
      else cell.append(key === 'sd' ? deviation(measured, metricDescriptor(metric).lowerIsBetter)
        : meter(measured, key === 'result' ? maxResult.get(metric) : max, format(measured, metric),
          run.status === 'failed' && ['reserved', 'storage'].includes(key)));
      if (key === 'result') {
        if (maxResult.size > 1 && Number.isFinite(measured)) cell.append(element('span', metricDescriptor(metric).label, { class: 'note' }));
        if (run.gate_result) {
          cell.append(statusLabel({ status: run.gate_result.verdict.toLowerCase() }));
          if (run.gate_result.objective) cell.append(element('span', run.gate_result.objective, { class: 'note gate-objective' }));
        } else if (run.is_control || expectsGate(run)) cell.append(element('span', run.is_control ? 'Control' : 'No gate report', { class: 'note' }));
      }
      return cell;
    }));
    return tr;
  };
  const first = activeView === 'runs' && visibleLimit === PAGE_SIZE ? FIRST_PAINT_ROWS : shown.length;
  const rows = shown.slice(0, first).map(renderRow);
  if (!sameValues(rows, body.rows)) body.replaceChildren(...rows);
  if (shown.length > first) whenIdle(() => {
    if (tableRendered?.key === key) body.append(...shown.slice(first).map(renderRow));
  });
  return visibleRows;
}

function runRow(run, history, params) {
  const tr = element('tr', null, { tabindex: '0', 'data-run-id': run.run_id });
  const open = () => { location.hash = route(run); };
  tr.onclick = (event) => { if (!event.target.closest('a, button, select')) open(); };
  tr.onkeydown = (event) => { if (event.target === tr && event.key === 'Enter') open(); };
  const name = element('td', null, { class: 'run-cell' });
  const heading = element('div', null, { class: 'run-title' });
  const runLink = element('a', series(run), { class: 'run-name', href: route(run, params), 'aria-label': `Details for ${run.label}` });
  heading.append(runLink,
    statusLabel(run), element('time', fmt.date(run.started_at ?? run.run_date ?? run.completed_at), { class: 'note' }));
  const settings = run.settings?.join(' · ');
  name.append(heading);
  if (settings) name.append(element('div', settings, { class: 'run-settings mono', title: settings }));
  const pick = comparePick(run);
  heading.append(element('span', [run.user, run.branch].filter(Boolean).join(' · '), { class: 'note' }));
  const reason = failureReason(run);
  const links = attemptLinks(run);
  if (history.length > 1) {
    const attempts = element('select', null, { 'aria-label': `Attempt for ${run.label}` });
    const labels = history.map((attempt) => `${fmt.date(attempt.started_at ?? attempt.run_date ?? attempt.completed_at) ?? 'Time unavailable'} · ${attempt.status}`);
    for (const [index, { attempt_id }] of history.entries()) {
      const label = labels[index];
      const option = element('option', labels.indexOf(label) === labels.lastIndexOf(label) ? label : `${label} · ${attempt_id}`, { value: attempt_id });
      option.selected = attempt_id === run.attempt_id;
      attempts.append(option);
    }
    attempts.onchange = () => { location.hash = route(history.find((attempt) => attempt.attempt_id === attempts.value)); };
    links.append(attempts);
  }
  links.append(pick);
  if (reason && run.status === 'failed') links.append(element('span', reason, { class: 'warning' }));
  name.append(links);
  const preset = element('td');
  preset.append(runPreset(run));
  if (run.compute) preset.append(element('div', `${run.compute.devices}×${run.compute.accelerator}`, { class: 'note' }));
  tr.append(name, preset);
  return tr;
}
function renderWeekly(resources) {
  if (sameValues(shownWeekly, [activeView, resources])) return;
  shownWeekly = [activeView, resources];
  const target = $('weekly');
  weeklyObserver.unobserve(target);
  if (activeView === 'overview' && !resources) weeklyObserver.observe(target);
  target.setAttribute('aria-busy', String(!resources));
  if (resources) showWeekly(target, activeView === 'preset' ? [[null, null, resources]] : resources,
    (model, preset, text) => presetName(model, preset, viewRoute('preset', presetKey(model, preset)), text ?? description(model, preset)));
  else target.replaceChildren(element('h2', 'Compute by week'), element('p', 'Loading weekly compute…', { class: 'note loading' }));
}

function showError(error) {
  $('error').textContent = error.message;
  $('error').hidden = false;
}

function presetFacts(preset, scores = false) {
  const [model, name] = presetParts(preset);
  return fetchView('trend?' + new URLSearchParams({ model, preset: name, scores }), ({ trend, resources, series }) => ({
    trend: new Map(trend.map(([run_id, attempt_id, points, marker]) => [attemptKey({ run_id, attempt_id }), { points, marker }])),
    resources: resources ?? {},
    series: scores ? series ?? [] : undefined,
  }));
}

async function loadView() {
  if (!viewData.has('control-health')) {
    const pending = fetchView('control-health');
    void pending.then((data) => {
      if (viewData.get('control-health') !== pending) return;
      health = new Map(data.map((row) => [presetKey(row.model, row.preset), row]));
      showHealth($('control-health'), data, route, (model, preset) => viewRoute('preset', presetKey(model, preset)));
      $('control-health').ariaBusy = 'false';
      for (const link of document.querySelectorAll('[data-preset-key]')) {
        const text = health.get(link.dataset.presetKey)?.description;
        if (text) link.dataset.tooltip = text;
        else delete link.dataset.tooltip;
      }
      render();
    }).catch(showError);
  }
  const preset = $('progress-preset').value, panel = $('progress-panel');
  const scores = activeView === 'overview' && (preset === landingPreset || hashParams().get('axis') === 'step');
  const chartView = activeView === 'preset' || scores;
  const needsTrend = chartView && preset && (plotted?.preset !== preset || !plotted.trend || scores && !plotted.series);
  panel.ariaBusy = String(Boolean(needsTrend));
  $('plot-options').inert = Boolean(needsTrend);
  if (!needsTrend) return;

  const request = presetFacts(preset, scores);
  if (request === trendRequest) return;
  trendRequest = request;
  try {
    const facts = await request;
    if (request !== trendRequest || plotted?.preset !== preset) return;
    Object.assign(plotted, facts);
    if (activeView === 'preset' || activeView === 'overview') render();
  } catch (error) {
    if (request === trendRequest && chartView) showError(error);
  } finally {
    if (request === trendRequest && chartView) {
      panel.ariaBusy = 'false';
      $('plot-options').inert = false;
    }
    if (request === trendRequest) trendRequest = null;
  }
}

const weeklyObserver = new IntersectionObserver(([entry]) => {
  if (!entry.isIntersecting || activeView !== 'overview' || fleetResources || !histories) return;
  const number = generation;
  void fetchView('compute').then((data) => {
    if (number !== generation) return;
    fleetResources = data;
    if (activeView === 'overview') renderWeekly(data);
  }).catch((error) => {
    if (number === generation && activeView === 'overview') $('weekly').replaceChildren(element('p', error.message, { role: 'alert' }));
  });
});
const tableObserver = new IntersectionObserver(([entry]) => {
  if (activeView === 'preset' && entry.isIntersecting && !reachedPresetTable) {
    reachedPresetTable = true;
    render();
  }
});

function setComparison(active) {
  comparisons = active ? [] : null;
  document.body.classList.toggle('comparing', active);
  for (const button of document.querySelectorAll('[data-compare-action]')) button.setAttribute('aria-pressed', String(active));
  document.querySelectorAll('.compare-pick').forEach(indicatePick);
  $('compare-status').textContent = active ? 'Choose two attempts from the table or plot.' : '';
}
function indicatePick(button) {
  const picked = comparisons?.length && attemptKey(comparisons[0]) === button.dataset.attemptKey;
  button.setAttribute('aria-pressed', String(Boolean(picked)));
  button.textContent = picked ? 'Selected' : 'Select';
}
function comparePick(run) {
  const pick = element('button', 'Select', { class: 'compare-pick text-link', 'aria-label': `Compare ${run.label}`,
    'data-attempt-key': attemptKey(run) });
  indicatePick(pick);
  pick.onclick = () => pickAttempt(run);
  return pick;
}
async function pickAttempt(run) {
  if (!comparisons || comparisons.some((picked) => attemptKey(run) === attemptKey(picked))) return;
  comparisons.push(run);
  if (comparisons.length === 1) {
    document.querySelectorAll('.compare-pick').forEach(indicatePick);
    $('compare-status').textContent = `Selected ${run.label}. Choose the second attempt.`;
    return;
  }
  const [left, right] = comparisons;
  setComparison(false);
  const dialog = $('compare-dialog'), target = $('compare-body');
  target.replaceChildren(element('p', 'Loading comparison…', { role: 'status' }));
  dialog.showModal();
  const pending = target.firstChild;
  try {
    const [data, ...attempts] = await Promise.all([readSettings(left, right), ...[left, right].map(async (attempt) => {
      const [details, { attempts: chain }] = await Promise.all([readAttempt(attempt), readEvals(attempt)]);
      return { ...details, evals: chain[0].evals, result_step: chain[0].result_step };
    })]);
    if (pending === target.firstChild && dialog.open) showComparison(target, { ...data, attempts }, compareCommits);
  } catch (error) {
    if (pending === target.firstChild) target.replaceChildren(element('p', error.message, { role: 'alert' }));
  }
}
async function paintLanding() {
  const { runs: initial, choices, gb200_h100_equivalent: ratio, landing_preset: pin } = await readView('landing');
  if (!initial.length || location.hash || histories) return;
  landingPreset = pin && presetKey(...pin);
  const [value, label] = presetChoices(choices)[0];
  if (value !== presetKey(initial[0].model, initial[0].series)) return;
  $('progress-preset').replaceChildren(new Option(label, value));
  setGb200H100Equivalent(ratio);
  renderPlots(initial);
  if (value === landingPreset) {
    const facts = await presetFacts(value, true);
    if (!histories && plotted?.history === initial) {
      Object.assign(plotted, facts);
      renderPlots(initial);
    }
  }
}

async function refresh({ landing = false } = {}) {
  $('refresh').disabled = true; $('error').hidden = true;
  document.querySelector('main').setAttribute('aria-busy', 'true');
  try {
    if (landing && !location.hash) void paintLanding().catch((error) => console.warn('Could not load the initial preset.', error));
    const response = await fetch('./api/runs?tracker=true', trackerEtag
      ? { cache: 'no-store', headers: { 'If-None-Match': trackerEtag } }
      : { mode: 'cors', credentials: 'same-origin' });
    if (response.status === 304) {
      viewData.delete('control-health');
      void loadView();
      return;
    }
    if (!response.ok) throw new Error(`Could not load runs (${response.status}).`);
    const etag = response.headers.get('ETag');
    if (etag && etag === trackerEtag) return;
    const data = await response.json();
    runs = data.runs;
    landingPreset = data.landing_preset && presetKey(...data.landing_preset);
    sortedRuns = runsByModel = undefined;
    measures = new WeakMap();
    modelSelections = new WeakMap();
    setGb200H100Equivalent(data.gb200_h100_equivalent);
    trackerEtag = etag;
    generation += 1;
    viewData.clear();
    health = null;
    fleetResources = shownWeekly = null;
    plotted = trendRequest = null;
    tableRendered = tableSelection = null;
    controlModels = new Set(runs.filter((run) => run.model && run.is_control && run.branch === 'main').map((run) => run.model));
    histories = new Map();
    for (const run of runs) {
      if (!run.series || !run.model) continue;
      const key = presetKey(run.model, run.series);
      if (!histories.has(key)) histories.set(key, []);
      histories.get(key).push(run);
    }
    const choices = presetChoices(data.choices);
    registeredPresets = new Set(choices.map(([value]) => value));
    $('progress-preset').replaceChildren(...choices.map(([value, label]) => new Option(label, value)));
    $('model-filter').replaceChildren(element('option', 'Main control models', { value: CONTROL_MODELS }),
      element('option', 'All models', { value: '' }), ...[...controlModels].sort().map((model) => element('option', model, { value: model })));
    const users = [...new Set(runs.map((run) => run.user).filter(Boolean))].sort();
    $('user-filter').replaceChildren(element('option', 'All users', { value: '' }),
      ...users.map((value) => element('option', value, { value })));
    $('warnings').hidden = !(data.skipped_records?.length);
    $('warnings').textContent = (data.skipped_records ?? []).map((record) => `Skipped malformed record ${record.run_id}/${record.attempt_id}: ${record.error}`).join('\n');
    followHash();
    const records = runs;
    for (const model of [CONTROL_MODELS, '']) {
      window.requestIdleCallback?.(() => { if (records === runs) modelSelection(modelRuns(model)); });
    }
  } catch (error) { showError(error); }
  finally { $('refresh').disabled = false; document.querySelector('main').setAttribute('aria-busy', 'false'); }
}
$('refresh').onclick = refresh;
$('show-more').onclick = () => { visibleLimit += PAGE_SIZE; render(); };
function updateRunLink(event) {
  const link = event.target.closest?.('a[href^="#run="]');
  if (!link) return;
  const identity = new URLSearchParams(link.getAttribute('href').slice(1));
  link.setAttribute('href', route({ run_id: identity.get('run'), attempt_id: identity.get('attempt') }));
}
for (const event of ['pointerdown', 'focusin', 'contextmenu', 'click']) {
  document.addEventListener(event, updateRunLink, { capture: true });
}
for (const button of document.querySelectorAll('.tracker-nav button[data-view]')) {
  button.onclick = () => { location.hash = viewRoute(button.dataset.view); };
}
for (const button of document.querySelectorAll('[data-compare-action]')) button.onclick = () => setComparison(!comparisons);
function comparePlotPoint(event) {
  const href = event.target.closest('a')?.getAttribute('href');
  if (!comparisons || !href?.startsWith('#')) return;
  event.preventDefault();
  const params = new URLSearchParams(href.slice(1));
  const run = runs.find((row) => row.run_id === params.get('run') && row.attempt_id === params.get('attempt'));
  if (run) pickAttempt(run);
}
$('progress-charts').onclick = $('scatter-chart').onclick = comparePlotPoint;
for (const key of ['axis', 'hours']) for (const button of document.querySelectorAll(`[data-${key}]`))
  button.onclick = () => updateRoute({ [key]: button.dataset[key] });
$('plot-all').onclick = () => updateRoute({ all: hashParams().has('all') ? null : '1' });
$('scatter-panel').ontoggle = render;
for (const [key, [id, defaultValue = '']] of Object.entries(URL_CONTROLS)) {
  const input = $(id);
  input.addEventListener(input.type === 'search' || input.type === 'number' ? 'input' : 'change', () => {
    const value = input.type === 'checkbox' ? Number(input.checked).toString() : input.value;
    if (input.closest('#run-filters')) visibleLimit = PAGE_SIZE;
    updateRoute({ [key]: value === defaultValue ? null : value, ...(key === 'p' && { family: null, step_run: null }) });
  });
}
$('clear-filters').onclick = () => updateRoute(Object.fromEntries(Object.entries(URL_CONTROLS)
  .filter(([, [id]]) => $(id).closest('#run-filters')).map(([key]) => [key, null])));
$('control-branch').onchange = render;
function closeDetails() {
  if (activeView !== 'run') replaceHash(changeRoute({ run: null, attempt: null }));
  detailRequest?.abort();
  detailRun = null;
  const dialog = $('run-detail');
  dialog.close();
  $('attempts').querySelector(`tr[data-run-id="${CSS.escape(dialog.dataset.runId)}"]`)?.focus();
}
$('close-detail').onclick = closeDetails;
$('run-detail').addEventListener('cancel', (event) => { event.preventDefault(); closeDetails(); });
function resizeDrawer() {
  const drawer = $('run-detail');
  if (!drawer.open || $('compare-dialog').open || splitDrawer.matches !== drawer.matches(':modal')) return;
  drawer.close();
  splitDrawer.matches ? drawer.show() : drawer.showModal();
}
splitDrawer.addEventListener('change', resizeDrawer);
$('compare-dialog').addEventListener('close', resizeDrawer);
document.addEventListener('keydown', (event) => {
  if (event.key === 'Escape' && splitDrawer.matches && $('run-detail').open && !$('compare-dialog').open) closeDetails();
});
$('run-detail').addEventListener('click', (event) => {
  const dialog = $('run-detail');
  if (event.target !== dialog) return;
  const bounds = dialog.getBoundingClientRect();
  if (event.clientX < bounds.left || event.clientX > bounds.right || event.clientY < bounds.top || event.clientY > bounds.bottom) closeDetails();
});
window.addEventListener('hashchange', followHash);
new ResizeObserver(([entry]) => {
  const width = Math.round(entry.contentRect.width);
  if (!width) return;
  chartWidth = width;
  if (histories && plotted && plotted.width !== width && ['overview', 'preset'].includes(activeView)) requestAnimationFrame(render);
}).observe($('progress-charts'));
for (const phase of [...PHASES, 'unattributed'])
  $('progress-legend').append(element('span', phase, { class: phaseClass(phase), 'data-series': phaseClass(phase), hidden: '' }));
themePreference();
chartTooltips($('chart-tip'));
refresh({ landing: true });
