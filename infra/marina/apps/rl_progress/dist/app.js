import { GB200_H100_EQUIVALENT, computeLabel, controlHistory, element, formatBytes, showProgress, comparison, invariant } from './progress.js';

const $ = (id) => document.getElementById(id);
const CONTROL_MODELS = 'control-models';
const REPOSITORY = 'https://github.com/marin-community/marin';
const PAGE_SIZE = 25;
const FILTERS = {
  model: 'model-filter', kind: 'kind-filter', status: 'status-filter', user: 'user-filter',
  q: 'search-filter', issue: 'issue-filter', within: 'age-filter',
};
const PLOT_OPTIONS = { band: 'control-band', initial: 'start-line', truncation: 'truncation' };
const VIEW_KEYS = ['view', 'preset', 'axis', 'family', 'branches', 'speed', 'sort', ...Object.keys(PLOT_OPTIONS)];
let runs = [];
let trackerEtag;
let controlModels = new Set();
let visibleLimit = PAGE_SIZE;
let detailRequest;
const selectedAttempts = new Map();
const viewData = new Map();
let comparisons = null;
let generation = 0;
let storage = new Map();
let activeView = 'overview';
let plotted;
let modelSelection;
let tableRendered;
let selectionVersion = 0;
let viewRequest = 0;
const sameValues = (left, right) => left?.length === right.length && left.every((value, index) => value === right[index]);
const views = () => import('./tracker_views.js');
const attemptKey = (run) => JSON.stringify([run.run_id, run.attempt_id]);
const fetchView = (path) => {
  if (path.startsWith('trend?')) {
    for (const key of viewData.keys()) if (key.startsWith('trend?') && key !== path) viewData.delete(key);
  }
  if (!viewData.has(path)) {
    const pending = views().then(({ readView }) => readView(path)).catch((error) => {
      if (viewData.get(path) === pending) viewData.delete(path);
      throw error;
    });
    viewData.set(path, pending);
  }
  return viewData.get(path);
};
const series = (run) => run.series ?? run.label;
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
const commitHash = (value) => /^[0-9a-f]{7,40}$/i.test(value ?? '');
const compareCommits = (a, b) => commitHash(a) && commitHash(b) && a !== b ? `${REPOSITORY}/compare/${a}...${b}` : null;
function viewRoute(view, preset) {
  const params = hashParams();
  params.delete('run');
  params.delete('attempt');
  if (view === 'overview') params.delete('view');
  else params.set('view', view);
  if (preset) params.set('preset', preset);
  return '#' + params;
}
function route(run) {
  const params = attemptParams(run), current = hashParams();
  for (const key of [...Object.keys(FILTERS), ...VIEW_KEYS]) if (current.has(key)) params.set(key, current.get(key));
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
  if (commitHash(run.commit)) external(detail ? 'Source commit' : 'Commit', `${REPOSITORY}/commit/${run.commit}`);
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
    if (run.diagnostics?.rollout_archive || run.rollout_archive) {
      query.set('view', 'rollouts');
      external('Rollouts', `/hublot/?${query}`);
    }
  }
  if (Number.isInteger(run.issue)) external(detail ? `Experiment #${run.issue}` : `Issue #${run.issue}`, `${REPOSITORY}/issues/${run.issue}`);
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
  const renderer = import('./details.js');
  const mini = run.native_run_id ? import('./mini_eval.js') : null;
  const earlyMini = mini?.then(({ loadMiniEval }) => loadMiniEval(run.native_run_id, miniEval, request.signal, stepCompute));
  earlyMini?.catch((error) => {
    if (!request.signal.aborted) miniEval.append(element('p', error.message, { role: 'alert' }));
  });
  try {
    const [record, { renderDetails }] = await Promise.all([attempt, renderer]);
    if (!request.signal.aborted) {
      renderDetails(record, details);
      body.firstElementChild.replaceWith(attemptLinks({ ...run, ...record }, { detail: true, config }));
      if (record.native_run_id && record.native_run_id === run.native_run_id) details.append(miniEval);
      else if (record.native_run_id) {
        const { loadMiniEval } = await import('./mini_eval.js');
        if (!request.signal.aborted) loadMiniEval(record.native_run_id, details, request.signal, stepCompute);
      }
    }
  } catch (error) {
    if (!request.signal.aborted) details.replaceChildren(element('p', error.message, { role: 'alert' }));
  }
}
function followHash() {
  const params = hashParams();
  const view = params.get('view');
  activeView = ['presets', 'runs', 'compute'].includes(view) ? view : 'overview';
  document.body.dataset.view = activeView;
  for (const button of document.querySelectorAll('[data-view]')) {
    if (button.tagName !== 'BUTTON') continue;
    if (button.dataset.view === activeView) button.setAttribute('aria-current', 'page');
    else button.removeAttribute('aria-current');
  }
  for (const [key, id] of Object.entries(PLOT_OPTIONS)) $(id).checked = params.has(key);
  $('show-branches').checked = params.get('branches') !== '0';
  $('run-sort').value = params.get('sort') === 'storage' ? 'storage' : '';
  $('progress-axis').value = params.get('axis') === 'compute' ? 'compute' : 'time';
  for (const [key, id] of Object.entries(FILTERS)) {
    const input = $(id), before = input.value;
    input.value = params.get(key) ?? (key === 'model' ? CONTROL_MODELS : '');
    if (input instanceof HTMLSelectElement && input.selectedIndex === -1) input.selectedIndex = 0;
    if (input.value !== before) visibleLimit = PAGE_SIZE;
  }
  const run = selectedFromHash();
  if (run && selectedAttempts.get(run.run_id) !== run.attempt_id) {
    selectedAttempts.set(run.run_id, run.attempt_id);
    selectionVersion += 1;
  }
  render();
  loadView();
  if (run) showDetails(run);
  else if ($('run-detail').open) closeDetails();
}

const expectsGate = (run) => run.gate || run.gate_result || run.failed_facts?.includes('required_gate_report');
function runKind(run) {
  if (run.is_control) return 'control';
  return run.branch && run.branch !== 'main' && expectsGate(run) ? 'gated' : 'other';
}
function render() {
  const showPlots = activeView === 'overview' || activeView === 'presets';
  const showTable = activeView === 'overview' || activeView === 'runs';
  $('progress-panel').hidden = !showPlots || !$('progress-preset').length;
  $('runs-panel').hidden = !showTable;
  $('run-filters').hidden = activeView === 'compute';
  $('plot-options').hidden = activeView !== 'presets';
  $('run-sort-label').hidden = activeView !== 'runs';
  if (!showPlots && !showTable) return;

  const model = $('model-filter').value;
  const modelChanged = modelSelection?.model !== model || modelSelection?.generation !== generation;
  if (modelChanged) {
    const records = model === CONTROL_MODELS ? runs.filter((run) => controlModels.has(run.model))
      : model ? runs.filter((run) => run.model === model) : runs;
    const histories = new Map(), choices = new Map();
    for (const run of records) {
      if (!run.model || !run.series) continue;
      const key = JSON.stringify([run.model, run.series]);
      if (!histories.has(key)) histories.set(key, []);
      histories.get(key).push(run);
      if (run.is_main_control || runKind(run) === 'gated' || run.series.startsWith('speed-')) {
        choices.set(key, `${run.model} · ${run.series}`);
      }
    }
    modelSelection = { model, generation, records, histories, choices };
    const previous = $('progress-preset').value;
    $('progress-preset').replaceChildren(...[...choices].sort((a, b) => a[1].localeCompare(b[1]))
      .map(([value, label]) => element('option', label, { value })));
    if (choices.has(previous)) $('progress-preset').value = previous;
  }
  const requested = hashParams().get('preset');
  if (modelSelection.choices.has(requested)) $('progress-preset').value = requested;
  $('progress-panel').hidden = !showPlots || !modelSelection.choices.size;
  if (!$('progress-panel').hidden) renderPlots(modelSelection.histories.get($('progress-preset').value));
  if (!showTable) return;

  const kind = $('kind-filter').value, status = $('status-filter').value, user = $('user-filter').value;
  const search = $('search-filter').value.trim().toLowerCase(), issue = $('issue-filter').value;
  const age = $('age-filter').value;
  const earliest = Date.now() - Number(age) * 86400000;
  const sortByStorage = activeView === 'runs' && $('run-sort').value === 'storage';
  const tableKey = [modelSelection, selectionVersion, visibleLimit, sortByStorage, storage,
    kind, status, user, search, issue, age, age ? Math.floor(earliest / 60000) : null];
  if (sameValues(tableRendered, tableKey)) return;
  tableRendered = tableKey;
  const matching = modelSelection.records.filter((run) => (!kind || runKind(run) === kind)
    && (!status || run.status === status) && (!user || run.user === user)
    && (!search || [run.label, series(run)].some((value) => value.toLowerCase().includes(search)))
    && (!issue || String(run.issue) === issue) && (!age || Date.parse(run.started_at) >= earliest));
  renderRows(matching, sortByStorage);
}
function openVersion(run, marker) {
  const view = $('version-detail');
  const link = compareCommits(marker.previous, run.commit);
  view.replaceChildren(element('h3', `Preset version ${run.preset_version}`),
    element('a', `First recorded attempt · ${run.label}`, { href: route(run) }),
    element('p', marker.keys?.join(', ') || (marker.keys ? 'No differences in the recorded settings.' : 'Configuration differences are unavailable.')));
  if (link) view.append(element('a', 'Compare commits on GitHub', { href: link, target: '_blank', rel: 'noopener noreferrer' }));
}
function renderPlots(history) {
  const params = hashParams(), preset = $('progress-preset').value;
  if (plotted?.preset !== preset || plotted?.history !== history) {
    plotted = { preset, history, controls: controlHistory(history), charts: new Map() };
    $('progress-charts').replaceChildren();
  }
  const { controls, charts, trend } = plotted;
  const branch = $('control-branch'), selectedBranch = branch.value;
  const availableBranches = ['main', ...[...controls.keys()].filter((name) => name !== 'main').sort()];
  if (!sameValues([...branch.options].map((option) => option.value), availableBranches)) {
    branch.replaceChildren(...availableBranches.map((value) => element('option', value, { value })));
    if (availableBranches.includes(selectedBranch)) branch.value = selectedBranch;
  }
  $('control-branch-label').hidden = availableBranches.length === 1;
  const axis = $('progress-axis').value;
  const computeAxis = axis === 'compute';
  const detailed = activeView === 'presets';
  $('version-detail').hidden = !detailed;
  const family = detailed ? params.get('family') ?? '' : '', showBranches = $('show-branches').checked;
  const key = [branch.value, axis, family, showBranches, detailed ? trend : null];
  let chart = charts.get(activeView);
  if (!sameValues(chart?.key, key)) {
    const container = element('div', null, { class: 'progress-group' });
    const result = showProgress(container, history, controls.get(branch.value) ?? [], showBranches, route, axis, {
      family, trend: detailed ? trend : null, openVersion, controlBranch: branch.value,
      speed: detailed && JSON.parse(preset)[1].startsWith('speed-'),
    });
    if (chart) chart.container.replaceWith(container);
    else $('progress-charts').append(container);
    chart = { key, container, ...result };
    charts.set(activeView, chart);
    $('version-detail').replaceChildren();
  }
  for (const entry of charts.values()) entry.container.hidden = entry !== chart;
  if (detailed) {
    const select = $('family-filter');
    if (!sameValues([...select.options].map((option) => option.value), ['', ...chart.families])) {
      select.replaceChildren(element('option', 'Average', { value: '' }),
        ...chart.families.map((value) => element('option', value, { value })));
    }
    select.value = chart.families.includes(family) ? family : '';
    chart.container.classList.toggle('show-band', params.has('band'));
    chart.container.classList.toggle('show-initial', params.has('initial'));
    const truncation = params.has('truncation');
    if (chart.truncation !== truncation) {
      for (const title of chart.container.querySelectorAll('title[data-truncation]')) {
        const suffix = title.dataset.truncation;
        if (truncation) title.textContent += suffix;
        else if (title.textContent.endsWith(suffix)) title.textContent = title.textContent.slice(0, -suffix.length);
      }
      chart.truncation = truncation;
    }
  }
  $('compute-caption').hidden = !computeAxis;
  $('control-legend').textContent = computeAxis ? 'Controls' : 'Comparable controls';
  $('global-legend').hidden = computeAxis;
  const empty = $('progress-empty'), { hasMeasurements, missing } = chart;
  empty.hidden = hasMeasurements && !missing;
  empty.textContent = missing ? `${missing} attempt${missing === 1 ? '' : 's'} without recorded training H100-hours.`
    : 'No measurements for the selected preset and branches.';
}
function renderRows(matching, sortByStorage) {
  const bytes = (run) => storage.get(attemptKey(run));
  const groups = groupedRuns(matching), selected = visibleRuns(groups);
  if (sortByStorage) {
    for (const [index, run] of selected.entries()) {
      if (!selectedAttempts.has(run.run_id)) {
        selected[index] = groups.get(run.run_id).reduce((largest, attempt) =>
          (bytes(attempt) ?? -1) > (bytes(largest) ?? -1) ? attempt : largest, run);
      }
    }
  }
  const shown = selected.sort((a, b) => (sortByStorage ? (bytes(b) ?? -1) - (bytes(a) ?? -1) : 0)
    || attemptTime(groups.get(b.run_id)[0]) - attemptTime(groups.get(a.run_id)[0]))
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
    const pick = element('button', 'Select to compare', { class: 'compare-pick', 'aria-label': `Compare ${run.label}` });
    pick.onclick = () => pickAttempt(run);
    name.append(attempts, element('span', run.status === 'failed' ? `Failed · ${run.failure_reason ?? 'unknown'}` : run.status,
      { class: run.status === 'failed' ? 'warning' : 'note' }), pick);
    const links = attemptLinks(run);
    if (links.childElementCount) name.append(links);
    const report = run.gate_result;
    tr.append(name, element('td', run.model ?? 'Not recorded'), element('td', computeLabel(run.compute), { class: 'attempt-compute' }));
    tr.append(element('td', formatBytes(bytes(run)), { class: 'storage-cell' }));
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
async function loadView(refreshHealth = false) {
  const view = activeView, number = generation, request = ++viewRequest;
  const stillCurrent = () => view === activeView && number === generation && request === viewRequest;
  try {
    if (view === 'overview' && ($('control-health').hidden || refreshHealth)) {
      const [data, { showHealth }] = await Promise.all([fetchView('control-health'), views()]);
      if (stillCurrent()) {
        showHealth($('control-health'), data, route);
        $('control-health').hidden = false;
      }
    } else if (view === 'compute' && $('compute-panel').hidden) {
      const [data, { showCompute }] = await Promise.all([fetchView('compute'), views()]);
      if (stillCurrent()) {
        showCompute($('compute-panel'), data, (model, preset) => viewRoute('presets', JSON.stringify([model, preset])));
        $('compute-panel').hidden = false;
      }
    } else if (view === 'presets' && plotted?.preset) {
      const preset = plotted.preset;
      const [model, name] = JSON.parse(preset);
      const data = await fetchView('trend?' + new URLSearchParams({ model, preset: name }));
      if (stillCurrent() && plotted?.preset === preset && !plotted.trend) {
        plotted.trend = new Map(data.map(([run, attempt, points, marker, timing]) =>
          [JSON.stringify([run, attempt]), { points, marker, timing }]));
        render();
      }
    } else if (view === 'runs' && !storage.size) {
      const data = await fetchView('diagnostics');
      if (stillCurrent()) {
        storage = new Map(data.map(([run, attempt, bytes]) => [JSON.stringify([run, attempt]), bytes]));
        render();
      }
    }
  } catch (error) {
    if (stillCurrent()) { $('error').textContent = error.message; $('error').hidden = false; }
  }
}
function setComparison(active) {
  comparisons = active ? [] : null;
  document.body.classList.toggle('comparing', active);
  $('compare').setAttribute('aria-pressed', String(active));
  $('compare-status').textContent = active ? 'Choose two attempts from the table or plot.' : '';
}
async function pickAttempt(run) {
  if (!comparisons || comparisons.some((picked) => attemptKey(run) === attemptKey(picked))) return;
  comparisons.push(run);
  if (comparisons.length === 1) {
    $('compare-status').textContent = `Selected ${run.label}. Choose the second attempt.`;
    return;
  }
  const [left, right] = comparisons;
  setComparison(false);
  const query = new URLSearchParams({ left_run: left.run_id, left_attempt: left.attempt_id,
    right_run: right.run_id, right_attempt: right.attempt_id });
  const dialog = $('compare-dialog'), target = $('compare-body');
  target.replaceChildren(element('p', 'Loading comparison…', { role: 'status' }));
  dialog.showModal();
  const pending = target.firstChild;
  try {
    const { readView, showComparison } = await views();
    const data = await readView(`compare?${query}`);
    if (pending === target.firstChild && dialog.open) showComparison(target, data, compareCommits);
  } catch (error) {
    if (pending === target.firstChild) target.replaceChildren(element('p', error.message, { role: 'alert' }));
  }
}
async function refresh() {
  $('refresh').disabled = true; $('error').hidden = true;
  try {
    const response = await fetch('./api/runs?tracker=true', trackerEtag
      ? { cache: 'no-store', headers: { 'If-None-Match': trackerEtag } }
      : { mode: 'cors', credentials: 'same-origin' });
    if (response.status === 304) {
      viewData.delete('control-health');
      void loadView(true);
      return;
    }
    if (!response.ok) throw new Error(`Could not load runs (${response.status}).`);
    const etag = response.headers.get('ETag');
    if (etag && etag === trackerEtag) return;
    const data = await response.json(); runs = data.runs;
    trackerEtag = etag;
    generation += 1;
    viewData.clear();
    plotted = null;
    modelSelection = null;
    tableRendered = null;
    storage = new Map();
    for (const id of ['attempts', 'progress-charts', 'control-health', 'compute-panel']) $(id).replaceChildren();
    $('control-health').hidden = true;
    $('compute-panel').hidden = true;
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
$('compare').onclick = () => setComparison(!comparisons);
$('progress-charts').onclick = (event) => {
  const href = event.target.closest('a')?.getAttribute('href');
  if (!comparisons || !href?.startsWith('#')) return;
  event.preventDefault();
  const params = new URLSearchParams(href.slice(1));
  const run = runs.find((row) => row.run_id === params.get('run') && row.attempt_id === params.get('attempt'));
  if (run) pickAttempt(run);
};
for (const [key, id] of Object.entries(FILTERS)) {
  const input = $(id);
  input.addEventListener(input instanceof HTMLInputElement ? 'input' : 'change', () => {
    const params = hashParams();
    if (input.value === (key === 'model' ? CONTROL_MODELS : '')) params.delete(key);
    else params.set(key, input.value);
    replaceHash(params);
    visibleLimit = PAGE_SIZE;
    render();
    loadView();
  });
}
$('progress-axis').onchange = () => {
  const params = hashParams();
  if ($('progress-axis').value === 'compute') params.set('axis', 'compute');
  else params.delete('axis');
  replaceHash(params);
  render();
};
function setOption(key, value) {
  const params = hashParams();
  if (value) params.set(key, value);
  else params.delete(key);
  replaceHash(params);
  render();
  loadView();
}
for (const [key, id] of Object.entries(PLOT_OPTIONS)) $(id).onchange = () => setOption(key, $(id).checked ? '1' : '');
$('family-filter').onchange = () => setOption('family', $('family-filter').value);
$('run-sort').onchange = () => { visibleLimit = PAGE_SIZE; setOption('sort', $('run-sort').value); };
$('progress-preset').onchange = () => {
  const params = hashParams();
  params.delete('family');
  replaceHash(params);
  setOption('preset', $('progress-preset').value);
};
$('control-branch').onchange = render;
$('show-branches').onchange = () => setOption('branches', $('show-branches').checked ? '' : '0');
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
