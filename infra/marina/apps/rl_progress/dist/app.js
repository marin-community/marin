import { attemptKey, chartTooltips, computeLabel, controlHistory, element, external, failureReason, fmt, formatBytes,
  gb200H100Equivalent, idleShare, series, setGb200H100Equivalent, showProgress, statusLabel, themePreference } from './progress.js';
import { configurationTable, readView, showComparison, showCompute, showHealth } from './tracker_views.js';

const $ = (id) => document.getElementById(id);
const CONTROL_MODELS = 'control-models';
const REPOSITORY = 'https://github.com/marin-community/marin';
const PAGE_SIZE = 25;
const URL_CONTROLS = {
  model: ['model-filter', CONTROL_MODELS], kind: ['kind-filter'], status: ['status-filter'], user: ['user-filter'],
  q: ['search-filter'], issue: ['issue-filter'], within: ['age-filter'], sort: ['run-sort'],
  preset: ['progress-preset'], family: ['family-filter'], axis: ['progress-axis', 'time'],
  band: ['control-band', '0'], initial: ['start-line', '0'], branches: ['show-branches', '1'],
};
let runs = [];
let trackerEtag;
let controlModels = new Set();
let visibleLimit = PAGE_SIZE;
let detailRequest;
const selectedAttempts = new Map();
const viewData = new Map();
let comparisons = null;
let generation = 0;
let activeView = 'overview';
let plotted;
let histories;
let tableRendered;
let selectionVersion = 0;
let viewRequest = 0;
const sameValues = (left, right) => left?.length === right.length && left.every((value, index) => value === right[index]);
const fetchView = (path) => {
  if (path.startsWith('trend?')) {
    for (const key of viewData.keys()) if (key.startsWith('trend?') && key !== path) viewData.delete(key);
  }
  if (!viewData.has(path)) {
    const pending = readView(path).catch((error) => {
      if (viewData.get(path) === pending) viewData.delete(path);
      throw error;
    });
    viewData.set(path, pending);
  }
  return viewData.get(path);
};
const attemptTime = (run) => Date.parse(run.started_at ?? run.run_date ?? run.completed_at) || 0;
function groupedRuns(records) {
  const groups = new Map();
  for (const run of records) {
    if (!groups.has(run.run_id)) groups.set(run.run_id, []);
    groups.get(run.run_id).push(run);
  }
  return groups;
}
const hashParams = () => new URLSearchParams(location.hash.slice(1));
const attemptParams = (run) => new URLSearchParams({ run: run.run_id, attempt: run.attempt_id });
const commitHash = (value) => /^[0-9a-f]{7,40}$/i.test(value ?? '');
const compareCommits = (a, b) => commitHash(a) && commitHash(b) && a !== b ? `${REPOSITORY}/compare/${a}...${b}` : null;
function viewRoute(view, preset) {
  const params = hashParams();
  params.delete('run');
  params.delete('attempt');
  params.set('view', view);
  if (preset) params.set('preset', preset);
  return '#' + params;
}
function linkState(current) {
  const params = new URLSearchParams([...current].filter(([key]) => key === 'view' || Object.hasOwn(URL_CONTROLS, key)));
  if (!params.has('view')) params.set('view', activeView);
  return params.toString();
}
const route = (run, state = linkState(hashParams())) => `#${attemptParams(run)}&${state}`;
const readAttempt = (run, signal) => readView(`attempt?${new URLSearchParams({ run_id: run.run_id, attempt_id: run.attempt_id })}`, { signal });
function replaceHash(params) {
  history.replaceState(null, '', location.pathname + location.search + (params.size ? `#${params}` : ''));
}
function selectedFromHash() {
  const params = hashParams();
  const runId = params.get('run');
  if (!runId) return null;
  const attemptId = params.get('attempt');
  const matches = (run) => attemptId == null || run.attempt_id === attemptId;
  return runs.find((run) => run.run_id === runId && matches(run))
    ?? runs.find((run) => run.native_run_id === runId && matches(run));
}

function configuration(run) {
  const details = element('details', null, { id: 'attempt-configuration' });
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
    link('Hublot', `/hublot/?${query}`);
    if (run.diagnostics?.rollout_archive) {
      query.set('view', 'rollouts');
      link('Rollouts', `/hublot/?${query}`);
    }
  }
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
  const attempt = readAttempt(run, request.signal);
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
  if (!params.has('view') && params.has('run')) {
    params.set('view', 'runs');
    replaceHash(params);
  }
  const view = params.get('view') ?? (Object.entries(URL_CONTROLS).some(([key, [id]]) => params.has(key) && $(id).closest('#run-filters')) ? 'runs' : 'overview');
  activeView = ['presets', 'runs', 'compute'].includes(view) ? view : 'overview';
  document.body.dataset.view = activeView;
  if (comparisons && !['presets', 'runs'].includes(activeView)) setComparison(false);
  for (const button of document.querySelectorAll('[data-view]')) {
    if (button.tagName !== 'BUTTON') continue;
    if (button.dataset.view === activeView) button.setAttribute('aria-current', 'page');
    else button.removeAttribute('aria-current');
  }
  for (const [key, [id, defaultValue = '']] of Object.entries(URL_CONTROLS)) {
    const input = $(id), before = input.value;
    const value = params.get(key) ?? defaultValue;
    if (input.type === 'checkbox') { input.checked = value === '1'; continue; }
    input.value = value;
    if (input instanceof HTMLSelectElement && input.selectedIndex === -1) input.selectedIndex = 0;
    if (input.value !== before && (input.closest('#run-filters') || key === 'sort')) visibleLimit = PAGE_SIZE;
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
  const showTable = activeView === 'runs';
  const preset = $('progress-preset');
  $('progress-panel').hidden = !showPlots || !preset.length;
  $('runs-panel').hidden = !showTable;
  $('run-filters').hidden = !showTable;
  $('plot-options').hidden = activeView !== 'presets';
  if (showPlots && preset.length) {
    const requested = hashParams().get('preset');
    if ([...preset.options].some(({ value }) => value === requested)) preset.value = requested;
    renderPlots(histories.get(preset.value));
  }
  if (!showTable) return;

  const model = $('model-filter').value;
  const kind = $('kind-filter').value, status = $('status-filter').value, user = $('user-filter').value;
  const search = $('search-filter').value.trim().toLowerCase(), issue = $('issue-filter').value;
  const age = $('age-filter').value;
  const earliest = Date.now() - Number(age) * 86400000;
  const sortByStorage = $('run-sort').value === 'storage';
  const tableKey = [model, selectionVersion, visibleLimit, sortByStorage,
    kind, status, user, search, issue, age, age ? Math.floor(earliest / 60000) : null];
  if (sameValues(tableRendered, tableKey)) return;
  tableRendered = tableKey;
  const matching = runs.filter((run) => (!model || (model === CONTROL_MODELS ? controlModels.has(run.model) : run.model === model))
    && (!kind || runKind(run) === kind)
    && (!status || run.status === status) && (!user || run.user === user)
    && (!search || [run.label, series(run)].some((value) => value.toLowerCase().includes(search)))
    && (!issue || String(run.issue) === issue) && (!age || Date.parse(run.started_at) >= earliest));
  renderRows(matching, sortByStorage);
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
  const root = $('progress-charts');
  plotted.width = root.clientWidth;
  const key = [branch.value, axis, family, showBranches, detailed ? trend : null, plotted.width];
  let chart = charts.get(activeView);
  if (detailed && !trend) chart = charts.get('overview') ?? chart;
  if ((!detailed || trend || !chart) && !sameValues(chart?.key, key)) {
    const container = element('div', null, { class: 'progress-group' });
    for (const entry of charts.values()) entry.container.hidden = true;
    if (charts.has(activeView)) charts.get(activeView).container.replaceWith(container);
    else root.append(container);
    const state = linkState(params);
    const result = showProgress(container, history, controls.get(branch.value) ?? [], showBranches, (run) => route(run, state), axis, {
      family, trend: detailed ? trend : null, openVersion, controlBranch: branch.value,
      summary: !detailed || !trend,
    });
    chart = { key, container, ...result };
    charts.set(activeView, chart);
    $('version-detail').replaceChildren();
  }
  for (const entry of charts.values()) entry.container.hidden = entry !== chart;
  if (detailed) {
    const select = $('family-filter');
    if (!sameValues([...select.options].map((option) => option.value), ['', ...chart.families])) {
      select.replaceChildren(element('option', 'All tasks', { value: '' }),
        ...chart.families.map((value) => element('option', value, { value })));
    }
    select.value = chart.families.includes(family) ? family : '';
    select.parentElement.hidden = !chart.families.length;
    $('compare-plot').hidden = !chart.container.querySelector('svg a[href]');
    $('start-line').parentElement.hidden = !chart.container.querySelector('.start-line');
    $('control-band').parentElement.hidden = !chart.container.querySelector('.control-band');
    chart.container.classList.toggle('show-band', $('control-band').checked);
    chart.container.classList.toggle('show-initial', $('start-line').checked);
  }
  $('compute-caption').hidden = !computeAxis;
  $('control-legend').textContent = computeAxis ? 'Controls' : 'Comparable controls';
  for (const entry of $('progress-legend').children) entry.hidden = !chart.container.querySelector(`.${entry.dataset.series}`)
    || (entry.dataset.series === 'control-band' && !$('control-band').checked)
    || (entry.dataset.series === 'start-line' && !$('start-line').checked);
  const empty = $('progress-empty'), { hasMeasurements, missing } = chart;
  empty.hidden = hasMeasurements && !missing;
  empty.textContent = missing ? `${missing} attempt${missing === 1 ? '' : 's'} without recorded training H100-hours.`
    : 'No measurements for the selected preset and branches.';
}
function renderRows(matching, sortByStorage) {
  const storage = (run) => run.diagnostics?.storage_bytes ?? -1;
  const groups = groupedRuns(matching);
  const selected = [...groups.values()].map((attempts) => {
    const picked = selectedAttempts.get(attempts[0].run_id);
    return attempts.find((run) => run.attempt_id === picked) ?? (sortByStorage
      ? attempts.reduce((largest, run) => storage(run) > storage(largest) ? run : largest)
      : attempts[0]);
  });
  if (sortByStorage) selected.sort((a, b) => storage(b) - storage(a));
  const shown = selected.slice(0, visibleLimit);
  $('count').textContent = `${shown.length} of ${selected.length} runs · ${matching.length} recorded attempts`;
  $('show-more').hidden = shown.length === selected.length;
  $('compare-runs').hidden = !matching.length;
  $('runs-empty').hidden = !!matching.length;
  $('run-table').hidden = !matching.length;
  const hasIdle = selected.some((run) => idleShare(run.diagnostics?.inference_activity) != null);
  $('idle-heading').hidden = !hasIdle;
  $('attempts').replaceChildren(...shown.map((run) => {
    const tr = element('tr', null, { tabindex: '0', 'data-run-id': run.run_id });
    const open = () => { location.hash = route(run); };
    tr.onclick = (event) => { if (!event.target.closest('a, button, select')) open(); };
    tr.onkeydown = (event) => { if (event.target === tr && event.key === 'Enter') open(); };
    const name = element('td', null, { class: 'run-cell' });
    const heading = element('div', null, { class: 'run-title' });
    heading.append(element('a', series(run), { class: 'run-name', href: route(run), 'aria-label': `Details for ${run.label}` }),
      statusLabel(run), element('time', fmt.date(run.started_at ?? run.run_date ?? run.completed_at), { class: 'note' }));
    const settings = run.settings?.join(' · ');
    name.append(heading);
    if (settings) name.append(element('div', settings, { class: 'run-settings mono', title: settings }));
    const pick = element('button', 'Select', { class: 'compare-pick text-link', 'aria-label': `Compare ${run.label}` });
    pick.onclick = () => pickAttempt(run);
    const reason = failureReason(run);
    const links = attemptLinks(run);
    const history = groups.get(run.run_id);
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
    const report = run.gate_result;
    tr.append(name, element('td', run.model ?? 'Not recorded'), element('td', computeLabel(run.compute), { class: 'attempt-compute' }));
    tr.append(element('td', formatBytes(run.diagnostics?.storage_bytes), { class: 'num' }));
    if (hasIdle) {
      const value = idleShare(run.diagnostics?.inference_activity);
      tr.append(element('td', value == null ? '—' : fmt.pct(value), { class: 'num' }));
    }
    const gate = element('td', report ? null : run.is_control ? 'Control' : expectsGate(run) ? 'No gate report' : '—');
    if (report) {
      gate.append(statusLabel({ status: report.verdict.toLowerCase() }));
      if (report.objective) gate.append(element('span', report.objective, { class: 'note gate-objective' }));
    }
    tr.append(gate);
    return tr;
  }));
}
async function loadView(refreshHealth = false) {
  const view = activeView, number = generation, request = ++viewRequest;
  const stillCurrent = () => view === activeView && number === generation && request === viewRequest;
  const busy = (id, value) => { $(id).setAttribute('aria-busy', value); };
  try {
    if (view === 'overview' && (!$('control-health').childElementCount || refreshHealth)) {
      $('control-health').hidden = false;
      busy('control-health', true);
      const data = await fetchView('control-health');
      if (stillCurrent()) {
        showHealth($('control-health'), data, route, (model, preset) => viewRoute('presets', JSON.stringify([model, preset])));
      }
    } else if (view === 'compute' && !$('compute-panel').childElementCount) {
      $('compute-panel').hidden = false;
      busy('compute-panel', true);
      const data = await fetchView('compute');
      if (stillCurrent()) {
        showCompute($('compute-panel'), data);
      }
    } else if (view === 'presets' && plotted?.preset) {
      const preset = plotted.preset;
      const [model, name] = JSON.parse(preset);
      busy('progress-panel', !plotted.trend);
      $('plot-options').inert = !plotted.trend;
      const data = await fetchView('trend?' + new URLSearchParams({ model, preset: name }));
      if (stillCurrent() && plotted?.preset === preset && !plotted.trend) {
        const attempts = new Map(plotted.history.map((run) => [attemptKey(run), run]));
        plotted.trend = new Map();
        for (const [run_id, attempt_id, points, marker] of data) {
          const run = attempts.get(attemptKey({ run_id, attempt_id }));
          if (run) plotted.trend.set(run, { points, marker });
        }
        render();
      }
    }
  } catch (error) {
    if (stillCurrent()) { $('error').textContent = error.message; $('error').hidden = false; }
  } finally {
    const panel = { overview: 'control-health', presets: 'progress-panel', compute: 'compute-panel' }[view];
    if (panel && (stillCurrent() || view !== activeView)) busy(panel, false);
    if (view === 'presets' && stillCurrent()) $('plot-options').inert = false;
  }
}
function setComparison(active) {
  comparisons = active ? [] : null;
  document.body.classList.toggle('comparing', active);
  for (const button of document.querySelectorAll('[data-compare-action]')) button.setAttribute('aria-pressed', String(active));
  const picked = document.querySelector('.compare-pick[aria-pressed="true"]');
  if (picked) { picked.removeAttribute('aria-pressed'); picked.textContent = 'Select'; }
  $('compare-status').textContent = active ? 'Choose two attempts from the table or plot.' : '';
}
async function pickAttempt(run) {
  if (!comparisons || comparisons.some((picked) => attemptKey(run) === attemptKey(picked))) return;
  comparisons.push(run);
  if (comparisons.length === 1) {
    const button = document.activeElement?.closest('.compare-pick');
    if (button) { button.setAttribute('aria-pressed', 'true'); button.textContent = 'Selected'; }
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
    const [data, a, b] = await Promise.all([readView(`compare?${query}`), readAttempt(left), readAttempt(right)]);
    const records = [a, b];
    const matches = (attempt, snapshot) => snapshot && attempt.status === snapshot.status
      && attempt.completed_at === snapshot.completed_at && (!attempt.compute
        || ['accelerator', 'devices', 'reserved_gpu_hours', 'training_gpu_hours'].every((key) => attempt.compute[key] === snapshot.compute?.[key]));
    let snapshots = [left, right];
    if (pending === target.firstChild && dialog.open && records.some((attempt, index) => !matches(attempt, snapshots[index]))) {
      await refresh();
      snapshots = records.map((attempt) => runs.find((run) => attemptKey(run) === attemptKey(attempt)));
    }
    if (pending === target.firstChild && dialog.open) {
      const attempts = records.map((attempt, index) => ({ ...attempt,
        compute: matches(attempt, snapshots[index]) ? snapshots[index].compute : null }));
      showComparison(target, { ...data, attempts }, compareCommits);
    }
  } catch (error) {
    if (pending === target.firstChild) target.replaceChildren(element('p', error.message, { role: 'alert' }));
  }
}
async function refresh() {
  $('refresh').disabled = true; $('error').hidden = true;
  document.querySelector('main').setAttribute('aria-busy', 'true');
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
    const data = await response.json();
    runs = data.runs.map((run) => [attemptTime(run), run])
      .sort(([a, left], [b, right]) => b - a || right.attempt_id.localeCompare(left.attempt_id)).map(([, run]) => run);
    setGb200H100Equivalent(data.gb200_h100_equivalent);
    $('compute-caption').textContent = `1 GB200-hour = ${gb200H100Equivalent} H100-hours (peak BF16 ratio). Training time excludes evaluation, Iris startup and teardown.`;
    trackerEtag = etag;
    generation += 1;
    viewData.clear();
    plotted = null;
    tableRendered = null;
    for (const id of ['attempts', 'progress-charts', 'control-health', 'compute-panel']) $(id).replaceChildren();
    $('control-health').hidden = true;
    $('compute-panel').hidden = true;
    controlModels = new Set(runs.filter((run) => run.model && run.is_control && run.branch === 'main').map((run) => run.model));
    histories = new Map();
    const choices = new Map();
    for (const run of runs) {
      if (!run.series || !controlModels.has(run.model)) continue;
      const key = JSON.stringify([run.model, run.series]);
      if (!histories.has(key)) histories.set(key, []);
      histories.get(key).push(run);
      if (run.is_control || runKind(run) === 'gated') choices.set(key, `${run.model} · ${run.series}`);
    }
    $('progress-preset').replaceChildren(...[...choices].sort((a, b) => a[1].localeCompare(b[1]))
      .map(([value, label]) => element('option', label, { value })));
    $('model-filter').replaceChildren(element('option', 'Main control models', { value: CONTROL_MODELS }),
      element('option', 'All models', { value: '' }), ...[...controlModels].sort().map((model) => element('option', model, { value: model })));
    const users = [...new Set(runs.map((run) => run.user).filter(Boolean))].sort();
    $('user-filter').replaceChildren(element('option', 'All users', { value: '' }),
      ...users.map((value) => element('option', value, { value })));
    $('warnings').hidden = !(data.skipped_records?.length);
    $('warnings').textContent = (data.skipped_records ?? []).map((record) => `Skipped malformed record ${record.run_id}/${record.attempt_id}: ${record.error}`).join('\n');
    followHash();
  } catch (error) { $('error').textContent = error.message; $('error').hidden = false; }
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
$('progress-charts').onclick = (event) => {
  const href = event.target.closest('a')?.getAttribute('href');
  if (!comparisons || !href?.startsWith('#')) return;
  event.preventDefault();
  const params = new URLSearchParams(href.slice(1));
  const run = runs.find((row) => row.run_id === params.get('run') && row.attempt_id === params.get('attempt'));
  if (run) pickAttempt(run);
};
for (const [key, [id, defaultValue = '']] of Object.entries(URL_CONTROLS)) {
  const input = $(id);
  input.addEventListener(input.type === 'search' || input.type === 'number' ? 'input' : 'change', () => {
    const params = hashParams();
    const value = input.type === 'checkbox' ? input.checked ? '1' : '0' : input.value;
    if (value === defaultValue) params.delete(key);
    else params.set(key, value);
    if (key === 'preset') params.delete('family');
    replaceHash(params);
    if (input.closest('#run-filters') || key === 'sort') visibleLimit = PAGE_SIZE;
    render();
    loadView();
  });
}
$('clear-filters').onclick = () => {
  const params = hashParams();
  for (const [key, [id]] of Object.entries(URL_CONTROLS)) if ($(id).closest('#run-filters')) params.delete(key);
  replaceHash(params);
  followHash();
};
$('control-branch').onchange = render;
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
new ResizeObserver(([entry]) => {
  const width = Math.round(entry.contentRect.width);
  if (width && plotted && plotted.width !== width && ['overview', 'presets'].includes(activeView)) render();
}).observe($('progress-charts'));
themePreference();
chartTooltips($('chart-tip'));
refresh();
