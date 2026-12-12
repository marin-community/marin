import { attemptKey, chartTooltips, controlHistory, element, external, failureReason, fmt, formatBytes,
  deviation, h100Hours, idleShare, meter, metricDescriptor, phaseClass, PHASES, resultMetric, series, setGb200H100Equivalent,
  showProgress, statusLabel, themePreference } from './progress.js';
import { configurationTable, presetName, readView, showComparison, showHealth, showPreset, showWeekly } from './tracker_views.js';

const $ = (id) => document.getElementById(id);
const CONTROL_MODELS = 'control-models';
const REPOSITORY = 'https://github.com/marin-community/marin';
const PAGE_SIZE = 25;
const URL_CONTROLS = {
  model: ['model-filter', CONTROL_MODELS], kind: ['kind-filter'], status: ['status-filter'], user: ['user-filter'],
  q: ['search-filter'], issue: ['issue-filter'], within: ['age-filter'],
  p: ['progress-preset'], family: ['family-filter'],
  band: ['control-band', '0'], initial: ['start-line', '0'], branches: ['show-branches', '1'],
};
const RUN_COLUMNS = [
  ['result', 'Result', (run) => run.points?.[resultMetric(run)]?.[0],
    (value, run) => metricDescriptor(resultMetric(run) ?? '').format(value)],
  ['sd', 'vs controls (SD)', (run, trend) => trend?.get(attemptKey(run))?.points?.[resultMetric(run)]?.noise, fmt.number],
  ['seconds', 's / update', (run) => run.points?.trainer_seconds?.[0], fmt.number],
  ['training', 'Training H100-h', (run) => h100Hours(run.compute, run.compute?.training_gpu_hours), fmt.number],
  ['reserved', 'Reserved H100-h', (run) => h100Hours(run.compute, run.compute?.reserved_gpu_hours), fmt.number],
  ['idle', 'Idle %', (run) => idleShare(run.diagnostics?.inference_activity), fmt.pct, true],
  ['storage', 'Kept at completion', (run) => run.diagnostics?.storage_bytes, formatBytes],
];
let health = null;
let purposes = '';
let fleetResources;
let shownWeekly;
let runs = [], sortedRuns;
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
let histories;
let tableRendered;
let tableSelection;
let reachedPresetTable = false;
let selectionVersion = 0;
const sameValues = (left, right) => left?.length === right.length && left.every((value, index) => value === right[index]);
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
function groupedRuns(records) {
  const groups = new Map();
  for (const run of records) {
    if (!groups.has(run.run_id)) groups.set(run.run_id, []);
    groups.get(run.run_id).push(run);
  }
  return groups;
}
const hashParams = () => new URLSearchParams(location.hash.slice(1));
const presetKey = (model, preset) => [model, preset].map(encodeURIComponent).join('/');
const presetParts = (key) => key.split('/').map(decodeURIComponent);
const description = (model, preset) => health?.get(presetKey(model, preset))?.description;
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
const viewRoute = (view, preset = hashParams().get('p')) => '#' + changeRoute({ view, p: preset, run: null, attempt: null });
const route = (run, state = hashParams()) => `#${attemptParams(run)}&` + changeRoute({
  view: state.get('view') ?? activeView, run: null, attempt: null,
}, new URLSearchParams(state));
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
  return histories?.has(key) ? presetName(run.model, run.series, viewRoute('preset', key), description(run.model, run.series))
    : element('span', series(run));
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
  const miniEval = element('div');
  const comparison = known?.trend ? known : histories?.has(key) && presetFacts(key).catch((error) => ({ error }));
  const attempt = readAttempt(run, request.signal);
  const renderer = import('./details.js');
  void import('./mini_eval.js').then(({ loadMiniEval }) => loadMiniEval(run, miniEval, request.signal, attempt, comparison)).catch((error) => {
    if (!request.signal.aborted) miniEval.append(element('p', error.message, { role: 'alert' }));
  });
  try {
    const [record, { renderDetails }] = await Promise.all([attempt, renderer]);
    if (!request.signal.aborted) {
      const showMeasurements = renderDetails({ ...run, ...record }, details, miniEval);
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
    activeView = ['preset', 'runs'].includes(view) ? view : 'overview';
    reachedPresetTable = false;
    tableObserver.unobserve($('runs-panel'));
    if (activeView === 'preset') tableObserver.observe($('runs-panel'));
  }
  if (comparisons && !['preset', 'runs'].includes(activeView)) setComparison(false);
  for (const button of document.querySelectorAll('.tracker-nav button[data-view]')) {
    const current = button.dataset.view === activeView;
    if (current !== button.hasAttribute('aria-current')) button.ariaCurrent = current ? 'page' : null;
  }
  for (const [key, [id, defaultValue = '']] of Object.entries(URL_CONTROLS)) {
    const input = $(id), before = input.value;
    const value = params.get(key) ?? defaultValue;
    if (input.type === 'checkbox') { input.checked = value === '1'; continue; }
    if (key === 'p' && value && histories.has(value) && ![...input.options].some((option) => option.value === value))
      input.add(new Option(presetParts(value).join(' · '), value));
    if (input.value !== value) input.value = value;
    if (input instanceof HTMLSelectElement && input.selectedIndex === -1) input.selectedIndex = 0;
    if (input.value !== before && input.closest('#run-filters')) visibleLimit = PAGE_SIZE;
  }
  const run = selectedFromHash();
  if (run && selectedAttempts.get(run.run_id) !== run.attempt_id) {
    selectedAttempts.set(run.run_id, run.attempt_id);
    selectionVersion += 1;
  }
  render();
  loadView();
  if (oldCompute) $('weekly').scrollIntoView();
  if (run) showDetails(run);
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
    const hide = !panel.dataset.views.includes(activeView);
    if (panel.hidden !== hide) panel.hidden = hide;
  }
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

  const model = $('model-filter').value;
  const kind = $('kind-filter').value, status = $('status-filter').value, user = $('user-filter').value;
  const search = $('search-filter').value.trim().toLowerCase(), issue = $('issue-filter').value;
  const age = $('age-filter').value;
  const earliest = Date.now() - Number(age) * 86400000;
  const sort = hashParams().get('sort') ?? '';
  const trend = detailed ? plotted?.trend : null;
  const filterKey = detailed ? [preset, trend] : [model, kind, status, user, search, issue, age, age ? Math.floor(earliest / 60000) : null];
  const tableKey = [...filterKey, selectionVersion, visibleLimit, sort, purposes];
  if (sameValues(tableRendered, tableKey)) return;
  tableRendered = tableKey;
  if (!sameValues(tableSelection?.key, filterKey)) {
    const matching = detailed ? newestFirst(histories.get(preset) ?? []) : orderedRuns().filter((run) =>
      (!model || (model === CONTROL_MODELS ? controlModels.has(run.model) : run.model === model))
      && (!kind || runKind(run) === kind) && (!status || run.status === status) && (!user || run.user === user)
      && (!search || [run.label, series(run)].some((value) => value.toLowerCase().includes(search)))
      && (!issue || String(run.issue) === issue) && (!age || Date.parse(run.started_at) >= earliest));
    tableSelection = { key: filterKey, matching, groups: groupedRuns(matching) };
  }
  renderRows(tableSelection, sort, trend);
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
    $('control-branch-label').hidden = branches.length === 1;
    plotted = { history, preset, controls, charts: new Map() };
    root.replaceChildren();
  }
  const { controls, charts, trend, resources } = plotted;
  const detailed = activeView === 'preset', showAll = params.get('all') === '1';
  const axis = params.get('axis') === 'date' ? 'date' : 'order', hours = params.get('hours') === 'training' ? 'training' : 'reserved';
  const family = detailed ? params.get('family') ?? '' : '', showBranches = $('show-branches').checked;
  const healthRow = health?.get(preset), heading = [detailed, healthRow, resources];
  if (!sameValues(plotted.heading, heading)) {
    plotted.heading = heading;
    if (detailed) showPreset($('preset-heading'), model, name, healthRow, resources);
    else $('preset-link').replaceChildren(presetName(model, name, viewRoute('preset', preset), healthRow?.description));
  }
  for (const [key, value] of Object.entries({ axis, hours }))
    document.querySelectorAll(`[data-${key}]`).forEach((button) => { button.ariaPressed = String(button.dataset[key] === value); });
  const selected = controls.get(branch.value) ?? [], href = (run) => route(run, params);
  const options = { family, trend: detailed ? trend : null, openVersion, controlBranch: branch.value, showAll,
    summary: !detailed || !trend, pick: (run) => { if (comparisons) void pickAttempt(run); else location.hash = route(run); } };
  plotted.width = root.clientWidth;
  const key = [branch.value, family, showBranches, options.trend, plotted.width, showAll];
  function draw(id, coordinate, container) {
    const cacheKey = [...key, coordinate], cached = charts.get(id);
    if (sameValues(cached?.key, cacheKey)) return cached;
    if (id !== 'scatter') {
      container = element('div', null, { class: 'progress-group' });
      if (cached) cached.container.replaceWith(container);
      else root.append(container);
      $('version-detail').replaceChildren();
    }
    const plot = { key: cacheKey, container, ...showProgress(container, history, selected, showBranches, href, coordinate, options) };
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
function renderRows(selection, sort, trend) {
  const { matching, groups } = selection;
  const ascending = sort.endsWith('-asc'), sortKey = sort.replace(/-asc$/, '');
  const columns = RUN_COLUMNS.filter(([key]) => key !== 'sd' || activeView === 'preset');
  if (!selection.values) {
    selection.results = new Map(matching.map((run) => [run, resultMetric(run) ?? '']));
    selection.maxResult = new Map();
    const maxima = columns.map(() => null);
    selection.values = new Map(matching.map((run) => [run, columns.map(([key, , value], index) => {
      const measured = value(run, trend);
      if (Number.isFinite(measured)) {
        if (key === 'result') {
          const metric = selection.results.get(run);
          selection.maxResult.set(metric, Math.max(selection.maxResult.get(metric) ?? 0, Math.abs(measured)));
        } else maxima[index] = Math.max(maxima[index] ?? 0, Math.abs(measured));
      }
      return measured;
    })]));
    selection.metrics = columns.map(([key, label, , format, optional], index) => ({ key, label, format, index, max: maxima[index], optional }))
      .filter(({ optional, max }) => !optional || max != null);
  }
  const metrics = selection.metrics, index = columns.findIndex(([key]) => key === sortKey);
  const score = (run) => selection.values.get(run)[index] ?? -Infinity;
  const selected = [...groups.values()].map((attempts) => {
    const picked = selectedAttempts.get(attempts[0].run_id);
    return (picked && attempts.find((run) => run.attempt_id === picked))
      || (index < 0 ? attempts[0] : attempts.reduce((largest, run) => score(run) > score(largest) ? run : largest));
  });
  if (index >= 0) selected.sort((a, b) => {
    const left = score(a), right = score(b);
    if (left === -Infinity || right === -Infinity) return Number(left === -Infinity) - Number(right === -Infinity);
    if (sortKey === 'result' && selection.maxResult.size > 1) {
      const first = selection.results.get(a), second = selection.results.get(b);
      if (first !== second) return first < second ? -1 : 1;
    }
    return (ascending ? 1 : -1) * (left - right);
  });
  const headings = $('run-columns'), existing = [...headings.querySelectorAll('[data-column]')];
  if (!sameValues(existing.map((head) => head.dataset.column), metrics.map(({ key }) => key))) {
    existing.forEach((head) => head.remove());
    for (const {key, label} of metrics) {
      const header = element('th', null, { class: 'num', 'data-column': key });
      const button = element('button', label, { class: 'text-link' });
      button.onclick = () => {
        visibleLimit = PAGE_SIZE;
        updateRoute({ sort: hashParams().get('sort') === key ? key + '-asc' : key });
      };
      header.append(button);
      headings.append(header);
    }
  }
  for (const head of headings.querySelectorAll('[data-column]')) {
    if (head.dataset.column === sortKey) head.setAttribute('aria-sort', ascending ? 'ascending' : 'descending');
    else head.removeAttribute('aria-sort');
  }
  const shown = selected.slice(0, visibleLimit);
  $('count').textContent = `${shown.length} of ${selected.length} runs · ${matching.length} recorded attempts`;
  $('show-more').hidden = shown.length === selected.length;
  $('compare-runs').hidden = !matching.length;
  $('runs-empty').hidden = !!matching.length;
  $('run-table').hidden = !matching.length;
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
    const pick = element('button', 'Select', { class: 'compare-pick text-link', 'aria-label': `Compare ${run.label}`,
      'data-attempt-key': attemptKey(run) });
    indicatePick(pick);
    pick.onclick = () => pickAttempt(run);
    heading.append(element('span', [run.user, run.branch].filter(Boolean).join(' · '), { class: 'note' }));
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
    const preset = element('td');
    preset.append(runPreset(run));
    if (run.compute) preset.append(element('div', `${run.compute.devices}×${run.compute.accelerator}`, { class: 'note' }));
    tr.append(name, preset, ...metrics.map(({ key, max, index, format }) => {
      const measured = selection.values.get(run)[index];
      const cell = element('td', null, { class: 'num' });
      const metric = selection.results.get(run);
      if (!Number.isFinite(measured)) cell.textContent = '—';
      else cell.append(key === 'sd' ? deviation(measured, metricDescriptor(metric).lowerIsBetter)
        : meter(measured, key === 'result' ? selection.maxResult.get(metric) : max, format(measured, run),
          run.status === 'failed' && ['reserved', 'storage'].includes(key)));
      if (key === 'result') {
        if (selection.maxResult.size > 1 && Number.isFinite(measured)) cell.append(element('span', metricDescriptor(metric).label, { class: 'note' }));
        if (run.gate_result) {
          cell.append(statusLabel({ status: run.gate_result.verdict.toLowerCase() }));
          if (run.gate_result.objective) cell.append(element('span', run.gate_result.objective, { class: 'note gate-objective' }));
        } else if (run.is_control || expectsGate(run)) cell.append(element('span', run.is_control ? 'Control' : 'No gate report', { class: 'note' }));
      }
      return cell;
    }));
    return tr;
  }));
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

function presetFacts(preset) {
  const [model, name] = presetParts(preset);
  return fetchView('trend?' + new URLSearchParams({ model, preset: name }), ({ trend, resources }) => ({
    trend: new Map(trend.map(([run_id, attempt_id, points, marker]) => [attemptKey({ run_id, attempt_id }), { points, marker }])),
    resources: resources ?? {},
  }));
}

async function loadView() {
  if (!viewData.has('control-health')) {
    const pending = fetchView('control-health');
    void pending.then((data) => {
      if (viewData.get('control-health') !== pending) return;
      health = new Map(data.map((row) => [presetKey(row.model, row.preset), row]));
      purposes = JSON.stringify(data.filter((row) => row.description).map((row) => [row.model, row.preset, row.description]));
      showHealth($('control-health'), data, route, (model, preset) => viewRoute('preset', presetKey(model, preset)));
      $('control-health').ariaBusy = 'false';
      if (detailRun) $('detail-preset').replaceChildren(runPreset(detailRun));
      render();
    }).catch(showError);
  }
  const chart = plotted, panel = $('progress-panel');
  const pending = activeView === 'preset' && chart && !chart.trend;
  panel.ariaBusy = String(Boolean(pending));
  $('plot-options').inert = Boolean(pending);
  if (!pending) return;

  try {
    const facts = await presetFacts(chart.preset);
    if (chart !== plotted || chart.trend) return;
    Object.assign(chart, facts);
    if (activeView === 'preset') render();
  } catch (error) {
    if (chart === plotted && activeView === 'preset') showError(error);
  } finally {
    if (chart === plotted && activeView === 'preset') {
      panel.ariaBusy = 'false';
      $('plot-options').inert = false;
    }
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
    const [data, ...attempts] = await Promise.all([readSettings(left, right), readAttempt(left), readAttempt(right)]);
    if (pending === target.firstChild && dialog.open) showComparison(target, { ...data, attempts }, compareCommits);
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
      void loadView();
      return;
    }
    if (!response.ok) throw new Error(`Could not load runs (${response.status}).`);
    const etag = response.headers.get('ETag');
    if (etag && etag === trackerEtag) return;
    const data = await response.json();
    runs = data.runs;
    sortedRuns = undefined;
    setGb200H100Equivalent(data.gb200_h100_equivalent);
    trackerEtag = etag;
    generation += 1;
    viewData.clear();
    health = null;
    fleetResources = shownWeekly = null;
    plotted = null;
    tableRendered = tableSelection = null;
    controlModels = new Set(runs.filter((run) => run.model && run.is_control && run.branch === 'main').map((run) => run.model));
    histories = new Map();
    const choices = new Map();
    for (const run of runs) {
      if (!run.series || !run.model) continue;
      const key = presetKey(run.model, run.series);
      if (!histories.has(key)) histories.set(key, []);
      histories.get(key).push(run);
      if (controlModels.has(run.model) && (run.is_control || runKind(run) === 'gated')) choices.set(key, `${run.model} · ${run.series}`);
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
    updateRoute({ [key]: value === defaultValue ? null : value, ...(key === 'p' && { family: null }) });
  });
}
$('clear-filters').onclick = () => updateRoute(Object.fromEntries(Object.entries(URL_CONTROLS)
  .filter(([, [id]]) => $(id).closest('#run-filters')).map(([key]) => [key, null])));
$('control-branch').onchange = render;
function closeDetails() {
  replaceHash(changeRoute({ run: null, attempt: null }));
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
  const width = entry.target.clientWidth;
  if (width && plotted && plotted.width !== width && activeView !== 'runs') requestAnimationFrame(render);
}).observe($('progress-charts'));
for (const phase of [...PHASES, 'unattributed'])
  $('progress-legend').append(element('span', phase, { class: phaseClass(phase), 'data-series': phaseClass(phase), hidden: '' }));
themePreference();
chartTooltips($('chart-tip'));
refresh();
