/* Copyright The Marin Authors. SPDX-License-Identifier: Apache-2.0 */
// The dataset chip picker above the plot: chips carry the datasets the chart
// draws, the box typeaheads over every Available source, and the chart follows
// the chips live. This check drives the page's own dashboard.js through the
// element tree it builds.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import vm from 'node:vm';
import {createDocument, installGlobals} from './dom_harness.mjs';

const DIST = new URL('../dist/', import.meta.url);
const source = name => readFileSync(new URL(name, DIST), 'utf8');

function fixture() {
  const sources = [];
  for (let index = 0; index < 18; index += 1) {
    sources.push({
      id: `Org:dataset-${index}`,
      display_name: `Dataset ${String(index).padStart(2, '0')}`,
      origin: 'Org',
      status: 'Available',
      intended_use: index % 3 === 0 ? 'eval' : 'train',
      task_count: 1000 - index * 10,
      parent_source_id: null,
      duplicate_group: null,
      coverage: {top_area: {name: 'Code'}},
    });
  }
  sources.push({
    id: 'Org:child',
    display_name: 'Dataset child subset',
    origin: 'Org',
    status: 'Available',
    intended_use: 'eval',
    task_count: 5,
    parent_source_id: 'Org:dataset-0',
    duplicate_group: null,
    coverage: {top_area: {name: 'Code'}},
  });
  sources.push({
    id: 'Org:pending',
    display_name: 'Dataset pending',
    origin: 'Org',
    status: 'Pending',
    intended_use: null,
    task_count: null,
    parent_source_id: null,
    duplicate_group: null,
  });
  const available = sources.filter(row => row.status === 'Available');
  const topLevel = available.filter(row => !row.parent_source_id).length;
  const totalTasks = available.reduce((sum, row) => sum + row.task_count, 0);
  const trainTasks = available
    .filter(row => row.intended_use === 'train')
    .reduce((sum, row) => sum + row.task_count, 0);
  return {
    sources,
    counts: {Available: topLevel, Pending: 1, Excluded: 0, Deprecated: 0, Drifted: 0, Removed: 0},
    labels: {Available: {label: 'Available', meaning: 'Served'}, Pending: {label: 'Pending', meaning: 'Waiting'}},
    loadMeta: {created_at: '2026-12-26T00:00:00+00:00'},
    buildDate: '2026-12-26',
    history: {
      basis: 'atlas_v2_loads',
      releases: [{
        released_at: '2026-12-26T00:00:00+00:00',
        available_sources: topLevel,
        pending_sources: 1,
        excluded_sources: 0,
        drifted_sources: 0,
        train_tasks: trainTasks,
        eval_tasks: totalTasks - trainTasks,
        total_tasks: totalTasks,
      }],
      recent_changes: [],
      revision_histogram: [],
      first_available: [],
    },
  };
}

const document = createDocument(['dash-tiles', 'chart-switch', 'chart-options', 'chart-table-toggle', 'dataset-picker', 'chart']);
const {window} = installGlobals({document, path: '/v/67/'});
vm.runInThisContext(source('dashboard-metrics.js'));
window.AtlasDashboardMetrics = globalThis.AtlasDashboardMetrics;
vm.runInThisContext(`${source('common.js')}\n${source('dashboard.js')}`);
const Dashboard = window.AtlasDashboard;

const chartHost = document.getElementById('chart');
const payload = fixture();
Dashboard.readChart(new URLSearchParams());
Dashboard.render(payload);

const box = () => document.querySelector('#dataset-search');
const picker = () => document.querySelector('#dataset-picker');
const chips = () => document.querySelectorAll('.dataset-chip');
const chipNames = () => chips().map(chip => chip.children[0].textContent);
const suggestions = () => document.querySelectorAll('.dataset-suggestion');
const rows = () => chartHost.querySelectorAll('.bar-row').map(row => row.children[0].textContent);
const reset = () => document.querySelector('.dataset-reset').fire('click');
const empty = () => chartHost.querySelector('.chart-empty');

function type(text) {
  const input = box();
  input.value = text;
  input.fire('input');
}

function press(key) {
  box().fire('keydown', {key});
}

const POPULATION = ['Dataset 00', 'Dataset 01', 'Dataset 02', 'Dataset 03', 'Dataset 04', 'Dataset 05', 'Dataset 06',
  'Dataset 07', 'Dataset 08', 'Dataset 09', 'Dataset 10', 'Dataset 11', 'Dataset 12', 'Dataset 13', 'Dataset 14'];

const checks = [];
function check(name, fn) {
  try {
    fn();
    checks.push({name, ok: true});
  } catch (error) {
    checks.push({name, ok: false, error: error.message});
  }
}

check('the picker is visible above the plot and carries the top 15 datasets', () => {
  reset();
  assert.equal(picker().hidden, false, 'picker hidden on the source panel');
  assert.deepEqual(chipNames(), POPULATION);
  assert.deepEqual(rows(), POPULATION);
});

check('a chip is a focusable button with a remove label', () => {
  reset();
  for (const chip of chips()) {
    assert.equal(chip.tag, 'button', 'chip element');
    assert.match(chip.getAttribute('aria-label'), /^Remove .+ from the chart$/);
  }
});

check('clicking a chip removes that dataset from the chips and the plot', () => {
  reset();
  chips()[2].fire('click');
  assert.equal(chips().length, 14);
  assert.ok(!chipNames().includes('Dataset 02'), 'removed chip still rendered');
  assert.ok(!rows().includes('Dataset 02'), 'removed dataset still plotted');
  assert.deepEqual(rows(), chipNames(), 'plot rows and chips disagree');
});

check('Backspace on an empty input removes the last chip', () => {
  reset();
  press('Backspace');
  assert.equal(chips().length, 14);
  assert.ok(!chipNames().includes('Dataset 14'), 'last chip still rendered');
  assert.deepEqual(rows(), chipNames(), 'plot rows and chips disagree');
});

check('typing a display name suggests the dataset and Enter adds it', () => {
  reset();
  chips()[3].fire('click');
  type('Dataset 17');
  const names = suggestions().map(item => item.children[0].textContent);
  assert.deepEqual(names, ['Dataset 17']);
  press('Enter');
  assert.equal(box().value, '', 'input keeps the added query');
  assert.ok(chipNames().includes('Dataset 17'), 'added chip missing');
  assert.equal(chips().length, 15);
  assert.ok(rows().includes('Dataset 17'), 'added dataset not plotted');
  assert.equal(suggestions().length, 0, 'suggestions stayed open after adding');
});

check('the box also matches a source id', () => {
  reset();
  type('org:dataset-17');
  assert.deepEqual(suggestions().map(item => item.children[0].textContent), ['Dataset 17']);
  type('org:dataset-1');
  assert.ok(suggestions().length > 1, 'expected several id matches');
  assert.ok(suggestions().every(item => /^Dataset 1\d$/.test(item.children[0].textContent)), 'id match leaked another dataset');
});

check('ArrowDown moves the active suggestion and Enter adds it', () => {
  reset();
  type('Dataset 1');
  const first = suggestions()[0].children[0].textContent;
  press('ArrowDown');
  const active = suggestions().find(item => item.getAttribute('aria-selected') === 'true');
  assert.ok(active, 'no active suggestion');
  const chosen = active.children[0].textContent;
  assert.notEqual(chosen, first, 'ArrowDown did not move the active suggestion');
  press('Enter');
  assert.ok(chipNames().includes(chosen), `${chosen} was not added`);
  assert.ok(!rows().includes(first), 'the unchosen suggestion was added');
});

check('Escape closes the suggestions without adding a chip', () => {
  reset();
  type('Dataset 16');
  assert.equal(suggestions().length, 1);
  press('Escape');
  assert.equal(suggestions().length, 0, 'suggestions stayed open');
  assert.equal(chips().length, 15, 'Escape changed the selection');
  assert.equal(box().getAttribute('aria-expanded'), 'false');
});

check('the table view shows exactly the chipped datasets', () => {
  reset();
  chips()[0].fire('click');
  document.getElementById('chart-table-toggle').fire('click');
  const table = chartHost.querySelector('.chart-table');
  const body = table.children.find(child => child.tag === 'tbody');
  const labels = body.children.map(row => row.children[0].textContent);
  assert.deepEqual(labels, chipNames());
  assert.equal(labels.length, 14);
  document.getElementById('chart-table-toggle').fire('click');
});

check('Reset to top 15 restores the default chips after every chip is removed', () => {
  reset();
  while (chips().length) chips()[0].fire('click');
  assert.equal(chips().length, 0, 'chips remained');
  assert.ok(empty(), 'expected the empty-state paragraph');
  assert.equal(rows().length, 0);
  assert.equal(document.querySelector('.dataset-reset').textContent, 'Reset to top 15');
  reset();
  assert.deepEqual(chipNames(), POPULATION);
  assert.deepEqual(rows(), POPULATION);
});

check('the picker hides on the panels that do not plot datasets', () => {
  reset();
  for (const [chart, group] of [['use', null], ['history', null], ['status', null], ['population', 'origin']]) {
    const params = new URLSearchParams();
    params.set('chart', chart);
    if (group) params.set('group', group);
    Dashboard.readChart(params);
    Dashboard.render(payload);
    assert.equal(picker().hidden, true, `picker visible on ${chart}${group ? `/${group}` : ''}`);
  }
  Dashboard.readChart(new URLSearchParams());
  Dashboard.render(payload);
  assert.equal(picker().hidden, false, 'picker hidden on the population panel');
});

const failures = checks.filter(entry => !entry.ok);
process.stdout.write(`${JSON.stringify({checks}, null, 2)}\n`);
if (failures.length) process.exit(1);
