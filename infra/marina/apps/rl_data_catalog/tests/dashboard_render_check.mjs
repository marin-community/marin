/* Copyright The Marin Authors. SPDX-License-Identifier: Apache-2.0 */
// The landing page renders tiles and one chart panel. This check renders every
// panel through the page's own dashboard.js and fails if a tile or panel grows
// a second line of text behind its number: no subtitle, caption, note or
// summary prose is allowed. The population plot draws the selected datasets and
// never a remainder ("Other") or child/subset row.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import vm from 'node:vm';
import {createDocument, installGlobals} from './dom_harness.mjs';

const DIST = new URL('../dist/', import.meta.url);
const source = name => readFileSync(new URL(name, DIST), 'utf8');

function fixture() {
  const sources = [];
  for (let index = 0; index < 20; index += 1) {
    sources.push({
      id: `Org:source-${index}`,
      display_name: `Org · A very long source name that the table ellipsizes ${index}`,
      origin: index < 12 ? 'Org' : 'Other',
      status: 'Available',
      intended_use: index % 3 === 0 ? 'eval' : index % 3 === 1 ? 'train' : null,
      task_count: 1000 + index,
      parent_source_id: null,
      duplicate_group: null,
      coverage: {top_area: {name: index % 2 ? 'Mathematics' : 'Code'}},
    });
  }
  sources.push({
    id: 'Org:child',
    display_name: 'Org · child subset',
    origin: 'Org',
    status: 'Available',
    intended_use: 'eval',
    task_count: 40,
    parent_source_id: 'Org:source-0',
    duplicate_group: null,
    coverage: {top_area: {name: 'Code'}},
  });
  sources.push({
    id: 'Org:pending',
    display_name: 'Org · pending source',
    origin: 'Org',
    status: 'Pending',
    intended_use: null,
    task_count: null,
    parent_source_id: null,
    duplicate_group: null,
  });
  const available = sources.filter(source => source.status === 'Available');
  const totalTasks = available.reduce((sum, source) => sum + source.task_count, 0);
  const trainTasks = available
    .filter(source => source.intended_use === 'train')
    .reduce((sum, source) => sum + source.task_count, 0);
  const releases = [0, 1, 2].map(index => ({
    released_at: `2026-12-0${index + 1}T00:00:00+00:00`,
    available_sources: 20,
    pending_sources: 1,
    excluded_sources: 0,
    drifted_sources: index === 1 ? 2 : 0,
    train_tasks: trainTasks,
    eval_tasks: totalTasks - trainTasks,
    total_tasks: totalTasks,
    drift_reason: index === 1 ? 'upstream moved' : null,
    drift_detected_at: index === 1 ? '2026-12-02T06:00:00+00:00' : null,
  }));
  return {
    sources,
    counts: {Available: 20, Pending: 1, Excluded: 0, Deprecated: 0, Drifted: 0, Removed: 0},
    labels: {Available: {label: 'Available', meaning: 'Served'}, Pending: {label: 'Pending', meaning: 'Waiting'}},
    loadMeta: {created_at: '2026-12-26T00:00:00+00:00'},
    buildDate: '2026-12-26',
    history: {
      basis: 'atlas_v2_loads',
      releases,
      recent_changes: [{source_id: 'Org:source-0', released_at: '2026-12-03T00:00:00+00:00', change: 'Tasks 1 → 2'}],
      revision_histogram: [{revisions: 1, sources: 3}, {revisions: 2, sources: 1}],
      first_available: [],
    },
  };
}

const document = createDocument(['dash-tiles', 'chart-switch', 'chart-options', 'chart-table-toggle', 'dataset-picker', 'chart']);
const {window} = installGlobals({document, path: '/v/66/'});
vm.runInThisContext(source('dashboard-metrics.js'));
window.AtlasDashboardMetrics = globalThis.AtlasDashboardMetrics;
vm.runInThisContext(`${source('common.js')}\n${source('dashboard.js')}`);
const Dashboard = window.AtlasDashboard;

const checks = [];
function check(name, fn) {
  try {
    fn();
    checks.push({name, ok: true});
  } catch (error) {
    checks.push({name, ok: false, error: error.message});
  }
}

const tileHost = document.getElementById('dash-tiles');
const chartHost = document.getElementById('chart');
const payload = fixture();

function renderPanel(chart, group) {
  const params = new URLSearchParams();
  if (chart !== 'population') params.set('chart', chart);
  if (group && group !== 'source') params.set('group', group);
  Dashboard.readChart(params);
  Dashboard.render(payload);
}

function descendants(host) {
  return host.querySelectorAll('*');
}

function assertNoSecondaryText(where) {
  for (const element of descendants(chartHost)) {
    const classes = element.className.split(/\s+/).filter(Boolean);
    assert.ok(!classes.includes('chart-note'), `${where}: chart note element rendered`);
    assert.ok(!classes.includes('bars-summary'), `${where}: bar summary prose rendered`);
    assert.ok(!classes.includes('tile-note'), `${where}: tile note rendered`);
    if (element.tag === 'p') {
      assert.equal(element.className, 'chart-empty', `${where}: caption paragraph "${element.textContent}"`);
    }
  }
  for (const group of chartHost.querySelectorAll('section.bar-group')) {
    assert.equal(group.children.length, 2, `${where}: bar group carries more than its title and bars`);
    assert.equal(group.children[0].tag, 'h3', `${where}: bar group opens with a title`);
  }
  for (const row of chartHost.querySelectorAll('.bar-row')) {
    assert.equal(row.children.length, 3, `${where}: bar row carries extra text`);
    assert.equal(row.children[0].className, 'bar-label', `${where}: bar row label`);
    assert.equal(row.children[2].className, 'bar-value', `${where}: bar row value`);
  }
}

function assertTiles() {
  const tiles = tileHost.children;
  assert.ok(tiles.length >= 6, `expected the KPI tiles, found ${tiles.length}`);
  for (const tile of tiles) {
    assert.equal(tile.children.length, 2, `tile "${tile.textContent}" carries a second line`);
    assert.equal(tile.children[0].className, 'tile-label', 'tile label');
    assert.equal(tile.children[1].className, 'tile-value', 'tile value');
    assert.equal(tile.children[1].tag, 'strong', 'tile value element');
    assert.ok(!/declared use/i.test(tile.textContent), `tile "${tile.textContent}" names a third use`);
  }
  const labels = tiles.map(tile => tile.children[0].textContent);
  assert.deepEqual(labels.filter(label => label === 'TRAIN TASKS' || label === 'EVAL TASKS').length, 2);
}

check('the KPI tiles state a label and a number only', () => {
  renderPanel('population');
  assertTiles();
});

for (const [chart, group] of [['population', 'source'], ['population', 'origin'], ['population', 'domain'],
  ['use', null], ['history', null], ['revisions', null], ['origins', null], ['status', null]]) {
  check(`${chart}${group ? ` by ${group}` : ''} renders no subtitle, caption or prose`, () => {
    renderPanel(chart, group);
    assertTiles();
    assertNoSecondaryText(`${chart}${group ? `/${group}` : ''}`);
  });
}

check('the plot draws the top 15 datasets and no Other or child/subset row', () => {
  renderPanel('population', 'source');
  const labels = chartHost.querySelectorAll('.bar-row').map(row => row.children[0].textContent);
  assert.equal(labels.length, 15, `expected the top 15 rows, found ${labels.length}`);
  for (const label of labels) {
    assert.ok(!/^Other \(/.test(label), `Other row "${label}" rendered`);
    assert.ok(!/^Child\/subset sources \(/.test(label), `child/subset row "${label}" rendered`);
  }
});

check('the table view draws those rows and no Other or child/subset row', () => {
  renderPanel('population', 'source');
  const toggle = document.getElementById('chart-table-toggle');
  toggle.fire('click');
  const table = chartHost.querySelector('.chart-table');
  const body = table.children.find(child => child.tag === 'tbody');
  const labels = body.children.map(row => row.children[0].textContent);
  assert.equal(labels.length, 15, `expected the top 15 rows, found ${labels.length}`);
  for (const label of labels) {
    assert.ok(!/^Other \(/.test(label), `Other table row "${label}" rendered`);
    assert.ok(!/^Child\/subset sources \(/.test(label), `child/subset table row "${label}" rendered`);
  }
  toggle.fire('click');
});

check('the Train / eval panel carries exactly the two uses', () => {
  renderPanel('use');
  const rows = chartHost.querySelectorAll('section.bar-group')[0].querySelectorAll('.bar-row');
  assert.deepEqual(rows.map(row => row.children[0].textContent), ['Train', 'Eval']);
});

check('the history legend names Train and Eval only', () => {
  renderPanel('history');
  const legend = chartHost.querySelector('.chart-legend').children.map(item => item.children[1].textContent);
  assert.deepEqual(legend, ['Train tasks', 'Eval tasks', 'Available sources']);
});

const failures = checks.filter(entry => !entry.ok);
process.stdout.write(`${JSON.stringify({checks}, null, 2)}\n`);
if (failures.length) process.exit(1);
