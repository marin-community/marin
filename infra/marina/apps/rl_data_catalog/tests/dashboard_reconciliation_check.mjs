/* Copyright The Marin Authors. SPDX-License-Identifier: Apache-2.0 */
// The landing page's tiles, charts and table read dashboard-metrics.js. This
// check fails when a tile disagrees with its chart or the table totals, and it
// runs the same module the browser loads.
import assert from 'node:assert/strict';
import metrics from '../dist/dashboard-metrics.js';

function fixture() {
  return {
    counts: {Available: 3, Pending: 1, Excluded: 0, Deprecated: 0, Drifted: 0, Removed: 0},
    sources: [
      {
        id: 'Org:parent', display_name: 'Parent', origin: 'Org', status: 'Available',
        intended_use: 'train', task_count: 120, parent_source_id: null, duplicate_group: null,
      },
      {
        id: 'Org:child', display_name: 'Child', origin: 'Org', status: 'Available',
        intended_use: 'train', task_count: 20, parent_source_id: 'Org:parent',
        duplicate_group: {group_id: 'g-child', canonical_source_id: 'Org:parent'},
      },
      {
        id: 'Org:eval', display_name: 'Eval', origin: 'Org', status: 'Available',
        intended_use: 'eval', task_count: 30, parent_source_id: null, duplicate_group: null,
      },
      {
        id: 'Other:duplicate', display_name: 'Duplicate', origin: 'Other', status: 'Available',
        intended_use: 'train', task_count: 5, parent_source_id: null,
        duplicate_group: {group_id: 'g-dup', canonical_source_id: 'Org:eval'},
      },
      {
        id: 'Org:pending', display_name: 'Pending', origin: 'Org', status: 'Pending',
        intended_use: 'train', task_count: null, parent_source_id: null, duplicate_group: null,
      },
    ],
    history: {
      basis: 'atlas_v2_loads',
      releases: [{available_sources: 3, total_tasks: 175}],
    },
  };
}

const checks = [];
function check(name, fn) {
  try {
    fn();
    checks.push({name, ok: true});
  } catch (error) {
    checks.push({name, ok: false, error: error.message});
  }
}

check('one top-level Available source definition', () => {
  const canonical = metrics.canonicalSources(fixture().sources).map(row => row.id).sort();
  assert.deepEqual(canonical, ['Org:eval', 'Org:parent', 'Other:duplicate']);
});

check('child task release folds into its top-level parent', () => {
  const totals = metrics.taskTotals(fixture().sources);
  assert.equal(totals.available, 175);
  assert.equal(totals.train, 145);
  assert.equal(totals.eval, 30);
  assert.equal(totals.sources, 3);
});

check('a source that declares no use counts as Eval', () => {
  const payload = fixture();
  payload.sources.push({
    id: 'Org:undeclared', display_name: 'Undeclared', origin: 'Org', status: 'Available',
    intended_use: null, task_count: 60, parent_source_id: null, duplicate_group: null,
  });
  payload.counts = {...payload.counts, Available: 4};
  payload.history = {basis: 'atlas_v2_loads', releases: [{available_sources: 4, total_tasks: 235}]};
  const totals = metrics.taskTotals(payload.sources);
  assert.equal(totals.train, 145);
  assert.equal(totals.eval, 90);
  assert.equal(totals.train + totals.eval, totals.available);
  assert.deepEqual(metrics.usePartition(payload.sources), {train: 2, eval: 2});
  assert.deepEqual(metrics.reconcile(payload), []);
});

check('tiles, charts, status bar and history reconcile', () => {
  assert.deepEqual(metrics.reconcile(fixture()), []);
});

check('Status tab Available bar equals the tile', () => {
  const payload = fixture();
  assert.equal(metrics.statusCounts(payload).Available, metrics.tileValues(payload).sourcesAvailable);
});

check('table footer accounting closes', () => {
  const accounting = metrics.tableAccounting(fixture().sources);
  assert.equal(accounting.totalCanonical, 3);
  assert.equal(accounting.inScope, 3);
  assert.equal(accounting.presented, 2);
  assert.equal(accounting.foldedDuplicates, 1);
  assert.equal(accounting.foldedChildren, 1);
  assert.equal(accounting.presented + accounting.foldedDuplicates, accounting.inScope);
  assert.equal(accounting.inScope + accounting.hidden, accounting.totalCanonical);
});

check('table footer folded children equals SOURCES AVAILABLE child count even without duplicate_group', () => {
  const payload = fixture();
  payload.sources.push({
    id: 'Org:child-no-dup', display_name: 'Child No Dup', origin: 'Org', status: 'Available',
    intended_use: 'train', task_count: 10, parent_source_id: 'Org:parent', duplicate_group: null,
  });
  payload.history = {basis: 'atlas_v2_loads', releases: [{available_sources: 3, total_tasks: 185}]};
  const tiles = metrics.tileValues(payload);
  const accounting = metrics.tableAccounting(payload.sources);
  assert.equal(tiles.childSources, 2);
  assert.equal(accounting.foldedChildren, 2);
  assert.deepEqual(metrics.reconcile(payload), []);
});

check('an orphan child keeps its tasks in the totals', () => {
  const sources = [{
    id: 'Lost:child', status: 'Available', intended_use: 'train', task_count: 70,
    parent_source_id: 'Lost:missing',
  }];
  assert.deepEqual(metrics.canonicalSources(sources).map(row => row.id), ['Lost:child']);
  assert.equal(metrics.taskTotals(sources).available, 70);
});

check('a stale counts.Available fails reconciliation', () => {
  const payload = fixture();
  payload.counts = {...payload.counts, Available: 4};
  const errors = metrics.reconcile(payload);
  assert.ok(errors.some(error => error.includes('payload counts.Available 4')), errors.join(' | '));
});

check('a history that disagrees with the tile fails reconciliation', () => {
  const payload = fixture();
  payload.history = {basis: 'atlas_v2_loads', releases: [{available_sources: 3, total_tasks: 999}]};
  const errors = metrics.reconcile(payload);
  assert.ok(errors.some(error => error.includes('release history tasks 999')), errors.join(' | '));
});

check('a table Tasks cell that disagrees with the chart fails reconciliation', () => {
  const errors = metrics.reconcile(fixture(), {perSource: {'Org:parent': 999}});
  assert.ok(errors.some(error => error.includes('table Tasks cell Org:parent=999')), errors.join(' | '));
});

const failures = checks.filter(entry => !entry.ok);
process.stdout.write(`${JSON.stringify({checks}, null, 2)}\n`);
if (failures.length) process.exit(1);
