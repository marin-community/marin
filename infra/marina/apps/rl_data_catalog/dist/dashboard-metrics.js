/* Copyright The Marin Authors. SPDX-License-Identifier: Apache-2.0 */
// The landing dashboard's canonical arithmetic. Every tile, chart and table
// cell reads these functions so one definition of an Available source and of
// a committed task release drives the whole page. The module is dependency
// free and loads both in the browser (window.AtlasDashboardMetrics) and under
// Node, where the reconciliation test executes the same code.
(function (root, factory) {
  const api = factory();
  if (typeof module === 'object' && module.exports) module.exports = api;
  if (root) root.AtlasDashboardMetrics = api;
})(typeof globalThis !== 'undefined' ? globalThis : this, () => {
  const AVAILABLE = 'Available';
  const STATUS_ORDER = ['Available', 'Pending', 'Excluded', 'Deprecated', 'Drifted', 'Removed'];
  // A fresh page plots the largest committed task releases.
  const TOP_SOURCES = 15;

  const taskCount = row => Number(row.task_count) || 0;
  const isAvailable = row => row.status === AVAILABLE;
  const isTopLevel = row => !row.parent_source_id;

  function sourceMap(sources) {
    return new Map((sources || []).map(row => [row.id, row]));
  }

  function parentMap(sources) {
    const parents = new Map();
    for (const row of sources || []) {
      if (row.parent_source_id) parents.set(row.id, row.parent_source_id);
    }
    return parents;
  }

  // A subset child belongs to its nearest served Available ancestor. A parent
  // the payload does not carry promotes the child to its own canonical root,
  // so no admitted task can fall out of the totals.
  function rootOf(id, byId, parents) {
    let current = id;
    const seen = new Set();
    while (parents.has(current)) {
      if (seen.has(current)) return id;
      seen.add(current);
      const parent = parents.get(current);
      const parentRow = byId.get(parent);
      if (!parentRow || !isAvailable(parentRow)) return current;
      current = parent;
    }
    return current;
  }

  function canonicalSources(sources) {
    const byId = sourceMap(sources);
    const parents = parentMap(sources);
    return (sources || []).filter(row => isAvailable(row) && rootOf(row.id, byId, parents) === row.id);
  }

  // A committed task release exists only for an Available row. A Pending or
  // Excluded row's task_count is its pre-admission input population, which the
  // Retained examples column reports; it is never a committed release.
  function committedTasks(row) {
    return isAvailable(row) ? taskCount(row) : null;
  }

  // The committed task release of each served source is its own final_task_count.
  // A subset child's release is a separate catalog row, so the totals include it
  // beside its parent's release.
  function perSourceTasks(sources) {
    const own = new Map();
    for (const row of sources || []) {
      const tasks = committedTasks(row);
      if (tasks !== null) own.set(row.id, tasks);
    }
    return own;
  }

  function childTaskTotal(sources) {
    return (sources || [])
      .filter(row => isAvailable(row) && !isTopLevel(row))
      .reduce((sum, row) => sum + taskCount(row), 0);
  }

  function tasksFor(row, own) {
    return own.get(row.id) ?? taskCount(row);
  }

  function declaredUses(row) {
    const value = row.intended_use;
    return Array.isArray(value) ? value : value ? [value] : [];
  }

  // The catalog has two uses. A source or task that declares no training use
  // counts as Eval, so the tiles, charts, history and table split one task
  // total into Train and Eval with no third category to disagree about.
  const useOf = row => (declaredUses(row).includes('train') ? 'train' : 'eval');

  function childUseTotals(sources) {
    const totals = {train: 0, eval: 0};
    for (const row of sources || []) {
      if (!isAvailable(row) || isTopLevel(row)) continue;
      totals[useOf(row)] += taskCount(row);
    }
    return totals;
  }

  function taskTotals(sources) {
    const totals = {available: 0, train: 0, eval: 0, sources: 0};
    for (const row of canonicalSources(sources)) {
      totals.sources += 1;
    }
    for (const row of sources || []) {
      if (!isAvailable(row)) continue;
      const count = taskCount(row);
      totals.available += count;
      totals[useOf(row)] += count;
    }
    return totals;
  }

  function usePartition(sources) {
    const partition = {train: 0, eval: 0};
    for (const row of canonicalSources(sources)) partition[useOf(row)] += 1;
    return partition;
  }

  function groupTotal(rows) {
    return (rows || []).reduce((sum, row) => sum + (Number(row.total) || 0), 0);
  }

  function populationGroups(sources, groupBy, limit) {
    const own = perSourceTasks(sources);
    const groups = new Map();
    for (const row of canonicalSources(sources)) {
      const key = groupBy === 'origin'
        ? (row.origin || 'Unknown')
        : groupBy === 'domain'
          ? (row.coverage?.top_area?.name || 'No curriculum area')
          : (row.display_name || row.id);
      const entry = groups.get(key) || {label: key, train: 0, eval: 0, sources: 0};
      entry[useOf(row)] += tasksFor(row, own);
      entry.sources += 1;
      groups.set(key, entry);
    }
    const sorted = [...groups.values()]
      .map(entry => ({...entry, total: entry.train + entry.eval}))
      .filter(entry => entry.total > 0)
      .sort((a, b) => b.total - a.total);
    return {
      rows: sorted.slice(0, limit),
      rest: sorted.slice(limit),
      whole: sorted.reduce((sum, entry) => sum + entry.total, 0),
      // The child/subset rows are separate catalog rows a parent's bar does not
      // carry, so their committed tasks and use split travel beside the groups.
      childTasks: childTaskTotal(sources),
      childSources: (sources || []).filter(row => isAvailable(row) && !isTopLevel(row)).length,
      childByUse: childUseTotals(sources),
    };
  }

  // One row per dataset the plot can draw: a top-level Available source that
  // committed a task release, largest release first. The plot, its table view
  // and the chip picker all read this one list.
  function sourceChoices(sources) {
    const own = perSourceTasks(sources);
    return canonicalSources(sources)
      .map(row => {
        const tasks = tasksFor(row, own);
        const train = useOf(row) === 'train';
        const label = row.display_name || row.id;
        return {id: row.id, name: label, label, sources: 1, train: train ? tasks : 0, eval: train ? 0 : tasks, total: tasks};
      })
      .filter(choice => choice.total > 0)
      .sort((a, b) => b.total - a.total || (a.label < b.label ? -1 : a.label > b.label ? 1 : 0));
  }

  // The chips a freshly loaded page carries: the largest committed task releases.
  function defaultSourceIds(sources, limit = TOP_SOURCES) {
    return sourceChoices(sources).slice(0, limit).map(choice => choice.id);
  }

  // Exactly the chipped datasets, empty selection included, in task order.
  function selectedSourceChoices(sources, ids) {
    const wanted = new Set(ids || []);
    return sourceChoices(sources).filter(choice => wanted.has(choice.id));
  }

  function taskGroups(sources) {
    const totals = taskTotals(sources);
    return [
      {key: 'train', label: 'Train', value: totals.train, total: totals.train},
      {key: 'eval', label: 'Eval', value: totals.eval, total: totals.eval},
    ];
  }

  function statusCounts(payload) {
    const counts = payload.counts || {};
    return {...counts, Available: canonicalSources(payload.sources).length};
  }

  function tileValues(payload) {
    const sources = payload.sources || [];
    const counts = payload.counts || {};
    const totals = taskTotals(sources);
    const topLevel = sumsStatusCounts(counts, sources);
    return {
      sourcesAvailable: canonicalSources(sources).length,
      topLevelSources: topLevel,
      childSources: sources.filter(row => isAvailable(row) && !isTopLevel(row)).length,
      childTasks: childTaskTotal(sources),
      tasksAvailable: totals.available,
      trainTasks: totals.train,
      evalTasks: totals.eval,
      sourcesPending: Number(counts.Pending) || 0,
      sourcesExcluded: Number(counts.Excluded) || 0,
    };
  }

  function sumsStatusCounts(counts, sources) {
    const values = STATUS_ORDER.map(status => Number(counts[status]) || 0);
    const sum = values.reduce((total, value) => total + value, 0);
    if (sum > 0) return sum;
    return (sources || []).filter(isTopLevel).length;
  }

  // The table footer's accounting: top-level Available sources split into rows
  // it presents, duplicate-group members it folds, and rows a filter hid. The
  // child/subset rows are extra catalog rows; the renderer folds one only when
  // collapsed() groups it under a parent row, which needs a duplicate group, so
  // a child the table keeps as its own row is reported separately.
  function tableAccounting(sources, scopeSources = null) {
    const canonical = canonicalSources(sources);
    const canonicalIds = new Set(canonical.map(row => row.id));
    const scope = (scopeSources || canonical).filter(row => canonicalIds.has(row.id));
    const scopeIds = new Set(scope.map(row => row.id));
    // A duplicate member folds only when its canonical row is also in scope;
    // otherwise the table presents it as its own row.
    const foldedDuplicates = scope.filter(row => {
      const canonicalId = row.duplicate_group?.canonical_source_id;
      return canonicalId && canonicalId !== row.id && scopeIds.has(canonicalId);
    }).length;
    const scopeChildren = (sources || []).filter(row => {
      if (!isAvailable(row) || isTopLevel(row)) return false;
      if (scope.length === canonical.length) return true;
      const parentId = row.parent_source_id || row.duplicate_group?.canonical_source_id;
      return Boolean(parentId && scopeIds.has(parentId));
    });
    const folds = row => {
      const canonicalId = row.duplicate_group?.canonical_source_id;
      return Boolean(row.duplicate_group?.group_id && canonicalId && canonicalId !== row.id);
    };
    const foldedChildren = scopeChildren.filter(folds).length;
    return {
      totalCanonical: canonical.length,
      inScope: scope.length,
      presented: scope.length - foldedDuplicates,
      foldedDuplicates,
      foldedChildren,
      renderedChildren: scopeChildren.length - foldedChildren,
      hidden: canonical.length - scope.length,
    };
  }

  function reconcile(payload, options = {}) {
    const errors = [];
    const sources = payload.sources || [];
    const canonical = canonicalSources(sources);
    const totals = taskTotals(sources);
    const tiles = tileValues(payload);
    const counts = statusCounts(payload);

    const payloadCounts = Number(payload.counts?.Available);
    if (Number.isFinite(payloadCounts) && payloadCounts !== canonical.length) {
      errors.push(`payload counts.Available ${payloadCounts} != top-level Available sources ${canonical.length}`);
    }
    if (Number.isFinite(Number(counts.Available)) && counts.Available !== canonical.length) {
      errors.push(`Status tab Available bar ${counts.Available} != SOURCES AVAILABLE tile ${canonical.length}`);
    }
    const split = tiles.trainTasks + tiles.evalTasks;
    if (split !== tiles.tasksAvailable) {
      errors.push(`TASKS AVAILABLE ${tiles.tasksAvailable} != Train+Eval ${split}`);
    }
    const sourceChart = populationGroups(sources, 'source', Infinity);
    const chartTotal = sourceChart.whole + sourceChart.childTasks;
    if (chartTotal !== tiles.tasksAvailable) {
      errors.push(`Tasks-by-source chart ${chartTotal} != TASKS AVAILABLE tile ${tiles.tasksAvailable}`);
    }
    const useChart = groupTotal(taskGroups(sources));
    if (useChart !== tiles.tasksAvailable) {
      errors.push(`Train/eval chart ${useChart} != TASKS AVAILABLE tile ${tiles.tasksAvailable}`);
    }
    const accounting = tableAccounting(sources);
    if (accounting.presented + accounting.foldedDuplicates !== accounting.inScope) {
      errors.push('table footer: presented rows + folded duplicate members != top-level sources in scope');
    }
    if (accounting.inScope + accounting.hidden !== accounting.totalCanonical) {
      errors.push('table footer: in-scope sources + hidden sources != top-level Available sources');
    }
    if (accounting.foldedChildren + accounting.renderedChildren !== tiles.childSources) {
      errors.push(
        `table footer child/subset members ${accounting.foldedChildren} folded + ${accounting.renderedChildren} ` +
          `presented != SOURCES AVAILABLE child count ${tiles.childSources}`,
      );
    }

    const releases = payload.history?.releases || [];
    if (payload.history?.basis === 'atlas_v2_loads' && releases.length) {
      const last = releases[releases.length - 1];
      if (Number(last.available_sources) !== canonical.length) {
        errors.push(`release history Available ${last.available_sources} != tile ${canonical.length}`);
      }
      if (Number(last.total_tasks) !== tiles.tasksAvailable) {
        errors.push(`release history tasks ${last.total_tasks} != tile ${tiles.tasksAvailable}`);
      }
    }

    if (options.perSource) {
      const expected = perSourceTasks(sources);
      for (const [id, value] of Object.entries(options.perSource)) {
        if (expected.get(id) !== value) {
          errors.push(`table Tasks cell ${id}=${value} != chart tasks ${expected.get(id)}`);
        }
      }
    }
    return errors;
  }

  return {
    canonicalSources,
    committedTasks,
    defaultSourceIds,
    isAvailable,
    isTopLevel,
    perSourceTasks,
    populationGroups,
    reconcile,
    selectedSourceChoices,
    sourceChoices,
    statusCounts,
    tableAccounting,
    taskTotals,
    tileValues,
    useOf,
    usePartition,
  };
});
