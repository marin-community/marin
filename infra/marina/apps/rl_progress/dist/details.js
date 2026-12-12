import { comparison, element, failureReason, fmt, formatBytes, idleShare, invariant, series, statusLabel, table } from './progress.js';

const noiseUnits = (row) => Number.isFinite(row.delta) && row.sd > 0
  ? ` · ${fmt.number((row.higher_is_better === false ? -1 : 1) * row.delta / row.sd)} control SD` : '';

function addField(list, title, value, mono = false) {
  const cell = element('dd', value instanceof Node ? null : value ?? 'Not recorded', mono ? { class: 'mono' } : {});
  if (value instanceof Node) cell.append(value);
  list.append(element('dt', title), cell);
}

function ranges(values) {
  const runs = [];
  for (const value of values ?? []) {
    const last = runs.at(-1);
    if (last && value === last[1] + 1) last[1] = value;
    else runs.push([value, value]);
  }
  return runs.map(([first, last]) => first === last ? String(first) : `${first}–${last}`).join(', ') || null;
}
export function renderDetails(run, body) {
  body.replaceChildren();
  const idle = idleShare(run.diagnostics?.inference_activity);
  const groups = {
    Identity: [['Model', run.model], ['Preset', series(run)], ['Preset version', run.preset_version, true],
      ['Base version', run.base_preset_version, true], ['Main base', run.base_commit, true], ['User', run.user],
      ['Branch', run.branch], ['Commit', run.commit, true], ['Uncommitted changes', run.dirty == null ? null : run.dirty ? 'Yes' : 'No'],
      ['PR', run.pr_number], ['Cluster', run.cluster], ['Issue', run.issue], ['Source', run.source_revision, true],
      ['Run ID', run.run_id, true], ['Attempt ID', run.attempt_id, true], ['Iris job', run.iris_job_id, true]],
    Outcome: [['Status', statusLabel(run)], ['Optimizer updates', run.optimizer_steps], ['Verdict', run.gate_result?.verdict],
      ['Effect', run.gate_result?.effect], ['Gate', run.gate], ['Failed invariants', run.failed_facts?.join(', ') || null],
      ...(run.status === 'failed' ? [['Failure reason', failureReason(run)], ['First error', run.diagnostics?.error_line]] : [])],
    Timing: [['Planned updates', run.planned_updates], ['Measured updates', ranges(run.measured_updates)],
      ['Elapsed', run.elapsed_seconds == null ? null : fmt.seconds(run.elapsed_seconds)],
      ['Elapsed excluding evaluation', run.elapsed_excluding_eval_seconds == null ? null : fmt.seconds(run.elapsed_excluding_eval_seconds)],
      ['Timing scope', run.timing_scope], ['Run date', fmt.date(run.run_date)], ['Started', fmt.date(run.started_at)], ['Completed', fmt.date(run.completed_at)],
      ...(idle == null ? [] : [['Inference idle share', fmt.pct(idle)]])],
    'Data and storage': [['Evaluation set', run.evaluation_data_identity, true], ['Training data', run.data_identity, true],
      ['Initializer', run.initializer_identity, true], ['Artifact location', run.artifact_uri, true],
      ['Artifacts kept at completion', run.diagnostics?.storage_bytes == null ? null : formatBytes(run.diagnostics.storage_bytes)],
      ['Explicit settings', run.settings?.join(', ') || null, true], ['Engine facts', run.engine == null ? null : JSON.stringify(run.engine), true]],
  };
  const missing = [];
  for (const [title, facts] of Object.entries(groups)) {
    const list = element('dl', null, { class: 'detail-grid' });
    for (const fact of facts) {
      if (fact[1] == null) missing.push(fact);
      else addField(list, ...fact);
    }
    if (list.childElementCount) body.append(element('h3', title), list);
  }
  if (missing.length) {
    const toggle = element('details'), list = element('dl', null, { class: 'detail-grid' });
    for (const fact of missing) addField(list, ...fact);
    toggle.append(element('summary', `Show ${missing.length} unrecorded fields`), list);
    body.append(toggle);
  }
  if (run.gate_result) {
    body.append(element('h3', `Gate report · ${run.gate_result.replicates} replicate(s)`));
    for (const row of run.gate_result.comparisons) body.append(element('p', comparison(row) + noiseUnits(row)));
    for (const row of run.gate_result.invariants) body.append(element('p', invariant(row), { class: row.holds ? 'note' : 'warning' }));
    if (run.gate_result.reason) body.append(element('p', run.gate_result.reason));
  }
  if (run.evaluations?.length) {
    body.append(element('h3', 'Evaluations'), table(['Metric', 'Value', 'Tasks'],
      run.evaluations.map((row) => [row.metric, row.run == null ? null : fmt.score(row.run), row.tasks])));
  }
  const evidence = element('ul', null, { class: 'evidence' });
  for (const text of run.evidence ?? []) evidence.append(element('li', text));
  if (evidence.childElementCount) body.append(element('h3', 'Evidence and caveats'), evidence);
}
