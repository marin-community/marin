import { comparison, element, formatBytes, invariant, number } from './progress.js';

const series = (run) => run.series ?? run.label;
const hours = (run) => run.elapsed_seconds == null ? null : run.elapsed_seconds / 3600;
const noiseUnits = (row) => Number.isFinite(row.delta) && row.sd > 0
  ? ` · ${number((row.higher_is_better === false ? -1 : 1) * row.delta / row.sd, 2)} control SD` : '';

function addField(list, title, value) {
  list.append(element('dt', title), element('dd', value ?? 'Not recorded'));
}
export function renderDetails(run, body) {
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
    ...(run.status === 'failed' ? [['Failure reason', run.diagnostics?.failure ?? 'unknown'],
      ['First error', run.diagnostics?.error_line]] : []),
    ['Planned updates', run.planned_updates], ['Measured updates', run.measured_updates?.join(', ')],
    ['Elapsed', `${number(hours(run), 2)} hours (${number(run.elapsed_seconds, 1)} seconds)`],
    ['Elapsed excluding evaluation', run.elapsed_excluding_eval_seconds == null ? null : `${number(run.elapsed_excluding_eval_seconds, 1)} seconds`],
    ['Timing scope', run.timing_scope], ['Run date', run.run_date], ['Started', run.started_at], ['Completed', run.completed_at],
    ['Source', run.source_revision], ['Training data', run.data_identity], ['Initializer', run.initializer_identity],
    ['Artifact location', run.artifact_uri],
    ['Artifacts kept', formatBytes(run.diagnostics?.storage_bytes)],
    ['Explicit settings', run.settings?.join(', ') || 'None recorded'],
    ['Engine facts', run.engine == null ? null : JSON.stringify(run.engine)],
  ];
  for (const [title, value] of facts) addField(fields, title, value);
  body.append(fields);
  if (run.gate_result) {
    body.append(element('h3', `Gate report · ${run.gate_result.replicates} replicate(s)`));
    for (const row of run.gate_result.comparisons) body.append(element('p', comparison(row) + noiseUnits(row)));
    for (const row of run.gate_result.invariants) body.append(element('p', invariant(row), { class: row.holds ? 'note' : 'warning' }));
    if (run.gate_result.reason) body.append(element('p', run.gate_result.reason));
  }
  if (run.evaluations?.length) {
    body.append(element('h3', 'Evaluations'));
    for (const row of run.evaluations) body.append(element('p', `${row.metric}: ${number(row.run)}${row.tasks == null ? '' : ` · ${row.tasks} tasks`}`));
  }
  for (const [metric, units] of Object.entries(run.score_noise ?? {})) {
    body.append(element('p', `${metric} · ${number(units, 2)} control SD`));
  }
  body.append(element('h3', 'Evidence and caveats'));
  const evidence = element('ul', null, { class: 'evidence' });
  for (const text of run.evidence ?? []) evidence.append(element('li', text));
  body.append(evidence);
}
