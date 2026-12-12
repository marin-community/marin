import { comparison, deviation, element, failureReason, fmt, formatBytes, h100Hours, idleShare, invariant,
  meter, metricDescriptor, phaseClass, PHASES, resultMetric, series, stackedBar, statusLabel, table, tile } from './progress.js';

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
export function renderDetails(run, body, scores) {
  const idle = idleShare(run.diagnostics?.inference_activity);
  const metric = resultMetric(run), info = metricDescriptor(metric ?? '');
  const report = run.gate_result?.comparisons?.find((row) => row.metric === metric);
  const train = h100Hours(run.compute, run.compute?.training_gpu_hours), reserved = h100Hours(run.compute, run.compute?.reserved_gpu_hours);
  const seconds = run.points?.trainer_seconds?.[0] ?? (run.optimizer_steps && run.elapsed_excluding_eval_seconds != null
    ? run.elapsed_excluding_eval_seconds / run.optimizer_steps : null);
  const kept = run.diagnostics?.storage_bytes;
  const tiles = element('div', null, { class: 'tiles' }), speed = element('div'), evaluations = element('section');
  body.replaceChildren(tiles, scores, speed);
  if (run.status === 'failed') body.append(element('p', failureReason(run) ?? 'Run failed', { class: 'warning' }));
  const factsBody = element('details');
  factsBody.append(element('summary', 'Attempt facts'));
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
    if (list.childElementCount) factsBody.append(element('h3', title), list);
  }
  if (missing.length) {
    const toggle = element('details'), list = element('dl', null, { class: 'detail-grid' });
    for (const fact of missing) addField(list, ...fact);
    toggle.append(element('summary', `Show ${missing.length} unrecorded fields`), list);
    factsBody.append(toggle);
  }
  if (run.gate_result) {
    body.append(element('h3', `Gate report · ${run.gate_result.replicates} replicate(s)`));
    for (const row of run.gate_result.comparisons) body.append(element('p', comparison(row) + noiseUnits(row)));
    for (const row of run.gate_result.invariants) body.append(element('p', invariant(row), { class: row.holds ? 'note' : 'warning' }));
    if (run.gate_result.reason) body.append(element('p', run.gate_result.reason));
  }
  if (run.evaluations?.length) body.append(evaluations);
  const evidence = element('ul', null, { class: 'evidence' });
  for (const text of run.evidence ?? []) evidence.append(element('li', text));
  if (evidence.childElementCount) factsBody.append(element('h3', 'Evidence and caveats'), evidence);
  body.append(factsBody);
  return (trend, summary) => {
    const score = trend?.points?.[metric], result = score?.value ?? run.points?.[metric]?.[0];
    const controlDeviation = score?.noise ?? (report?.sd > 0 && Number.isFinite(report.run) && Number.isFinite(report.control)
      ? (report.run - report.control) / report.sd : null);
    tiles.replaceChildren(tile('Result', info.format(result), deviation(controlDeviation, info.lowerIsBetter)),
      tile('Seconds per update', fmt.number(seconds), deviation(trend?.points?.trainer_seconds?.noise, true)),
      tile('Reserved H100-h', fmt.number(reserved), meter(train, reserved, `${fmt.number(train)} training`)));
    if (idle != null) tiles.append(tile('Inference idle', fmt.pct(idle), meter(idle, 1, '')));
    if (kept != null) tiles.append(tile('Kept storage', formatBytes(kept), meter(kept, summary?.kept_bytes, '')));
    const phases = [[run.diagnostics?.step_seconds, 'This run'], [summary?.step_seconds, 'Control median']];
    if (phases.some(([values]) => Object.keys(values ?? {}).length)) {
      const maximum = Math.max(...phases.map(([values]) => PHASES.reduce((sum, phase) => sum + (values?.[phase] ?? 0), 0)));
      speed.replaceChildren(element('h3', 'Speed by phase'));
      for (const [values, label] of phases) speed.append(element('small', label, { class: 'note' }),
        stackedBar(PHASES.map((phase) => [phaseClass(phase), values?.[phase], phase]), maximum, fmt.seconds));
    }
    if (run.evaluations?.length) evaluations.replaceChildren(element('h3', 'Evaluations'),
      table(['Metric', 'Value', 'Tasks', 'Gain', 'Truncated', 'vs controls'], run.evaluations.map((row) => {
        const score = row.evaluation_score, fact = score?.final && trend?.points?.[`${score.profile}/${score.statistic}`];
        return [row.metric, row.run == null ? null : fmt.score(row.run), row.tasks, fmt.pct(fact?.gain),
          fmt.pct(fact?.truncation), deviation(fact?.noise, false)];
      }), { className: 'evaluation-table' }));
  };
}
