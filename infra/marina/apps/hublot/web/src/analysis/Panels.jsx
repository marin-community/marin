import { memo, useMemo, useState } from 'react';
import { Chart, display, groupLabel, Keys, label, line, Missing, Panel, percent, reference } from './Chart.jsx';
import { largestExcess, share, STAGES } from './findingLabels.js';
import { GRAD_SPIKE_Z, VERL_ESS, VERL_KL } from './runHealth.js';
import { groupSmallSegments } from './barGeometry.js';
import { lagResumeChange, summarizePolicyLag } from './policyLag.js';
import { PolicyLag } from './PolicyLag.jsx';

const integer = new Intl.NumberFormat('en-US', { maximumFractionDigits: 0 });
const decimal = new Intl.NumberFormat('en-US', { maximumFractionDigits: 2 });
const countText = (n) => n == null ? '—' : integer.format(n);
const measure = (n) => n == null ? '—' : typeof n === 'number' ? decimal.format(n) : String(n);
const tableShare = (n, total) => n ? share(n, total) : '—';
const shareCI = (n, total, bounds) => n && bounds
  ? `${share(n, total)} ± ${decimal.format(100 * Math.max(n / total - bounds[0], bounds[1] - n / total))} pp` : '—';
const stopName = (value) => ({ finished: 'Finished', stop: 'Finished', unrecorded: 'Missing records' })[value] ?? label(value);
const percentTooltip = ({ data, seriesName }) => data?.detail ?? seriesName;
const stepLabel = (row) => 'Lease step ' + row.first + (row.last === row.first ? '' : '–' + row.last);
const GROUPINGS = [['family', 'Family'], ['source', 'Source'], ['task', 'Task'], ['stop', 'Stop reason'],
  ['reason', 'Stage outcome'], ['timeout', 'Timeout kind'], ['lag', 'Lag bucket']];
const COLUMNS = [
  ['label', 'Slice'], ['count', 'Rollouts'], ['trained', 'Trained'], ['losses', 'Confirmed loss'],
  ['missing', 'Missing records'], ['timeouts', 'Timeouts'], ['reward', 'Mean reward'],
  ['length', 'Median tokens'], ['p90', 'P90 tokens'], ['lag', 'Mean lag'],
];
const losses = (row) => row.count - (row.stages.trained ?? 0) - (row.stages.unknown ?? 0);

function Statistics({ stats }) {
  return <dl className="analysis-statistics">{Object.entries(stats).map(([name, value]) =>
    <div key={name}><dt>{label(name)}</dt><dd>{measure(value)}</dd></div>)}</dl>;
}

function StageMiniBar({ row }) {
  const stages = Object.entries(STAGES).filter(([key]) => row.stages[key]);
  const split = stages.map(([key, [name]]) => name + ' ' + share(row.stages[key], row.count)).join(' · ');
  const groups = groupSmallSegments(stages.map(([key, [name, color]]) => ({ name, color, count: row.stages[key] })), 95);
  return <span className="analysis-mini-bar" role="img" aria-label={split} title={split}>
    {groups.map(({ items, count }) => <i key={items.map(({ name }) => name).join('/')} data-remainder={items.length > 1}
      style={{ width: 100 * count / row.count + '%', backgroundColor: items.length === 1 ? items[0].color : '#a1aab3' }}
      title={items.map(({ name, count }) => name + ' ' + share(count, row.count)).join(' · ')} />)}
  </span>;
}

export function Slices({ slices, pending, error, filter, change, inspect, baseline }) {
  const rows = slices?.rows ?? [];
  const leaders = largestExcess(rows.map((row) => ({ name: row.label, total: row.count, fraction: losses(row) / row.count, baseline })));
  const columns = COLUMNS.filter(([key]) => ({
    missing: () => rows.some((row) => row.stages.unknown),
    timeouts: () => rows.some((row) => row.timeouts), reward: () => rows.some((row) => row.reward.count),
    length: () => rows.some((row) => row.length.count), p90: () => rows.some((row) => row.length.count),
    lag: () => rows.some((row) => row.lag.count),
  })[key]?.() ?? true);
  function sort(key) {
    change({ sort: key, descending: filter.sort === key ? !filter.descending : key !== 'label', offset: 0 });
  }
  return <Panel id="analysis-slices" title="How do rollout groups compare?"
    guide="Compare training stages, rewards, response lengths and lag by group."
    help="Intervals show the wider side of the 95% Wilson interval in percentage points."
    takeaway={!pending && leaders.length ? leaders.map(({ name, fraction }) => `${groupLabel(name)}: ${share(fraction, 1)} confirmed loss`).join(' · ') : null}>
    <div className="analysis-controls"><label>Group by
      <select aria-label="Group by" value={filter.group_by} onChange={(event) => change({ group_by: event.target.value, offset: 0 })}>
        {GROUPINGS.map(([key, title]) => <option key={key} value={key}>{title}</option>)}
      </select></label>
    </div>
    {error && <p className="missing-line" role="alert">Could not read rollout slices.</p>}
    {pending && <p className="analysis-note" role="status">Loading slices…</p>}
    {!!rows.length && <>
      <div className="analysis-table-scroll"><table className="analysis-table">
        <thead><tr>{columns.map(([key, title]) => <th key={key}
          aria-sort={filter.sort === key ? (filter.descending ? 'descending' : 'ascending') : undefined}>
          {key === 'missing' ? title : <button onClick={() => sort(key)}>{title}{filter.sort === key && (filter.descending ? ' ↓' : ' ↑')}</button>}</th>)}</tr></thead>
        <tbody>{rows.map((row) => {
          const values = { label: groupLabel(row.label), count: countText(row.count), trained: share(row.stages.trained ?? 0, row.count),
            losses: share(losses(row), row.count), missing: share(row.stages.unknown ?? 0, row.count),
            timeouts: shareCI(row.timeouts, row.count, row.timeout_interval), reward: measure(row.reward.mean),
            length: countText(row.length.median), p90: countText(row.p90), lag: measure(row.lag.mean) };
          return <tr key={row.label ?? ''}>{columns.map(([key]) => <td key={key}>{key === 'label' ? <>
            <button className="analysis-text-button" title={row.label ?? undefined} onClick={() => inspect({ group_by: filter.group_by,
              group_value_filter: row.label, unrecorded: row.label == null, slice: row,
              ...(filter.group_by === 'family' ? { pivot: 'source' } : {}) })}>{values.label}</button>
            <StageMiniBar row={row} />
          </> : values[key]}</td>)}</tr>;
        })}</tbody>
      </table></div>
      <Pages total={slices.total} offset={filter.offset} limit={15} change={(offset) => change({ offset })} />
    </>}
  </Panel>;
}

export function Pages({ total, offset, limit, change }) {
  if (total <= limit) return null;
  return <div className="analysis-controls analysis-pages">
    <button disabled={offset === 0} onClick={() => change(Math.max(0, offset - limit))}>Previous</button>
    <span>{offset + 1}–{Math.min(total, offset + limit)} of {countText(total)}</span>
    <button disabled={offset + limit >= total} onClick={() => change(offset + limit)}>Next</button>
  </div>;
}

export function SliceDetails({ slice }) {
  return <details className="analysis-details"><summary>Slice statistics</summary>
    {[['Reward', slice.reward], ['Response tokens', slice.length], ['Attempt hours', Object.fromEntries(Object.entries(slice.elapsed).map(([key, value]) => [key, value == null || key === 'count' ? value : value / 3600]))], ['Lag', slice.lag]]
      .map(([name, stats]) => <div key={name}><h3>{name}</h3><Statistics stats={stats} /></div>)}
  </details>;
}

export const Stops = memo(function Stops({ data, stops, inspect, offset, page }) {
  const [metric, setMetric] = useState('stops');
  const { rows, matrix, total, limits, has_elapsed: hasElapsed, has_attempt_elapsed: hasAttemptElapsed,
    has_loops: hasLoops, bin_size: binSize } = stops;
  const domain = useMemo(() => [stops.step_bounds[0] - .5, stops.step_bounds[1] + .5], [stops.step_bounds]);
  const reasons = matrix.columns.filter((name) => name !== 'finished' && name !== 'unrecorded');
  const matrixColumns = ['total_turn_timeout', 'length', 'error', 'max_turns', 'repetition', 'other', 'finished', 'unrecorded']
    .filter((name) => matrix.columns.includes(name));
  const series = useMemo(() => matrix.columns.filter((name) => name !== 'finished' && name !== 'unrecorded').map((stop) => ({
    name: stopName(stop), type: 'bar', stack: 'stop', barWidth: 18,
    data: matrix.steps.map(({ first, last, count, counts }) => ({
      value: [(first + last) / 2, (counts[stop] ?? 0) / count], first, last, stop,
      detail: stepLabel({ first, last }) + ' · ' + stopName(stop) + '\n' + share(counts[stop] ?? 0, count) +
        ' (' + countText(counts[stop] ?? 0) + '/' + countText(count) + ' recorded stops)' })),
  })), [matrix]);
  const openStop = ({ data: item }) => inspect({ drill_first: item.first, drill_last: item.last, stop_category: item.stop });
  const maxShare = Math.max(.05, ...matrix.steps.map((row) =>
    reasons.reduce((sum, reason) => sum + (row.counts[reason] ?? 0), 0) / row.count));
  const byLength = metric === 'length' && matrix.columns.includes('length');
  const thresholds = reference(.05, 'ScaleRL · 5% generation truncation');
  thresholds.data.push({ yAxis: .1, name: 'ScaleRL · 10% generation truncation' });
  const totalRollouts = matrix.rows.reduce((sum, row) => sum + row.count, 0);
  const average = Object.fromEntries(reasons.map((reason) => [reason,
    matrix.rows.reduce((sum, row) => sum + (row.counts[reason] ?? 0), 0) / totalRollouts]));
  const leaders = largestExcess(matrix.rows.filter(({ source }) => source != null).flatMap((row) =>
    (byLength ? ['length'] : reasons).map((reason) => ({ name: row.source, reason, total: row.count,
      fraction: (row.counts[reason] ?? 0) / row.count, baseline: average[reason] }))));
  return <Panel id="analysis-stops" title="Why did rollouts stop?"
    guide="Cells compare stop rates by source. Bars show when those reasons occurred."
    help={`Heat compares sources within each reason. Rows are sorted by non-finished share. ${binSize} sampling steps per bar.`}
    takeaway={leaders.length ? leaders.map(({ name, reason, fraction }) => `${groupLabel(name)}: ${share(fraction, 1)} ${label(reason)}`).join(' · ') : null}>
    {!!matrix.rows.length && <>
      {matrix.columns.includes('length') && <div className="analysis-controls"><label>Metric
        <select value={metric} onChange={(event) => setMetric(event.target.value)}>
          <option value="stops">Top stop reasons</option><option value="length">Length stops</option>
        </select></label></div>}
      {byLength ? <>
        <Chart title="Recorded length-stop share by lease step" series={[line('Length stops', matrix.steps.map((row) =>
          ({ value: [(row.first + row.last) / 2, (row.counts.length ?? 0) / row.count], first: row.first, last: row.last,
            stop: 'length', detail: stepLabel(row) + ' · Length stops ' + share(row.counts.length ?? 0, row.count) })), { showSymbol: true })]}
          y="Length stops / recorded stops" ratio domain={domain} boundaries={data.boundaries} threshold={thresholds} select={openStop} />
        <p className="analysis-note">References for generation truncation <a href="https://openreview.net/pdf?id=FMjeC9Msws#page=25"
          title="ScaleRL · 5% and 10% generation truncation references">ScaleRL</a></p>
      </> : series.length ? <>
        <Chart title="Non-finished stop reason shares by lease step" series={series} y="Non-finished share · Finished = the rest"
          ratio max={Math.min(1, Math.ceil(maxShare * 20) / 20)} domain={domain}
          boundaries={data.boundaries} tooltip={percentTooltip} select={openStop} />
        <Keys names={series.map((row) => row.name)} />
      </> : <p className="analysis-note">No non-finished stop reasons were recorded.</p>}
      <div className="analysis-table-scroll"><table className="analysis-table analysis-stop-matrix">
        <thead><tr><th>Source</th><th>Rollouts</th>{matrixColumns.map((stop) => <th key={stop}>{stopName(stop)}</th>)}</tr></thead>
        <tbody>{matrix.rows.map((row) => <tr key={row.source ?? ''}>
          <th title={row.source ?? undefined}>{groupLabel(row.source)}</th><td>{countText(row.count)}</td>
          {matrixColumns.map((stop) => <td key={stop}
            style={{ backgroundColor: matrix.heat_max[stop] ?
              `rgb(38 94 135 / ${.4 * (row.counts[stop] ?? 0) / row.count / matrix.heat_max[stop]})` : undefined }}>
            <button className="analysis-text-button" title={countText(row.counts[stop] ?? 0) + ' rollouts'}
              onClick={() => inspect({ source: row.source, missing_source: row.source == null,
                stop_category: stop })}>
              {tableShare(row.counts[stop] ?? 0, row.count)}</button></td>)}</tr>)}</tbody>
      </table></div>
    </>}
    {total > 0 && <details className="analysis-details"><summary>Timeouts by step and source</summary>
      {limits.length > 0 && <p className="analysis-note">Recorded limits · {limits.map(([source, kind, seconds]) =>
        groupLabel(source) + ' ' + label(kind) + ' ' + countText(seconds) + '\u00a0s').join(' · ')}</p>}
      <div className="analysis-table-scroll"><table className="analysis-table">
        <thead><tr>{['Lease step', 'Source', 'Timeout kind', 'Rollouts', ...(limits.length ? ['Limit (s)'] : []),
          ...(hasElapsed ? ['Deadline elapsed (s)'] : []), ...(hasAttemptElapsed ? ['Attempt hours'] : []), ...(hasLoops ? ['Loop hits'] : [])].map((name) =>
          <th key={name}>{name}</th>)}</tr></thead>
        <tbody>{rows.map((row) => <tr key={JSON.stringify([row.step, row.source, row.stop, row.timeout, row.limit])}>
          <td><button className="analysis-text-button" onClick={() => inspect({
            step: row.step, source: row.source, missing_source: row.source == null, stop: row.stop, missing_stop: row.stop == null,
            timeout: row.timeout, timeout_limit: row.limit, missing_limit: row.limit == null,
          })}>{row.step}</button></td>
          <td title={row.source ?? undefined}>{groupLabel(row.source)}</td>
          <td>{label(row.timeout)}</td><td>{countText(row.count)}</td>{limits.length > 0 && <td>{countText(row.limit)}</td>}
          {hasElapsed && <td>{row.elapsed.count ? <details><summary>Median {measure(row.elapsed.median)}</summary>
            {row.limit > 0 && <meter value={Math.min(1, row.elapsed.p90 / row.limit)} min="0" max="1"
              title="P90 elapsed relative to the configured timeout limit" />}
            <Statistics stats={row.elapsed} /></details> : '—'}</td>}
          {hasAttemptElapsed && <td>{row.attempt_elapsed.count ? <details><summary>Median {measure(row.attempt_elapsed.median / 3600)} h</summary>
            <Statistics stats={Object.fromEntries(Object.entries(row.attempt_elapsed).map(([key, value]) =>
              [key, value == null || key === 'count' ? value : value / 3600]))} /></details> : '—'}</td>}
          {hasLoops && <td>{row.loops == null ? '—' : Object.entries(row.loops).map(([detector, n]) => detector + ' ' + n).join(', ') || '0'}</td>}
        </tr>)}</tbody>
      </table></div>
      <Pages total={total} offset={offset} limit={15} change={page} />
    </details>}
    <Missing fields={[!matrix.steps.length && 'rollout stop reasons', !limits.length && 'configured timeout limits',
      !hasElapsed && 'elapsed time within the deadline', !hasLoops && 'per-rollout loop hits']} producer={data.producer} />
  </Panel>;
});

const SIGNALS = [
  ['log_ratio_abs_p99', 'Absolute log ratio p99', '|log ratio|, p99'],
  ['log_ratio_abs_max', 'Absolute log ratio max', '|log ratio|, max'],
  ['frac_outside_0_5_2', 'Ratio outside [0.5, 2]', 'Token share outside [0.5, 2]'],
  ['log_ratio_abs_p50', 'Absolute log ratio p50', '|log ratio|, p50'],
  ['kl_k1', 'KL (k1)', 'KL (k1), nats'], ['ess_fraction', 'ESS fraction', 'Effective sample share'],
];
const VERL = 'https://verl.readthedocs.io/en/latest/algo/rollout_corr.html';
const lagName = (scope) => scope === 'pooled' ? 'Pooled' : scope.replace(/^staleness/, 'Lag ');

export const Mismatch = memo(function Mismatch({ data, inspect, scatter, domain, lagSelection }) {
  const [metric, setMetric] = useState(SIGNALS[0][0]);
  const [scope, setScope] = useState('all');
  const scopes = useMemo(() => [...new Set(Object.keys(data.mismatch).filter((name) => name.endsWith('/' + metric)).map((name) => name.split('/')[0]))].sort(), [data.mismatch, metric]);
  const charts = useMemo(() => (scopes.includes(scope) ? [scope] : scopes).flatMap((name) => {
    const points = data.mismatch[name + '/' + metric];
    if (!points?.length) return [];
    const values = new Map(points);
    return [line(lagName(name), data.updates.map(({ step }) => ({ value: [step, values.get(step) ?? null], lag: name })),
      { showSymbol: true })];
  }), [data.mismatch, data.updates, metric, scope, scopes]);
  const tis = useMemo(() => [line('Truncated tokens', data.updates.map((row) => [row.step, row.tis_truncated_fraction]),
    { showSymbol: true })], [data.updates]);
  const tisValues = tis[0].data.map(([, value]) => value).filter((value) => value != null).sort((a, b) => a - b);
  const cap = data.tis_caps.length ? data.tis_caps : data.recipe_tis_cap != null ? [data.recipe_tis_cap] : [];
  const byRollout = data.lag_unit === 'rollouts';
  const lag = useMemo(() => summarizePolicyLag(data.lag_events, data.updates, lagSelection, data.lag_low_coverage_steps),
    [data.lag_events, data.updates, lagSelection, data.lag_low_coverage_steps]);
  const tokenAge = useMemo(() => [['Mean', data.token_age.mean], ['Maximum', data.token_age.max]].flatMap(([name, points]) => {
    if (!points?.length) return [];
    const recorded = new Map(points);
    return [line(name, data.updates.map(({ step }) => [step, recorded.get(step) ?? null]), { showSymbol: true })];
  }), [data.token_age, data.updates]);
  function openStep({ value, data: point }) {
    const lag = point.lag?.replace('staleness', '');
    inspect({ step: value[0], consumed: true, ...(lag && lag !== 'pooled' ? { group_by: 'lag', group_value_filter: lag } : {}) });
  }
  const threshold = useMemo(() => metric === 'kl_k1' ? reference(VERL_KL, `verl · KL > ${VERL_KL}`)
    : metric === 'ess_fraction' ? reference(VERL_ESS, `verl · ESS < ${VERL_ESS}`) : undefined, [metric]);
  const [, heading, units] = SIGNALS.find(([id]) => id === metric);
  let maximum = 0, minimum = 1;
  if (threshold) for (const chart of charts) for (const { value: [, value] } of chart.data) {
    if (value == null) continue;
    maximum = Math.max(maximum, value);
    minimum = Math.min(minimum, value);
  }
  const mismatchAlert = metric === 'kl_k1' && maximum > VERL_KL
    ? `Trainer-to-sampler divergence reached ${display(maximum)} nats.`
    : metric === 'ess_fraction' && minimum < VERL_ESS
      ? `Effective sample size fell to ${percent(minimum)} of the batch.`
      : null;
  const change = lagResumeChange(lag, data.boundaries, data.lagWindow);
  const trend = change ? ` Lag 8+ share ${change.after > change.before ? 'rose' : 'fell'} from ${share(change.before, 1)} to ${share(change.after, 1)} after resume ${change.resume}.` : '';
  const takeaway = lag.total ? `${share(lag.older, lag.total)} of consumed ${data.lag_unit} used an older model version. Typical lag ${lag.median}.${trend}`
    : 'No policy lag observations in this range.';
  return <Panel id="analysis-mismatch" title="How closely do sampling and training agree?"
    guide="Lag counts model versions. Mismatch compares the sampler’s probabilities with the trainer’s."
    help={`Lag change compares recorded shares within ${data.lagWindow} steps either side of the resume, excluding low stage coverage.${data.unit_ppo_ratio ? ' Recorded updates use one optimizer step per batch and a PPO ratio of 1.' : ''}`}
    takeaway={takeaway}>
    <PolicyLag stats={lag} selection={lagSelection} unit={data.lag_unit} boundaries={data.boundaries}
      inspect={byRollout ? inspect : undefined} runDomain={domain} />
    <p className="analysis-note">Mismatch and token measurements cover the full run.</p>
    <div className="analysis-subgrid">
      <div><h3>Unclipped mismatch</h3>
        {mismatchAlert && <p className="analysis-note"><strong>{mismatchAlert}</strong></p>}
        <div className="analysis-controls">
          <label>Lag bucket <select aria-label="Lag bucket" value={scopes.includes(scope) ? scope : 'all'} onChange={(event) => setScope(event.target.value)}>
            <option value="all">All recorded</option>{scopes.map((value) => <option key={value} value={value}>{lagName(value)}</option>)}</select></label>
          <label title="KL measures probability divergence. ESS estimates the fraction of effectively independent samples.">Metric <select aria-label="Mismatch metric" value={metric} onChange={(event) => setMetric(event.target.value)}>
            {SIGNALS.map(([key, title]) => <option key={key} value={key}>{title}</option>)}</select></label>
        </div>
        {charts.length ? <>
          <Chart title="Unclipped trainer versus behavior mismatch" x="Optimizer step" series={charts} y={units} domain={domain} select={openStep}
            boundaries={data.boundaries} threshold={threshold} ratio={metric === 'frac_outside_0_5_2' || metric === 'ess_fraction'} />
          <Keys names={charts.map((row) => row.name)} />
          {threshold && <p className="analysis-note"><a href={VERL} title="verl · KL above 0.1 or ESS below 0.3">verl reference</a></p>}
        </> : <p className="analysis-note">{heading} has no observations for this bucket and range.</p>}
      </div>
      {tokenAge.length > 0 && <div><h3 title="Model versions between generation and consumption, measured for loss-bearing tokens">Loss-token age</h3>
        <Chart title="Loss-token policy age" x="Optimizer step" y="Policy versions" domain={domain} boundaries={data.boundaries}
          series={tokenAge} select={({ value }) => inspect({ step: value[0], consumed: true })} />
        <Keys names={tokenAge.map(({ name }) => name)} />
      </div>}
      {tisValues.length > 0 && <div><h3 title="Truncated importance sampling limits very large trainer-to-sampler ratios.">TIS truncated fraction</h3>
        <p className="analysis-note">Median {percent((tisValues[Math.floor((tisValues.length - 1) / 2)] +
          tisValues[Math.floor(tisValues.length / 2)]) / 2)} of loss-bearing tokens.
          {cap.length > 0 && <> {data.tis_caps.length ? 'Recorded' : 'Recipe'} cap {cap.map((value) =>
            `${display(value)} → log ${Math.log(value).toFixed(2)}`).join(' · ')}.</>}</p>
        <Chart title="TIS truncated fraction" x="Optimizer step" ratio y="Share of loss-bearing tokens" domain={domain} boundaries={data.boundaries}
          series={tis} select={openStep} />
      </div>}
      {data.scatter_available && scatter}
    </div>
    <Missing fields={[!data.lag_events.length && 'policy lag', !charts.length && heading, !data.tis_caps.length && 'recorded TIS cap',
      !data.scatter_available && 'rollout scatter and flagged token traces', !tokenAge.length && 'loss-token age']} producer={data.producer} />
  </Panel>;
});

const GRAD_SIGNALS = [['raw_grad_norm', 'Raw gradient norm'], ['grad_norm_z', 'Robust gradient z-score']];

export const Health = memo(function Health({ data, inspect, domain }) {
  const [signal, setSignal] = useState('raw_grad_norm');
  const title = GRAD_SIGNALS.find(([key]) => key === signal)[1];
  const spikes = data.updates.filter((row) => row.grad_norm_z > GRAD_SPIKE_Z || typeof row.raw_grad_norm === 'string');
  const graded = data.updates.some((row) => row.grad_clipped != null || row.grad_clip_threshold != null);
  const threshold = signal === 'grad_norm_z' ? reference(GRAD_SPIKE_Z, `Robust z > ${GRAD_SPIKE_Z}`) : undefined;
  const open = (step) => inspect({ step, consumed: true, group_by: 'family' });
  const invalid = spikes.find((row) => typeof row.raw_grad_norm === 'string');
  const peak = spikes.reduce((best, row) => row.grad_norm_z > (best?.grad_norm_z ?? 0) ? row : best, null);
  const graphs = useMemo(() => [
    [title, [signal]], ['Policy entropy', ['entropy']], ['Loss', ['loss']], ['PPO clip fractions', ['clip_low_fraction', 'clip_high_fraction']],
  ].map(([heading, fields]) => ({ heading, series: fields.flatMap((field) => {
    const points = data.updates.map((row) => [row.step, typeof row[field] === 'number' ? row[field] : null]);
    if (!points.some(([, value]) => value != null)) return [];
    return [line(field.endsWith('_fraction') ? (field.includes('low') ? 'Low' : 'High') : heading, points, { showSymbol: true })];
  }) })), [data.updates, title, signal]);
  return <Panel id="analysis-health" title="Which training updates look unusual?"
    guide="Compare gradients, entropy, loss and clipping across optimizer steps."
    help="Robust spread measures typical variation around the median of the previous 20 recorded updates."
    takeaway={invalid ? `Step ${invalid.step} recorded an invalid gradient.` : peak ? `Step ${peak.step} had the largest gradient spike.` : null}>
    <p className="analysis-note">Run-wide, not filtered.</p>
    <div className="analysis-controls"><label>Gradients
      <select aria-label="Update health metric" value={signal} onChange={(event) => setSignal(event.target.value)}>
        {GRAD_SIGNALS.map(([key, name]) => <option key={key} value={key}>{name}</option>)}
      </select></label>
    </div>
    <div className="analysis-subgrid">{graphs.filter(({ series }) => series.length).map(({ heading, series }) => <div key={heading}>
      <h3>{heading}</h3>
      <Chart title={heading} x="Optimizer step" domain={domain} boundaries={data.boundaries} labelResumes
        series={series} ratio={heading === 'PPO clip fractions'} select={({ value }) => open(value[0])}
        threshold={heading === title ? threshold : undefined} />
      {series.length > 1 && <Keys names={series.map(({ name }) => name)} />}
    </div>)}</div>
    <div className="analysis-controls">
      {spikes.map((row) => <button key={row.step} className="analysis-spike" onClick={() => open(row.step)}>
        Groups consumed at step {row.step} · grad {measure(row.raw_grad_norm)} · z {measure(row.grad_norm_z)}</button>)}
      {graded && <span>{data.updates.some((row) => row.grad_clip_threshold != null)
        ? 'Grad clip threshold ' + measure(data.updates.findLast((row) => row.grad_clip_threshold != null)?.grad_clip_threshold) + ' · '
          + data.updates.filter((row) => row.grad_clipped).length + ' active'
        : 'Gradient clipping off for recorded updates'}</span>}
      <a className="analysis-note" href="https://github.com/marin-community/marin/issues/13540"
        title="Gradient spike reference at robust z > 6">Gradient spike reference</a>
    </div>
    {data.updates.filter((row) => row.nonfinite && Object.values(row.nonfinite).some(Boolean)).map((row) =>
      <p className="analysis-note" key={row.step}>Step {row.step} · nonfinite {Object.entries(row.nonfinite)
        .filter(([, count]) => count)
        .map(([field, count]) => `${label(field)} ${count} ${field === 'grad' ? 'parameter arrays' : 'loss tokens'}`)
        .join(' · ')}</p>)}
    <Missing fields={[...graphs.filter(({ series }) => !series.length).map(({ heading }) => heading.toLowerCase()),
      !graded && 'gradient clipping', !data.updates.some((row) => row.nonfinite != null) && 'nonfinite counts']} producer={data.producer} />
  </Panel>;
});
