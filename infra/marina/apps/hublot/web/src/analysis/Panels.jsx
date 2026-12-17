import { memo, useEffect, useMemo, useRef, useState } from 'react';
import { Chart, display, groupLabel, Keys, label, line, Missing, Panel, percent, reference } from './Chart.jsx';

const PALETTE = { trained: '#14784f', all_pass: '#99c8e4', all_fail: '#4969a7', drop: '#bc502f',
  dropSecond: '#ecaa54', other: '#87919c', unclassified: '#393d54' };
const compactCount = new Intl.NumberFormat('en-US', { maximumFractionDigits: 0 });
const oneDecimal = new Intl.NumberFormat('en-US', { minimumFractionDigits: 1, maximumFractionDigits: 1 });
const countText = (n) => n == null ? '—' : compactCount.format(n);
const share = (n, total) => total ? oneDecimal.format(100 * n / total) + '%' : '—';
const shareCI = (n, total, bounds) => bounds
  ? share(n, total) + ' ±' + oneDecimal.format(100 * Math.max(n / total - bounds[0], bounds[1] - n / total))
  : share(n, total);
const stopName = (value) => value === 'stop' ? 'Finished' : label(value);
const percentTooltip = ({ data, seriesName }) => data?.detail ?? seriesName;
const gapName = (value) => ({ no_disposition: 'no disposition recorded', ambiguous_eligibility: 'training eligibility unclear',
  incomplete_rewards: 'incomplete group rewards', retry: 'retry without a disposition' })[value] ?? label(value);

export function FateSummary({ data }) {
  const { count, fates, no_signal: noSignal, drops, gaps } = data.fate_totals;
  if (!count) return <p className="analysis-note">No archived rollouts in this selection.</p>;
  const top = Object.entries(drops).slice(0, 2).map(([name, n]) => label(name) + ' ' + share(n, count));
  const dropped = data.worst_sources.dropped, flat = data.worst_sources.no_signal;
  return <div className="analysis-answer">
    <p><strong>{countText(count)} rollouts</strong> · {share(fates.trained ?? 0, count)} trained ·
      {' '}{share(fates.no_signal ?? 0, count)} no signal
      {' '}({share(noSignal.all_pass ?? 0, count)} all pass, {share(noSignal.all_fail ?? 0, count)} all fail)
      {' '}· {share(fates.dropped ?? 0, count)} dropped{top.length ? ' (' + top.join(', ') + ')' : ''}
      {' '}· {share(fates.unclassified ?? 0, count)} unclassified</p>
    {(dropped || flat) && <p className="analysis-note">
      {dropped && <>Highest dropped share <strong title={dropped.source}>{groupLabel(dropped.source)}</strong>
        {' '}{share(dropped.count, dropped.total)} ({countText(dropped.count)}/{countText(dropped.total)})</>}
      {dropped && flat && ' · '}
      {flat && <>Highest no-signal share <strong title={flat.source}>{groupLabel(flat.source)}</strong>
        {' '}{share(flat.count, flat.total)} ({countText(flat.count)}/{countText(flat.total)})</>}
    </p>}
    {Object.keys(gaps).length > 0 && <details className="analysis-gap"><summary>Why rollouts are unclassified</summary>
      <p className="analysis-note">{Object.entries(gaps).map(([key, n]) => gapName(key) + ' ' + countText(n)).join(' · ')}</p>
    </details>}
  </div>;
}

function useBarBudget() {
  const container = useRef(null);
  const [budget, setBudget] = useState(14);
  useEffect(() => {
    const observer = new ResizeObserver(([entry]) => {
      setBudget(Math.max(6, Math.floor((entry.contentRect.width - 74) / 16)));
    });
    observer.observe(container.current);
    return () => observer.disconnect();
  }, []);
  return [container, budget];
}

function groupedFates(data, domain, budget, tokens) {
  const start = Math.ceil(domain[0]);
  const span = Math.floor(domain[1]) - start + 1;
  const size = Math.max(1, Math.ceil(span / budget));
  const bins = new Map();
  for (const row of data.fate_steps) {
    const index = Math.floor((row.step - start) / size);
    const first = start + index * size;
    const item = bins.get(index) ?? {
      first, last: Math.min(first + size - 1, Math.floor(domain[1])), count: 0, tokenCount: 0, trainedLoss: 0,
      completeYield: true, fates: {}, gaps: {},
    };
    item.count += row.generated;
    item.tokenCount += row.recorded_tokens ?? 0;
    item.trainedLoss += row.yield == null ? 0 : row.yield * row.generated_tokens;
    item.completeYield &&= row.yield != null;
    for (const [key, value] of Object.entries(row.fates)) {
      const current = item.fates[key] ?? { count: 0, tokens: 0 };
      current.count += value.count;
      current.tokens += value.response_tokens ?? 0;
      item.fates[key] = current;
    }
    for (const [key, value] of Object.entries(row.gaps)) item.gaps[key] = (item.gaps[key] ?? 0) + value;
    bins.set(index, item);
  }

  const dropKeys = Object.keys(data.fate_totals.drops);
  const positions = [
    { name: 'Trained', keys: ['trained'], color: PALETTE.trained },
    { name: 'All pass', keys: ['all_pass'], color: PALETTE.all_pass },
    { name: 'All fail / equal', keys: ['all_fail', 'all_equal', 'no_signal'], color: PALETTE.all_fail },
    ...dropKeys.slice(0, 2).map((key, index) => ({ name: label(key), keys: [key], color: index ? PALETTE.dropSecond : PALETTE.drop,
      decal: index ? undefined : { symbol: 'rect', dashArrayX: [1, 0], dashArrayY: [2, 3], rotation: Math.PI / 4,
        color: 'rgba(57, 25, 9, .55)' } })),
    { name: 'Other dropped', keys: dropKeys.slice(2), color: PALETTE.other },
    { name: 'Unclassified', keys: ['unclassified'], color: PALETTE.unclassified },
  ].filter(({ keys }) => keys.some((key) => [...bins.values()].some(({ fates }) => fates[key])));
  const points = [...bins.values()].sort((a, b) => a.first - b.first);
  const series = positions.map(({ name, keys, color, decal }) => ({
    name, type: 'bar', stack: 'share', barWidth: 13, itemStyle: { color, decal },
    data: points.map((bin) => {
      const count = keys.reduce((total, key) => total + (bin.fates[key]?.[tokens ? 'tokens' : 'count'] ?? 0), 0);
      const total = tokens ? bin.tokenCount : bin.count;
      const split = (name === 'Unclassified' ? Object.entries(bin.gaps)
        : keys.map((key) => [key, bin.fates[key]?.[tokens ? 'tokens' : 'count'] ?? 0]))
        .filter(([, n]) => n > 0).map(([key, n]) => (name === 'Unclassified' ? gapName(key) : label(key)) + ' ' + countText(n));
      return { value: [(bin.first + bin.last) / 2, total ? count / total : 0], first: bin.first, last: bin.last,
        keys, detail: 'Step ' + bin.first + (bin.last === bin.first ? '' : '–' + bin.last) + '\n' +
          name + ' · ' + share(count, total) + ' (' + countText(count) + '/' + countText(total) + ')' +
          (split.length > 1 || name === 'Unclassified' ? '\n' + split.join(' · ') : '') };
    }),
  }));
  if (points.some((row) => row.completeYield && row.tokenCount)) {
    series.push(line('Token yield', points.map((bin) => ({ first: bin.first, last: bin.last,
      value: [(bin.first + bin.last) / 2, bin.completeYield && bin.tokenCount ? bin.trainedLoss / bin.tokenCount : null],
      detail: 'Trained loss tokens / generated tokens' })), { itemStyle: { color: '#132a3e' }, showSymbol: true }));
  }
  return { series, colors: [...positions.map((row) => row.color), '#132a3e'], size };
}

export const Waterfall = memo(function Waterfall({ data, inspect, domain }) {
  const [unit, setUnit] = useState('rollouts');
  const [container, budget] = useBarBudget();
  const { series, colors, size } = useMemo(() => groupedFates(data, domain, budget, unit === 'tokens'),
    [data, domain, budget, unit]);
  return <Panel id="analysis-fate" title="Rollout fate">
    <div className="analysis-controls">
      <div className="analysis-segments" aria-label="Fate units">{['rollouts', 'tokens'].map((option) =>
        <button key={option} aria-pressed={unit === option} onClick={() => setUnit(option)}>{label(option)}</button>)}</div>
      <span className="analysis-note">{size === 1 ? 'One lease step per bar' : size + ' lease steps per bar'}</span>
    </div>
    <div ref={container}>
      {series.length ? <>
        <Chart title="Rollout fate by lease policy step" series={series} ratio max={1} domain={domain}
          boundaries={data.boundaries} tooltip={percentTooltip} y={unit === 'tokens' ? 'Share of recorded tokens' : 'Share of rollouts'}
          select={({ data: point }) => inspect({ drill_first: point.first, drill_last: point.last, fate_keys: point.keys?.join(',') })} />
        <Keys names={series.map((row) => row.name)} colors={colors} />
      </> : <p className="analysis-note">No rollout fates in this selection.</p>}
    </div>
    {unit === 'tokens' && data.fate_steps.some((step) => step.response_coverage < step.generated) &&
      <p className="analysis-note">Token shares use archived response tokens. Some rollouts have no token record.</p>}
    {!data.fate_steps.some((step) => step.yield !== null) &&
      <Missing field="trained loss tokens for token yield" producer={data.producer} />}
  </Panel>;
});

const GROUPINGS = [['family', 'Family'], ['source', 'Source'], ['task', 'Task'], ['stop', 'Stop reason'],
  ['reason', 'Fate reason'], ['timeout', 'Timeout kind'], ['lag', 'Lag bucket']];
const COLUMNS = [
  ['label', 'Slice'], ['count', 'Count'], ['trained', 'Trained'], ['no_signal', 'No signal'],
  ['dropped', 'Dropped'], ['drop_reason', 'Top dropped reason'], ['timeouts', 'Timeouts'],
  ['reward', 'Mean reward'], ['length', 'Median tokens'], ['p90', 'P90 tokens'], ['lag', 'Mean lag'],
];

function Statistics({ stats }) {
  return <dl className="analysis-statistics">{Object.entries(stats).map(([name, value]) =>
    <div key={name}><dt>{label(name)}</dt><dd>{display(value)}</dd></div>)}</dl>;
}

function FateMiniBar({ row }) {
  return <span className="analysis-mini-bar" aria-label="Fate shares">
    {[['trained', PALETTE.trained], ['no_signal', PALETTE.all_fail], ['dropped', PALETTE.drop],
      ['unclassified', PALETTE.unclassified]].map(([key, color]) =>
      <i key={key} title={label(key) + ' ' + share(row.fates[key] ?? 0, row.count)}
        style={{ width: share(row.fates[key] ?? 0, row.count), background: color }} />)}
  </span>;
}

export function Slices({ slices, pending, error, filter, change, inspect }) {
  function sort(key) {
    if (key !== 'drop_reason') change({ sort: key, descending: filter.sort === key ? !filter.descending : key !== 'label', offset: 0 });
  }
  return <Panel id="analysis-slices" title="Slices">
    <div className="analysis-controls"><label>Group by
      <select aria-label="Group by" value={filter.group_by} onChange={(event) => change({ group_by: event.target.value, offset: 0 })}>
        {GROUPINGS.map(([key, title]) => <option key={key} value={key}>{title}</option>)}
      </select></label>
      <span className="analysis-note">± shows the wider side of the 95% Wilson interval.</span>
    </div>
    {error && <p className="missing-line" role="alert">{error}</p>}
    {pending && <p className="analysis-note" role="status">Loading slices…</p>}
    {slices?.total ? <>
      <div className="analysis-table-scroll"><table className="analysis-table">
        <thead><tr>{COLUMNS.map(([key, title]) => <th key={key}
          aria-sort={filter.sort === key ? (filter.descending ? 'descending' : 'ascending') : undefined}>
          {key === 'drop_reason' ? title : <button onClick={() => sort(key)}>{title}</button>}</th>)}</tr></thead>
        <tbody>{slices.rows.map((row) => {
          const top = Object.keys(row.drops)[0], timeout = Object.keys(row.timeout_kinds)[0];
          const extra = [share(row.no_signal.all_pass ?? 0, row.count), share(row.no_signal.all_fail ?? 0, row.count)];
          const values = [groupLabel(row.label), countText(row.count),
            ...['trained', 'no_signal', 'dropped'].map((key) => shareCI(row.fates[key] ?? 0, row.count, row.fate_intervals[key])),
            top ? label(top) : '—', shareCI(row.timeouts, row.count, row.timeout_interval), display(row.reward.mean),
            countText(row.length.median), countText(row.p90), display(row.lag.mean)];
          function open(fate, bySource) {
            inspect({ group_by: filter.group_by, group_value_filter: row.label, unrecorded: row.label == null,
              slice: row, ...(bySource ? { pivot: 'source' } : {}), ...(fate ? { fate } : {}) });
          }
          return <tr key={row.label ?? ''}>{values.map((text, i) => <td key={COLUMNS[i][0]}>
            <button className="analysis-text-button" title={i === 0 ? row.label ?? undefined : undefined}
              onClick={() => open(i === 5 ? top : i >= 2 && i <= 4 ? COLUMNS[i][0] : null,
                i === 0 && filter.group_by === 'family')}>{text}</button>
            {i === 0 && <FateMiniBar row={row} />}
            {i === 3 && <small>{extra.join(' / ')} pass / fail</small>}
            {i === 6 && timeout && <small>{label(timeout)}</small>}
          </td>)}</tr>;
        })}</tbody>
      </table></div>
      {filter.group_by === 'source' && <p className="analysis-note">
        Selection and telemetry source labels can name different revisions of the same dataset. Rows preserve each recorded label.
      </p>}
      <Pages total={slices.total} offset={filter.offset} limit={15} change={(offset) => change({ offset })} />
    </> : slices && <p className="analysis-note">No rollout slices in this selection.</p>}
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
    {[['Reward', slice.reward], ['Response tokens', slice.length], ['Attempt elapsed (s)', slice.elapsed], ['Lag', slice.lag]]
      .map(([name, stats]) => <div key={name}><h3>{name}</h3><Statistics stats={stats} /></div>)}
  </details>;
}

export function Stops({ data, inspect, offset, page, domain }) {
  const [metric, setMetric] = useState('stops');
  const { rows, matrix, total, limits, has_elapsed: hasElapsed, has_loops: hasLoops } = data.stops;
  const series = matrix.columns.slice(0, 6).map((stop) => ({
    name: stopName(stop), type: 'bar', stack: 'stop', barMaxWidth: 12,
    data: matrix.steps.map(({ step, count, counts }) => ({ value: [step, (counts[stop] ?? 0) / count], stop,
      detail: 'Step ' + step + ' · ' + stopName(stop) + '\n' + share(counts[stop] ?? 0, count) +
        ' (' + countText(counts[stop] ?? 0) + '/' + countText(count) + ')' })),
  }));
  const openStop = ({ value, data: item }) => inspect({ step: value[0], stop: item.stop === 'unrecorded' ? null : item.stop,
    missing_stop: item.stop === 'unrecorded' });
  const byLength = metric === 'length' && matrix.columns.includes('length');
  const thresholds = reference(.05, 'ScaleRL · 5% generation truncation');
  thresholds.data.push({ yAxis: .1, name: 'ScaleRL · 10% generation truncation' });
  return <Panel id="analysis-stops" title="Stop reasons and timeouts">
    {limits.length > 0 && <p className="analysis-note">Recorded timeout limits · {limits.map(([source, kind, seconds]) =>
      groupLabel(source) + ' ' + label(kind) + ' ' + countText(seconds) + ' s').join(' · ')}</p>}
    {!!series.length && <>
      {matrix.columns.includes('length') && <div className="analysis-controls"><label>Metric
        <select value={metric} onChange={(event) => setMetric(event.target.value)}>
          <option value="stops">Top stop reasons</option><option value="length">Length stops</option>
        </select></label></div>}
      {byLength ? <>
        <Chart title="Recorded length-stop share by lease step" series={[line('Length stops', matrix.steps.map((row) =>
          ({ value: [row.step, (row.counts.length ?? 0) / row.count], stop: 'length' })), { showSymbol: true })]}
          y="Share" ratio domain={domain} boundaries={data.boundaries} threshold={thresholds} select={openStop} />
        <p className="analysis-note">References for generation truncation <a href="https://openreview.net/pdf?id=FMjeC9Msws#page=25"
          title="ScaleRL · 5% and 10% generation truncation references">ScaleRL</a></p>
      </> : <>
        <Chart title="Stop reason shares by lease step" series={series} y="Share" ratio max={1} domain={domain}
          boundaries={data.boundaries} tooltip={percentTooltip} select={openStop} />
        <Keys names={series.map((row) => row.name)} />
      </>}
      <div className="analysis-table-scroll"><table className="analysis-table analysis-stop-matrix">
        <thead><tr><th>Source</th><th>Rollouts</th>{matrix.columns.map((stop) => <th key={stop}>{stopName(stop)}</th>)}</tr></thead>
        <tbody>{matrix.rows.map((row) => <tr key={row.source ?? ''}>
          <th title={row.source ?? undefined}>{groupLabel(row.source)}</th><td>{countText(row.count)}</td>
          {matrix.columns.map((stop) => <td key={stop}
            style={{ background: 'rgb(38 94 135 / ' + (.45 * (row.counts[stop] ?? 0) / row.count) + ')' }}>
            <button className="analysis-text-button" title={countText(row.counts[stop] ?? 0) + ' rollouts'}
              onClick={() => inspect({ source: row.source, missing_source: row.source == null,
                stop: stop === 'unrecorded' ? null : stop, missing_stop: stop === 'unrecorded' })}>
              {share(row.counts[stop] ?? 0, row.count)}</button></td>)}</tr>)}</tbody>
      </table></div>
    </>}
    {total > 0 && <details className="analysis-details"><summary>Timeouts by step and source</summary>
      <div className="analysis-table-scroll"><table className="analysis-table">
        <thead><tr>{['Lease step', 'Source', 'Timeout kind', 'Count', 'Limit (s)', 'Deadline elapsed (s)', 'Attempt elapsed (s)', 'Loop hits'].map((name) =>
          <th key={name}>{name}</th>)}</tr></thead>
        <tbody>{rows.map((row) => <tr key={JSON.stringify([row.step, row.source, row.stop, row.timeout, row.limit])}>
          <td><button className="analysis-text-button" onClick={() => inspect({
            step: row.step, source: row.source, missing_source: row.source == null, stop: row.stop, missing_stop: row.stop == null,
            timeout: row.timeout, timeout_limit: row.limit, missing_limit: row.limit == null,
          })}>{row.step}</button></td>
          <td title={row.source ?? undefined}>{groupLabel(row.source)}</td>
          <td>{label(row.timeout)}</td><td>{countText(row.count)}</td><td>{countText(row.limit)}</td>
          <td>{row.elapsed.count ? <details><summary>Median {display(row.elapsed.median)}</summary>
            {row.limit > 0 && <meter value={Math.min(1, row.elapsed.p90 / row.limit)} min="0" max="1"
              title="P90 elapsed relative to the configured timeout limit" />}
            <Statistics stats={row.elapsed} /></details> : '—'}</td>
          <td>{row.attempt_elapsed.count ? <details><summary>Median {display(row.attempt_elapsed.median)}</summary>
            <Statistics stats={row.attempt_elapsed} /></details> : '—'}</td>
          <td>{row.loops == null ? '—' : Object.entries(row.loops).map(([detector, n]) => detector + ' ' + n).join(', ') || '0'}</td>
        </tr>)}</tbody>
      </table></div>
      <Pages total={total} offset={offset} limit={15} change={page} />
    </details>}
    <Missing fields={[!series.length && 'rollout stop reasons', !limits.length && 'configured timeout limits',
      !hasElapsed && 'elapsed time within the deadline', !hasLoops && 'per-rollout loop hits']} producer={data.producer} />
  </Panel>;
}

const SIGNALS = [
  ['log_ratio_abs_p99', 'Absolute log ratio p99'], ['log_ratio_abs_max', 'Absolute log ratio max'],
  ['frac_outside_0_5_2', 'Ratio outside [0.5, 2]'], ['log_ratio_abs_p50', 'Absolute log ratio p50'],
  ['kl_k1', 'KL (k1)'], ['ess_fraction', 'ESS fraction'],
];
const VERL = 'https://verl.readthedocs.io/en/latest/algo/rollout_corr.html';

export const Mismatch = memo(function Mismatch({ data, inspect, scatter, domain }) {
  const [metric, setMetric] = useState(SIGNALS[0][0]);
  const [scope, setScope] = useState('all');
  const scopes = [...new Set(Object.keys(data.mismatch).map((name) => name.split('/')[0]))].sort();
  const availableScopes = scope === 'all' ? scopes : [scope];
  const charts = availableScopes.flatMap((name) => {
    const points = data.mismatch[name + '/' + metric];
    if (!points?.length) return [];
    const values = new Map(points);
    return [line(name, data.updates.map(({ step }) => ({ value: [step, values.get(step) ?? null], lag: name })),
      { showSymbol: true })];
  });
  const tis = data.updates.map((row) => [row.step, row.tis_truncated_fraction]);
  const cap = data.tis_caps;
  const lag = new Map();
  for (const row of data.lag_events) {
    const counts = lag.get(row.step) ?? {};
    counts[row.lag] = (counts[row.lag] ?? 0) + row.groups;
    lag.set(row.step, counts);
  }
  const byRollout = !lag.size;
  if (byRollout) {
    for (const row of data.fate_steps) if (Object.keys(row.lags).length) lag.set(row.step, row.lags);
  }
  const buckets = [...new Set([...lag.values()].flatMap(Object.keys))].sort((a, b) => a.localeCompare(b, undefined, { numeric: true }));
  const lagSeries = buckets.map((bucket) => ({
    name: 'Lag ' + bucket, type: 'bar', stack: 'lag', barMaxWidth: 12,
    data: [...lag].map(([step, counts]) => ({ value: [step, counts[bucket] ?? 0], bucket })),
  }));
  function openStep({ value, data: point }) {
    const lag = point.lag?.replace('staleness', '');
    inspect({ step: value[0], consumed: true, ...(lag && lag !== 'pooled' ? { group_by: 'lag', group_value_filter: lag } : {}) });
  }
  const threshold = metric === 'kl_k1' ? reference(.1, 'verl · KL > 0.1')
    : metric === 'ess_fraction' ? reference(.3, 'verl · ESS < 0.3') : undefined;
  const heading = SIGNALS.find(([id]) => id === metric)[1];
  return <Panel id="analysis-mismatch" title="Lag and mismatch">
    <p className="analysis-note">{data.unit_ppo_ratio
      ? 'Recorded optimizer updates use one step per batch and a PPO ratio of 1. Mismatch compares trainer and vLLM log probabilities.'
      : 'Trainer mismatch compares recorded behavior and trainer log probabilities across the update.'}</p>
    <div className="analysis-subgrid">
      {buckets.length > 0 && <div><h3>Policy lag</h3>
        <Chart title="Policy step lag distribution" series={lagSeries} y={byRollout ? 'Rollouts' : 'Groups'} domain={domain}
          boundaries={data.boundaries} select={byRollout ? ({ value, data }) =>
            inspect({ drill_first: value[0], drill_last: value[0], group_by: 'lag', group_value_filter: data.bucket }) : undefined} />
        <Keys names={lagSeries.map(({ name }) => name)} />
      </div>}
      <div><h3>Unclipped mismatch</h3>
        <div className="analysis-controls">
          <label>Lag bucket <select aria-label="Lag bucket" value={scope} onChange={(event) => setScope(event.target.value)}>
            <option value="all">All recorded</option>{scopes.map((value) => <option key={value}>{value}</option>)}</select></label>
          <label>Metric <select aria-label="Mismatch metric" value={metric} onChange={(event) => setMetric(event.target.value)}>
            {SIGNALS.map(([key, title]) => <option key={key} value={key}>{title}</option>)}</select></label>
        </div>
        {charts.length ? <>
          <Chart title="Unclipped trainer versus behavior mismatch" series={charts} domain={domain} select={openStep}
            boundaries={data.boundaries} threshold={threshold} ratio={metric === 'frac_outside_0_5_2' || metric === 'ess_fraction'} />
          <Keys names={charts.map((row) => row.name)} />
          {threshold && <p className="analysis-note"><a href={VERL} title="verl · KL above 0.1 or ESS below 0.3">verl reference</a></p>}
        </> : <p className="analysis-note">{heading} has no observations for this bucket and range.</p>}
      </div>
      {tis.some(([, value]) => value !== null) && <div><h3>TIS truncated fraction</h3>
        <Chart title="TIS truncated fraction" ratio domain={domain} boundaries={data.boundaries}
          series={[line('TIS truncated fraction', tis, { showSymbol: true })]} select={openStep} />
        {cap.length > 0 && <p className="analysis-note">Recorded TIS cap {cap.join(', ')}</p>}
      </div>}
      {data.scatter_available && scatter}
    </div>
    <Missing fields={[!buckets.length && 'policy lag', !charts.length && heading, !cap.length && 'recorded TIS cap',
      !data.scatter_available && 'rollout scatter and flagged token traces']} producer={data.producer} />
  </Panel>;
});

const HEALTH = [
  ['raw_grad_norm', 'Raw gradient norm'], ['grad_norm_z', 'Robust gradient z-score'],
  ['entropy', 'Policy entropy'], ['loss', 'Loss'],
  ['clip_low_fraction', 'PPO clip low fraction'], ['clip_high_fraction', 'PPO clip high fraction'],
];

export const Health = memo(function Health({ data, inspect, domain }) {
  const [signal, setSignal] = useState('raw_grad_norm');
  const title = HEALTH.find(([key]) => key === signal)[1];
  const points = data.updates.map((row) => [row.step, typeof row[signal] === 'number' ? row[signal] : null]);
  const spikes = data.updates.filter((row) => row.grad_norm_z > 6 || typeof row.raw_grad_norm === 'string');
  const skipped = data.updates.filter((row) => row.skipped);
  const graded = data.updates.some((row) => row.grad_clipped !== null || row.grad_clip_threshold !== null);
  const threshold = signal === 'grad_norm_z' ? reference(6, 'marin#13540 · robust z > 6') : undefined;
  const top = threshold ? Math.ceil(Math.max(6.01, ...points.map(([, value]) => value ?? 0)) / 10) * 10 : undefined;
  const band = threshold ? { markArea: { itemStyle: { color: '#d8755840' }, silent: true,
    data: [[{ name: 'Robust z > 6 · marin#13540', yAxis: 6 }, { yAxis: top }]] } } : {};
  const open = (step) => inspect({ step, consumed: true, group_by: 'family' });
  return <Panel id="analysis-health" title="Update health">
    <div className="analysis-controls"><label>Metric
      <select aria-label="Update health metric" value={signal} onChange={(event) => setSignal(event.target.value)}>
        {HEALTH.map(([key, name]) => <option key={key} value={key}>{name}</option>)}
      </select></label>
      <span className="analysis-note">Robust z uses the previous 20 recorded updates</span>
    </div>
    {points.some(([, value]) => value !== null) && <Chart title={title} domain={domain} max={top} boundaries={data.boundaries} series={[
      line(title, points, { showSymbol: true, ...band }),
      { name: 'Grad spike', type: 'scatter', symbolSize: 8, itemStyle: { color: '#a65443' },
        data: spikes.filter((row) => typeof row[signal] === 'number').map((row) => [row.step, row[signal]]) },
    ]} ratio={signal.endsWith('_fraction')} select={({ value }) => open(value[0])} threshold={threshold} />}
    <div className="analysis-controls">
      {spikes.map((row) => <button key={row.step} className="analysis-spike" onClick={() => open(row.step)}>
        Step {row.step} · grad {display(row.raw_grad_norm)} · z {display(row.grad_norm_z)}</button>)}
      {data.updates.some((row) => row.skipped !== null) && <span>{skipped.length} recorded skips</span>}
      {graded && <span>{data.updates.some((row) => row.grad_clip_threshold != null)
        ? 'Grad clip threshold ' + display(data.updates.at(-1)?.grad_clip_threshold) + ' · '
          + data.updates.filter((row) => row.grad_clipped).length + ' active'
        : 'Gradient clipping off for recorded updates'}</span>}
      <a className="analysis-note" href="https://github.com/marin-community/marin/issues/13540"
        title="Marin #13540 · gradient spike reference at robust z > 6">Grad reference</a>
    </div>
    {skipped.map((row) => <p className="analysis-note" key={row.step}>Step {row.step} skipped · {row.skip_reason ?? 'reason unrecorded'}</p>)}
    {data.updates.filter((row) => row.nonfinite_counts && Object.values(row.nonfinite_counts).some(Boolean)).map((row) =>
      <p className="analysis-note" key={row.step}>Step {row.step} · nonfinite {Object.entries(row.nonfinite_counts)
        .map(([field, count]) => field + ' ' + count).join(', ')}</p>)}
    <Missing fields={[!points.some(([, value]) => value !== null) && title, !graded && 'gradient clipping',
      !data.updates.some((row) => row.nonfinite_counts !== null) && 'nonfinite counts',
      !data.updates.some((row) => row.skipped !== null) && 'skipped updates and reasons']} producer={data.producer} />
  </Panel>;
});
