import { memo, useMemo, useState } from 'react';
import { Chart, display, groupLabel, Keys, label, line, Missing, Panel, palette, percent, reference } from './Chart.jsx';

const PALETTE = { trained: '#14784f', all_pass: '#99c8e4', all_fail: '#4969a7', drop: '#bc502f',
  dropSecond: '#ecaa54', other: '#87919c', unclassified: '#eef1f4' };
const HATCH = '#8a98a6';
const compactCount = new Intl.NumberFormat('en-US', { maximumFractionDigits: 0 });
const oneDecimal = new Intl.NumberFormat('en-US', { minimumFractionDigits: 1, maximumFractionDigits: 1 });
const countText = (n) => n == null ? '—' : compactCount.format(n);
const share = (n, total) => total ? (n && 100 * n / total < .05 ? '<0.1%' : oneDecimal.format(100 * n / total) + '%') : '—';
const tableShare = (n, total) => n ? share(n, total) : '—';
const shareCI = (n, total, bounds) => n && bounds
  ? share(n, total) + ' ±' + oneDecimal.format(100 * Math.max(n / total - bounds[0], bounds[1] - n / total))
  : tableShare(n, total);
const stopName = (value) => value === 'finished' || value === 'stop' ? 'Finished' : label(value);
const percentTooltip = ({ data, seriesName }) => data?.detail ?? seriesName;
const gapName = (value) => ({ no_disposition: 'Finelog disposition missing', ambiguous_eligibility: 'training eligibility unclear',
  incomplete_rewards: 'incomplete group rewards', retry: 'retry without a disposition', in_flight: 'groups still in flight at capture' })[value] ?? label(value);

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
      {' '}· {share(fates.unclassified ?? 0, count)} unclassified
      {gaps.no_disposition > 0 && <> ({share(gaps.no_disposition, count)} of rollouts lack a Finelog disposition)</>}
      {fates.unclassified > 0 && <> · <a href={data.producer}>#13560</a> records every fate</>}</p>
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

const stepLabel = (row) => 'Step ' + row.first + (row.last === row.first ? '' : '–' + row.last);

function fateSeries(data, unit) {
  const { bins, categories } = data.fate_chart;
  const drops = Object.keys(data.fate_totals.drops);
  const names = { trained: 'Trained', all_pass: 'All pass', all_fail: 'All fail / equal',
    other_dropped: 'Other dropped', unclassified: 'Unclassified' };
  const series = Object.entries(categories).map(([key, keys]) => {
    const name = names[key] ?? label(key);
    const color = PALETTE[key] ?? (key === 'other_dropped' ? PALETTE.other : key === drops[0] ? PALETTE.drop : PALETTE.dropSecond);
    const hatch = key === 'unclassified' ? HATCH : key === drops[0] ? '#873d25' : undefined;
    return { name, type: 'bar', stack: 'share', barWidth: 13, itemStyle: { color, hatch },
      data: bins.flatMap((bin) => {
        const segment = bin.segments[key];
        if (!segment) return [];
        const [bottom, top, n] = segment[unit];
        const split = Object.entries(key === 'unclassified' ? bin.gaps : segment[unit + '_split'] ?? {})
          .map(([reason, count]) => (key === 'unclassified' ? gapName(reason) : label(reason)) + ' ' + countText(count));
        return [{ value: [(bin.first + bin.last) / 2, top - bottom], bottom, first: bin.first, last: bin.last,
          keys, detail: `${stepLabel(bin)} · ${name}\n${share(n, bin[unit])} (${countText(n)}/${countText(bin[unit])} ${unit})` +
            (split.length ? '\n' + split.join(' · ') + (key === 'unclassified' && unit === 'tokens' ? ' rollouts by reason' : '') : '') }];
      }),
    };
  });
  if (bins.some((row) => row.yield != null)) {
    series.push(line('Token yield', bins.map((bin) => ({ first: bin.first, last: bin.last,
      value: [(bin.first + bin.last) / 2, bin.yield], detail: stepLabel(bin) + ' · Token yield ' + percent(bin.yield) })),
    { itemStyle: { color: '#132a3e' }, showSymbol: true }));
  }
  return series;
}

export const Waterfall = memo(function Waterfall({ data, inspect, domain }) {
  const [unit, setUnit] = useState('rollouts');
  const { bins, size } = data.fate_chart;
  const series = useMemo(() => fateSeries(data, unit), [data, unit]);
  return <Panel id="analysis-fate" title="Rollout fate">
    <div className="analysis-controls">
      <div className="analysis-segments" aria-label="Fate units">{['rollouts', 'tokens'].map((option) =>
        <button key={option} aria-pressed={unit === option} onClick={() => setUnit(option)}>{label(option)}</button>)}</div>
      <span className="analysis-note">{size === 1 ? 'One lease step per bar' : size + ' lease steps per bar'}</span>
    </div>
    <div>
      {series.length ? <>
        <Chart title="Rollout fate by lease policy step" series={series} ratio max={1} domain={domain}
          boundaries={data.boundaries} tooltip={percentTooltip} y={unit === 'tokens' ? 'Share of recorded tokens' : 'Share of rollouts'}
          select={({ data: point }) => inspect({ drill_first: point.first, drill_last: point.last, fate_keys: point.keys?.join(',') })} />
        <Keys names={series.map((row) => row.name)} colors={series.map((row) => row.itemStyle.color)}
          hatches={series.map((row) => row.itemStyle.hatch)} />
      </> : <p className="analysis-note">No rollout fates in this selection.</p>}
    </div>
    {data.fate_totals.gaps.in_flight > 0 && <p className="analysis-note">
      {countText(data.fate_totals.gaps.in_flight)} archived rollouts belong to groups still in flight at capture.</p>}
    {unit === 'tokens' && bins.some((bin) => bin.response_coverage < bin.rollouts) &&
      <p className="analysis-note">Token shares use archived response tokens. Some rollouts have no token record.</p>}
    {!bins.some((bin) => bin.yield !== null) &&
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
const MINI_KEYS = ['trained', 'no_signal', 'dropped', 'unclassified'];
const MINI_COLORS = [PALETTE.trained, PALETTE.all_fail, PALETTE.drop, PALETTE.unclassified];

function SourceName({ source }) {
  if (!source) return 'Unrecorded';
  const [name, revision] = source.replace(/^hf:\/\/datasets\//, '').split('@');
  const separator = name.indexOf(':');
  const origin = separator >= 0 ? name.slice(0, separator) : null;
  const pinned = revision?.match(/^[0-9a-f]{40}(?:\/|$)/i);
  const version = pinned ? 'Revision ' + pinned[0].slice(0, 10) : revision;
  return <span title={source}>{groupLabel(name.slice(separator + 1))}
    {(origin || version) && <small>{[origin, version].filter(Boolean).join(' · ')}</small>}</span>;
}

function Statistics({ stats }) {
  return <dl className="analysis-statistics">{Object.entries(stats).map(([name, value]) =>
    <div key={name}><dt>{label(name)}</dt><dd>{display(value)}</dd></div>)}</dl>;
}

function FateMiniBar({ row }) {
  const split = MINI_KEYS.map((key) => label(key) + ' ' + tableShare(row.fates[key] ?? 0, row.count)).join(' · ');
  return <span className="analysis-mini-bar" role="img" aria-label={split} title={split}>
    {MINI_KEYS.map((key, i) => <i key={key} className={key === 'unclassified' ? 'is-unclassified' : undefined}
      style={{ width: 100 * (row.fates[key] ?? 0) / row.count + '%', backgroundColor: MINI_COLORS[i] }} />)}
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
      <Keys names={MINI_KEYS.map(label)} colors={MINI_COLORS} hatches={[null, null, null, HATCH]} />
      <p className="analysis-note analysis-scroll-hint">Scroll the table for more slice statistics.</p>
      <div className="analysis-table-scroll"><table className="analysis-table">
        <thead><tr>{COLUMNS.map(([key, title]) => <th key={key}
          aria-sort={filter.sort === key ? (filter.descending ? 'descending' : 'ascending') : undefined}>
          {key === 'drop_reason' ? title : <button onClick={() => sort(key)}>{title}</button>}</th>)}</tr></thead>
        <tbody>{slices.rows.map((row) => {
          const top = Object.keys(row.drops)[0], timeout = Object.keys(row.timeout_kinds)[0];
          const extra = [tableShare(row.no_signal.all_pass ?? 0, row.count), tableShare(row.no_signal.all_fail ?? 0, row.count)];
          const values = [filter.group_by === 'source' ? <SourceName source={row.label} /> : groupLabel(row.label), countText(row.count),
            ...['trained', 'no_signal', 'dropped'].map((key) => shareCI(row.fates[key] ?? 0, row.count, row.fate_intervals[key])),
            top ? label(top) : '—', shareCI(row.timeouts, row.count, row.timeout_interval), display(row.reward.mean),
            countText(row.length.median), countText(row.p90), row.lag.mean == null ? '—' : oneDecimal.format(row.lag.mean)];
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

export const Stops = memo(function Stops({ data, inspect, offset, page, domain }) {
  const [metric, setMetric] = useState('stops');
  const { rows, matrix, total, limits, has_elapsed: hasElapsed, has_loops: hasLoops } = data.stops;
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
  return <Panel id="analysis-stops" title="Stop reasons and timeouts">
    {limits.length > 0 && <p className="analysis-note">Recorded timeout limits · {limits.map(([source, kind, seconds]) =>
      groupLabel(source) + ' ' + label(kind) + ' ' + countText(seconds) + '\u00a0s').join(' · ')}</p>}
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
      <p className="analysis-note">{data.fate_chart.size === 1 ? 'One lease step per bar.' : `${data.fate_chart.size} lease steps per bar.`}
        {' '}Heat compares sources within each reason. Rows are ordered by non-finished share.</p>
      <p className="analysis-note analysis-scroll-hint">Scroll the matrix for more stop reasons.</p>
      <div className="analysis-table-scroll"><table className="analysis-table analysis-stop-matrix">
        <thead><tr><th>Source</th><th>Rollouts</th>{matrixColumns.map((stop) => <th key={stop}>{stopName(stop)}</th>)}</tr></thead>
        <tbody>{matrix.rows.map((row) => <tr key={row.source ?? ''}>
          <th><SourceName source={row.source} /></th><td>{countText(row.count)}</td>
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
const LAG_COLORS = [palette[0], palette[1], palette[2], palette[3], '#7197c3', palette[5]];
const lagName = (scope) => scope === 'pooled' ? 'Pooled' : scope.replace(/^staleness/, 'Lag ');

export const Mismatch = memo(function Mismatch({ data, inspect, scatter, domain }) {
  const [metric, setMetric] = useState(SIGNALS[0][0]);
  const [scope, setScope] = useState('all');
  const scopes = useMemo(() => [...new Set(Object.keys(data.mismatch).map((name) => name.split('/')[0]))].sort(), [data.mismatch]);
  const charts = useMemo(() => (scope === 'all' ? scopes : [scope]).flatMap((name) => {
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
  const lagSeries = useMemo(() => ['0', '1', '2', '3', '4-7', '8+'].flatMap((bucket, index) => {
    const points = data.lag_events.filter((row) => row.lag === bucket);
    return points.length ? [{ name: 'Lag ' + bucket.replace('-', '–'), type: 'bar', stack: 'lag', barMaxWidth: 12,
      itemStyle: { color: LAG_COLORS[index] },
      data: points.map((row) => ({ value: [row.step, row.count], bucket,
        detail: `Consume step ${row.step} · Lag ${bucket}\n${countText(row.count)} ${data.lag_unit}` })),
    }] : [];
  }), [data.lag_events, data.lag_unit]);
  const tokenAge = useMemo(() => [['Mean', data.token_age.mean], ['Maximum', data.token_age.max]].flatMap(([name, points]) => {
    if (!points?.length) return [];
    const recorded = new Map(points);
    return [line(name, data.updates.map(({ step }) => [step, recorded.get(step) ?? null]), { showSymbol: true })];
  }), [data.token_age, data.updates]);
  function openStep({ value, data: point }) {
    const lag = point.lag?.replace('staleness', '');
    inspect({ step: value[0], consumed: true, ...(lag && lag !== 'pooled' ? { group_by: 'lag', group_value_filter: lag } : {}) });
  }
  const threshold = useMemo(() => metric === 'kl_k1' ? reference(.1, 'verl · KL > 0.1')
    : metric === 'ess_fraction' ? reference(.3, 'verl · ESS < 0.3') : undefined, [metric]);
  const [, heading, units] = SIGNALS.find(([id]) => id === metric);
  return <Panel id="analysis-mismatch" title="Lag and mismatch">
    <p className="analysis-note">{data.unit_ppo_ratio
      ? 'Recorded optimizer updates use one step per batch and a PPO ratio of 1. Mismatch compares trainer and vLLM log probabilities.'
      : 'Trainer mismatch compares recorded behavior and trainer log probabilities across the update.'}</p>
    <div className="analysis-subgrid">
      {lagSeries.length > 0 && <div><h3>Policy lag</h3>
        <p className="analysis-note">Consume step minus the rollout lease step, counted per {byRollout ? 'rollout' : 'group'}.</p>
        <Chart title="Policy step lag distribution" series={lagSeries} y={byRollout ? 'Consumed rollouts' : 'Consumed groups'} domain={domain}
          tooltip={percentTooltip}
          boundaries={data.boundaries} select={byRollout ? ({ value, data }) =>
            inspect({ step: value[0], consumed: true, group_by: 'lag', group_value_filter: data.bucket }) : undefined} />
        <Keys names={lagSeries.map(({ name }) => name)} colors={lagSeries.map(({ itemStyle }) => itemStyle.color)} />
      </div>}
      <div><h3>Unclipped mismatch</h3>
        <div className="analysis-controls">
          <label>Lag bucket <select aria-label="Lag bucket" value={scope} onChange={(event) => setScope(event.target.value)}>
            <option value="all">All recorded</option>{scopes.map((value) => <option key={value} value={value}>{lagName(value)}</option>)}</select></label>
          <label>Metric <select aria-label="Mismatch metric" value={metric} onChange={(event) => setMetric(event.target.value)}>
            {SIGNALS.map(([key, title]) => <option key={key} value={key}>{title}</option>)}</select></label>
        </div>
        {charts.length ? <>
          <Chart title="Unclipped trainer versus behavior mismatch" series={charts} y={units} domain={domain} select={openStep}
            boundaries={data.boundaries} threshold={threshold} ratio={metric === 'frac_outside_0_5_2' || metric === 'ess_fraction'} />
          <Keys names={charts.map((row) => row.name)} />
          {threshold && <p className="analysis-note"><a href={VERL} title="verl · KL above 0.1 or ESS below 0.3">verl reference</a></p>}
        </> : <p className="analysis-note">{heading} has no observations for this bucket and range.</p>}
      </div>
      {tokenAge.length > 0 && <div><h3>Loss-token age</h3>
        <p className="analysis-note">Policy versions between generation and consumption, measured for loss-bearing tokens.</p>
        <Chart title="Loss-token policy age" y="Policy versions" domain={domain} boundaries={data.boundaries}
          series={tokenAge} select={({ value }) => inspect({ step: value[0], consumed: true })} />
        <Keys names={tokenAge.map(({ name }) => name)} />
      </div>}
      {tisValues.length > 0 && <div><h3>TIS truncated fraction</h3>
        <p className="analysis-note">Median {percent((tisValues[Math.floor((tisValues.length - 1) / 2)] +
          tisValues[Math.floor(tisValues.length / 2)]) / 2)} of loss-bearing tokens.
          {cap.length > 0 && <> {data.tis_caps.length ? 'Recorded' : 'Recipe'} cap {cap.map((value) =>
            `${display(value)} → log ${Math.log(value).toFixed(2)}`).join(' · ')}.</>}</p>
        <Chart title="TIS truncated fraction" ratio y="Share of loss-bearing tokens" domain={domain} boundaries={data.boundaries}
          series={tis} select={openStep} />
      </div>}
      {data.scatter_available && scatter}
    </div>
    {!tokenAge.length && <p className="analysis-note">Loss-token age requires the learner’s token-weighted policy-version metrics.</p>}
    <Missing fields={[!lagSeries.length && 'policy lag', !charts.length && heading, !data.tis_caps.length && 'recorded TIS cap',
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
