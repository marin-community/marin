import { memo, useMemo, useState } from 'react';
import { Chart, DeferredPanel, groupLabel, Keys, Panel, label, line } from './Chart.jsx';
import { SourceMatrix } from './Findings.jsx';
import { count, LOSS_STAGES, lossReason, share, stageName, STAGES, trendName } from './findingLabels.js';

const GENERATION_TIMEOUTS = 'generation_timeouts';
const HATCH = '#8a98a6';
const SMALL_SHARE = 0.025;
const NO_SOURCES = [];

const ReasonSources = memo(function ReasonSources({ sources, stage, reason, inspect }) {
  const show = ({ name, rollouts, generated }) => <button type="button" key={name ?? ''} className="analysis-text-button"
    title={name ?? undefined} onClick={() => inspect({ loss_stage: stage, loss_reasons: reason,
      ...(name == null ? { missing_source: true } : { source: name }) })}>
    {groupLabel(name)} · {count(rollouts)} ({share(rollouts, generated)} of source)
  </button>;
  return <div className="stage-sources">{sources.slice(0, 3).map(show)}
    {sources.length > 3 && <details><summary>+{sources.length - 3} more</summary>{sources.slice(3).map(show)}</details>}
  </div>;
});

function FunnelRow({ row, total, unit, inspect, records, missing }) {
  const measure = unit === 'rollouts' ? 0 : 1;
  const generated = total[measure];
  const entered = row.entering[measure], amount = row.count[measure];
  const isTrained = row.stage === 'trained';
  const reasons = Object.entries(row.reasons).sort(([, a], [, b]) => b[measure] - a[measure] || b[0] - a[0]);
  const gap = reasons.reduce((sum, [key, size]) => sum + (missing.has(key) ? size[measure] : 0), 0);
  const loss = amount - gap;
  const small = reasons.filter(([key, size], index) => !missing.has(key) && reasons.length > 2 && index > 0 && size[measure] < SMALL_SHARE * generated);
  const prominent = reasons.filter((item) => !small.includes(item));
  const hover = reasons.map(([key, size]) => lossReason(key) + ' · ' + count(size[measure])).join('\n');
  const open = (keys) => inspect({ loss_stage: row.stage, loss_reasons: keys.join(',') });
  const displayReason = ([key, size], index) =>
    <div key={key} className="stage-detail" data-missing={missing.has(key)}>
      <button type="button" className="stage-reason" style={{ '--reason-strength': (100 - index % 3 * 22) + '%' }}
        onClick={() => open([key])} aria-label={stageName(row.stage) + ' · ' + lossReason(key) + ' · ' + count(size[measure]) + ' ' + unit}>
        {lossReason(key)} <strong>{count(size[measure])}</strong>{missing.has(key) && <> · missing record</>}
      </button>
      <ReasonSources sources={records[key]?.sources ?? NO_SOURCES} stage={row.stage} reason={key} inspect={inspect} />
    </div>;
  return <div className="stage-row" data-stage={row.stage} style={{ '--stage-color': STAGES[row.stage][1] }}>
    <div className="stage-row-heading"><h3>{stageName(row.stage)}</h3>
      <span>{(loss > 0 || gap === 0) && <><strong>{count(loss)}</strong> {isTrained ? unit : 'lost'} · {share(loss, generated)} of generated
        {!isTrained && <> · {share(loss, entered)} of {count(entered)} entering</>}</>}
        {gap > 0 && <>{loss > 0 && ' · '}<strong>{count(gap)}</strong> missing {unit === 'tokens' ? 'record tokens' : 'records'}</>}</span></div>
    <div className="stage-track" title={hover}>
      <div className="stage-entering" style={{ width: (generated ? 100 * entered / generated : 0) + '%' }}>
        {prominent.map(([key, size], index) => size[measure] > 0 && <button key={key} type="button" className="stage-loss" data-missing={missing.has(key)}
          style={{ flexGrow: size[measure], '--reason-strength': (100 - index % 3 * 22) + '%' }}
          title={lossReason(key) + ' · ' + count(size[measure])} aria-label={stageName(row.stage) + ' bar · ' + lossReason(key)}
          onClick={() => open([key])} />)}
        {small.some(([, size]) => size[measure] > 0) && <button type="button" className="stage-loss stage-small"
          style={{ flexGrow: small.reduce((size, [, part]) => size + part[measure], 0) }}
          title={small.map(([key, size]) => lossReason(key) + ' · ' + count(size[measure])).join('\n')}
          aria-label={stageName(row.stage) + ' bar · ' + small.length + ' small reasons'}
          onClick={() => open(small.map(([key]) => key))} />}
        <span className="stage-through" style={{ flexGrow: Math.max(0, entered - amount) }} />
      </div>
    </div>
    {!isTrained && reasons.length > 0 && <div className="stage-reasons">
      {prominent.map(displayReason)}
      {small.length === 1 && displayReason(small[0], prominent.length)}
      {small.length > 1 && <details className="stage-small-reasons">
        <summary>+{small.length} small</summary><div>{small.map(displayReason)}</div>
      </details>}
    </div>}
  </div>;
}

function TrainerUnavailable({ producer }) {
  return <span className="analysis-note">Not recorded for this run · <a href={producer}>#13560</a></span>;
}

function StageTrend({ funnel, findings, unit, boundaries, domain, inspect, producer }) {
  const [selection, select] = useState(null);
  const change = findings.change;
  const focus = selection ?? change?.key ?? '';
  const index = unit === 'rollouts' ? 0 : 1;
  const unknownView = focus === 'unknown';
  const custom = change?.points && change.key === focus ? findings.issues[focus] : null;
  const series = useMemo(() => {
    const denominator = (row) => unknownView ? row.generated[index] : row.low_coverage ? 0 : row.evidenced[index];
    const lines = (focus ? [focus] : LOSS_STAGES).flatMap((stage) => {
      if (!funnel.steps.some((row) => denominator(row) && (focus || row[stage]?.[index]))) return [];
      const color = STAGES[custom?.stage ?? stage]?.[1] ?? STAGES.generation[1];
      return [line(trendName(stage), funnel.steps.map((row) => {
        const lost = (custom ? change.points[row.step]?.[index] : row[stage]?.[index]) ?? 0;
        const total = denominator(row);
        return {
          value: [row.step, total ? lost / total : null], step: row.step, stage, lost,
          detail: 'Lease step ' + row.step + ' · ' + trendName(stage) + '\n' +
            count(lost) + '/' + count(total) + ' ' + unit + (unknownView ? '' : ' with stage evidence') + ' · ' + share(lost, total),
        };
      }), { itemStyle: { color }, showSymbol: true })];
    });
    const gaps = unknownView ? [] : funnel.steps.filter((row) => row.low_coverage).map((row) => ({
      value: [row.step, 0], step: row.step, stage: 'unknown', lost: row.unknown[0],
      detail: 'Lease step ' + row.step + '\n' + count(row.unknown[0]) + ' of ' +
        count(row.generated[0]) + ' rollouts have no stage evidence',
    }));
    if (gaps.length) lines.push({
      name: 'Low stage coverage', type: 'scatter', hollow: true, symbolSize: 7,
      itemStyle: { color: STAGES.unknown[1] }, data: gaps,
    });
    return lines;
  }, [funnel, focus, index, unit, unknownView, custom, change]);
  function drill({ data: point }) {
    if (!point.lost) return;
    const timeout = point.stage === GENERATION_TIMEOUTS;
    inspect({
      step: point.step, loss_stage: timeout ? 'generation' : custom && point.stage === focus ? custom.stage : point.stage,
      loss_reasons: timeout ? funnel.generation_timeout_reasons.join(',') : custom && point.stage === focus ? focus : undefined,
      missing_record: point.stage === 'unknown',
    });
  }
  return <Panel id="analysis-stage-trend" title="Stage losses by lease step">
    <div className="analysis-controls"><label>Show <select value={focus} onChange={(event) => select(event.target.value)}>
      <option value="">All loss stages</option>
      {[...LOSS_STAGES, GENERATION_TIMEOUTS, 'unknown', ...(change?.points ? [change.key] : [])].map((stage) =>
        <option key={stage} value={stage}>{trendName(stage)}</option>)}
    </select></label></div>
    {change && focus === change.key && <p className="analysis-note">Largest rise across resume {findings.resume} · {share(change.before, 1)} to {share(change.after, 1)} of evidenced rollouts in the adjacent {findings.window}-step windows.</p>}
    {focus === 'trainer' && !funnel.trainer_recorded ? <TrainerUnavailable producer={producer} /> : series.length ? <>
      <Chart title="Stage loss share by lease step" series={series} domain={domain} boundaries={boundaries}
        labelResumes ratio y={unit === 'tokens' ? 'Share of recorded response tokens' : 'Share of rollouts'}
        tooltip={({ data }) => data?.detail} select={drill} />
      <Keys names={series.map((row) => row.name)} colors={series.map((row) => row.itemStyle.color)}
        hatches={series.map((row) => row.name === 'Unknown stage' ? HATCH : null)} />
      {!unknownView && <p className="analysis-note">Loss shares use {unit === 'tokens' ? 'recorded response tokens from ' : ''}
        rollouts with stage evidence. Hollow points mark steps where over half of rollouts lack stage evidence.</p>}
    </> : <p className="analysis-note">No recorded losses in this selection.</p>}
  </Panel>;
}

function Funnel({ data, inspect, unit, select }) {
  const { funnel, findings } = data;
  const stops = Object.entries(funnel.stops);
  const missing = new Set(findings.missing.reasons.map(({ reason }) => reason));
  const records = { ...findings.issues, ...Object.fromEntries(findings.missing.reasons.map((row) => [row.reason, row])) };
  return <Panel id="analysis-funnel" title="Rollout stage funnel">
    <div className="analysis-controls">
      <div className="analysis-segments" aria-label="Funnel units">{['rollouts', 'tokens'].map((value) =>
        <button key={value} type="button" aria-pressed={unit === value} onClick={() => select(value)}>{label(value)}</button>)}</div>
      {unit === 'tokens' && <span className="analysis-note">Response tokens recorded for {count(funnel.token_coverage)} of {count(funnel.generated[0])} rollouts.</span>}
    </div>
    <p className="analysis-note">Each bar starts with what remains after earlier recorded losses. Select a reason to inspect its rollouts.</p>
    {funnel.stages.map((row) => <div key={row.stage}>
      {row.stage === 'trainer' && !funnel.trainer_recorded
        ? <div className="stage-row" data-stage="trainer"><div className="stage-row-heading">
          <h3>Trainer</h3><TrainerUnavailable producer={data.producer} />
        </div></div>
        : <FunnelRow row={row} unit={unit} total={funnel.generated} inspect={inspect} records={records} missing={missing} />}
      {row.stage === 'generation' && stops.length > 0 && <p className="analysis-note stage-stops">Recorded generation stops · {' '}
        {stops.map(([reason, amount]) => label(reason) + ' ' + count(amount)).join(' · ')}.
        {funnel.stops.length > 0 && <> Length stops {share(findings.length_stop.rate, 1)}{' '}
          <a className="finding-verdict" data-level={findings.length_stop.level}
            title="ScaleRL length truncation reference · Watch from 5% · Act from 10%"
            href="https://openreview.net/pdf?id=FMjeC9Msws#page=25">{findings.length_stop.level}</a></>}
        {' '}Stops overlap the funnel.</p>}
      {row.stage === 'trained' && <p className="analysis-note">Token yield {funnel.yield == null
        ? 'requires complete response and trained loss-token counts' : share(funnel.yield, 1) + ' of generated response tokens used for loss'}.</p>}
    </div>)}
  </Panel>;
}

export const StageFunnel = memo(function StageFunnel({ data, inspect, domain }) {
  const [unit, select] = useState('rollouts');
  const { funnel, findings } = data;
  if (!funnel.generated[0]) return null;
  return <>
    <DeferredPanel panel="analysis-funnel" placeholder={800}>
      <Funnel data={data} inspect={inspect} unit={unit} select={select} />
    </DeferredPanel>
    <DeferredPanel panel="analysis-source-matrix" placeholder={480}>
      <SourceMatrix findings={findings} runRates={data.run_stage_rates} inspect={inspect} trainerRecorded={funnel.trainer_recorded} />
    </DeferredPanel>
    <DeferredPanel panel="analysis-stage-trend">
      <StageTrend key={findings.change?.key} funnel={funnel} findings={findings} unit={unit} domain={domain} boundaries={data.boundaries} inspect={inspect}
        producer={data.producer} />
    </DeferredPanel>
  </>;
});
