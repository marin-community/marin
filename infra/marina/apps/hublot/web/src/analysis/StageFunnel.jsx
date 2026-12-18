import { memo, useMemo, useState } from 'react';
import { Chart, DeferredPanel, groupLabel, Keys, Panel, label, line } from './Chart.jsx';
import { SourceMatrix } from './Findings.jsx';
import { compactCount, count, LOSS_STAGES, lossReason, share, stageName, STAGES, trendName } from './findingLabels.js';

const GENERATION_TIMEOUTS = 'generation_timeouts';
const HATCH = '#8a98a6';
const SMALL_SHARE = 0.025;

const ReasonSources = memo(function ReasonSources({ sources, stage, reason, inspect, unit }) {
  const [open, setOpen] = useState(false);
  const show = ({ name, rollouts, generated, tokens, generated_tokens: tokenTotal }) => <button type="button" key={name ?? ''} className="analysis-text-button"
    title={name ?? undefined} onClick={() => inspect({ loss_stage: stage === 'unknown' ? null : stage,
      missing_record: stage === 'unknown', loss_reasons: reason,
      ...(name == null ? { missing_source: true } : { source: name }) })}>
    {groupLabel(name)} · {unit === 'tokens' ? `${compactCount.format(tokens)} tokens (${share(tokens, tokenTotal)})`
      : `${count(rollouts)} rollouts (${share(rollouts, generated)})`}
  </button>;
  return <details className="stage-detail-sources" onToggle={(event) => setOpen(event.currentTarget.open)}><summary>Sources</summary>
    {open && <div className="stage-sources">{sources.slice(0, 3).map(show)}
      {sources.length > 3 && <details><summary>+{sources.length - 3} more</summary>{sources.slice(3).map(show)}</details>}
    </div>}
  </details>;
});

function FunnelRow({ row, total, unit, inspect, records, missing }) {
  const measure = unit === 'rollouts' ? 0 : 1;
  const generated = total[measure];
  const format = unit === 'tokens' ? (value) => compactCount.format(value) : count;
  const entered = row.entering[measure], amount = row.count[measure];
  const isTrained = row.stage === 'trained';
  const unknown = row.stage === 'unknown';
  const reasons = Object.entries(row.reasons).sort(([, a], [, b]) => b[measure] - a[measure] || b[0] - a[0]);
  const gap = reasons.reduce((sum, [key, size]) => sum + (missing.has(key) ? size[measure] : 0), 0);
  const loss = amount - gap;
  const small = reasons.filter(([key, size], index) => !missing.has(key) && reasons.length > 2 && index > 0 && size[measure] < SMALL_SHARE * generated);
  const prominent = reasons.filter((item) => !small.includes(item));
  const visibleLosses = prominent.filter(([, size]) => size[measure] > 0).length +
    Number(small.some(([, size]) => size[measure] > 0));
  const hover = reasons.map(([key, size]) => lossReason(key) + ' · ' + count(size[measure])).join('\n');
  const open = (keys) => inspect({ loss_stage: unknown ? null : row.stage, missing_record: unknown,
    loss_reasons: keys.join(',') });
  const displayReason = ([key, size], index) =>
    <div key={key} className="stage-detail" data-missing={missing.has(key)}>
      <button type="button" className="stage-reason" style={{ '--reason-strength': (100 - index % 3 * 22) + '%' }}
        onClick={() => open([key])} aria-label={stageName(row.stage) + ' · ' + lossReason(key) + ' · ' + count(size[measure]) + ' ' + unit}>
        {lossReason(key)} <strong>{format(size[measure])}</strong>
      </button>
      {!!records[key]?.sources.length && <ReasonSources sources={records[key].sources}
        stage={row.stage} reason={key} inspect={inspect} unit={unit} />}
    </div>;
  return <div className="stage-row" data-stage={row.stage} style={{ '--stage-color': STAGES[row.stage][1] }}>
    <div className="stage-row-heading"><h3>{stageName(row.stage)}</h3>
      <span>{(loss > 0 || gap === 0) && <><strong>{format(loss)}</strong> {isTrained ? unit : 'lost'} · {share(loss, generated)} of {unknown ? 'generated' : 'known stage'}
        {!isTrained && <> · {share(loss, entered)} of {format(entered)} entering</>}</>}
        {gap > 0 && <>{loss > 0 && ' · '}<strong>{format(gap)}</strong> missing {unit === 'tokens' ? 'record tokens' : 'records'}</>}</span></div>
    <div className="stage-track" title={hover}>
      <div className="stage-entering" style={{ width: (generated ? 100 * entered / generated : 0) + '%',
        minWidth: entered ? Math.max(8, 9 * visibleLosses) : 0 }}>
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

function StageTrend({ funnel, findings, unit, boundaries, domain, inspect }) {
  const [selection, select] = useState(null);
  const change = findings.change;
  const focus = selection ?? change?.key ?? '';
  const index = unit === 'rollouts' ? 0 : 1;
  const unknownView = focus === 'unknown';
  const custom = change?.points && change.key === focus ? findings.issues[focus] : null;
  const series = useMemo(() => {
    const denominator = (row, stage) => row.low_coverage && stage !== 'unknown' && stage !== 'trained' ? 0 : row.generated[index];
    const lines = (focus ? [focus] : [...LOSS_STAGES, 'trained', 'unknown']).flatMap((stage) => {
      if (!funnel.steps.some((row) => denominator(row, stage) && (focus || row[stage]?.[index]))) return [];
      const color = STAGES[custom?.stage ?? stage]?.[1] ?? STAGES.generation[1];
      return [line(trendName(stage), funnel.steps.map((row) => {
        const lost = (custom ? change.points[row.step]?.[index] : row[stage]?.[index]) ?? 0;
        const total = denominator(row, stage);
        return {
          value: [row.step, total ? lost / total : null], step: row.step, stage, lost, total,
          detail: 'Lease step ' + row.step + ' · ' + trendName(stage) + '\n' +
            count(lost) + '/' + count(total) + ' recorded ' + unit + ' · ' + share(lost, total),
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
  let shift;
  if (findings.resume != null) {
    for (const line of series.filter(({ type }) => type === 'line')) {
      const totals = [[0, 0], [0, 0]];
      for (const { step, lost, total } of line.data) {
        if (!total || step < findings.resume - findings.window || step >= findings.resume + findings.window) continue;
        const window = totals[Number(step >= findings.resume)];
        window[0] += lost;
        window[1] += total;
      }
      const [before, after] = totals.map(([lost, total]) => total ? lost / total : null);
      if (before == null || after == null || share(before, 1) === share(after, 1)) continue;
      const impact = Math.abs(after - before) * totals[1][1];
      if (impact > (shift?.impact ?? 0)) {
        shift = { name: line.name, before, after, impact };
      }
    }
  }
  function drill({ data: point }) {
    if (!point.lost) return;
    const timeout = point.stage === GENERATION_TIMEOUTS;
    inspect({
      step: point.step, loss_stage: point.stage === 'unknown' ? null : timeout ? 'generation' : custom && point.stage === focus ? custom.stage : point.stage,
      loss_reasons: timeout ? funnel.generation_timeout_reasons.join(',') : custom && point.stage === focus ? focus : undefined,
      missing_record: point.stage === 'unknown',
    });
  }
  return <Panel id="analysis-stage-trend" title="When did losses change?"
    guide={unknownView ? 'The line shows how much evidence was missing at each sampling step.' : 'Lines show loss rates. Hollow points mark limited evidence.'}
    help="Loss rates use rollouts with stage evidence. Hollow points mark steps where over half lack that evidence."
    takeaway={shift && `${shift.name} ${shift.after > shift.before ? 'rose' : 'fell'} from ${share(shift.before, 1)} to ${share(shift.after, 1)} after resume ${findings.resume}.`}>
    <div className="analysis-controls"><label>Show <select value={focus} onChange={(event) => select(event.target.value)}>
      <option value="">All loss stages</option>
      {[...LOSS_STAGES.filter((stage) => stage !== 'trainer' || funnel.trainer_recorded), GENERATION_TIMEOUTS, 'trained', 'unknown', ...(change?.points ? [change.key] : [])].map((stage) =>
        <option key={stage} value={stage}>{trendName(stage)}</option>)}
    </select></label></div>
    {series.length ? <>
      <Chart title="Stage loss share by lease step" series={series} domain={domain} boundaries={boundaries}
        labelResumes directLabels ratio y={unit === 'tokens' ? 'Share of recorded response tokens' : 'Share of rollouts'}
        tooltip={({ data }) => data?.detail} select={drill} />
      <Keys names={series.map((row) => row.name)} colors={series.map((row) => row.itemStyle.color)}
        hatches={series.map((row) => row.name === 'Missing records' ? HATCH : null)} />
    </> : null}
  </Panel>;
}

function Funnel({ data, inspect, unit, select }) {
  const { funnel, findings } = data;
  const stops = Object.entries(funnel.stops);
  const missing = new Set(findings.missing.reasons.map(({ reason }) => reason));
  const records = { ...findings.issues, ...Object.fromEntries(findings.missing.reasons.map((row) => [row.reason, row])) };
  const index = unit === 'tokens' ? 1 : 0;
  const leading = funnel.stages.filter(({ stage }) => LOSS_STAGES.includes(stage)).reduce((best, row) => {
    const lost = Object.entries(row.reasons).reduce((sum, [reason, volume]) => sum + (missing.has(reason) ? 0 : volume[index]), 0);
    return lost > (best?.lost ?? 0) ? { stage: row.stage, lost } : best;
  }, null);
  return <Panel id="analysis-funnel" title="Where do rollouts stop?"
    guide="The chain counts known stages. Missing records sit below it."
    help="No learning signal means every rollout in the group got the same reward. Generation stops can overlap recorded stages."
    takeaway={leading && `${stageName(leading.stage)} accounts for the most losses at ${unit === 'tokens' ? compactCount.format(leading.lost) : count(leading.lost)} ${unit === 'tokens' ? 'recorded tokens' : 'rollouts'}.`}>
    <div className="analysis-controls">
      <div className="analysis-segments" aria-label="Funnel units">{['rollouts', 'tokens'].map((value) =>
        <button key={value} type="button" aria-pressed={unit === value} onClick={() => select(value)}>{label(value)}</button>)}</div>
      {unit === 'tokens' && <span className="analysis-note">Response tokens recorded for {count(funnel.token_coverage)} of {count(funnel.generated[0])} rollouts.</span>}
    </div>
    {funnel.stages.filter((row) => row.stage === 'trainer' ? funnel.trainer_recorded : row.stage !== 'unknown' || row.count[0]).map((row) => <div key={row.stage}>
      <FunnelRow row={row} total={row.stage === 'unknown' ? funnel.generated : funnel.known} unit={unit} inspect={inspect} records={records} missing={missing} />
      {row.stage === 'generation' && stops.length > 0 && <p className="analysis-note stage-stops">Recorded generation stops · {' '}
        {stops.map(([reason, amount]) => label(reason) + ' ' + count(amount)).join(' · ')}.
        {funnel.stops.length > 0 && <> Length-stop share{' '}
          <span className="finding-verdict" data-level={findings.length_stop.level}
            title="Length stops use 5% and 10% thresholds">{share(findings.length_stop.rate, 1)}</span></>}
      </p>}
      {row.stage === 'trained' && funnel.yield != null && <p className="analysis-note">
        Training used {share(funnel.yield, 1)} of generated response tokens.</p>}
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
      <StageTrend key={findings.change?.key} funnel={funnel} findings={findings} unit={unit} domain={domain} boundaries={data.boundaries} inspect={inspect} />
    </DeferredPanel>
  </>;
});
