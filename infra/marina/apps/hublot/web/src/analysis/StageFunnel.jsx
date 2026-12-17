import { memo, useMemo, useState } from 'react';
import { Chart, DeferredPanel, Keys, Panel, label, line } from './Chart.jsx';

const STAGES = {
  sandbox: ['Sandbox start', '#9b4029'],
  generation: ['Generation', '#006ba6'],
  reward: ['Reward', '#83529b'],
  admission: ['Batch admission', '#a05e00'],
  group_signal: ['Group signal', '#007f68'],
  trainer: ['Trainer', '#a13765'],
  unknown: ['Unknown stage', '#8794a3'],
  trained: ['Trained', '#166645'],
};
const GENERATION_TIMEOUTS = 'generation_timeouts';
const TREND_STAGES = Object.keys(STAGES).slice(0, 6);
const HATCH = '#8a98a6';
const SMALL_SHARE = 0.025;
const integer = new Intl.NumberFormat('en-US');

export const stageName = (stage) => STAGES[stage]?.[0];
export const lossReason = (key) => ({
  incomplete_rewards: 'Incomplete group rewards', no_disposition: 'Finelog disposition missing',
  ambiguous_eligibility: 'Training eligibility unclear', retry: 'Retry without a disposition',
  in_flight: 'Groups still in flight at capture', other_drop: 'Drop stage unrecorded',
  timeout_scope_missing: 'Timeout scope unrecorded', all_pass: 'All pass', all_fail: 'All fail',
  all_equal: 'All equal',
})[key] ?? label(key);

const count = (number) => integer.format(number);
const share = (part, total) => !total ? '—' : part && part / total < .001 ? '<0.1%' : (100 * part / total).toFixed(1) + '%';

export function FunnelSummary({ funnel }) {
  const total = funnel.generated[0];
  const trained = funnel.stages.find((row) => row.stage === 'trained').count[0];
  const unknown = funnel.stages.find((row) => row.stage === 'unknown').count[0];
  const losses = funnel.stages.filter((row) => TREND_STAGES.includes(row.stage));
  const biggest = losses.reduce((largest, row) => row.count[0] > (largest?.count[0] ?? 0) ? row : largest, null);
  const reason = biggest && Object.entries(biggest.reasons).sort(([, a], [, b]) => b[0] - a[0])[0];
  const nonSignal = new Map();
  for (const row of losses) {
    if (row.stage === 'group_signal') continue;
    for (const [key, [n]] of Object.entries(row.reasons)) {
      const name = row.stage === 'generation' && funnel.generation_timeout_reasons.includes(key)
        ? 'generation timeouts' : lossReason(key).toLowerCase();
      nonSignal.set(name, (nonSignal.get(name) ?? 0) + n);
    }
  }
  const largestOther = [...nonSignal].reduce((largest, pair) => pair[1] > (largest?.[1] ?? 0) ? pair : largest, null);
  if (!total) return <p className="analysis-note">No archived rollouts in this selection.</p>;
  return <div className="analysis-answer">
    {reason && <p><strong>{stageName(biggest.stage)} is the largest loss stage</strong> with {count(biggest.count[0])} rollouts,
      led by {lossReason(reason[0]).toLowerCase()} ({count(reason[1][0])}).</p>}
    {largestOther && <p>Largest non-signal loss · <strong>{largestOther[0]}</strong> ({count(largestOther[1])} rollouts).</p>}
    <p>{count(total)} archived rollouts · {count(trained)} trained · {count(unknown)} with unknown stage</p>
  </div>;
}

function FunnelRow({ row, total, unit, inspect }) {
  const measure = unit === 'rollouts' ? 0 : 1;
  const generated = total[measure];
  const entered = row.entering[measure], amount = row.count[measure];
  const isTrained = row.stage === 'trained', isUnknown = row.stage === 'unknown';
  const reasons = Object.entries(row.reasons).sort(([, a], [, b]) => b[measure] - a[measure] || b[0] - a[0]);
  const small = reasons.filter(([, size], index) => reasons.length > 2 && index > 0 && size[measure] < SMALL_SHARE * generated);
  const prominent = reasons.filter((item) => !small.includes(item));
  const hover = reasons.map(([key, size]) => lossReason(key) + ' · ' + count(size[measure])).join('\n');
  const open = (keys) => inspect({ loss_stage: row.stage, loss_reasons: keys.join(',') });
  const displayReason = ([key, size], index) => <button key={key} type="button" className="stage-reason"
    style={{ '--reason-strength': (100 - index % 3 * 22) + '%' }} onClick={() => open([key])}
    aria-label={stageName(row.stage) + ' · ' + lossReason(key) + ' · ' + count(size[measure]) + ' ' + unit}>
    {lossReason(key)} <strong>{count(size[measure])}</strong>
  </button>;
  return <div className="stage-row" data-stage={row.stage} style={{ '--stage-color': STAGES[row.stage][1] }}>
    <div className="stage-row-heading"><h3>{stageName(row.stage)}</h3>
      <span><strong>{count(amount)}</strong> {isTrained ? unit : isUnknown ? 'unresolved' : 'lost'}
        {' · '}{share(amount, generated)} of generated
        {!isTrained && !isUnknown && <> · {share(amount, entered)} of {count(entered)} entering</>}</span></div>
    <div className="stage-track" title={hover}>
      <div className="stage-entering" style={{ width: (generated ? 100 * entered / generated : 0) + '%' }}>
        {prominent.map(([key, size], index) => size[measure] > 0 && <button key={key} type="button" className="stage-loss"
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

const trendName = (stage) => stage === GENERATION_TIMEOUTS ? 'Generation timeouts' : stageName(stage);

function TrainerUnavailable({ producer }) {
  return <span className="analysis-note">Not recorded for this run · <a href={producer}>#13560</a></span>;
}

function StageTrend({ funnel, unit, boundaries, domain, inspect, producer }) {
  const [focus, select] = useState('');
  const index = unit === 'rollouts' ? 0 : 1;
  const unknownView = focus === 'unknown';
  const series = useMemo(() => {
    const denominator = (row) => unknownView ? row.generated[index] : row.low_coverage ? 0 : row.evidenced[index];
    const lines = (focus ? [focus] : TREND_STAGES).flatMap((stage) => {
      if (!funnel.steps.some((row) => denominator(row) && (focus || row[stage]?.[index]))) return [];
      const color = STAGES[stage]?.[1] ?? STAGES.generation[1];
      return [line(trendName(stage), funnel.steps.map((row) => {
        const lost = row[stage]?.[index] ?? 0;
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
  }, [funnel, focus, index, unit, unknownView]);
  function drill({ data: point }) {
    if (!point.lost) return;
    const timeout = point.stage === GENERATION_TIMEOUTS;
    inspect({
      step: point.step, loss_stage: timeout ? 'generation' : point.stage,
      loss_reasons: timeout ? funnel.generation_timeout_reasons.join(',') : undefined,
    });
  }
  return <Panel id="analysis-stage-trend" title="Stage losses by lease step">
    <div className="analysis-controls"><label>Show <select value={focus} onChange={(event) => select(event.target.value)}>
      <option value="">All loss stages</option>
      {[...TREND_STAGES, GENERATION_TIMEOUTS, 'unknown'].map((stage) =>
        <option key={stage} value={stage}>{trendName(stage)}</option>)}
    </select></label></div>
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

export const StageFunnel = memo(function StageFunnel({ data, inspect, domain }) {
  const [unit, select] = useState('rollouts');
  const funnel = data.funnel;
  const stops = Object.entries(funnel.stops);
  if (!funnel.generated[0]) return null;
  return <>
    <Panel id="analysis-funnel" title="Rollout stage funnel">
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
          : <FunnelRow row={row} unit={unit} total={funnel.generated} inspect={inspect} />}
        {row.stage === 'generation' && stops.length > 0 && <p className="analysis-note stage-stops">Recorded generation stops · {' '}
          {stops.map(([reason, amount]) => label(reason) + ' ' + count(amount)).join(' · ')}. Stop counts overlap the funnel.</p>}
        {row.stage === 'reward' && row.reasons.incomplete_rewards && <p className="analysis-note">
          Incomplete group rewards marks a gap in the archive evidence.</p>}
        {row.stage === 'unknown' && row.count[0] > 0 && <p className="analysis-note">
          <a href={data.producer}>#13560</a> records every fate.</p>}
        {row.stage === 'trained' && <p className="analysis-note">Token yield {funnel.yield == null
          ? 'requires complete response and trained loss-token counts' : share(funnel.yield, 1) + ' of generated response tokens used for loss'}.</p>}
      </div>)}
    </Panel>
    <DeferredPanel panel="analysis-stage-trend">
      <StageTrend funnel={funnel} unit={unit} domain={domain} boundaries={data.boundaries} inspect={inspect}
        producer={data.producer} />
    </DeferredPanel>
  </>;
});
