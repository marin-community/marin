import { memo, useState } from 'react';
import { groupLabel, Panel } from './Chart.jsx';
import { cardCopy, trendText } from './findingCopy.js';
import { compactCount, count, largestExcess, LOSS_STAGES, lossReason, share, stageName, STAGES } from './findingLabels.js';

const sliceName = groupLabel;
const rate = (value) => value == null ? '—' : share(value, 1);
const rankNames = { tokens: 'Response tokens', rollouts: 'Rollouts', seconds: 'Rollout hours' };

const VERDICTS = { steady: 'Steady', rising: 'Rising', spiking: 'Spiking', no_baseline: 'No baseline', size: 'Size alert' };

function Verdict({ issue, resume }) {
  const { verdict, trend } = issue;
  const { median, spread, watch_above: watch, act_above: act, act_at: relative,
    min_act_losses: minimum, large_source: large } = verdict;
  const baseline = resume == null ? 'Earlier covered steps' : `Covered steps before resume ${resume}`;
  const rule = verdict.reference === 'length' ? 'ScaleRL flags length stops at 5% and 10% of generated rollouts.'
    : median == null ? `${baseline}. A baseline needs four covered steps and a recent covered step.`
    : `${baseline} had a median of ${rate(median)} and a robust spread of ${rate(spread)}. ` +
      `A rise starts above ${rate(watch)}. A spike starts above ${rate(act)}` +
      (relative == null ? '. ' : ` or at ${rate(relative)} after resume. `) + `A spike needs ${minimum} recent losses.`;
  return <details className="finding-rule"><summary className="finding-verdict" data-level={verdict.level} data-trend={verdict.trend}>
    <b>{VERDICTS[verdict.trend]}</b>{large && ' · High share'}</summary>
    <p>{rule}</p>
    {median != null && <p>{rate(trend.recent)} recent, {rate(median)} typical.</p>}
    {large && <p>{sliceName(large.name)} accounts for {share(large.rollouts, large.generated)} of that source’s generated rollouts.</p>}
  </details>;
}

function Contributors({ rows, total, kind, filter, active }) {
  return <div className="finding-contributors"><h4>{kind}</h4><ul>{rows.slice(0, 3).map(({ name, rollouts, generated }) =>
    <li key={name ?? ''}>{name == null || active ? sliceName(name) : <button className="analysis-filter-button" type="button"
      aria-label={`Filter to ${name}`} onClick={() => filter(name)}>{sliceName(name)}</button>}
      <span>{share(rollouts, total)} of loss · {share(rollouts, generated)} of its rollouts</span>
    </li>)}</ul></div>;
}

function Issue({ issue, total, generatedTokens, metric, resume, inspect, change, scope }) {
  const [showSlices, setShowSlices] = useState(false);
  const { reason, stage, rollouts, seconds, tokens, timed, token_count: tokenCount, sources, families, trend } = issue;
  const top = sources.find(({ name }) => name != null);
  const topShare = sources.slice(0, 3).reduce((sum, row) => sum + row.rollouts, 0) / rollouts;
  const copy = cardCopy(issue, { total, generatedTokens, metric, resume, sourceLabel: sliceName });
  const evidence = issue.decision ?? {};
  return <article className="finding-card" data-reason={reason} style={{ '--stage-color': STAGES[stage][1] }}>
    <header><h3>{stageName(stage)} · {lossReason(reason)}</h3><Verdict issue={issue} resume={resume} /></header>
    <p className="finding-copy"><strong>Outcome</strong> {copy.happened}</p>
    <p className="finding-copy"><strong>Cost</strong> {copy.matters}</p>
    {trendText(trend, resume) && <p className="finding-comparison">{trendText(trend, resume)}{issue.verdict.median != null && ` Typical ${rate(issue.verdict.median)}.`}</p>}
    <p className="finding-copy" title={evidence.attempt_p90 != null || evidence.deadline_p90 != null
      ? 'P90 is the time at or below which 90% of recorded timings fall.' : undefined}><strong>Next</strong> {copy.next}</p>
    <details className="finding-slices" onToggle={(event) => setShowSlices(event.currentTarget.open)}>
      <summary>{topShare > .5 ? `Concentrated · ${rate(topShare)} from ${Math.min(sources.length, 3)} ${sources.length === 1 ? 'source' : 'sources'}` : 'Sources and costs'}</summary>
      {showSlices && <>
        <dl className="finding-cost">
          <div><dt>Rollouts</dt><dd>{count(rollouts)}</dd></div>
          <div><dt>Response tokens</dt><dd>{tokenCount ? count(tokens) : '—'} <small>· {count(tokenCount)} with counts</small></dd></div>
          <div><dt>Rollout hours</dt><dd>{seconds == null ? '—' : count(Math.round(seconds / 3600))} <small>· {count(timed)} timed</small></dd></div>
        </dl>
        {evidence.attempt_count > 0 && <p className="analysis-note">{count(evidence.limit_count)} limits · {count(evidence.deadline_count)} deadline times · {count(evidence.attempt_count)} attempt times</p>}
        <div><Contributors rows={sources} total={rollouts} kind="Top sources" active={scope.source} filter={(source) => change({ source })} />
          <Contributors rows={families} total={rollouts} kind="Top families" active={scope.family} filter={(family) => change({ family })} /></div>
      </>}
    </details>
    <div className="analysis-controls">
      <button type="button" onClick={() => inspect({ loss_stage: stage, loss_reasons: reason })}>Inspect rollouts</button>
      {top && !scope.source && <button className="analysis-filter-button" type="button" title={top.name}
        onClick={() => change({ source: top.name })}>Filter to top source</button>}
    </div>
  </article>;
}

export const Findings = memo(function Findings({ data, inspect, change, scope }) {
  const [metric, rankBy] = useState('tokens');
  const [showSteady, setShowSteady] = useState(false);
  const { findings, funnel } = data;
  const { ranked, issues, resume } = findings;
  const active = ranked[metric].filter((key) => issues[key].verdict.level !== 'ok');
  const steady = ranked[metric].filter((key) => issues[key].verdict.level === 'ok');
  const first = issues[active[0]];
  const [source] = first ? largestExcess(first.sources.filter(({ name }) => name != null)
    .map(({ name, rollouts, generated }) => ({ name, total: generated, fraction: rollouts / generated,
      baseline: first.rollouts / funnel.generated[0] })), 1) : [];
  const takeaway = first ? `${lossReason(first.reason)}${source ? ` in ${sliceName(source.name)}` : ''}.` : null;
  const card = (key) => <Issue key={key} issue={issues[key]} total={funnel.generated[0]}
    generatedTokens={funnel.generated[1]} metric={metric} resume={resume} inspect={inspect} change={change} scope={scope} />;
  return <Panel id="analysis-findings" title="What should I fix first?"
    guide="Spikes and size alerts lead. Rollout rates use generated rollouts in covered steps." takeaway={takeaway}>
    {ranked[metric].length > 0 && <div className="analysis-controls"><label>Rank by <select value={metric} onChange={(event) => rankBy(event.target.value)}>
      {Object.entries(rankNames).map(([value, name]) => <option key={value} value={value}>{name}</option>)}
    </select></label></div>}
    {active.length > 0 && <div className="finding-cards">{active.map(card)}</div>}
    {steady.length > 0 && <details className="analysis-details" open={showSteady} onToggle={(event) => setShowSteady(event.currentTarget.open)}>
      <summary>{steady.length} more {steady.length === 1 ? 'finding' : 'findings'}, steady</summary>
      {showSteady && <div className="finding-cards">{steady.map(card)}</div>}
    </details>}
  </Panel>;
});

const matrixLabel = (stage) => stage === 'missing' ? 'Missing records' : stageName(stage);
const elevated = (lost, fraction, baseline) => lost >= 5 && fraction >= baseline + .03;

export const SourceMatrix = memo(function SourceMatrix({ findings, runRates, inspect, trainerRecorded }) {
  const [group, groupBy] = useState('source');
  const [expanded, showAll] = useState(false);
  const rows = findings.matrix[group];
  const shown = expanded ? rows : rows.slice(0, 10);
  const stages = [...LOSS_STAGES.filter((stage) => trainerRecorded || stage !== 'trainer'), 'missing'];
  const cellsByImpact = [];
  for (const row of rows) {
    for (const stage of stages.filter((stage) => stage !== 'missing')) {
      const lost = row.cells[stage] ?? 0;
      const fraction = lost / row.generated, baseline = runRates[stage] ?? 0;
      if (row.name != null && elevated(lost, fraction, baseline)) {
        cellsByImpact.push({ name: row.name, stage, fraction, baseline, total: row.generated });
      }
    }
  }
  const leaders = largestExcess(cellsByImpact);
  return <Panel id="analysis-source-matrix" title="Which sources lose rollouts, and where?"
    guide="Cells show loss rates per row. Outlines mark unusually high rates."
    help="Rows are sorted by lost response tokens. Outlines require five losses and a rate at least three points above the run average."
    takeaway={leaders.length ? leaders.map(({ name, stage, fraction }) => `${sliceName(name)}: ${rate(fraction)} ${stage === 'group_signal' ? 'equal-reward groups' : stageName(stage).toLowerCase()}`).join(' · ') : null}>
    <div className="analysis-controls"><label>Group by <select aria-label="Group loss matrix by" value={group}
      onChange={(event) => { groupBy(event.target.value); showAll(false); }}><option value="source">Source</option>
      <option value="family">Family</option></select></label></div>
    <div className="analysis-table-scroll" tabIndex={0} role="region" aria-label="Source and stage loss rates">
      <table className="analysis-table finding-matrix"><thead><tr><th scope="col">{group === 'source' ? 'Source' : 'Family'}</th>
        <th scope="col">Lost tokens</th>{stages.map((stage) => <th key={stage} scope="col">{matrixLabel(stage)}</th>)}</tr></thead>
        <tbody>{shown.map(({ name, generated, tokens, cells }) => <tr key={name ?? ''}>
          <th scope="row" title={name ?? undefined}>{sliceName(name)}<small>{count(generated)} rollouts</small>
            <small className="finding-phone-cost">{compactCount.format(tokens)} lost tokens</small></th>
          <td title={count(tokens)}>{compactCount.format(tokens)}</td>
          {stages.map((stage) => {
            const missing = stage === 'missing';
            const lost = cells[stage] ?? 0;
            const fraction = lost / generated;
            const baseline = runRates[stage] ?? 0;
            const high = !missing && elevated(lost, fraction, baseline);
            const detail = `${sliceName(name)} · ${matrixLabel(stage)} · ${count(lost)} of ${count(generated)} rollouts (${rate(fraction)})`;
            return <td key={stage} data-label={matrixLabel(stage)}>{lost ? <button type="button" data-missing={missing} data-elevated={high} title={detail} aria-label={detail}
                style={{ '--stage-color': STAGES[missing ? 'unknown' : stage][1], '--strength': (fraction < .01 ? 0 : 10 + fraction * 37) + '%' }}
                onClick={() => inspect({ ...(name == null ? { [`missing_${group}`]: true } : { [group]: name }),
                  loss_stage: missing ? undefined : stage, missing_record: missing })}>{rate(fraction)}</button>
              : <span title={detail}>0%</span>}</td>;
          })}
        </tr>)}</tbody>
      </table>
    </div>
    {rows.length > 10 && <div className="analysis-controls"><button type="button" onClick={() => showAll(!expanded)}>
      {expanded ? 'Show top 10' : `Show all ${rows.length}`}</button></div>}
  </Panel>;
});
