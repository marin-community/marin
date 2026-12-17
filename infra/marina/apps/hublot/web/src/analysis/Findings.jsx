import { memo, useState } from 'react';
import { groupLabel, Panel } from './Chart.jsx';
import { count, leverFor, LOSS_STAGES, lossReason, share, stageName, STAGES, trendName } from './findingLabels.js';

const compact = new Intl.NumberFormat('en-US', { notation: 'compact', maximumFractionDigits: 1 });
const sliceName = (name) => name == null ? 'Unrecorded' : groupLabel(name);
const rate = (value) => value == null ? '—' : share(value, 1);
const rankNames = { tokens: 'Response tokens', rollouts: 'Rollouts', seconds: 'Rollout seconds' };

export function FindingSummary({ findings, total }) {
  const leader = findings.issues[findings.ranked.tokens[0]];
  const highestTokenCost = Object.values(findings.issues).reduce((highest, issue) =>
    issue.tokens > (highest?.tokens ?? 0) ? issue : highest, null);
  const change = findings.change;
  if (!leader && !findings.missing.rollouts) return null;
  return <div className="analysis-answer">
    {leader ? <p><strong>{leverFor(leader.reason)}</strong>{' '}
      {leader.token_count ? <>{lossReason(leader.reason)} cost {compact.format(leader.tokens)} recorded response tokens ({share(leader.tokens, total[1])} of recorded generation).</>
        : <>{count(leader.rollouts)} {lossReason(leader.reason).toLowerCase()} rollouts have no recorded token cost.</>}
      {leader.sources.some(({ name }) => name != null) && <> Top sources are {leader.sources.filter(({ name }) => name != null)
        .slice(0, 2).map(({ name }) => sliceName(name)).join(' and ')}.</>}
    </p> : <p><strong>Check the missing rollout records.</strong> The selection has no confirmed losses.</p>}
    {highestTokenCost && highestTokenCost !== leader && <p>{lossReason(highestTokenCost.reason)} has the largest recorded token cost at {compact.format(highestTokenCost.tokens)}.</p>}
    {change && <p>{trendName(change.key)} rose from {rate(change.before)} to {rate(change.after)}, the largest rise after resume {findings.resume}.</p>}
  </div>;
}

function Verdict({ verdict, resume }) {
  const { median, spread, watch_above: watch, act_above: act, act_at: relative,
    recent_losses: losses, recent_rollouts: rollouts, min_act_losses: minimum } = verdict;
  const baseline = resume == null ? 'Earlier covered steps' : `Covered steps before resume ${resume}`;
  const rule = verdict.reference === 'length' ? 'ScaleRL length-stop reference. Watch from 5%, act from 10%.'
    : median == null ? `${baseline}. At least four baseline steps and a recent covered step are needed.`
    : `${baseline} had a median of ${rate(median)} and a robust spread of ${rate(spread)}. ` +
      `Recent rate ${share(losses, rollouts)} (${count(losses)} of ${count(rollouts)} rollouts). ` +
      `Watch above ${rate(watch)} (median + 1.5 spreads). Act above ${rate(act)} (median + 3 spreads)` +
      (relative == null ? '. ' : ` or from ${rate(relative)} (at least 2× the median and 3 percentage points higher). `) +
      `Act requires at least ${minimum} recent losses.`;
  return <span className="finding-verdict" data-level={verdict.level} title={rule} tabIndex={0}
    aria-label={`${verdict.level}. ${rule}`}>{verdict.level}</span>;
}

function Contributors({ rows, total, kind, filter }) {
  return <div className="finding-contributors"><h4>{kind}</h4><ul>{rows.slice(0, 3).map(({ name, rollouts, generated }) =>
    <li key={name ?? ''}>{name == null ? 'Unrecorded' : <button className="analysis-text-button" type="button"
      aria-label={`Filter to ${name}`} onClick={() => filter(name)}>{sliceName(name)}</button>}
      <span>{share(rollouts, total)} of loss · {share(rollouts, generated)} of its rollouts</span>
    </li>)}</ul></div>;
}

function Issue({ issue, total, resume, window, inspect, change }) {
  const [showSlices, setShowSlices] = useState(false);
  const { reason, stage, rollouts, seconds, tokens, timed, token_count: tokenCount, sources, families, trend } = issue;
  const top = sources[0];
  const topShare = sources.slice(0, 3).reduce((sum, row) => sum + row.rollouts, 0) / rollouts;
  const direction = trend.before == null || trend.after == null ? '' : trend.after > trend.before ? '↑' : trend.after < trend.before ? '↓' : '→';
  return <article className="finding-card" data-reason={reason} style={{ '--stage-color': STAGES[stage][1] }}>
    <header><h3>{stageName(stage)} · {lossReason(reason)}</h3><Verdict verdict={issue.verdict} resume={resume} /></header>
    <p className="finding-lever">{leverFor(reason)}</p>
    <dl className="finding-cost">
      <div><dt>Rollouts</dt><dd>{count(rollouts)} <small>· {share(rollouts, total)} of generated</small></dd></div>
      <div title={tokenCount === rollouts ? count(tokens) : `${count(tokens)} tokens from ${count(tokenCount)} of ${count(rollouts)} rollouts`}>
        <dt>Response tokens</dt><dd>{tokenCount ? compact.format(tokens) : 'Not recorded'}{tokenCount > 0 && tokenCount < rollouts && <small> · partial</small>}</dd></div>
      <div title={seconds == null ? undefined : `${count(seconds)} seconds from ${count(timed)} of ${count(rollouts)} rollouts`}>
        <dt>Rollout seconds</dt><dd>{seconds == null ? 'Not recorded' : compact.format(seconds)}{timed > 0 && timed < rollouts && <small> · partial</small>}</dd></div>
    </dl>
    <p className="finding-trend">{resume != null && (trend.before != null || trend.after != null) &&
      <>Resume {resume} <b>{rate(trend.before)} {direction || '→'} {rate(trend.after)}</b> · </>}
      Last {window} steps <b>{rate(trend.recent)}</b></p>
    <details className="finding-slices" onToggle={(event) => setShowSlices(event.currentTarget.open)}>
      <summary>{topShare > .5 ? `Concentrated · ${rate(topShare)} from ${Math.min(sources.length, 3)} ${sources.length === 1 ? 'source' : 'sources'}` : 'Sources and families'}
        {top?.name != null && <span title={top.name}>{sliceName(top.name)} · {share(top.rollouts, top.generated)} of its rollouts</span>}
      </summary>
      {showSlices && <div><Contributors rows={sources} total={rollouts} kind="Top sources" filter={(source) => change({ source })} />
        <Contributors rows={families} total={rollouts} kind="Top families" filter={(family) => change({ family })} /></div>}
    </details>
    <div className="analysis-controls">
      <button type="button" onClick={() => inspect({ loss_stage: stage, loss_reasons: reason })}>Inspect rollouts</button>
      {top?.name != null && <button type="button" title={top.name}
        onClick={() => change({ source: top.name })}>Filter to top source</button>}
    </div>
  </article>;
}

export const Findings = memo(function Findings({ data, inspect, change }) {
  const [metric, rankBy] = useState('tokens');
  const { findings, funnel, producer } = data;
  const { ranked, issues, missing, resume, window } = findings;
  if (!funnel.generated[0]) return null;
  return <Panel id="analysis-findings" title="What to fix">
    {ranked[metric].length > 0 ? <>
      <div className="analysis-controls"><label>Rank by <select value={metric} onChange={(event) => rankBy(event.target.value)}>
        {Object.entries(rankNames).map(([value, name]) => <option key={value} value={value}>{name}</option>)}
      </select></label><span className="analysis-note">ACT findings appear first.</span></div>
      <div className="finding-cards">{ranked[metric].map((key) => <Issue key={key} issue={issues[key]} total={funnel.generated[0]}
        resume={resume} window={window} inspect={inspect} change={change} />)}</div>
    </> : <p className="analysis-note">No confirmed losses in this selection.</p>}
    {missing.rollouts > 0 && <article className="finding-missing">
      <h3>Missing records · {count(missing.rollouts)} rollouts ({share(missing.rollouts, funnel.generated[0])})</h3>
      <p>Check Finelog dispositions against the attempt archive and use the rollout fate and reward records from <a href={producer}>#13560</a>.</p>
      <div className="analysis-controls">{missing.reasons.map(({ stage, reason, rollouts }) => <button key={reason} type="button"
        onClick={() => inspect({ loss_stage: stage, loss_reasons: reason, missing_record: true })}>
        {lossReason(reason)} · {count(rollouts)}
      </button>)}</div>
    </article>}
  </Panel>;
});

const MATRIX_STAGES = [...LOSS_STAGES, 'missing'];
const matrixLabel = (stage) => stage === 'missing' ? 'Missing records' : stageName(stage);

export const SourceMatrix = memo(function SourceMatrix({ findings, runRates, inspect, trainerRecorded }) {
  const [group, groupBy] = useState('source');
  const [expanded, showAll] = useState(false);
  const rows = findings.matrix[group];
  return <Panel id="analysis-source-matrix" title="Loss rates by source and stage">
    <div className="analysis-controls"><label>Group by <select aria-label="Group loss matrix by" value={group}
      onChange={(event) => { groupBy(event.target.value); showAll(false); }}><option value="source">Source</option>
      <option value="family">Family</option></select></label></div>
    <p className="analysis-note">Share of each row’s rollouts. Sorted by lost response tokens. Outlines mark rates at least twice the run-wide rate and 3 percentage points higher, with at least five losses.</p>
    <p className="analysis-note analysis-scroll-hint">Scroll for more stages.</p>
    <div className="analysis-table-scroll" tabIndex={0} role="region" aria-label="Source and stage loss rates">
      <table className="analysis-table finding-matrix"><thead><tr><th scope="col">{group === 'source' ? 'Source' : 'Family'}</th>
        <th scope="col">Lost tokens</th>{MATRIX_STAGES.map((stage) => <th key={stage} scope="col">{matrixLabel(stage)}</th>)}</tr></thead>
        <tbody>{(expanded ? rows : rows.slice(0, 10)).map(({ name, generated, tokens, cells }) => <tr key={name ?? ''}>
          <th scope="row" title={name ?? undefined}>{sliceName(name)}<small>{count(generated)} rollouts</small>
            <small className="finding-phone-cost">{compact.format(tokens)} lost tokens</small></th>
          <td title={count(tokens)}>{compact.format(tokens)}</td>
          {MATRIX_STAGES.map((stage) => {
            const missing = stage === 'missing';
            const lost = cells[stage] ?? 0;
            const fraction = lost / generated;
            const baseline = runRates[stage] ?? 0;
            const elevated = !missing && lost >= 5 && fraction >= 2 * baseline && fraction >= baseline + .03;
            const detail = `${sliceName(name)} · ${matrixLabel(stage)} · ${count(lost)} of ${count(generated)} rollouts (${rate(fraction)})`;
            return <td key={stage}>{stage === 'trainer' && !trainerRecorded ? <span title="Trainer evidence unrecorded">—</span>
              : lost ? <button type="button" data-missing={missing} data-elevated={elevated} title={detail} aria-label={detail}
                style={{ '--stage-color': STAGES[missing ? 'unknown' : stage][1], '--strength': (12 + fraction * 48) + '%' }}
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
