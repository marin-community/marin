import { memo, useState } from 'react';
import { groupLabel, Panel } from './Chart.jsx';
import { cardCopy, verdictContext } from './findingCopy.js';
import { count, LOSS_STAGES, lossReason, share, stageName, STAGES } from './findingLabels.js';

const compact = new Intl.NumberFormat('en-US', { notation: 'compact', maximumFractionDigits: 1 });
const sliceName = (name) => name == null ? 'Unrecorded' : groupLabel(name);
const rate = (value) => value == null ? '—' : share(value, 1);
const rankNames = { tokens: 'Response tokens', rollouts: 'Rollouts', seconds: 'Rollout hours' };

function Verdict({ issue, resume }) {
  const { verdict } = issue;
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
    aria-label={`${verdict.level}. ${rule}`}><b>{verdict.level}</b> · {verdictContext(issue, resume)}</span>;
}

function Contributors({ rows, total, kind, filter }) {
  return <div className="finding-contributors"><h4>{kind}</h4><ul>{rows.slice(0, 3).map(({ name, rollouts, generated }) =>
    <li key={name ?? ''}>{name == null ? 'Unrecorded' : <button className="analysis-text-button" type="button"
      aria-label={`Filter to ${name}`} onClick={() => filter(name)}>{sliceName(name)}</button>}
      <span>{share(rollouts, total)} of loss · {share(rollouts, generated)} of its rollouts</span>
    </li>)}</ul></div>;
}

function Issue({ issue, total, generatedTokens, metric, resume, window, inspect, change }) {
  const [showSlices, setShowSlices] = useState(false);
  const { reason, stage, rollouts, seconds, tokens, timed, token_count: tokenCount, sources, families, trend } = issue;
  const top = sources[0];
  const topShare = sources.slice(0, 3).reduce((sum, row) => sum + row.rollouts, 0) / rollouts;
  const copy = cardCopy(issue, { total, generatedTokens, metric, resume, window, sourceLabel: sliceName });
  const evidence = issue.decision ?? {};
  return <article className="finding-card" data-reason={reason} style={{ '--stage-color': STAGES[stage][1] }}>
    <header><h3>{stageName(stage)} · {lossReason(reason)}</h3><Verdict issue={issue} resume={resume} /></header>
    <p className="finding-copy"><strong>Outcome</strong> {copy.happened}</p>
    <p className="finding-copy"><strong>Cost</strong> {copy.matters}</p>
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
        <p className="analysis-note">{resume != null && <>Resume {resume} · {rate(trend.before)} to {rate(trend.after)} · </>}Last {window} steps {rate(trend.recent)}</p>
        {evidence.attempt_count > 0 && <p className="analysis-note">{count(evidence.limit_count)} limits · {count(evidence.deadline_count)} deadline times · {count(evidence.attempt_count)} attempt times</p>}
        <div><Contributors rows={sources} total={rollouts} kind="Top sources" filter={(source) => change({ source })} />
          <Contributors rows={families} total={rollouts} kind="Top families" filter={(family) => change({ family })} /></div>
      </>}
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
  const first = issues[ranked[metric][0]];
  const source = first?.sources.find(({ name }) => name != null);
  const takeaway = first ? `Start with ${lossReason(first.reason).toLowerCase()}${source ? ` in ${sliceName(source.name)}` : ''}.`
    : missing.rollouts ? `${count(missing.rollouts)} rollouts are missing outcome records.` : null;
  return <Panel id="analysis-findings" title="What should I fix first?" guide="ACT findings come first. Rank the others by the cost you want to reduce." takeaway={takeaway}>
    {ranked[metric].length > 0 ? <>
      <div className="analysis-controls"><label>Rank by <select value={metric} onChange={(event) => rankBy(event.target.value)}>
        {Object.entries(rankNames).map(([value, name]) => <option key={value} value={value}>{name}</option>)}
      </select></label></div>
      <div className="finding-cards">{ranked[metric].map((key) => <Issue key={key} issue={issues[key]} total={funnel.generated[0]}
        generatedTokens={funnel.generated[1]} metric={metric} resume={resume} window={window} inspect={inspect} change={change} />)}</div>
    </> : <p className="analysis-note">No confirmed losses in this selection.</p>}
    {missing.rollouts > 0 && <article className="finding-missing">
      <h3>Missing records</h3>
      <p><strong>Outcome</strong> {count(missing.rollouts)} rollouts lack enough evidence to assign a loss.</p>
      <p><strong>Cost</strong> {share(missing.rollouts, funnel.generated[0])} of rollouts sit outside the loss ranking.</p>
      <p><strong>Next</strong> Check Finelog against the archive and add outcome records from <a href={producer}>#13560</a>.</p>
      <div className="analysis-controls">{missing.reasons.map(({ stage, reason, rollouts }) => <button key={reason} type="button"
        onClick={() => inspect({ loss_stage: stage, loss_reasons: reason, missing_record: true })}>
        {lossReason(reason)} · {count(rollouts)}
      </button>)}</div>
    </article>}
  </Panel>;
});

const MATRIX_STAGES = [...LOSS_STAGES, 'missing'];
const matrixLabel = (stage) => stage === 'missing' ? 'Missing records' : stageName(stage);
const elevated = (lost, fraction, baseline) => lost >= 5 && fraction >= 2 * baseline && fraction >= baseline + .03;

export const SourceMatrix = memo(function SourceMatrix({ findings, runRates, inspect, trainerRecorded }) {
  const [group, groupBy] = useState('source');
  const [expanded, showAll] = useState(false);
  const rows = findings.matrix[group];
  const shown = expanded ? rows : rows.slice(0, 10);
  let standout;
  for (const row of shown) {
    for (const stage of LOSS_STAGES) {
      const lost = row.cells[stage] ?? 0;
      const fraction = lost / row.generated, baseline = runRates[stage] ?? 0;
      const excess = fraction - baseline;
      if (elevated(lost, fraction, baseline) && excess > (standout?.excess ?? 0)) {
        standout = { name: row.name, stage, fraction, excess };
      }
    }
  }
  return <Panel id="analysis-source-matrix" title="Which sources lose rollouts, and where?"
    guide="Cells show loss rates per row. Outlines mark unusually high rates."
    help="Sorted by lost response tokens. Outlines require five losses, twice the run average and at least three percentage points above it."
    takeaway={standout && `${sliceName(standout.name)} loses ${rate(standout.fraction)} at ${stageName(standout.stage).toLowerCase()}, ${rate(standout.excess).replace('%', '')} points above the run average.`}>
    <div className="analysis-controls"><label>Group by <select aria-label="Group loss matrix by" value={group}
      onChange={(event) => { groupBy(event.target.value); showAll(false); }}><option value="source">Source</option>
      <option value="family">Family</option></select></label></div>
    <div className="analysis-table-scroll" tabIndex={0} role="region" aria-label="Source and stage loss rates">
      <table className="analysis-table finding-matrix"><thead><tr><th scope="col">{group === 'source' ? 'Source' : 'Family'}</th>
        <th scope="col">Lost tokens</th>{MATRIX_STAGES.map((stage) => <th key={stage} scope="col">{matrixLabel(stage)}</th>)}</tr></thead>
        <tbody>{shown.map(({ name, generated, tokens, cells }) => <tr key={name ?? ''}>
          <th scope="row" title={name ?? undefined}>{sliceName(name)}<small>{count(generated)} rollouts</small>
            <small className="finding-phone-cost">{compact.format(tokens)} lost tokens</small></th>
          <td title={count(tokens)}>{compact.format(tokens)}</td>
          {MATRIX_STAGES.map((stage) => {
            const missing = stage === 'missing';
            const lost = cells[stage] ?? 0;
            const fraction = lost / generated;
            const baseline = runRates[stage] ?? 0;
            const high = !missing && elevated(lost, fraction, baseline);
            const detail = `${sliceName(name)} · ${matrixLabel(stage)} · ${count(lost)} of ${count(generated)} rollouts (${rate(fraction)})`;
            return <td key={stage}>{stage === 'trainer' && !trainerRecorded ? <span title="Trainer evidence unrecorded">—</span>
              : lost ? <button type="button" data-missing={missing} data-elevated={high} title={detail} aria-label={detail}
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
