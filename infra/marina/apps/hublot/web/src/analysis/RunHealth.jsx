import { count, lossReason, share } from './findingLabels.js';
import { GRAD_DEFINITION, optimizerHealth, POLICY_DEFINITION, policyHealth } from './runHealth.js';

export function revealEvidence(target) {
  const section = document.getElementById(target);
  if (!section) return false;
  if (section instanceof HTMLDetailsElement) section.open = true;
  section.tabIndex = -1;
  section.focus({ preventScroll: true });
  section.scrollIntoView();
  return true;
}

export function RunHealth({ data, jump }) {
  const { funnel, findings, optimizer, policy_health: policy } = data;
  const top = findings.issues[findings.ranked.rollouts[0]];
  const missing = findings.missing;
  const inFlight = missing.reasons.find(({ reason }) => reason === 'in_flight')?.rollouts;
  const recent = top && (top.trend.recent ?? top.rollouts / funnel.generated[0]);
  const tiles = [
    {
      label: 'Trained yield', target: 'analysis-funnel',
      value: `${share(funnel.trained[0], funnel.generated[0])} of all`,
      details: [`${share(funnel.trained[0], funnel.known[0])} of known stage`],
      definition: 'Share of rollouts used for training out of all rollouts and out of those with a known stage.',
      level: funnel.generated[0] ? 'ok' : 'unknown',
    },
    {
      label: 'Top loss', target: 'analysis-findings',
      value: top ? `${lossReason(top.reason)} · ${share(recent, 1)}` : 'None recorded',
      details: top ? [top.verdict.median == null ? 'No baseline' : `Typical ${share(top.verdict.median, 1)}`] : [],
      definition: 'Highest-ranked known loss by rollout count, with its recent rate and the typical rate when available.',
      level: top?.verdict.level ?? 'unknown',
    },
    {
      label: 'Optimizer update', target: 'analysis-health', definition: GRAD_DEFINITION, ...optimizerHealth(optimizer),
    },
    {
      label: 'Lag and mismatch', target: 'analysis-mismatch', ...policyHealth(policy),
      definition: POLICY_DEFINITION + (policy.mismatch_step == null ? '' : ` Measured at step ${policy.mismatch_step}.`),
    },
    {
      label: 'Record coverage', target: 'analysis-data-notes',
      value: `${share(missing.rollouts, funnel.generated[0])} missing`,
      details: [inFlight ? `${count(inFlight)} in flight` : `${count(missing.rollouts)} rollouts`],
      definition: 'Share of rollouts without enough records to assign a stage, including groups still in flight.',
      level: !funnel.generated[0] ? 'unknown' : missing.rollouts ? 'watch' : 'ok',
    },
  ];
  return <nav className="analysis-health-strip" aria-label="Run health">
    {tiles.map(({ label, value, details, target, level, definition }) => <a key={target} href={'#' + target}
      title={definition} aria-description={definition} data-level={level} onClick={(event) => {
        event.preventDefault();
        if (!revealEvidence(target)) jump(target);
      }}>
      <span className="analysis-health-label">{label} <span aria-hidden="true">↓</span></span>
      <strong>{value}</strong>
      {details.map((detail) => <small key={detail}>{detail}</small>)}
    </a>)}
  </nav>;
}
