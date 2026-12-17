import { count, lossReason, share } from './findingLabels.js';

const number = new Intl.NumberFormat('en-US', { maximumFractionDigits: 1 });

export function RunHealth({ data }) {
  const { funnel, findings, optimizer, boundaries, token_age: tokenAge, lag_events: lag, lag_unit: lagUnit } = data;
  const trained = share(funnel.trained[0], funnel.generated[0]);
  const top = findings.issues[findings.ranked.rollouts[0]];
  const last = optimizer.at(-1);
  const clip = optimizer.findLast((row) => row.grad_clip_threshold != null || row.grad_clipped != null);
  const flagged = optimizer.filter((row) => row.grad_norm_z > 6 || typeof row.raw_grad_norm === 'string');
  const tokenMax = Object.entries(tokenAge).filter(([key]) => key.includes('max')).flatMap(([, points]) => points.map(([, n]) => n));
  const totalLag = lag.reduce((sum, row) => sum + row.count, 0);
  const zeros = lag.filter(({ lag }) => lag === '0').reduce((sum, row) => sum + row.count, 0);
  const missing = findings.missing;
  const inFlight = missing.reasons.find(({ reason }) => reason === 'in_flight')?.rollouts;
  const severity = top?.verdict.level;
  const recent = top && (top.trend.recent ?? top.rollouts / funnel.generated[0]);
  const tiles = [
    ['Trained yield', trained, missing.rollouts ? 'Lower bound' : 'Recorded', 'analysis-funnel'],
    ['Top loss', top ? `${lossReason(top.reason)} · ${share(recent, 1)}` : 'None recorded',
      top?.verdict.median == null ? (top ? 'No baseline' : '') : `Typical ${share(top.verdict.median, 1)}`, 'analysis-findings', severity],
    ['Optimizer update', last ? `${flagged.length} flagged · step ${last.step}` : 'Missing records',
      last ? [flagged.length && `Flag ${flagged.at(-1).step}`, boundaries.length && `resume ${boundaries.at(-1)}`, clip?.grad_clip_threshold != null ? 'clipping on' : clip?.grad_clipped === false ? 'clipping off' : 'clipping unrecorded'].filter(Boolean).join(' · ') : '', 'analysis-health', flagged.length ? 'watch' : 'ok'],
    ['Lag and mismatch', tokenMax.length ? `Token age max ${number.format(Math.max(...tokenMax))}` : totalLag ? `${share(totalLag - zeros, totalLag)} older ${lagUnit}` : 'Missing records',
      'Run-wide', 'analysis-mismatch'],
    ['Record coverage', `${share(missing.rollouts, funnel.generated[0])} missing`, inFlight ? `${count(inFlight)} in flight` : `${count(missing.rollouts)} rollouts`, 'analysis-data-notes', missing.rollouts ? 'watch' : 'ok'],
  ];
  return <nav className="analysis-health-strip" aria-label="Run health">
    {tiles.map(([label, value, detail, target, level]) => <a key={target} href={'#' + target} data-level={level} onClick={(event) => {
      event.preventDefault();
      const section = document.getElementById(target) ?? document.getElementById('analysis-optimizer');
      if (section instanceof HTMLDetailsElement) section.open = true;
      section?.scrollIntoView();
    }}>
      <span>{label}</span><strong>{value}</strong>{detail && <small>{detail}</small>}
    </a>)}
  </nav>;
}
