import { memo, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { groupSmallSegments, MIN_BAR_WIDTH } from './barGeometry.js';
import { Chart } from './Chart.jsx';
import { count, share } from './findingLabels.js';
import { lagAreaSeries } from './policyLag.js';

const COLORS = {
  '<0': ['#e8dcf5', '#26334a'], '0': ['#e1eef5', '#26334a'],
  '1': ['#c4dbe9', '#26334a'], '2': ['#98bdcf', '#26334a'],
  '3': ['#549cba', '#142c3c'], '4–7': ['#236d96', '#fff'], '8+': ['#123e65', '#fff'],
};
const lagLabel = (name) => name === '<0' ? 'Ahead' : 'Lag ' + name;
const number = new Intl.NumberFormat('en-US', { maximumFractionDigits: 1 });

function LagDistribution({ distribution, total }) {
  const element = useRef(null);
  const [width, setWidth] = useState(0);
  useLayoutEffect(() => {
    const observer = new ResizeObserver(([entry]) => setWidth(entry.contentRect.width));
    observer.observe(element.current);
    return () => observer.disconnect();
  }, []);
  const groups = groupSmallSegments(distribution, width, width < 500 ? 38 : 46, MIN_BAR_WIDTH);
  const fitsLabel = ({ items, count }) => count * width / total >= (items.length === 1 ? 38 : 28);
  const breakdown = (items) => distribution.filter((item) => items.includes(item))
    .map(({ name, count: amount }) => `${lagLabel(name)} · ${share(amount, total)}`);
  const remainder = groups.find((group) => group.items.length > 1 || !fitsLabel(group));
  const remainderItems = distribution.filter((item) => remainder?.items.includes(item));
  return <>
    <div ref={element} className="analysis-lag-distribution" role="img"
      aria-label={breakdown(distribution.filter((item) => item.count)).join(', ')}>
      {groups.map((group) => {
        const { items, count: amount } = group;
        const single = items.length === 1;
        const [background, color] = single ? COLORS[items[0].name] : ['#e3e7eb', '#26334a'];
        return <div key={items.map(({ name }) => name).join('/')} style={{ flex: amount, background, color }}
          title={items.map(({ name, count: size }) => `${lagLabel(name)}: ${count(size)} (${share(size, total)})`).join('\n')}>
          {fitsLabel(group) && <><span>{single ? lagLabel(items[0].name) : 'Other'}</span><strong>{share(amount, total)}</strong></>}
        </div>;
      })}
    </div>
    {remainder && <p className="analysis-note analysis-lag-remainder">
      {remainder.items.length > 1 && `Other${fitsLabel(remainder) ? '' : ' ' + share(remainder.count, total)}: `}
      {remainderItems.map((item, index) => <span key={item.name} className="analysis-lag-key">
        <i aria-hidden="true" style={{ background: COLORS[item.name][0] }} />
        {lagLabel(item.name)} · {share(item.count, total)}{index < remainderItems.length - 1 && ' · '}
      </span>)}
    </p>}
  </>;
}

export const PolicyLag = memo(function PolicyLag({ stats, selection, unit, boundaries, inspect, runDomain }) {
  const scoped = Object.values(selection).some((value) => value != null);
  const timeScoped = selection.start_ms != null || selection.end_ms != null;
  const bounds = stats.total && timeScoped ? [stats.steps[0].step - .5, stats.steps.at(-1).step + .5] : runDomain;
  const domain = [selection.first == null ? bounds[0] : selection.first - .5,
    selection.last == null ? bounds[1] : selection.last + .5];
  const series = useMemo(() => lagAreaSeries(stats).map((row) => ({
    ...row, name: lagLabel(row.name), itemStyle: { color: COLORS[row.name][0] },
  })), [stats]);
  const tooltip = ({ data: { stepStats: row } }) => [
    `Optimizer step ${row.step} · ${count(row.total)} ${unit}`,
    ...row.distribution.filter(({ name, count }) => name !== '<0' || count > 0)
      .map(({ name, count: amount }) => `${lagLabel(name)} · ${count(amount)} (${share(amount, row.total)})`),
    `Mean lag ${number.format(row.mean)} · P90 ${row.p90}`,
    row.lowCoverage && 'Low stage coverage at matching lease step',
  ].filter(Boolean).join('\n');
  return <div className="analysis-policy-lag">
    <h3 title="Consume step minus sampling step">Policy lag</h3>
    <p className="analysis-note">{scoped ? 'Selected optimizer steps' : 'All optimizer steps'} · All sources · {count(stats.total)} recorded {unit}
      {boundaries.length > 0 && ' · ↪ resume'}</p>
    {stats.total ? <>
      <p className="analysis-lag-summary" title="Mean weighted by recorded count. Median and P90 use the first distance whose cumulative count reaches the corresponding percentile.">
        <strong>Mean {number.format(stats.mean)} · median {stats.median} · p90 {stats.p90}</strong> model versions behind
      </p>
      <LagDistribution distribution={stats.distribution} total={stats.total} />
      <Chart title="Policy lag share by optimizer step" x="Optimizer step" y={`Share of consumed ${unit}`}
        ratio max={1} domain={domain} series={series} boundaries={boundaries} labelResumes directLabels tooltip={tooltip}
        select={inspect ? ({ value }) => inspect({ step: value[0], consumed: true }) : undefined} />
      <p className="analysis-note">Hover or tap a step for counts and quantiles.
        {stats.steps.some((row) => row.lowCoverage) && ' Hatched steps (grey strips) have stage evidence for fewer than half of archived rollouts at the matching lease step.'}
      </p>
    </> : <p className="analysis-note">No policy lag observations in this range.</p>}
  </div>;
});
