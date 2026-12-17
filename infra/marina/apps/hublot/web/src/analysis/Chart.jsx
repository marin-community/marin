import { useEffect, useEffectEvent, useRef, useState } from 'react';
import { number } from '../display.js';

const renders = new Set();
function renderFrame() {
  const next = renders.values().next().value;
  renders.delete(next);
  next?.();
  if (renders.size) requestAnimationFrame(() => setTimeout(renderFrame, 0));
}

function queueRender(draw) {
  if (!renders.size) requestAnimationFrame(() => setTimeout(renderFrame, 0));
  renders.add(draw);
  return () => renders.delete(draw);
}

export const palette = ['#055fa6', '#11826d', '#7651a7', '#a65443', '#416078', '#aa5a02', '#547e97'];
export const display = (value) => value == null ? '—' : typeof value === 'number' ? number.format(value) : String(value);
export const percent = (value) => value == null ? '—' : display(100 * value) + '%';
export const label = (name) => name == null ? 'Unrecorded' : name.replaceAll('_', ' ');
export const groupLabel = (name) => name?.startsWith('hf://datasets/')
  ? name.slice('hf://datasets/'.length).split('@')[0] : label(name);

export function Panel({ id, title, children }) {
  return <section id={id} className="inspect-card analysis-panel" aria-labelledby={id + '-heading'}>
    <div className="pane-heading"><h2 id={id + '-heading'}>{title}</h2></div>
    {children}
  </section>;
}

export function Missing({ field, fields, producer }) {
  const waiting = fields?.filter(Boolean) ?? (field ? [field] : []);
  if (!waiting.length) return null;
  return <p className="missing-line">Waiting on producer data · {waiting.join(' · ')}
    {producer && <> · <a href={producer}>Levanter rollout diagnostics</a></>}</p>;
}

export function line(name, points, extra = {}) {
  return { name, type: 'line', data: points, showSymbol: false, connectNulls: false, lineStyle: { width: 2 }, ...extra };
}

export function reference(value, source) {
  return { symbol: 'none', lineStyle: { color: '#607d96', opacity: .65, type: 'dashed' },
    label: { show: false }, data: [{ yAxis: value, name: source }] };
}

export function Chart({ title, series, select, x = 'Step', y = '', ratio = false, ratioAxis = false, threshold,
  domain, boundaries = [], tooltip, max }) {
  const element = useRef(null);
  const instance = useRef(null);
  const [visible, setVisible] = useState(false);
  const [ready, setReady] = useState(false);
  const click = useEffectEvent((event) => select?.(event));
  useEffect(() => {
    const observer = new IntersectionObserver(([entry]) => {
      if (entry.isIntersecting) {
        setVisible(true);
        observer.disconnect();
      }
    }, { rootMargin: '120px' });
    observer.observe(element.current);
    return () => observer.disconnect();
  }, []);
  useEffect(() => {
    if (!visible) return;
    let cancelled = false;
    let close = () => {};
    import('./chartEngine.js').then(({ openChart }) => {
      if (cancelled) return;
      const chart = openChart(element.current);
      instance.current = chart;
      chart.on('click', click);
      chart.on('finished', () => { if (element.current) element.current.dataset.painted = 'true'; });
      const observer = new ResizeObserver(([entry]) => {
        if (Math.abs(entry.contentRect.width - chart.getWidth()) >= 1) chart.resize();
      });
      observer.observe(element.current);
      close = () => {
        observer.disconnect();
        chart.dispose();
        instance.current = null;
      };
      setReady(true);
    });
    return () => {
      cancelled = true;
      close();
    };
  }, [visible]);
  useEffect(() => {
    if (!ready) return;
    const axis = { type: 'value', splitNumber: 3, axisLabel: { color: '#536a7e', fontSize: 11, hideOverlap: true } };
    const yAxis = { ...axis, max, name: y, nameTextStyle: { color: '#536a7e' }, splitLine: { lineStyle: { color: '#e6edf3' } },
      axisLabel: { ...axis.axisLabel, formatter: ratio ? percent : display } };
    const marks = boundaries.filter((step) => !domain || step >= domain[0] && step <= domain[1]).map((step) => ({
      xAxis: step, name: 'Resume at step ' + step, lineStyle: { color: '#526b85', type: 'dashed', opacity: .78 },
    }));
    const marker = threshold || marks.length ? { ...reference(0, ''), ...threshold,
      data: [...marks, ...(threshold?.data ?? [])] } : undefined;
    const plot = marker && series.length ? [{ ...series[0], markLine: marker }, ...series.slice(1)] : series;
    return queueRender(() => instance.current?.setOption({
      animation: false, color: palette, grid: { left: 58, right: ratioAxis ? 48 : 16, top: 28, bottom: 27 },
      tooltip: { trigger: 'item', renderMode: 'richText', confine: true, formatter: tooltip },
      xAxis: { ...axis, name: x, nameLocation: 'insideEndTop', nameTextStyle: { color: '#536a7e' },
        axisLabel: { ...axis.axisLabel, formatter: x === 'Step' ? (value) =>
          value === domain?.[1] ? Math.floor(value) : Number.isInteger(value) ? value : '' : undefined },
        minInterval: 1, min: domain?.[0] ?? 'dataMin', max: domain?.[1] ?? 'dataMax', splitLine: { show: false } },
      yAxis: ratioAxis ? [yAxis, { ...yAxis, name: 'Yield', min: 0, max: 1, axisLabel: { formatter: percent },
        splitLine: { show: false } }] : yAxis,
      series: plot,
    }, { replaceMerge: ['series'] }));
  }, [ready, series, x, y, ratio, ratioAxis, threshold, domain, boundaries, max, tooltip]);

  return <div className="analysis-chart-frame"><div ref={element} className="analysis-chart" role="img" aria-label={title} />
    <p className="analysis-chart-wait" role="status">Drawing chart…</p></div>;
}

export function Keys({ names, colors = palette }) {
  return <div className="chart-legend" aria-label="Chart series">{names.map((name, index) =>
    <span className="legend-item" key={name} title={name}>
      <i aria-hidden="true" style={{ background: colors[index % colors.length] }} />{name}
    </span>)}</div>;
}
