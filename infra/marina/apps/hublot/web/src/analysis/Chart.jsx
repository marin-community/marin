import { startTransition, useEffect, useId, useRef, useState } from 'react';
import { number } from '../display.js';
import { drawChart } from './chartEngine.js';

const renders = new Set();
let frame = 0;
function scheduleDraw() {
  if (frame || !renders.size) return;
  frame = requestAnimationFrame(() => {
    frame = 0;
    const render = renders.values().next().value;
    renders.delete(render);
    render?.();
    scheduleDraw();
  });
}

function queueRender(draw) {
  renders.add(draw);
  scheduleDraw();
  return () => renders.delete(draw);
}

export const palette = ['#055fa6', '#11826d', '#7651a7', '#a65443', '#416078', '#aa5a02', '#547e97'];
export const display = (value) => value == null ? '—' : typeof value === 'number' ? number.format(value) : String(value);
export const percent = (value) => value == null ? '—' : display(100 * value) + '%';
export const label = (name) => name == null ? 'Unrecorded' : name.replaceAll('_', ' ');
export const groupLabel = (name) => label(name?.replace(/^hf:\/\/datasets\//, '')?.split('@')[0]);

export function SectionReadout({ guide, takeaway, help }) {
  return <div className="analysis-readout">
    <p className="analysis-guide" title={help}>{guide}</p>
    <p className="analysis-takeaway"><strong>{takeaway || 'Nothing stands out.'}</strong></p>
  </div>;
}

export function Panel({ id, title, guide, takeaway, help, children }) {
  return <section id={id} className="inspect-card analysis-panel" aria-labelledby={id + '-heading'}>
    <div className="pane-heading"><h2 id={id + '-heading'}>{title}</h2></div>
    {guide && <SectionReadout guide={guide} takeaway={takeaway} help={help} />}
    {children}
  </section>;
}

export function DeferredPanel({ panel, children, placeholder = 360 }) {
  const element = useRef(null);
  const [mounted, mount] = useState(false);
  useEffect(() => {
    let frame;
    const observer = new IntersectionObserver(([entry]) => {
      if (!entry.isIntersecting) return;
      observer.disconnect();
      frame = requestAnimationFrame(() => startTransition(() => mount(true)));
    }, { rootMargin: '110px' });
    observer.observe(element.current);
    return () => { observer.disconnect(); cancelAnimationFrame(frame); };
  }, []);
  return <div ref={element} className="analysis-deferred" data-analysis-panel={panel}
    id={mounted ? undefined : panel} style={mounted ? undefined : { minHeight: placeholder }}>
    {mounted && children}
  </div>;
}

export function Missing({ field, fields, producer }) {
  const waiting = fields?.filter(Boolean) ?? (field ? [field] : []);
  if (!waiting.length) return null;
  return <p className="missing-line">Waiting on producer data · {waiting.join(' · ')}
    {producer && <> · <a href={producer}>Levanter rollout diagnostics</a></>}</p>;
}

export function line(name, points, extra = {}) {
  return { name, type: 'line', data: points, ...extra };
}

export function reference(value, source) {
  return { data: [{ yAxis: value, name: source }] };
}

export function Chart({ title, series, select, x = 'Step', y = '', ratio = false, ratioAxis = false, threshold,
  domain, boundaries = EMPTY, labelResumes = false, tooltip, max, colors = palette }) {
  const element = useRef(null);
  const hits = useRef([]);
  const [size, setSize] = useState(null);
  const [active, hover] = useState(null);
  const tipId = useId();
  useEffect(() => {
    const canvas = element.current;
    const resize = new ResizeObserver(([{ contentRect }]) => {
      const width = Math.round(contentRect.width), height = Math.round(contentRect.height);
      setSize((previous) => previous?.width === width && previous?.height === height ? previous : { width, height });
    });
    const observer = new IntersectionObserver(([entry]) => {
      if (entry.isIntersecting) {
        observer.disconnect();
        resize.observe(canvas);
      }
    }, { rootMargin: '48px' });
    observer.observe(canvas);
    return () => { observer.disconnect(); resize.disconnect(); };
  }, []);
  useEffect(() => {
    if (!size?.width) return;
    const canvas = element.current;
    const points = [];
    const drawing = drawChart(canvas, {
      ...size, domain, series, x, y, format: ratio ? percent : display, formatX: display, max, ratioAxis, threshold, colors,
      labelResumes,
      boundaries: boundaries.filter((step) => !domain || step >= domain[0] && step <= domain[1]),
    }, points);
    function draw() {
      const end = performance.now() + 6;
      do {
        if (drawing.next().done) {
          hits.current = points;
          canvas.dataset.painted = 'true';
          return;
        }
      } while (performance.now() < end);
      queueRender(draw);
    }
    return queueRender(draw);
  }, [size, series, x, y, ratio, ratioAxis, threshold, domain, boundaries, labelResumes, max, colors]);

  function pointAt(event) {
    const bounds = event.currentTarget.getBoundingClientRect();
    const left = event.clientX - bounds.left, top = event.clientY - bounds.top;
    return hits.current.findLast((point) => left >= point.x && left <= point.x + point.width && top >= point.y &&
      top <= point.y + point.height);
  }

  function move(event) {
    const hit = pointAt(event);
    hover(hit ?? null);
  }

  function keyboard(event) {
    if (event.key === 'Escape') hover(null);
    if (event.key === 'Enter' && active && !active.guide) select?.(active);
    if (event.key !== 'ArrowRight' && event.key !== 'ArrowLeft') return;
    event.preventDefault();
    const points = hits.current.filter((point) => !point.guide).sort((a, b) => a.x - b.x);
    const index = points.indexOf(active);
    const next = index < 0 ? 0 : index + (event.key === 'ArrowRight' ? 1 : -1);
    hover(points[Math.max(0, Math.min(points.length - 1, next))] ?? null);
  }

  const detail = active?.detail ?? (active && (tooltip?.(active) ??
    `${active.seriesName} · ${x} ${display(active.value[0])}\n${(ratio ? percent : display)(active.value[1])}`));
  const anchor = active && size ? Math.min(size.width - Math.min(218, size.width), active.x + 10) : 0;
  return <div className="analysis-chart-frame"><canvas ref={element} className="analysis-chart" role="img"
    aria-label={title} aria-describedby={detail ? tipId : undefined} tabIndex={0} onPointerMove={move}
    onPointerLeave={() => hover(null)} onBlur={() => hover(null)} onKeyDown={keyboard} onClick={(event) => {
      const hit = pointAt(event);
      if (hit && !hit.guide) select?.(hit);
    }} />
    <p className="analysis-chart-wait" role="status">Drawing chart…</p>
    {detail && <div id={tipId} className="analysis-chart-tip" role="tooltip"
      style={{ left: Math.max(0, anchor), top: active.y < 90 ? active.y + 14 : undefined,
        bottom: active.y >= 90 ? size.height - active.y + 5 : undefined }}>{detail}</div>}
  </div>;
}

const EMPTY = [];

export function Keys({ names, colors = palette, hatches = EMPTY }) {
  return <div className="chart-legend" aria-label="Chart series">{names.map((name, index) =>
    <span className="legend-item" key={name} title={name}>
      <i aria-hidden="true" style={{ background: colors[index % colors.length],
        backgroundImage: hatches[index] ? `repeating-linear-gradient(135deg, transparent 0 2px, ${hatches[index]} 2px 3px)` : undefined }} />{name}
    </span>)}</div>;
}
