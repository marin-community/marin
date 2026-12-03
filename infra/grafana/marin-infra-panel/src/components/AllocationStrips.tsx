import React, { MouseEvent, useEffect, useMemo, useRef, useState } from 'react';
import { css } from '@emotion/css';
import { DataFrame } from '@grafana/data';
import { useTheme2 } from '@grafana/ui';
import { allocationPoints, frameWithField } from '../data';
import { AllocationPoint } from '../types';
import { PanelMessage } from './PanelMessage';
import { BAND_COLORS, OTHER_COLOR, USER_COLORS } from './palette';

interface Props { frames: DataFrame[]; width: number; height: number }

interface Series { key: string; label: string; color: string }

interface Row {
  cluster: string;
  generation: string;
  // chips[bucketIndex][seriesIndex]
  chips: number[][];
  peak: number;
}

interface Strips {
  series: Series[];
  buckets: number[];
  interval: number;
  rows: Row[];
}

interface Layout { labelWidth: number; rowHeight: number; plotWidth: number; plotHeight: number }

interface Hovered {
  row: Row;
  bucket: number;
  series: Series;
  chips: number;
  total: number;
  x: number;
  y: number;
}

// The bridge's name for every user outside the named ones.
const OTHER_USERS = 'others';
const LABEL_WIDTH = 170;
const MIN_ROW_HEIGHT = 40;
const ROW_GAP = 6;
const AXIS_HEIGHT = 20;
const FALLBACK_INTERVAL = 60_000;

function fnv1a(text: string): number {
  let hash = 0x811c9dc5;
  for (let index = 0; index < text.length; index += 1) {
    hash ^= text.charCodeAt(index);
    hash = Math.imul(hash, 0x01000193) >>> 0;
  }
  return hash;
}

/**
 * Each named user's colour comes from a hash of the user's name, so it does not change with the user's
 * rank. Two users whose hashes pick the same colour are settled in name order: the later name takes the
 * next free colour.
 */
export function userColors(users: string[]): Map<string, string> {
  const taken = new Set<number>();
  const colors = new Map<string, string>();
  for (const user of [...users].sort()) {
    let slot = fnv1a(user) % USER_COLORS.length;
    for (let tries = 0; taken.has(slot) && tries < USER_COLORS.length; tries += 1) {
      slot = (slot + 1) % USER_COLORS.length;
    }
    taken.add(slot);
    colors.set(user, USER_COLORS[slot]);
  }
  return colors;
}

function medianInterval(buckets: number[]): number {
  const differences = buckets.slice(1).map((bucket, index) => bucket - buckets[index]).sort((a, b) => a - b);
  return differences.length === 0 ? FALLBACK_INTERVAL : differences[Math.floor(differences.length / 2)];
}

function seriesFor(points: AllocationPoint[], seriesField: 'band' | 'user'): Series[] {
  const present = new Set(points.map((point) => point.series));
  if (seriesField === 'band') {
    const known = BAND_COLORS.filter(([band]) => present.has(band)).map(([band, color]) => ({ key: band, label: band, color }));
    const listed = new Set(BAND_COLORS.map(([band]) => band));
    const rest = [...present].filter((band) => !listed.has(band)).sort();
    return [...known, ...rest.map((band) => ({ key: band, label: band, color: OTHER_COLOR }))];
  }
  const totals = new Map<string, number>();
  for (const point of points) {
    totals.set(point.series, (totals.get(point.series) ?? 0) + point.chips);
  }
  const named = [...present].filter((user) => user !== OTHER_USERS);
  const colors = userColors(named);
  named.sort((a, b) => (totals.get(b) ?? 0) - (totals.get(a) ?? 0) || a.localeCompare(b));
  const series = named.map((user) => ({ key: user, label: user, color: colors.get(user) ?? OTHER_COLOR }));
  return present.has(OTHER_USERS) ? [...series, { key: OTHER_USERS, label: 'other users', color: OTHER_COLOR }] : series;
}

export function allocationStrips(points: AllocationPoint[], seriesField: 'band' | 'user'): Strips {
  const series = seriesFor(points, seriesField);
  const seriesIndex = new Map(series.map((entry, index) => [entry.key, index]));
  const buckets = [...new Set(points.map((point) => point.bucket))].sort((a, b) => a - b);
  const bucketIndex = new Map(buckets.map((bucket, index) => [bucket, index]));
  const rowsByKey = new Map<string, Row>();
  for (const point of points) {
    const key = `${point.cluster}\u0000${point.generation}`;
    const row = rowsByKey.get(key) ?? {
      cluster: point.cluster,
      generation: point.generation,
      chips: buckets.map(() => series.map(() => 0)),
      peak: 0,
    };
    row.chips[bucketIndex.get(point.bucket)!][seriesIndex.get(point.series)!] += point.chips;
    rowsByKey.set(key, row);
  }
  const rows = [...rowsByKey.values()].sort((a, b) =>
    a.cluster.localeCompare(b.cluster, undefined, { numeric: true })
    || a.generation.localeCompare(b.generation, undefined, { numeric: true })
  );
  for (const row of rows) {
    row.peak = Math.max(0, ...row.chips.map((values) => values.reduce((sum, value) => sum + value, 0)));
  }
  return { series, buckets, interval: medianInterval(buckets), rows };
}

function layout(width: number, height: number, rows: number): Layout {
  const labelWidth = width >= 520 ? LABEL_WIDTH : 0;
  const rowHeight = Math.max(MIN_ROW_HEIGHT, (height - AXIS_HEIGHT) / Math.max(1, rows));
  return { labelWidth, rowHeight, plotWidth: Math.max(1, width - labelWidth - 4), plotHeight: rowHeight * rows };
}

function formatUtc(timestamp: number): string {
  return new Intl.DateTimeFormat(undefined, {
    month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit', hourCycle: 'h23', timeZone: 'UTC',
  }).format(new Date(timestamp));
}

function formatChips(chips: number): string {
  return chips >= 100 ? Math.round(chips).toLocaleString() : chips.toFixed(1);
}

function draw(
  canvas: HTMLCanvasElement,
  strips: Strips,
  box: Layout,
  width: number,
  colors: { background: string; border: string; text: string }
): void {
  const height = box.plotHeight + AXIS_HEIGHT;
  const pixelRatio = Math.min(2, window.devicePixelRatio || 1);
  canvas.width = Math.max(1, Math.ceil(width * pixelRatio));
  canvas.height = Math.max(1, Math.ceil(height * pixelRatio));
  canvas.style.width = `${width}px`;
  canvas.style.height = `${height}px`;
  const context = canvas.getContext('2d');
  if (!context) {return;}
  context.setTransform(pixelRatio, 0, 0, pixelRatio, 0, 0);
  context.clearRect(0, 0, width, height);
  const start = strips.buckets[0];
  const span = strips.buckets[strips.buckets.length - 1] + strips.interval - start;
  const columnWidth = box.plotWidth * strips.interval / span;
  const gap = Math.min(1, columnWidth * 0.1);
  strips.rows.forEach((row, rowIndex) => {
    const top = rowIndex * box.rowHeight + ROW_GAP / 2;
    const plotHeight = box.rowHeight - ROW_GAP;
    context.fillStyle = colors.background;
    context.fillRect(box.labelWidth, top, box.plotWidth, plotHeight);
    if (row.peak <= 0) {return;}
    row.chips.forEach((values, bucketIndex) => {
      const x = box.labelWidth + (strips.buckets[bucketIndex] - start) / span * box.plotWidth;
      let stacked = 0;
      values.forEach((chips, seriesIndex) => {
        if (chips <= 0) {return;}
        const segment = chips / row.peak * plotHeight;
        context.fillStyle = strips.series[seriesIndex].color;
        context.fillRect(x + gap / 2, top + plotHeight - stacked - segment, Math.max(0.5, columnWidth - gap), segment);
        stacked += segment;
      });
    });
  });
  context.fillStyle = colors.text;
  context.font = '11px Inter, sans-serif';
  context.textBaseline = 'bottom';
  for (const fraction of [0, 0.25, 0.5, 0.75, 1]) {
    context.textAlign = fraction === 0 ? 'left' : fraction === 1 ? 'right' : 'center';
    context.fillText(formatUtc(start + fraction * span), box.labelWidth + fraction * box.plotWidth, height - 2);
  }
}

/** Stacked chips allocated per bucket, one row per cluster and chip type, each row scaled to its own peak. */
export function AllocationStrips({ frames, width, height }: Props) {
  const theme = useTheme2();
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [hovered, setHovered] = useState<Hovered | null>(null);
  const frame = frameWithField(frames, 'chips_allocated');
  const seriesField = frame?.fields.some((field) => field.name === 'band') ? 'band' : 'user';
  const points = useMemo(() => (frame ? allocationPoints(frame, seriesField) : []), [frame, seriesField]);
  const strips = useMemo(() => allocationStrips(points, seriesField), [points, seriesField]);
  const legendHeight = 26;
  const box = layout(width, height - legendHeight, strips.rows.length);

  useEffect(() => {
    if (!canvasRef.current || strips.rows.length === 0) {return;}
    draw(canvasRef.current, strips, box, width, {
      background: theme.colors.background.secondary,
      border: theme.colors.border.weak,
      text: theme.colors.text.secondary,
    });
  }, [box, strips, theme.colors.background.secondary, theme.colors.border.weak, theme.colors.text.secondary, width]);

  if (points.length === 0) {
    return <PanelMessage width={width} height={height}>No allocation data</PanelMessage>;
  }

  const updateHovered = (event: MouseEvent<HTMLCanvasElement>) => {
    const bounds = event.currentTarget.getBoundingClientRect();
    const x = event.clientX - bounds.left;
    const y = event.clientY - bounds.top;
    const rowIndex = Math.floor(y / box.rowHeight);
    const row = strips.rows[rowIndex];
    const start = strips.buckets[0];
    const span = strips.buckets[strips.buckets.length - 1] + strips.interval - start;
    const time = start + (x - box.labelWidth) / box.plotWidth * span;
    const bucketIndex = strips.buckets.findIndex((bucket) => time >= bucket && time < bucket + strips.interval);
    if (!row || x < box.labelWidth || bucketIndex < 0 || row.peak <= 0) {
      setHovered(null);
      return;
    }
    const values = row.chips[bucketIndex];
    const plotHeight = box.rowHeight - ROW_GAP;
    const fromBottom = rowIndex * box.rowHeight + ROW_GAP / 2 + plotHeight - y;
    let stacked = 0;
    const seriesIndex = values.findIndex((chips) => {
      stacked += chips / row.peak * plotHeight;
      return chips > 0 && fromBottom <= stacked;
    });
    if (seriesIndex < 0) {
      setHovered(null);
      return;
    }
    setHovered({
      row,
      bucket: strips.buckets[bucketIndex],
      series: strips.series[seriesIndex],
      chips: values[seriesIndex],
      total: values.reduce((sum, chips) => sum + chips, 0),
      x: Math.max(4, Math.min(width - 244, x + 12)),
      y: Math.max(4, y + 10),
    });
  };

  return (
    <section
      aria-label="Fleet allocation"
      className={css`width:${width}px;height:${height}px;position:relative;overflow:hidden auto;color:${theme.colors.text.primary};`}
    >
      <ul
        aria-label="Legend"
        className={css`list-style:none;display:flex;flex-wrap:wrap;gap:2px 14px;margin:0;padding:2px 4px 6px ${box.labelWidth}px;font-size:12px;height:${legendHeight}px;overflow:hidden;box-sizing:border-box;`}
      >
        {strips.series.map((entry) => (
          <li key={entry.key} className={css`display:flex;align-items:center;gap:5px;white-space:nowrap;`}>
            <span data-testid={`swatch-${entry.key}`} style={{ background: entry.color }} className={css`width:10px;height:10px;border-radius:2px;display:inline-block;`} />
            {entry.label}
          </li>
        ))}
      </ul>
      <div className={css`position:relative;`}>
        {box.labelWidth > 0 && strips.rows.map((row, rowIndex) => (
          <div
            key={`${row.cluster}\u0000${row.generation}`}
            aria-label={`${row.cluster} ${row.generation}`}
            className={css`position:absolute;left:0;top:${rowIndex * box.rowHeight}px;width:${box.labelWidth - 10}px;height:${box.rowHeight}px;display:flex;flex-direction:column;justify-content:center;align-items:flex-end;font-size:11px;line-height:1.3;pointer-events:none;`}
          >
            <strong>{row.cluster} · {row.generation}</strong>
            <span className={css`color:${theme.colors.text.secondary};`}>peak {formatChips(row.peak)} chips</span>
          </div>
        ))}
        <canvas
          ref={canvasRef}
          role="img"
          aria-label={`Chips allocated by ${seriesField} for ${strips.rows.length} cluster and chip type rows`}
          className={css`display:block;`}
          onMouseMove={updateHovered}
          onMouseLeave={() => setHovered(null)}
        />
        {hovered && (
          <div
            role="tooltip"
            className={css`
              position:absolute;left:${hovered.x}px;top:${hovered.y}px;min-width:230px;padding:7px 9px;border-radius:4px;
              background:${theme.colors.background.elevated};border:1px solid ${theme.colors.border.medium};
              box-shadow:${theme.shadows.z2};font-size:12px;line-height:1.35;pointer-events:none;
            `}
          >
            <strong>{hovered.series.label}: {formatChips(hovered.chips)} chips</strong>
            <div>{hovered.row.cluster} · {hovered.row.generation} · {formatChips(hovered.total)} chips in all</div>
            <div className={css`color:${theme.colors.text.secondary};`}>
              {formatUtc(hovered.bucket)} to {formatUtc(hovered.bucket + strips.interval)} UTC
            </div>
          </div>
        )}
      </div>
    </section>
  );
}
