import { barBounds } from './barGeometry.js';

const valueOf = (point) => point.value ?? point;
const clamp = (value, low, high) => Math.max(low, Math.min(high, value));

function tickStep(span) {
  const scale = 10 ** Math.floor(Math.log10(span / 4));
  return ([1, 2, 2.5, 5, 10].find((step) => span / (step * scale) <= 4) ?? 10) * scale;
}

function extents(series) {
  let xMin = Infinity, xMax = -Infinity, yMin = 0, yMax = 0;
  const totals = new Map();
  for (const row of series) {
    if (row.yAxisIndex) continue;
    for (const point of row.data) {
      const [x, y] = valueOf(point);
      if (Number.isFinite(x)) {
        xMin = Math.min(xMin, x);
        xMax = Math.max(xMax, x);
      }
      if (!Number.isFinite(y)) continue;
      const key = `${row.stack}/${x}`;
      const top = row.stack ? (point.bottom ?? totals.get(key) ?? 0) + y : y;
      if (row.stack) totals.set(key, top);
      yMin = Math.min(yMin, y);
      yMax = Math.max(yMax, top);
    }
  }
  if (!Number.isFinite(xMin)) return [0, 1, yMin, yMax];
  if (xMin === xMax) return [xMin - .5, xMax + .5, yMin, yMax];
  return [xMin, xMax, yMin, yMax];
}

function stroke(ctx, x, y, endX, endY) {
  ctx.beginPath();
  ctx.moveTo(x, y);
  ctx.lineTo(endX, endY);
  ctx.stroke();
}

function fillHatch(ctx, left, top, width, height, colors, opacity = 1, spacing = 5) {
  ctx.save();
  ctx.beginPath();
  ctx.rect(left, top, width, height);
  ctx.clip();
  ctx.lineWidth = .75;
  ctx.globalAlpha = opacity;
  for (const [index, color] of colors.entries()) {
    ctx.strokeStyle = color;
    ctx.beginPath();
    for (let offset = -height + index * spacing; offset < width; offset += spacing * colors.length) {
      ctx.moveTo(left + offset, top + height);
      ctx.lineTo(left + offset + height, top);
    }
    ctx.stroke();
  }
  ctx.restore();
}

function* drawArea(ctx, row, px, py, start, end, color) {
  const runs = [];
  let run = null;
  for (const point of row.data) {
    const [step, share] = valueOf(point);
    if (!Number.isFinite(share) || step < start || step > end) {
      run = null;
      continue;
    }
    if (!run || step !== valueOf(run.at(-1))[0] + 1) {
      run = [];
      runs.push(run);
    }
    run.push(point);
  }
  ctx.fillStyle = color;
  ctx.strokeStyle = '#fff';
  ctx.lineWidth = .75;
  const upper = (point) => py(point.bottom + valueOf(point)[1]);
  const lower = (point) => py(point.bottom);
  let lastPoint;
  for (const points of runs) {
    const first = points[0], last = points.at(-1);
    const left = px(Math.max(start, valueOf(first)[0] - .5));
    const right = px(Math.min(end, valueOf(last)[0] + .5));
    ctx.beginPath();
    ctx.moveTo(left, upper(first));
    for (const [index, point] of points.entries()) {
      if ((index & 63) === 0) yield;
      ctx.lineTo(px(valueOf(point)[0]), upper(point));
    }
    ctx.lineTo(right, upper(last));
    ctx.lineTo(right, lower(last));
    for (let index = points.length - 1; index >= 0; index--) {
      if ((index & 63) === 0) yield;
      const point = points[index];
      ctx.lineTo(px(valueOf(point)[0]), lower(point));
    }
    ctx.lineTo(left, lower(first));
    ctx.closePath();
    ctx.fill();
    ctx.stroke();
    lastPoint = lower(last) - upper(last) >= 12 ? [right, (upper(last) + lower(last)) / 2] : null;
    yield;
  }
  return lastPoint;
}

export function* drawChart(canvas, options, hits) {
  const { series, width, height, domain, x, y, format, colors, boundaries, labelResumes, directLabels, threshold, max, ratioAxis,
    coverageColors } = options;
  const pixelRatio = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.round(width * pixelRatio);
  canvas.height = Math.round(height * pixelRatio);
  const ctx = canvas.getContext('2d');
  ctx.scale(pixelRatio, pixelRatio);
  ctx.font = '11px system-ui, sans-serif';
  ctx.textBaseline = 'middle';
  ctx.lineWidth = 1;
  const areas = series.filter((row) => row.type === 'area');
  const labelWidth = directLabels ? (areas.length ? 58 : width > 500 ? 126 : 74) : 0;
  const left = areas.length ? 38 : 52, right = width - (ratioAxis ? 48 : 12) - labelWidth;
  const top = labelResumes ? 38 : 25, bottom = height - (areas.length ? 35 : 31);
  const [xMin, xMax, yMin, yMax] = extents(series);
  const [start, end] = domain?.[0] < domain?.[1] ? domain : [xMin, xMax];
  const limit = Math.max(yMax, ...(threshold?.data ?? []).map((mark) => (mark.yAxis ?? 0) * 1.03));
  const step = tickStep((max ?? limit) - yMin || 1);
  const low = Math.floor(yMin / step) * step, high = max ?? Math.ceil((limit || step) / step) * step;
  const px = (value) => left + (value - start) / (end - start) * (right - left);
  const py = (value, secondary) => secondary ? bottom - value * (bottom - top)
    : bottom - (value - low) / (high - low) * (bottom - top);
  const ticks = Array.from({ length: Math.floor((high - low) / step) + 1 }, (_, i) => low + step * i);
  if (high - ticks.at(-1) > step / 5) ticks.push(high);

  for (const row of series) {
    const area = row.markArea;
    if (!area) continue;
    ctx.fillStyle = area.itemStyle.color;
    for (const [from, to] of area.data) {
      const upper = py(to.yAxis);
      ctx.fillRect(left, upper, right - left, py(from.yAxis) - upper);
      ctx.fillStyle = '#52677a';
      ctx.textAlign = 'center';
      ctx.fillText(from.name, (left + right) / 2, upper + 10);
    }
  }
  const labels = [];
  for (const [index, row] of areas.entries()) {
    const color = row.itemStyle?.color ?? colors[index % colors.length];
    const point = yield* drawArea(ctx, row, px, py, start, end, color);
    if (labelWidth && point) labels.push({ name: row.name, color, point });
  }
  const areaPoints = areas[0]?.data ?? [];
  const coverageRanges = [];
  for (const point of areaPoints) {
    const [step, share] = valueOf(point);
    if (!point.lowCoverage || !Number.isFinite(share) || step < start || step > end) continue;
    const from = px(Math.max(start, step - .5)), to = px(Math.min(end, step + .5));
    const previous = coverageRanges.at(-1);
    if (previous && previous[1] === from) previous[1] = to;
    else coverageRanges.push([from, to]);
  }
  for (const [from, to] of coverageRanges) {
    fillHatch(ctx, from, top, to - from, bottom - top, coverageColors.slice(0, 2), .65, 6);
    ctx.fillStyle = coverageColors[2];
    ctx.fillRect(from, bottom + 2, to - from, 3);
    yield;
  }
  ctx.lineWidth = 1;
  ctx.textAlign = 'right';
  ctx.fillStyle = '#52677a';
  for (const value of ticks) {
    const at = py(value);
    ctx.strokeStyle = '#e1e9f0';
    stroke(ctx, left, at, right, at);
    ctx.fillText(format(value), left - 6, at);
    if (ratioAxis) {
      ctx.textAlign = 'left';
      ctx.fillText(format((value - low) / (high - low)), right + 5, at);
      ctx.textAlign = 'right';
    }
  }
  ctx.strokeStyle = '#75899c';
  stroke(ctx, left, top, left, bottom);
  stroke(ctx, left, bottom, right, bottom);
  ctx.textAlign = 'center';
  const steps = /step/i.test(x);
  const first = steps ? Math.ceil(start) : start;
  const last = steps ? Math.floor(end) : end;
  const stride = Math.max(steps ? 1 : 0, tickStep((last - first || end - start) * (width < 460 ? 1.5 : 1)));
  const xTicks = [first];
  for (let value = Math.ceil(first / stride) * stride; value < last; value += stride) {
    if (px(value) - px(first) > 27 && px(last) - px(value) > 27) xTicks.push(value);
  }
  if (first !== last) xTicks.push(last);
  for (const value of xTicks) {
    ctx.fillText(options.formatX(value === 0 ? 0 : value), px(value), bottom + (areas.length ? 14 : 10));
  }
  ctx.fillText(x, (left + right) / 2, height - 7);
  ctx.textAlign = 'left';
  ctx.fillText(y, left, 11, right - left + 10);
  if (ratioAxis) {
    ctx.textAlign = 'right';
    ctx.fillText('Yield', width - 8, 11);
  }

  ctx.setLineDash([3, 3]);
  ctx.strokeStyle = '#7b92a9';
  const compactResumes = labelResumes && width < 460;
  const chartFont = ctx.font;
  if (compactResumes) ctx.font = '10px system-ui, sans-serif';
  let lastLabelRight = left - 5;
  for (const boundary of boundaries) {
    if (boundary < start || boundary > end) continue;
    const at = px(boundary);
    stroke(ctx, at, top, at, bottom);
    if (labelResumes) {
      const title = compactResumes ? `↪ ${boundary}` : `Resume ${boundary}`;
      const size = ctx.measureText(title).width;
      const labelLeft = clamp(compactResumes ? at - size / 2 : at, left, right - size);
      if (labelLeft > lastLabelRight + 4) {
        ctx.textAlign = 'left';
        ctx.fillText(title, labelLeft, top - 9);
        lastLabelRight = labelLeft + size;
      }
    }
    const guideTop = labelResumes ? top - 17 : top + 1;
    hits.push({ x: at - 3, y: guideTop, width: 7, height: bottom - guideTop, guide: true, detail: `Resume at step ${boundary}` });
  }
  if (compactResumes) ctx.font = chartFont;
  for (const mark of threshold?.data ?? []) {
    const at = py(mark.yAxis);
    stroke(ctx, left, at, right, at);
    hits.push({ x: left, y: at - 2, width: right - left, height: 4, guide: true, detail: mark.name });
  }
  ctx.setLineDash([]);
  yield;

  for (const point of areaPoints) {
    const value = valueOf(point);
    const [step, share] = value;
    if (!Number.isFinite(share) || step < start || step > end) continue;
    const from = px(Math.max(start, step - .5)), to = px(Math.min(end, step + .5));
    hits.push({ x: from, y: top, width: to - from, height: bottom - top, data: point, value });
  }
  const stacks = new Map();
  const centers = [...new Set(series.filter((row) => row.type === 'bar').flatMap((row) => row.data.map((point) => valueOf(point)[0])))].sort((a, b) => a - b);
  const spacing = centers.reduce((gap, value, i) => i ? Math.min(gap, px(value) - px(centers[i - 1])) : gap, right - left);
  for (const [index, row] of series.entries()) {
    if (row.type === 'area') continue;
    const color = row.itemStyle?.color ?? colors[index % colors.length];
    const barWidth = Math.min(row.barWidth ?? row.barMaxWidth ?? 12,
      spacing * 2 / 3, (right - left) / Math.max(1, centers.length));
    ctx.setLineDash(row.dash ?? []);
    let previous, lastPoint;
    for (const [i, point] of row.data.entries()) {
      if ((i & 31) === 0) yield;
      const value = valueOf(point);
      const [xValue, yValue] = value;
      if (!Number.isFinite(yValue) || xValue < start || xValue > end) {
        previous = null;
        continue;
      }
      const at = px(xValue);
      const second = row.yAxisIndex === 1;
      if (row.type === 'bar' && yValue > 0) {
        const key = `${row.stack}/${xValue}`;
        const base = point.bottom ?? stacks.get(key) ?? 0;
        const upper = py(base + yValue, second), lower = py(base, second);
        stacks.set(key, base + yValue);
        const [barLeft, barRight] = barBounds(at, barWidth, left, right);
        ctx.fillStyle = color;
        ctx.fillRect(barLeft, upper, barRight - barLeft, lower - upper);
        if (row.itemStyle?.hatch) fillHatch(ctx, barLeft, upper, barRight - barLeft, lower - upper, [row.itemStyle.hatch]);
        hits.push({ x: barLeft, y: upper, width: barRight - barLeft, height: lower - upper, seriesName: row.name, data: point, value });
      } else if (row.type !== 'bar') {
        const vertical = py(yValue, second);
        ctx.strokeStyle = color;
        const hollow = row.type !== 'scatter' || row.hollow;
        ctx.fillStyle = hollow ? 'white' : color;
        ctx.lineWidth = 1.7;
        if (row.type === 'line' && previous) stroke(ctx, previous[0], previous[1], at, vertical);
        if (row.type === 'scatter' || row.showSymbol) {
          ctx.beginPath();
          ctx.arc(at, vertical, (row.symbolSize ?? 5) / 2, 0, 2 * Math.PI);
          ctx.fill();
          if (hollow) ctx.stroke();
        }
        previous = lastPoint = [at, vertical];
        hits.push({ x: at - 4, y: vertical - 4, width: 8, height: 8, seriesName: row.name, data: point, value });
      }
    }
    if (labelWidth && row.type === 'line' && lastPoint) labels.push({ name: row.name, color, point: lastPoint });
  }
  ctx.setLineDash([]);
  let previousLabel = top - 13;
  for (const [i, row] of labels.sort((a, b) => a.point[1] - b.point[1]).entries()) {
    const at = clamp(row.point[1], previousLabel + 13, bottom - (labels.length - i - 1) * 13);
    ctx.fillStyle = '#20344a';
    ctx.textAlign = 'left';
    ctx.strokeStyle = row.color;
    stroke(ctx, row.point[0], row.point[1], right + 2, at);
    ctx.fillText(row.name, right + 5, at, labelWidth - 4);
    previousLabel = at;
  }
}
