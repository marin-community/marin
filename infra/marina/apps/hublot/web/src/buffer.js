const sampleGapMs = 45000;

export const policyAges = [
  { through: 0, label: '0' }, { through: 3, label: '1–3' },
  { through: 7, label: '4–7' }, { through: Infinity, label: '8+' },
];

// Use the last reading at or before time. Earlier counts are unknown.
export function atTime(frames, time) {
  let lo = 0, hi = frames.length;
  while (lo < hi) {
    const mid = (lo + hi) >>> 1;
    if (frames[mid].time_ms <= time) lo = mid + 1;
    else hi = mid;
  }
  return frames[lo - 1];
}

// Advance policy age once, at the instant the trainer takes a whole batch.
function after(take) {
  const families = take.families && Object.fromEntries(Object.entries(take.families).map(
    ([name, [quota, leased, cells]]) => [name, [quota, leased, cells.filter(([batch]) => batch > take.step)]],
  ));
  return { ...take, families, step: take.step + 1, stage: 'after' };
}

function validCounts(frame) {
  if (!frame.families || !Object.keys(frame.families).length) return false;
  return Object.values(frame.families).every((row) => {
    if (!Array.isArray(row)) return false;
    const [quota, leased, cells] = row;
    if (!Number.isSafeInteger(quota) || quota <= 0 || !Array.isArray(cells) ||
      !Number.isSafeInteger(leased) || leased < 0) return false;
    const totals = new Map();
    for (const cell of cells) {
      if (!Array.isArray(cell) || cell.length !== 3 || !cell.every(Number.isSafeInteger)) return false;
      const [batch, policy, count] = cell;
      if (count <= 0 || batch < frame.step || policy < 1 || policy > frame.step || batch - policy > frame.limit) return false;
      const total = (totals.get(batch) ?? 0) + count;
      if (total > quota) return false;
      totals.set(batch, total);
    }
    return frame.stage !== 'take' || totals.get(frame.step) === quota;
  });
}

export function recordedTimeline(unique) {
  const readings = [...unique.values()].sort((a, b) => a.time_ms - b.time_ms || a.ordinal - b.ordinal);
  const frames = [], steps = [];
  let previous, gaps = 0, restarts = 0;
  for (const reading of readings) {
    const { epoch, ordinal, step, time_ms, stage } = reading;
    const last = frames.at(-1);
    if (previous && (epoch !== previous.epoch || ordinal !== previous.ordinal + 1 ||
        step !== last.step || time_ms - last.time_ms > sampleGapMs)) {
      frames.push({ time_ms: Math.min(time_ms, last.time_ms + 1), stage: 'gap' });
      gaps++;
      if (epoch !== previous.epoch) restarts++;
    }
    const frame = validCounts(reading) ? reading : { ...reading, families: null };
    if (!frame.families) gaps++;
    frames.push(frame);
    if (stage === 'wait' || stage === 'take') {
      if (steps.at(-1)?.id !== epoch + ':' + step) steps.push({ id: epoch + ':' + step, step });
      const marker = steps.at(-1);
      marker[stage] = frame;
      if (stage === 'take') {
        marker.after = after(frame);
        frames.push(marker.after);
      }
    }
    previous = frame;
  }
  return { frames, steps, gaps, restarts };
}

function parse(value) {
  try {
    return JSON.parse(value);
  } catch (error) {
    if (error instanceof SyntaxError) return null;
    throw error;
  }
}

export function snapshots(previous, rows, start = 0) {
  const unique = new Map(previous);
  for (const row of rows) {
    const reading = parse(row);
    if (!reading) continue;
    const { epoch, ordinal, time_ms, step, stage, limit } = reading;
    if (!epoch || ![ordinal, time_ms, step, limit].every(Number.isSafeInteger) ||
        !['wait', 'sample', 'take'].includes(stage)) continue;
    const key = epoch + ':' + ordinal;
    if (unique.has(key)) continue;
    unique.set(key, { ...reading, families: parse(reading.families) });
  }
  if (rows.length && !unique.size) throw new Error('No valid buffer readings.');
  const added = unique.size !== previous?.size;
  // Keep one reading for the count at the left edge of the sliding window.
  let boundary;
  for (const [key, reading] of unique) {
    if (reading.time_ms >= start) continue;
    if (!boundary || reading.time_ms > boundary.time_ms) boundary = reading;
    unique.delete(key);
  }
  if (boundary) unique.set(boundary.epoch + ':' + boundary.ordinal, boundary);
  return added || unique.size !== previous?.size ? unique : previous;
}

export function counts(frame) {
  if (!frame?.families) return null;
  const result = { total: 0, ready: 0, quota: 0, leased: 0, oldest: null, atLimit: 0, rows: [] };
  for (const [name, [quota, leased, cells]] of Object.entries(frame.families)) {
    const row = { name, quota, leased, ready: 0, total: 0, oldest: null, ages: policyAges.map(() => 0) };
    for (const [batch, policy, n] of cells) {
      const age = frame.step - policy;
      if (batch === frame.step) row.ready += n;
      row.total += n;
      row.oldest = Math.max(row.oldest ?? 0, age);
      row.ages[policyAges.findIndex((bucket) => age <= bucket.through)] += n;
      if (age === frame.limit) result.atLimit += n;
    }
    result.rows.push(row);
    result.total += row.total;
    result.ready += row.ready;
    result.quota += quota;
    result.leased += leased;
    if (row.oldest !== null) result.oldest = Math.max(result.oldest ?? 0, row.oldest);
  }
  return result;
}
