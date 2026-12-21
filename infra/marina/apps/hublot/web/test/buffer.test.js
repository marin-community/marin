import { test } from 'node:test';
import assert from 'node:assert/strict';
import { atTime, counts, recordedTimeline, snapshots } from '../src/buffer.js';

function reading(ordinal, time_ms, stage, step, families, epoch = 'trainer') {
  return JSON.stringify({ epoch, ordinal, time_ms, stage, step, limit: 8, stale: 2,
    families: families && JSON.stringify(families) });
}

test('only the assigned batch leaves at selection, including same-millisecond arrivals', () => {
  const before = { a: [1, 2, [[8, 6, 1], [9, 1, 1]]], b: [2, 1, [[8, 8, 2]]] };
  const { frames, steps: [step] } = recordedTimeline(snapshots(null, [
    reading(1, 100, 'wait', 8, { ...before, b: [2, 3, [[9, 8, 1]]] }),
    reading(2, 200, 'sample', 8, before), reading(3, 200, 'take', 8, before),
  ]));
  const waiting = counts(atTime(frames, 199));
  assert.equal(waiting.total, 3);
  assert.equal(waiting.leased, 5);
  assert.equal(waiting.ready, 1);
  assert.equal(counts(step.take).ready, 3);
  assert.equal(counts(step.take).oldest, 7);
  assert.equal(counts(atTime(frames, 200)).total, 1);
  assert.equal(counts(step.after).atLimit, 1);
  assert.equal(counts(step.after).ready, 1);
  assert.deepEqual(counts(step.take).rows[0].ages, [0, 1, 1, 0]);
  assert.deepEqual(counts(step.after).rows[0].ages, [0, 0, 0, 1]);
  assert.equal(step.after.step, 9);
});

test('late samples repair a gap without joining two buffer lifetimes', () => {
  const families = { a: [1, 4, []] };
  const last = reading(3, 300, 'sample', 7, families);
  const first = snapshots(null, [reading(1, 100, 'wait', 7, families), last]);
  assert.equal(counts(atTime(recordedTimeline(first).frames, 150)), null);
  assert.equal(recordedTimeline(first).gaps, 1);
  const next = snapshots(first, [last, reading(2, 200, 'sample', 7, families),
    reading(1, 400, 'wait', 7, families, 'restored'), reading(2, 450, 'take', 7, null, 'restored')]);
  const model = recordedTimeline(next);
  assert.equal(next.size, 5);
  assert.equal(model.restarts, 1);
  assert.equal(model.gaps, 2);
  assert.equal(counts(atTime(model.frames, 150)).total, 0);
  assert.equal(counts(atTime(model.frames, 350)), null);
  assert.equal(model.steps.length, 2);
  assert.equal(counts(model.steps[1].after), null);
});

test('a late first snapshot fills empty history without inventing a count before it', () => {
  const empty = snapshots(null, []);
  assert.equal(recordedTimeline(empty).frames.length, 0);
  const sample = reading(1, 100, 'sample', 1, { 'All groups': [2, 1, []] });
  const { frames } = recordedTimeline(snapshots(empty, [sample]));
  assert.equal(counts(atTime(frames, 99)), null);
  assert.equal(counts(atTime(frames, 100)).total, 0);
});

test('full-batch replay can start after a restore and leaves an incomplete take unknown', () => {
  const full = { 'All groups': [2, 1, [[111, 111, 1]]] };
  const model = recordedTimeline(snapshots(null, [
    reading(1, 100, 'wait', 111, full), reading(2, 200, 'take', 111, full),
  ]));
  const [step] = model.steps;
  assert.equal(counts(step.wait).ready, 1);
  assert.equal(counts(step.wait).leased, 1);
  assert.equal(counts(step.take), null);
  assert.equal(counts(step.after), null);
});

test('live history keeps one boundary reading when the window advances', () => {
  const sample = (n) => reading(n, 100 * n, 'sample', 4, { a: [1, n, []] });
  const initial = snapshots(null, [sample(1), sample(2), sample(3)]);
  const shifted = snapshots(initial, [sample(3), sample(4)], 250);
  const { frames } = recordedTimeline(shifted);
  assert.deepEqual(frames.map((f) => f.time_ms), [200, 300, 400]);
  assert.equal(counts(atTime(frames, 250)).leased, 2);
  assert.equal(counts(atTime(frames, 400)).leased, 4);
});

test('a corrupt record or family list leaves valid history available', () => {
  const valid = { a: [1, 1, []] };
  const malformed = JSON.parse(reading(3, 300, 'sample', 1, valid));
  const { frames } = recordedTimeline(snapshots(null, [
    reading(1, 100, 'sample', 1, valid), '{', JSON.stringify({ ...malformed, families: '[' }),
    reading(4, 400, 'sample', 1, valid),
  ]));
  assert.equal(counts(atTime(frames, 100)).leased, 1);
  assert.equal(counts(atTime(frames, 250)), null);
  assert.equal(counts(atTime(frames, 300)), null);
  assert.equal(counts(atTime(frames, 400)).leased, 1);
});
