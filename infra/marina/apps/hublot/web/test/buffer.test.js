import { test } from 'node:test';
import assert from 'node:assert/strict';
import { atTime, counts, estimatedTimeline, recordedTimeline, snapshots } from '../src/buffer.js';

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
  assert.equal(step.after.step, 9);
});

test('late samples repair a gap without joining two buffer lifetimes', () => {
  const families = { a: [1, 4, []] };
  const last = reading(3, 300, 'sample', 7, families);
  const first = snapshots(null, [reading(1, 100, 'wait', 7, families), last]);
  assert.equal(counts(atTime(recordedTimeline(first).frames, 150)), null);
  assert.equal(recordedTimeline(first).repairFrom, 100);
  const next = snapshots(first, [last, reading(2, 200, 'sample', 7, families),
    reading(1, 400, 'wait', 7, families, 'restored'), reading(2, 450, 'take', 7, null, 'restored')]);
  const model = recordedTimeline(next);
  assert.equal(next.size, 5);
  assert.equal(model.restarts, 1);
  assert.equal(model.repairFrom, undefined);
  assert.equal(counts(atTime(model.frames, 150)).total, 0);
  assert.equal(counts(atTime(model.frames, 350)), null);
  assert.equal(model.steps.length, 2);
  assert.equal(counts(model.steps[1].after), null);
});

test('a missing family blocks the batch even with enough completed groups for two updates', () => {
  const events = [[20, 'a', 1, 1], [21, 'a', 1, 2], [22, 'a', 1, 3], [23, 'a', 1, 4], [40, 'b', 1, 1]];
  const model = estimatedTimeline({ events, waits: { 1: [30, 40] }, quotas: { a: 1, b: 1 }, stale: [24], limit: 4 });
  const [step] = model.steps;
  assert.equal(counts(step.wait).leased, null);
  assert.equal(counts(step.wait).total, 4);
  assert.equal(counts(step.wait).ready, 1);
  assert.equal(step.wait.stale, 1);
  assert.equal(counts(step.take).total, 5);
  assert.equal(counts(step.after).total, 3);
  assert.equal(counts(step.after).oldest, 1);
});

test('a partial batch never presents a successful selection', () => {
  const result = estimatedTimeline({ events: [[30, 'a', 1, 1]], waits: { 1: [10, 40] },
    quotas: { a: 2 }, stale: [], limit: 8 });
  assert.equal(counts(result.steps[0].take), null);
  assert.equal(counts(result.steps[0].after), null);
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
