import assert from 'node:assert/strict'
import test from 'node:test'

import { formatDelta, formatInterval, formatScore, formatValue, objectStoreUrl } from '../src/utils/formatting.ts'

test('scores and intervals use metric kind even when measurements have the same values', () => {
  const aggregate = { value: 0.85, low: 0.75, high: 0.95 }
  const continuous = { ...aggregate, metric_kind: 'continuous' }
  const binary = { ...aggregate, metric_kind: 'binary' }

  assert.equal(formatScore(continuous), '0.850')
  assert.equal(formatInterval(continuous), '0.750–0.950')
  assert.equal(formatDelta(-0.025, continuous), '-0.025')

  assert.equal(formatScore(binary), '85.0%')
  assert.equal(formatInterval(binary), '75.0–95.0%')
  assert.equal(formatDelta(-0.025, binary), '-2.5')

  assert.equal(formatScore(aggregate), '0.850')
  assert.equal(formatInterval(aggregate), '0.750–0.950')
})

test('the metric Value display rounds to 2 significant digits in plain decimal notation', () => {
  assert.equal(formatValue(0.58193), '0.58')
  assert.equal(formatValue(0.0012345), '0.0012')
  assert.equal(formatValue(12345.6), '12000')
  assert.equal(formatValue(0), '0')
  assert.equal(formatValue(null), '—')
})

test('raw item and repeat counts remain exact without a decimal suffix', () => {
  const cases = [
    [5, '5'],
    [1319, '1319'],
    [14042, '14042'],
    [-1319, '-1319'],
    [Number.MAX_SAFE_INTEGER, '9007199254740991'],
  ]
  for (const [value, expected] of cases) assert.equal(formatValue(value), expected)
})

test('rounding across a magnitude boundary never prints a third significant digit', () => {
  assert.equal(formatValue(0.996), '1.0')
  assert.equal(formatValue(0.0996), '0.1')
  assert.equal(formatValue(9.96), '10')
  assert.equal(formatValue(99.6), '100')
  assert.equal(formatValue(-0.999), '-1.0')
})

test('tiny and large finite values render as plain decimals without throwing', () => {
  const cases = [
    [1e-100, `0.${'0'.repeat(99)}1`],
    [1.2345e-101, `0.${'0'.repeat(100)}12`],
    [1e21, `1${'0'.repeat(21)}`],
    [Number.MIN_VALUE, `0.${'0'.repeat(323)}5`],
    [Number.MAX_VALUE, `18${'0'.repeat(307)}`],
  ]
  for (const [value, expected] of cases) {
    assert.equal(formatValue(value), expected)
    assert.equal(formatValue(-value), `-${expected}`)
  }
})

test('the Value display keeps sign, integers, and ordinary magnitudes readable', () => {
  assert.equal(formatValue(3.14159), '3.1')
  assert.equal(formatValue(42), '42')
  assert.equal(formatValue(-0.58193), '-0.58')
  assert.equal(formatValue(1234567.8), '1200000')
  assert.equal(formatValue(undefined), '—')
  assert.equal(formatValue(Number.NaN), '—')
  assert.equal(formatValue(Infinity), 'Infinity')
  assert.equal(formatValue(-Infinity), '-Infinity')
})

test('objectStoreUrl links s3:// paths through Filer and leaves other paths unlinked', () => {
  assert.equal(
    objectStoreUrl('s3://marin-us-east-02a/marin/evals/run-1'),
    'https://filer.marina.oa.dev/#s3%3A%2F%2Fmarin-us-east-02a%2Fmarin%2Fevals%2Frun-1',
  )
  assert.equal(objectStoreUrl('s3://'), null)
  assert.equal(objectStoreUrl('gs://marin-eval-metadata/evals/run-1'), null)
  assert.equal(objectStoreUrl('meta-llama/Llama-3.1-8B'), null)
  assert.equal(objectStoreUrl(''), null)
  assert.equal(objectStoreUrl(null), null)
  assert.equal(objectStoreUrl(undefined), null)
})
