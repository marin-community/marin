import assert from 'node:assert/strict'
import test from 'node:test'

import { hublotLink } from '../src/components/controller/hublot.ts'

test('Hublot opens the exact training job, including its parent path', () => {
  const job = '/team/ablation & eval/experiment-a123456789ab'
  assert.equal(hublotLink('localhost', job), null)
  const url = new URL(hublotLink('iris.oa.dev', job, Date.parse('2026-12-04T19:30:00-08:00'))!)
  assert.equal(url.origin + url.pathname, 'https://marina.oa.dev/hublot/')
  assert.equal(url.searchParams.get('run'), job)
  assert.equal(url.searchParams.get('date'), '2026-12-05')
})

test('coordinators, child workers and unrelated jobs have no Hublot link', () => {
  assert.equal(hublotLink('iris.oa.dev', '/team/experiment-coordinator-abcd1234'), null)
  assert.equal(hublotLink('iris.oa.dev', '/team/experiment-a123456789ab/inference'), null)
  assert.equal(hublotLink('iris.oa.dev', '/team/data-prep'), null)
})
