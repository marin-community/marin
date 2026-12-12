import assert from 'node:assert/strict'
import test from 'node:test'

import { hublotLink } from '../src/utils/jobTree.ts'

test('Hublot opens the exact training job, including its parent path', () => {
  const job = '/team/ablation & eval/experiment-a123456789ab'
  const url = new URL(hublotLink(job)!)
  assert.equal(url.origin + url.pathname, 'https://marina.oa.dev/hublot/')
  assert.equal(url.searchParams.get('run'), job)
})

test('coordinators, child workers and unrelated jobs have no Hublot link', () => {
  assert.equal(hublotLink('/team/experiment-coordinator-abcd1234'), null)
  assert.equal(hublotLink('/team/experiment-a123456789ab/inference'), null)
  assert.equal(hublotLink('/team/data-prep'), null)
})
