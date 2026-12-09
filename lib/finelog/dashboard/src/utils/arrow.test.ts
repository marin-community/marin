import assert from 'node:assert/strict'
import test from 'node:test'

import {
  Binary,
  BinaryView,
  Field,
  Int64,
  List,
  Map_,
  Struct,
  Table,
  tableToIPC,
  Utf8,
  Utf8View,
  vectorFromArray,
} from 'apache-arrow'

import { decodeArrowIpc } from './arrow.ts'

function encodeTableBase64(table: Table): string {
  return Buffer.from(tableToIPC(table, 'stream')).toString('base64')
}

test('decodeArrowIpc formats list, struct, and map columns as compact JSON', () => {
  const jobs = vectorFromArray(
    [['job-a', 'job-b'], ['job-c'], [], null],
    new List(new Field('item', new Utf8(), true)),
  )
  const counts = vectorFromArray(
    [[10n, 20n], [30n], [], null],
    new List(new Field('item', new Int64(), true)),
  )
  const blobs = vectorFromArray(
    [[new Uint8Array([1, 2, 3])], [], [], null],
    new List(new Field('item', new Binary(), true)),
  )
  const detail = vectorFromArray(
    [
      { gh_issue: '101', count: 2n },
      { gh_issue: '202', count: 1n },
      { gh_issue: '303', count: 0n },
      null,
    ],
    new Struct([
      new Field('gh_issue', new Utf8(), true),
      new Field('count', new Int64(), true),
    ]),
  )
  const labels = vectorFromArray(
    [new Map([['gh_issue', '101']]), new Map(), new Map(), null],
    new Map_(
      new Field(
        'entries',
        new Struct([
          new Field('key', new Utf8(), false),
          new Field('value', new Utf8(), true),
        ]),
        false,
      ),
    ),
  )

  const decoded = decodeArrowIpc(encodeTableBase64(new Table({ jobs, counts, blobs, detail, labels })))
  assert.deepEqual(decoded.columns, ['jobs', 'counts', 'blobs', 'detail', 'labels'])
  assert.deepEqual(decoded.rows, [
    {
      jobs: '["job-a","job-b"]',
      counts: '[10,20]',
      blobs: '["<bytes 3>"]',
      detail: '{"gh_issue":"101","count":2}',
      labels: '{"gh_issue":"101"}',
    },
    {
      jobs: '["job-c"]',
      counts: '[30]',
      blobs: '[]',
      detail: '{"gh_issue":"202","count":1}',
      labels: '{}',
    },
    {
      jobs: '[]',
      counts: '[]',
      blobs: '[]',
      detail: '{"gh_issue":"303","count":0}',
      labels: '{}',
    },
    {
      jobs: null,
      counts: null,
      blobs: null,
      detail: null,
      labels: null,
    },
  ])
})

test('decodeArrowIpc decodes Utf8View and BinaryView IPC payloads directly', () => {
  const gh_issue = vectorFromArray(['101', 'issue-with-long-identifier', null], new Utf8View())
  const jobs = vectorFromArray(
    [['job-alpha-exceeding-inline-view-bytes', 'job-b'], [], null],
    new List(new Field('item', new Utf8View(), true)),
  )
  const payload = vectorFromArray([new Uint8Array([1, 2, 3, 4]), null, new Uint8Array([9])], new BinaryView())

  const decoded = decodeArrowIpc(encodeTableBase64(new Table({ gh_issue, jobs, payload })))
  assert.deepEqual(decoded.columns, ['gh_issue', 'jobs', 'payload'])
  assert.deepEqual(decoded.rows, [
    {
      gh_issue: '101',
      jobs: '["job-alpha-exceeding-inline-view-bytes","job-b"]',
      payload: '<bytes 4>',
    },
    {
      gh_issue: 'issue-with-long-identifier',
      jobs: '[]',
      payload: null,
    },
    {
      gh_issue: null,
      jobs: null,
      payload: '<bytes 1>',
    },
  ])
})
