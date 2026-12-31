/* Copyright The Marin Authors. SPDX-License-Identifier: Apache-2.0 */
// Checks the main Atlas table UI contract: dropped columns (Issue rate,
// Independent QC, Overlap), Corpus filter (Both / RL only / SFT only),
// SFT N/A chips for Grading and Grader, clickable Result trigger, visual
// filtration bar, and removal of the stale footer timestamp.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import vm from 'node:vm';
import {createDocument, installGlobals} from './dom_harness.mjs';

const DIST = new URL('../dist/', import.meta.url);
const source = name => readFileSync(new URL(name, DIST), 'utf8');

const html = source('index.html');
const appJs = source('app.js');

const document = createDocument([]);
installGlobals({document, path: '/'});
vm.runInThisContext(source('common.js'));

const checks = [];
function check(name, fn) {
  try {
    fn();
    checks.push({name, ok: true});
  } catch (error) {
    checks.push({name, ok: false, error: error.message});
  }
}

check('index.html includes the Both / RL only / SFT only corpus filter and canonical Type options', () => {
  assert.match(html, /id="corpus"/);
  assert.match(html, /<option value="all">Both<\/option>/);
  assert.match(html, /<option value="rl">RL only<\/option>/);
  assert.match(html, /<option value="sft">SFT only<\/option>/);
  assert.match(html, /<option value="RLVR">RLVR<\/option>/);
  assert.match(html, /<option value="SFT">SFT<\/option>/);
  assert.match(html, /<option value="EVAL">EVAL<\/option>/);
  assert.match(html, /<option value="RLHF">RLHF<\/option>/);
  assert.doesNotMatch(html, /<option value="Alignment">/);
  assert.doesNotMatch(html, /<option value="Agentic">/);
});

check('app.js renders Type as a chip and never a dash', () => {
  assert.match(appJs, /chip type-chip type-/);
  assert.doesNotMatch(appJs, /return node\('td', row\.type \|\| '—'\)/);
});

check('index.html replaces footer text spam with the visual filtration bar and drops snapshot-info', () => {
  assert.match(html, /id="filtration-bar"/);
  assert.doesNotMatch(html, /Select a column title to sort/);
  assert.doesNotMatch(html, /Open Evidence for everything behind a label/);
  assert.doesNotMatch(html, /id="snapshot-info"/);
});

check('app.js drops Issue rate, Independent QC, and Overlap columns and wires Result click-through', () => {
  const colMatch = appJs.match(/const columns = \[([\s\S]*?)\];/);
  assert.ok(colMatch, 'columns array found');
  const colBlock = colMatch[1];
  assert.doesNotMatch(colBlock, /'independent'/);
  assert.doesNotMatch(colBlock, /'issue_rate'/);
  assert.doesNotMatch(colBlock, /'overlap'/);
  assert.match(appJs, /result-trigger/);
  assert.match(appJs, /\['Issue rate',/);
  assert.match(appJs, /\['Independent QC',/);
});

check('SFT sources render N/A chips for Grading and Grader', () => {
  const sft = {id: 'Datakit:org/set', type: 'SFT', grading_environment: null, grader_type: null};
  const grading = globalThis.gradingChips(sft);
  assert.equal(grading.children.length, 1);
  assert.equal(grading.children[0].textContent, 'N/A');
  assert.ok(grading.children[0].className.includes('chip'));

  const grader = globalThis.graderChip(sft);
  assert.equal(grader.textContent, 'N/A');
  assert.ok(grader.className.includes('chip'));
});

const failures = checks.filter(entry => !entry.ok);
process.stdout.write(`${JSON.stringify({checks}, null, 2)}\n`);
if (failures.length) process.exit(1);
