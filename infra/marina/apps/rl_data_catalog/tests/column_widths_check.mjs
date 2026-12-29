/* Copyright The Marin Authors. SPDX-License-Identifier: Apache-2.0 */
// Regression check for dragging the source table's column borders. A column's
// minimum width used to be measured from the full, ellipsized cell text, which
// pinned the Source column at its longest name and made a drag jump straight to
// that width. Every drag now moves the border by the pointer's own distance and
// a column shrinks down to what its header and badges need.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import vm from 'node:vm';
import {createDocument, installGlobals} from './dom_harness.mjs';

const DIST = new URL('../dist/', import.meta.url);
const source = name => readFileSync(new URL(name, DIST), 'utf8');

const LONG_NAME = 'Org · A very long source name that the table always ellipsizes in its cell';

function fixture({saved = null} = {}) {
  const document = createDocument([]);
  const {window, localStorage} = installGlobals({document, path: '/'});
  if (saved) localStorage.setItem('atlas.source-column-widths.v1', JSON.stringify(saved));
  // The module seeds its stored widths at load time, so each fixture loads it
  // fresh against its own storage.
  vm.runInThisContext(source('column-widths.js'));

  const columns = [
    {key: 'display_name', title: 'Source', design: 300, text: 'Source',
      cells: [{text: `▸${LONG_NAME}`, tag: 'td', className: ''}]},
    {key: 'tasks', title: 'Tasks', design: 90, text: 'Tasks',
      cells: [{text: '5,310,526', tag: 'td', className: 'num tasks-cell'}]},
    {key: 'result', title: 'Result', design: 140, text: 'Result',
      cells: [{text: 'Some issues · provisional', tag: 'td', className: 'result-cell', chip: 120}]},
  ];

  const table = document.createElement('table');
  table.id = 'source-table';
  table.className = 'source-table';
  document.body.append(table);
  const thead = document.createElement('thead');
  const headRow = document.createElement('tr');
  const tbody = document.createElement('tbody');
  const bodyRow = document.createElement('tr');
  table.append(thead, tbody);
  thead.append(headRow);
  tbody.append(bodyRow);
  table.tHead = thead;
  table.tBodies = [tbody];
  thead.rows = [headRow];
  tbody.rows = [bodyRow];
  headRow.cells = [];
  bodyRow.cells = [];

  const headers = columns.map((column, index) => {
    const header = document.createElement('th');
    const content = document.createElement('button');
    content.textContent = column.text;
    content.__computedStyle = {font: '600 12px system-ui', paddingLeft: '8px', paddingRight: '8px', whiteSpace: 'nowrap'};
    header.append(content);
    header.measure = () => {
      const col = table.querySelector('colgroup')?.children[index];
      const width = col ? parseFloat(col.style.width) : column.design;
      return {x: 0, y: 0, left: 0, top: 0, right: width, bottom: 35, width, height: 35};
    };
    headRow.append(header);
    headRow.cells.push(header);
    const cell = document.createElement('td');
    cell.textContent = column.cells[0].text;
    cell.className = column.cells[0].className;
    cell.__computedStyle = {font: '12px system-ui', paddingLeft: '8px', paddingRight: '8px', whiteSpace: 'nowrap'};
    if (column.cells[0].chip) {
      const chip = document.createElement('span');
      chip.className = 'chip';
      chip.measure = () => ({x: 0, y: 0, left: 0, top: 0, right: column.cells[0].chip, bottom: 16,
        width: column.cells[0].chip, height: 16});
      cell.append(chip);
    }
    bodyRow.append(cell);
    bodyRow.cells.push(cell);
    return header;
  });

  const atlasColumns = window.AtlasColumns;
  atlasColumns.attach(table, columns.map(column => [column.key, column.title]));
  return {
    table, headers, atlasColumns, localStorage, columns,
    widths: () => [...table.querySelectorAll('colgroup')].flatMap(group =>
      group.children.map(col => parseFloat(col.style.width))),
    savedWidths: () => JSON.parse(localStorage.getItem('atlas.source-column-widths.v1') || '{}'),
    handle: index => headers[index].querySelector('.column-resize-handle'),
  };
}

function drag(handle, from, to) {
  handle.fire('pointerdown', {button: 0, clientX: from, pointerId: 1});
  handle.fire('pointermove', {clientX: to, pointerId: 1});
  handle.fire('pointerup', {clientX: to, pointerId: 1});
}

const checks = [];
function check(name, fn) {
  try {
    fn();
    checks.push({name, ok: true});
  } catch (error) {
    checks.push({name, ok: false, error: error.message});
  }
}

check('every header carries a resize handle before any drag', () => {
  const page = fixture();
  assert.equal(page.headers.length, 3);
  for (const [index, header] of page.headers.entries()) {
    assert.ok(page.handle(index), `header ${index} has no handle`);
    assert.ok(header.querySelector('.column-resize-handle'));
  }
  assert.equal(page.widths().length, 0, 'no column widths are applied before the first drag');
});

check('a drag moves the border by the pointer distance, past the ellipsized text', () => {
  const page = fixture();
  drag(page.handle(0), 300, 360);
  assert.equal(page.widths()[0], 360, 'the Source column follows the pointer instead of jumping to its longest name');
  assert.equal(page.widths()[1], 90, 'the untouched column keeps its drafted width');
  assert.equal(page.table.style.width, '590px', 'the table takes the sum of its columns');
  assert.ok(page.table.classList.contains('resized-columns'));
  assert.deepEqual(page.savedWidths(), {display_name: 360}, 'the new width persists');
});

check('a column shrinks below its default width', () => {
  const page = fixture();
  drag(page.handle(0), 300, 100);
  assert.equal(page.widths()[0], 100, 'dragging left narrows the column');
  assert.deepEqual(page.savedWidths(), {display_name: 100});
});

check('a column stops at the minimum its header and badges need', () => {
  const page = fixture();
  drag(page.handle(0), 300, -2000);
  assert.equal(page.widths()[0], 86, 'the header label keeps the column readable');
  drag(page.handle(2), 140, -2000);
  assert.equal(page.widths()[2], 138, 'the widest chip keeps the result column whole');
});

check('a persisted width survives a re-render', () => {
  const page = fixture();
  drag(page.handle(0), 300, 420);
  page.atlasColumns.attach(page.table, page.columns.map(column => [column.key, column.title]));
  assert.equal(page.widths()[0], 420, 'attach re-applies the stored width');
});

check('a click that never moves leaves the table alone', () => {
  const page = fixture();
  page.handle(1).fire('pointerdown', {button: 0, clientX: 120, pointerId: 1});
  page.handle(1).fire('pointerup', {clientX: 120, pointerId: 1});
  assert.deepEqual(page.savedWidths(), {}, 'a plain click does not persist a resize');
  assert.equal(page.widths().length, 0, 'a plain click keeps the table on its automatic layout');
});

check('arrow keys and Home resize from the keyboard', () => {
  const page = fixture();
  const handle = page.handle(0);
  handle.fire('keydown', {key: 'ArrowRight', shiftKey: false, preventDefault() {}, stopPropagation() {}});
  assert.equal(page.widths()[0], 316);
  handle.fire('keydown', {key: 'ArrowLeft', shiftKey: true, preventDefault() {}, stopPropagation() {}});
  assert.equal(page.widths()[0], 252);
  handle.fire('keydown', {key: 'End', shiftKey: false, preventDefault() {}, stopPropagation() {}});
  assert.equal(page.widths()[0], 2000);
  handle.fire('keydown', {key: 'Home', shiftKey: false, preventDefault() {}, stopPropagation() {}});
  assert.equal(page.widths()[0], 86);
});

check('a double-click restores the drafted widths', () => {
  const page = fixture();
  drag(page.handle(0), 300, 400);
  page.handle(0).fire('dblclick', {preventDefault() {}, stopPropagation() {}});
  assert.deepEqual(page.savedWidths(), {});
  assert.equal(page.table.querySelector('colgroup'), null, 'the reset returns to the automatic layout');
});

const failures = checks.filter(entry => !entry.ok);
process.stdout.write(`${JSON.stringify({checks}, null, 2)}\n`);
if (failures.length) process.exit(1);
