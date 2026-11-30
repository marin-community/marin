const LABEL_TEXT = { official: "Official", unofficial: "Unofficial", candidate: "Candidate policy" };
const LABEL_LEGEND = {
  official: "Official: run under the eval-policy pin",
  unofficial: "Unofficial: run from Marin main, outside the policy pin",
  candidate: "Candidate policy: run from the candidate policy's integration branch, not the official pin",
};
const MODEL_COLUMN_WIDTH = 170;
const EVAL_COLUMN_WIDTH = 68;
const LINK_TEXT = { evaldash: "Click to open the run in EvalDash", storage: "Click to open the raw results in Filer" };

function element(tag, attributes = {}, text) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  if (text !== undefined) node.textContent = text;
  return node;
}

// Let long benchmark names wrap between words in the fixed-width columns: humaneval|plus, olympiad|bench.
function headerText(name) {
  return name.replace(/(bench|plus)$/, "\u200b$1");
}

function scoreCell(cell, column, groupStart) {
  const td = element("td", { "data-col": column });
  if (groupStart) td.classList.add("group-start");
  if ("missing" in cell) {
    td.classList.add("missing");
    td.textContent = "–";
    return td;
  }
  td.classList.add("scored", cell.label);
  const link = element("a", { href: cell.link.url, target: "_blank", rel: "noopener" });
  link.append(element("span", { class: "score" }, cell.score.toFixed(2)));
  if (cell.note) link.append(element("span", { class: "note-mark" }, "*"));
  td.append(link);
  return td;
}

function tooltipLines(model, evalName, cell) {
  const lines = [[`${model.name} · ${evalName}`, "tip-title"]];
  if ("missing" in cell) {
    lines.push(["No score"]);
    if (cell.missing) lines.push([cell.missing]);
    return lines;
  }
  lines.push([cell.score.toFixed(2), "tip-score"], [LABEL_TEXT[cell.label]]);
  if (cell.note) lines.push([cell.note]);
  lines.push([LINK_TEXT[cell.link.kind]]);
  if (cell.run_id) lines.push([cell.run_id, "tip-id"]);
  return lines;
}

function groupStarts(groups) {
  const starts = new Set();
  let column = 0;
  for (const group of groups) {
    starts.add(column);
    column += group.evals.length;
  }
  return starts;
}

function renderHeader(table, groups, evals, starts) {
  const columns = table.appendChild(element("colgroup"));
  columns.append(element("col", { class: "model-col" }));
  for (const _ of evals) columns.append(element("col"));
  table.style.minWidth = `${MODEL_COLUMN_WIDTH + EVAL_COLUMN_WIDTH * evals.length}px`;

  const groupRow = element("tr", { class: "groups" });
  groupRow.append(element("th", { class: "model", scope: "col" }));
  for (const group of groups) {
    groupRow.append(element("th", { scope: "colgroup", colspan: group.evals.length, class: "group-start" }, group.name));
  }
  const head = element("tr");
  head.append(element("th", { class: "model", scope: "col" }, "Model"));
  evals.forEach((name, column) => {
    const attributes = { scope: "col", "data-col": column, title: name };
    if (starts.has(column)) attributes.class = "group-start";
    head.append(element("th", attributes, headerText(name)));
  });
  table.appendChild(element("thead")).append(groupRow, head);
  return head.querySelectorAll("th[data-col]");
}

function renderBody(table, models, evals, starts) {
  const body = table.appendChild(element("tbody"));
  models.forEach((model, row) => {
    const tr = body.appendChild(element("tr", { "data-row": row }));
    const name = element("th", { class: "model", scope: "row", title: model.location });
    name.append(
      model.url ? element("a", { href: model.url, target: "_blank", rel: "noopener" }, model.name) : model.name,
    );
    tr.append(name);
    evals.forEach((evalName, column) => tr.append(scoreCell(model.cells[evalName], column, starts.has(column))));
  });
  return body;
}

function renderLegend(models) {
  const labels = new Set(models.flatMap((model) => Object.values(model.cells).map((cell) => cell.label)));
  const legend = document.getElementById("legend");
  for (const label of Object.keys(LABEL_LEGEND).filter((name) => labels.has(name)).reverse()) {
    const entry = element("span");
    entry.append(element("span", { class: `swatch ${label}` }), LABEL_LEGEND[label]);
    legend.prepend(entry);
  }
}

function attachHover(body, headers, models, evals) {
  const tooltip = document.getElementById("tooltip");
  let active = null;

  function clear() {
    if (!active) return;
    active.row.classList.remove("active");
    headers[active.column].classList.remove("active");
    tooltip.hidden = true;
    active = null;
  }

  function show(td) {
    if (active && active.td === td) return;
    clear();
    const row = td.parentElement;
    const column = Number(td.dataset.col);
    row.classList.add("active");
    headers[column].classList.add("active");
    active = { td, row, column };

    const model = models[Number(row.dataset.row)];
    const evalName = evals[column];
    tooltip.replaceChildren(
      ...tooltipLines(model, evalName, model.cells[evalName]).map(([text, cls]) =>
        element("div", cls ? { class: cls } : {}, text),
      ),
    );
    tooltip.hidden = false;
    const rect = td.getBoundingClientRect();
    const tip = tooltip.getBoundingClientRect();
    const left = Math.min(rect.left, window.innerWidth - tip.width - 12);
    const below = rect.bottom + 8 + tip.height < window.innerHeight;
    tooltip.style.left = `${Math.max(12, left)}px`;
    tooltip.style.top = `${below ? rect.bottom + 8 : rect.top - tip.height - 8}px`;
  }

  function showFromEvent(event) {
    const td = event.target.closest("td");
    if (td) show(td);
  }

  body.addEventListener("mouseover", showFromEvent);
  body.addEventListener("focusin", showFromEvent);
  body.addEventListener("mouseleave", clear);
  body.addEventListener("focusout", clear);
  window.addEventListener("scroll", clear, { passive: true, capture: true });
}

const data = JSON.parse(document.getElementById("scorecard-data").textContent);
const evals = data.groups.flatMap((group) => group.evals);
const table = document.getElementById("scorecard");
document.getElementById("notice").textContent = data.notice;
const starts = groupStarts(data.groups);
const headers = renderHeader(table, data.groups, evals, starts);
attachHover(renderBody(table, data.models, evals, starts), headers, data.models, evals);
renderLegend(data.models);
