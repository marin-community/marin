const API = new URL("./api/", window.location.href);
const KINDS = ["rl", "sft"];
const STATE_LABELS = {
  not_started: "Not started",
  in_progress: "In progress",
  blocked: "Blocked",
  ingested: "Ingested",
  rejected: "Rejected",
};
const STATE_ORDER = ["not_started", "in_progress", "blocked", "ingested", "rejected"];
const PRIORITIES = ["P0", "P1", "P2", "P3"];
const PRIORITY_MEANING = {
  P0: "Fills a gap in the current RL mixes",
  P1: "Strong domain value; needs grader or packaging work",
  P2: "Duplicates a domain we already cover well, or small",
  P3: "Eval-like, unclear license, or a heavy environment",
};
const SORTED_STATE = "sorted";
const numberFormat = new Intl.NumberFormat();
const timeFormat = new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" });

const board = { sources: [], counts: null, atlas: null };
const views = {
  rl: { search: "", state: "", priority: "", category: "" },
  sft: { search: "", state: "", category: "" },
};
const expanded = new Set();
const dragging = { id: null };

const $ = (id) => document.getElementById(id);

async function api(path, options = {}) {
  const response = await fetch(new URL(path, API), {
    cache: "no-store",
    headers: options.body ? { "Content-Type": "application/json" } : undefined,
    ...options,
  });
  if (!response.ok) {
    let detail = `HTTP ${response.status}`;
    try {
      const payload = await response.json();
      detail = payload.detail || detail;
    } catch {
      /* the status is enough */
    }
    throw new Error(detail);
  }
  return response.json();
}

function truncate(text, limit) {
  return text.length > limit ? `${text.slice(0, limit - 1)}…` : text;
}

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text != null) node.textContent = text;
  return node;
}

function link(url, label, className) {
  const anchor = element("a", className, label);
  anchor.href = url;
  anchor.target = "_blank";
  anchor.rel = "noopener noreferrer";
  return anchor;
}

function rowsOf(kind) {
  return board.sources.filter((source) => source.kind === kind).sort((a, b) => a.position - b.position || a.id - b.id);
}

function matches(source, view) {
  if (view.state && source.state !== view.state) return false;
  if (view.priority) {
    if (view.priority === "unset" ? source.priority : source.priority !== view.priority) return false;
  }
  if (view.category && source.category !== view.category) return false;
  if (!view.search) return true;
  const needle = view.search.toLowerCase();
  return [source.name, source.owner, source.category, source.notes, source.license_notes, source.atlas_source_id]
    .filter(Boolean)
    .some((value) => value.toLowerCase().includes(needle));
}

function statePill(state) {
  return element("span", `badge state-${state}`, STATE_LABELS[state] ?? state);
}

function clipped(text) {
  const cell = element("td");
  const span = element("span", "cell-clip", text ?? "—");
  cell.title = text ?? "";
  cell.append(span);
  return cell;
}

function atlasCell(source) {
  const cell = element("td");
  if (source.atlas_status === "Available") {
    cell.append(element("span", "badge atlas-available", "Available"));
  } else if (source.atlas_source_id) {
    cell.append(element("span", "badge atlas-absent", "not listed"));
  } else {
    cell.append(element("span", "badge atlas-absent", "no match"));
  }
  const meta = [];
  if (source.atlas_source_id) meta.push(source.atlas_source_id);
  if (source.task_count != null) meta.push(`${numberFormat.format(source.task_count)} tasks`);
  if (meta.length) cell.append(element("div", "source-detail", meta.join(" · ")));
  return cell;
}

function sourceCell(source) {
  const cell = element("td");
  cell.append(element("span", "source-name", source.name));
  if (source.url) {
    cell.append(link(source.url, source.url.replace(/^https?:\/\//, ""), "source-link"));
  } else {
    cell.append(element("span", "source-url-missing", "No link recorded"));
  }
  const detail = [];
  if (source.origin === "manual") detail.push("added by hand");
  else detail.push(`#12649 ${source.origin === "body" ? "body" : `comment ${source.origin.slice(0, 10)}`}`);
  if (source.issue_priority) detail.push(`issue priority ${source.issue_priority}`);
  if (source.notes) detail.push(source.notes);
  cell.append(element("div", "source-detail", truncate(detail.join(" · "), 240)));
  return cell;
}

function priorityCell(source) {
  const cell = element("td", "priority-cell");
  if (source.kind !== "rl") return cell;
  const select = element("select", `priority-select ${source.priority ?? ""}`);
  select.setAttribute("aria-label", `Priority for ${source.name}`);
  select.append(new Option("unset", ""));
  for (const priority of PRIORITIES) select.append(new Option(priority, priority));
  select.value = source.priority ?? "";
  select.title = source.priority_reason || (source.priority ? PRIORITY_MEANING[source.priority] : "No priority set yet");
  select.addEventListener("change", async () => {
    try {
      await api(`sources/${source.id}`, {
        method: "PATCH",
        body: JSON.stringify({ priority: select.value || null }),
      });
      await load();
    } catch (error) {
      report(error.message, true);
      select.value = source.priority ?? "";
    }
  });
  cell.append(select);
  if (source.needs_review) {
    const flag = element("div", "review-flag", "needs review");
    flag.title = source.needs_review;
    cell.append(flag);
  }
  if (source.priority && !source.priority_reason) {
    cell.append(element("div", "source-detail", "reason missing"));
  } else if (source.priority_reason) {
    cell.append(element("div", "source-detail", truncate(source.priority_reason, 90)));
  }
  if (source.needs_review) {
    cell.append(element("div", "source-detail", truncate(source.needs_review, 90)));
  }
  return cell;
}

function stateCell(source) {
  const cell = element("td");
  cell.append(statePill(source.state));
  if (source.state === "ingested" && source.ingested_at) {
    cell.append(
      element("div", "source-detail", `by ${source.ingested_by ?? "unknown"} · ${timeFormat.format(new Date(source.ingested_at))}`)
    );
  }
  return cell;
}

function actionCell(source) {
  const cell = element("td");
  const actions = element("div", "actions");
  const toggle =
    source.state === "ingested"
      ? element("button", "queue-action danger", "Reopen")
      : element("button", "queue-action", "Check off");
  toggle.type = "button";
  toggle.addEventListener("click", () => {
    const action = source.state === "ingested" ? "reopen" : "check-off";
    mutate(`sources/${source.id}/${action}`, {});
  });
  const edit = element("button", "queue-action", "Edit");
  edit.type = "button";
  edit.addEventListener("click", () => {
    if (expanded.has(source.id)) expanded.delete(source.id);
    else expanded.add(source.id);
    render();
  });
  const history = element("button", "queue-action", "History");
  history.type = "button";
  history.addEventListener("click", () => toggleHistory(source.id, history));
  actions.append(toggle);
  if (source.needs_review) {
    const reviewed = element("button", "queue-action", "Reviewed");
    reviewed.type = "button";
    reviewed.title = source.needs_review;
    reviewed.addEventListener("click", () => mutate(`sources/${source.id}/reviewed`, {}));
    actions.append(reviewed);
  }
  actions.append(edit, history);
  cell.append(actions);
  return cell;
}

async function mutate(path, body) {
  try {
    await api(path, { method: "POST", body: JSON.stringify(body) });
    await load();
  } catch (error) {
    report(error.message, true);
  }
}

async function toggleHistory(sourceId, button) {
  const row = button.closest("tr");
  const next = row.nextElementSibling;
  if (next && next.dataset.history === String(sourceId)) {
    next.remove();
    return;
  }
  const { events } = await api(`history?source_id=${sourceId}&limit=50`);
  const panel = element("tr");
  panel.dataset.history = String(sourceId);
  const cell = element("td");
  cell.colSpan = 9;
  cell.className = "edit-panel";
  const list = element("ul", "history-list");
  if (!events.length) list.append(element("li", null, "No recorded changes yet."));
  for (const event of events) {
    const item = element("li");
    item.append(element("b", null, `${event.action}`), document.createTextNode(` · ${event.actor} · `));
    item.append(element("time", null, timeFormat.format(new Date(event.at))));
    const detail = [];
    if (event.field) detail.push(event.field);
    if (event.before && JSON.stringify(event.before) !== "{}") detail.push(`from ${JSON.stringify(event.before)}`);
    if (event.after && JSON.stringify(event.after) !== "{}") detail.push(`to ${JSON.stringify(event.after)}`);
    if (event.note) detail.push(event.note);
    if (detail.length) item.append(document.createTextNode(` — ${detail.join(" ")}`));
    list.append(item);
  }
  cell.append(list);
  panel.append(cell);
  row.after(panel);
}

function editPanel(source) {
  const panel = element("tr");
  panel.dataset.edit = String(source.id);
  const cell = element("td");
  cell.colSpan = 9;
  cell.className = "edit-panel";
  const grid = element("div", "edit-grid");
  const inputs = {};
  const fields = [
    ["name", "Name", "text"],
    ["url", "Link", "url"],
    ["category", "Category or blocker", "text"],
    ["license_notes", "License notes", "text"],
    ["owner", "Owner", "text"],
  ];
  if (source.kind === "rl") fields.push(["priority_reason", "Why that priority", "text"]);
  for (const [name, label, type] of fields) {
    const wrapper = element("label", null, label);
    const input = element("input");
    input.type = type;
    input.value = source[name] ?? "";
    inputs[name] = input;
    wrapper.append(input);
    grid.append(wrapper);
  }
  const notesLabel = element("label", "wide", "Notes");
  const notes = element("textarea");
  notes.rows = 2;
  notes.value = source.notes ?? "";
  inputs.notes = notes;
  notesLabel.append(notes);
  grid.append(notesLabel);
  const stateLabel = element("label", null, "State");
  const state = element("select");
  for (const value of STATE_ORDER) state.append(new Option(STATE_LABELS[value], value));
  state.value = source.state;
  state.disabled = source.state === "ingested";
  stateLabel.append(state);
  inputs.state = state;
  grid.append(stateLabel);

  const actions = element("div", "edit-actions");
  const save = element("button", "primary-button", "Save");
  save.type = "button";
  const cancel = element("button", "queue-action", "Cancel");
  cancel.type = "button";
  const feedback = element("span", "source-detail");
  actions.append(save, cancel, feedback);

  save.addEventListener("click", async () => {
    const changes = {};
    for (const [name, input] of Object.entries(inputs)) {
      if (name === "state" && input.disabled) continue;
      const value = input.value.trim();
      if ((source[name] ?? "") === value) continue;
      changes[name] = value === "" ? null : value;
    }
    if (!Object.keys(changes).length) {
      feedback.textContent = "Nothing changed.";
      return;
    }
    try {
      await api(`sources/${source.id}`, { method: "PATCH", body: JSON.stringify(changes) });
      expanded.delete(source.id);
      await load();
    } catch (error) {
      feedback.textContent = error.message;
    }
  });
  cancel.addEventListener("click", () => {
    expanded.delete(source.id);
    render();
  });

  cell.append(grid, actions);
  panel.append(cell);
  return panel;
}

function draggable(row, source) {
  row.draggable = true;
  row.dataset.id = String(source.id);
  row.addEventListener("dragstart", (event) => {
    dragging.id = source.id;
    row.classList.add("dragging");
    event.dataTransfer.setData("text/plain", String(source.id));
    event.dataTransfer.effectAllowed = "move";
  });
  row.addEventListener("dragend", () => {
    dragging.id = null;
    row.classList.remove("dragging");
    document.querySelectorAll(".drop-target").forEach((node) => node.classList.remove("drop-target"));
  });
  row.addEventListener("dragover", (event) => {
    event.preventDefault();
    row.classList.add("drop-target");
  });
  row.addEventListener("dragleave", () => row.classList.remove("drop-target"));
  row.addEventListener("drop", async (event) => {
    event.preventDefault();
    row.classList.remove("drop-target");
    const moved = dragging.id;
    if (moved == null || moved === source.id) return;
    const ordered = rowsOf(source.kind).map((item) => item.id);
    ordered.splice(ordered.indexOf(moved), 1);
    ordered.splice(ordered.indexOf(source.id), 0, moved);
    try {
      await api("order", { method: "POST", body: JSON.stringify({ kind: source.kind, ids: ordered }) });
      await load();
    } catch (error) {
      report(error.message, true);
    }
  });
}

function renderTable(kind) {
  const body = $(`rows-${kind}`);
  body.replaceChildren();
  const view = views[kind];
  const all = rowsOf(kind);
  const visible = all.filter((source) => matches(source, view));
  if (!visible.length) {
    const row = element("tr");
    const cell = element("td");
    cell.colSpan = 9;
    cell.append(element("p", "empty", "No sources match these filters."));
    row.append(cell);
    body.append(row);
    return;
  }
  for (const source of visible) {
    const row = element("tr");
    draggable(row, source);
    const handleCell = element("td", "drag-column");
    const handle = element("button", "drag-handle", "⋮⋮");
    handle.type = "button";
    handle.title = "Drag to reorder within this queue";
    handle.addEventListener("keydown", (event) => nudge(source, event));
    handleCell.append(handle);
    row.append(
      handleCell,
      sourceCell(source),
      ...(kind === "rl" ? [priorityCell(source)] : []),
      stateCell(source),
      clipped(source.category),
      atlasCell(source),
      clipped(source.license_notes),
      clipped(source.owner),
      actionCell(source)
    );
    body.append(row);
    if (expanded.has(source.id)) body.append(editPanel(source));
  }
}

async function nudge(source, event) {
  if (event.key !== "ArrowUp" && event.key !== "ArrowDown") return;
  event.preventDefault();
  const ordered = rowsOf(source.kind).map((item) => item.id);
  const index = ordered.indexOf(source.id);
  const target = event.key === "ArrowUp" ? index - 1 : index + 1;
  if (target < 0 || target >= ordered.length) return;
  ordered.splice(index, 1);
  ordered.splice(target, 0, source.id);
  try {
    await api("order", { method: "POST", body: JSON.stringify({ kind: source.kind, ids: ordered }) });
    await load();
  } catch (error) {
    report(error.message, true);
  }
}

function fillFilter(select, values, label, current) {
  select.replaceChildren(new Option(label, ""));
  for (const value of values) select.append(new Option(value === "unset" ? "unset" : (STATE_LABELS[value] ?? value), value));
  select.value = current;
}

function renderStats(kind) {
  const all = rowsOf(kind);
  const byState = {};
  for (const source of all) byState[source.state] = (byState[source.state] ?? 0) + 1;
  const parts = STATE_ORDER.filter((state) => byState[state]).map(
    (state) => `${STATE_LABELS[state]} <strong>${byState[state]}</strong>`
  );
  if (kind === "rl") {
    const byPriority = {};
    for (const source of all) byPriority[source.priority ?? "unset"] = (byPriority[source.priority ?? "unset"] ?? 0) + 1;
    const priorityParts = [...PRIORITIES, "unset"]
      .filter((priority) => byPriority[priority])
      .map((priority) => `${priority} <strong>${byPriority[priority]}</strong>`);
    parts.push(`priority ${priorityParts.join(" · ")}`);
  }
  $(`stats-${kind}`).innerHTML = `<strong>${all.length}</strong> sources · ${parts.join(" · ")}`;
  $(`count-${kind}`).textContent = String(all.length);
}

function renderCategories(kind) {
  const categories = [...new Set(rowsOf(kind).map((source) => source.category).filter(Boolean))].sort();
  fillFilter($(`category-${kind}`), categories, "All categories", views[kind].category);
}

function renderAtlas() {
  const atlas = board.atlas;
  if (!atlas) return;
  const live = atlas.live;
  $("atlas-live").textContent = live
    ? `Atlas now: ${live.status_counts?.Available ?? 0} Available · ${live.status_counts?.Drifted ?? 0} Drifted · ${live.status_counts?.Pending ?? 0} Pending · ${live.status_counts?.Excluded ?? 0} Excluded`
    : "Atlas status unavailable.";
  const reconciled = atlas.reconciled_at
    ? `Last reconciled ${timeFormat.format(new Date(atlas.reconciled_at))}`
    : "Not reconciled yet";
  const matched = board.counts?.atlas_available ?? 0;
  $("atlas-reconciled").textContent = `${reconciled} · ${matched} queue rows Available in Atlas`;
}

function render() {
  renderCategories("rl");
  renderCategories("sft");
  renderTable("rl");
  renderTable("sft");
  renderStats("rl");
  renderStats("sft");
  renderAtlas();
}

function report(message, error = false) {
  $("footer").textContent = message;
  $("footer").style.color = error ? "var(--stop)" : "";
}

async function load() {
  const payload = await api("board");
  board.sources = payload.sources;
  board.counts = payload.counts;
  board.atlas = payload.atlas;
  render();
}

async function loadActivity() {
  const { events } = await api("history?limit=60");
  const list = $("activity-list");
  list.replaceChildren();
  if (!events.length) {
    list.append(element("p", "empty", "No changes recorded yet."));
    return;
  }
  for (const event of events) {
    const row = element("div", "activity-row");
    const when = element("time", null, timeFormat.format(new Date(event.at)));
    const detail = element("div");
    detail.append(element("b", null, event.source_key), document.createTextNode(` · ${event.action}`));
    if (event.field) detail.append(document.createTextNode(` ${event.field}`));
    if (event.note) detail.append(document.createTextNode(` — ${event.note}`));
    detail.append(document.createTextNode(` · ${event.actor}`));
    row.append(when, detail);
    list.append(row);
  }
}

function selectTab(kind) {
  for (const value of KINDS) {
    const selected = value === kind;
    $(`tab-${value}`).setAttribute("aria-selected", String(selected));
    $(`panel-${value}`).hidden = !selected;
  }
}

async function sortByPriority() {
  const ordered = rowsOf("rl")
    .slice()
    .sort((a, b) => {
      const rank = (source) => (source.priority ? PRIORITIES.indexOf(source.priority) : PRIORITIES.length);
      return rank(a) - rank(b) || a.position - b.position;
    })
    .map((source) => source.id);
  try {
    await api("order", { method: "POST", body: JSON.stringify({ kind: "rl", ids: ordered }) });
    await load();
    report("Queue order now follows priority.");
  } catch (error) {
    report(error.message, true);
  }
}

function start() {
  for (const kind of KINDS) {
    fillFilter($(`state-${kind}`), STATE_ORDER, "All states", "");
    $(`state-${kind}`).addEventListener("change", (event) => {
      views[kind].state = event.target.value;
      renderTable(kind);
    });
    $(`search-${kind}`).addEventListener("input", (event) => {
      views[kind].search = event.target.value.trim();
      renderTable(kind);
    });
    $(`category-${kind}`).addEventListener("change", (event) => {
      views[kind].category = event.target.value;
      renderTable(kind);
    });
    $(`tab-${kind}`).addEventListener("click", () => selectTab(kind));
  }
  fillFilter($("priority-rl"), [...PRIORITIES, "unset"], "All priorities", "");
  $("priority-rl").addEventListener("change", (event) => {
    views.rl.priority = event.target.value;
    renderTable("rl");
  });
  $("sort-rl").addEventListener("click", sortByPriority);
  $("reconcile").addEventListener("click", async () => {
    $("reconcile").disabled = true;
    report("Reading the Atlas catalog…");
    try {
      const result = await api("reconcile", { method: "POST", body: "{}" });
      await load();
      await loadActivity();
      report(
        `Atlas reconciled: ${result.atlas_newly_ingested} newly ingested, ${result.atlas_available} rows Available.`
      );
    } catch (error) {
      report(error.message, true);
    } finally {
      $("reconcile").disabled = false;
    }
  });

  $("add-form").addEventListener("submit", async (event) => {
    event.preventDefault();
    const feedback = $("add-feedback");
    feedback.classList.remove("error");
    const payload = {
      name: $("add-name").value.trim(),
      kind: $("add-kind").value,
      url: $("add-url").value.trim() || null,
      priority: $("add-priority").value || null,
      priority_reason: $("add-reason").value.trim() || null,
      category: $("add-category").value.trim() || null,
      license_notes: $("add-license").value.trim() || null,
      owner: $("add-owner").value.trim() || null,
      notes: $("add-notes").value.trim() || null,
    };
    try {
      await api("sources", { method: "POST", body: JSON.stringify(payload) });
      $("add-form").reset();
      feedback.textContent = `Added ${payload.name}.`;
      await load();
      await loadActivity();
    } catch (error) {
      feedback.classList.add("error");
      feedback.textContent = error.message;
    }
  });

  $("activity-title").addEventListener("click", loadActivity);

  load().catch((error) => report(error.message, true));
}

start();
