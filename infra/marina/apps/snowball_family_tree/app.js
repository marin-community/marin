// Snowball family tree frontend, in three classic scripts sharing one global
// scope, loaded in order: app.js (graph, layout, zoom, detail view, init
// tail), search.js (query/filter) and timeline.js (timeline player). The
// mutable state below is crossed by all three scripts; nothing runs
// cross-cluster synchronously at load time — the init tail defers via
// requestAnimationFrame, after every script has executed.
const DATA = JSON.parse(document.getElementById("graph-data").textContent),
  nodes = DATA.nodes,
  byId = new Map(nodes.map((n) => [n.id, n]));
const SNAPSHOT_MONTHS = [
  "JAN",
  "FEB",
  "MAR",
  "APR",
  "MAY",
  "JUN",
  "JUL",
  "AUG",
  "SEP",
  "OCT",
  "NOV",
  "DEC",
];
const [snapshotYear, snapshotMonth, snapshotDay] = DATA.snapshot.split("-");
document.querySelector(".stamp").textContent =
  `RESEARCH SNAPSHOT · ${snapshotDay} ${SNAPSHOT_MONTHS[Number(snapshotMonth) - 1]} ${snapshotYear}`;
document.getElementById("graph-updated").textContent = DATA.snapshot;
const $ = (s) => document.querySelector(s),
  esc = (s) =>
    String(s ?? "").replace(
      /[&<>"']/g,
      (c) =>
        ({
          "&": "&amp;",
          "<": "&lt;",
          ">": "&gt;",
          '"': "&quot;",
          "'": "&#39;",
        })[c],
    );
const COOLDOWN_ROOTS = {
  "2.7T": "base-2.7",
  "5.7T": "base-5.7",
  "10T": "base-10",
};
const FAMILIES = Object.keys(COOLDOWN_ROOTS);
const FAMILY_10T = "10T";
const BLOCK_BORDER = 22;
const TIMELINE_ROWS = 6;
const SCRUBBER_STEPS = Number($("#timeline-scrub").max);
const SEPT21 = "open-athena/Grug-67B-A2B-Datakit-SFT-262K-2026.09.21";
const PRETRAIN = "pretrain";
const HF_URL = "https://huggingface.co/";
let detailId = null,
  resultsDismissed = false,
  selected = PRETRAIN,
  zoom = 1,
  expandedNode = null,
  overviewMode = true,
  offsetX = 0,
  offsetY = 0,
  viewMode = "map",
  focusRoot = null,
  visibleNodes = nodes,
  positions = new Map(),
  canvasWidth = 0,
  canvasHeight = 0;
const children = new Map(
  nodes.map((n) => [n.id, nodes.filter((c) => c.parents.includes(n.id))]),
);
function sourceName(url) {
  const m = url.match(/issues\/(\d+)/);
  return m
    ? "Issue #" + m[1]
    : url.includes("discord.com")
      ? "Discord thread"
      : "Experiment record";
}
function sourceLink(url, cls) {
  return `<a${cls ? ` class="${cls}"` : ""} target="_blank" rel="noopener noreferrer" href="${esc(url)}">${sourceName(url)} ↗</a>`;
}
function weightsLink(n, cls, label = "Weights ↗") {
  return n.model
    ? `<a${cls ? ` class="${cls}"` : ""} target="_blank" rel="noopener noreferrer" href="${HF_URL}${esc(n.model)}">${label}</a>`
    : "";
}
function ancestors(id, set = new Set()) {
  if (set.has(id)) return set;
  set.add(id);
  for (const p of byId.get(id)?.parents || []) ancestors(p, set);
  return set;
}
function descendants(id, set = new Set()) {
  if (set.has(id)) return set;
  set.add(id);
  for (const n of nodes) if (n.parents.includes(id)) descendants(n.id, set);
  return set;
}
// Nodes' own `short` fields take precedence over these fallback labels.
const NODE_LABELS = {
  [PRETRAIN]: "67B A2B pretrain",
  "base-2.7": "2.7T cooldown",
  "base-5.7": "5.7T cooldown",
  "base-10": "10T cooldown",
  "lce-qk157": "262K · QK 1.57",
  "lce-qk175": "262K · QK 1.75",
  "lce-skew2": "262K · 2× long docs",
  "lce-skew4": "262K · 4× long docs",
  "lce-skew8": "262K · 8× long docs",
  base157000: "September 14 base",
  "antidoom-ftpo-math-step35": "FTPO · math 35",
  "antidoom-ftpo-full-window-step45": "FTPO · full window 45",
  "antidoom-ftpo-reset-math-step5": "FTPO · reset math 5",
  "antidoom-ftpo-mixed-step5": "FTPO · mixed 5",
  "antidoom-ftpo-mixed-step10": "FTPO · mixed 10",
  "loop-length-sweep-six-arms": "Loop / length · 6 arms",
};
function shortTitle(n) {
  if (n.short) return n.short;
  if (NODE_LABELS[n.id]) return NODE_LABELS[n.id];
  if (n.id.includes("Antidoom-RLVR1-Reference-KL"))
    return "Antidoom · ref/KL 20";
  if (n.id.includes("Antidoom-RLVR1-Step12")) return "Antidoom · RLVR1 12";
  if (n.model?.endsWith("-dr-doom")) return "Dr. Doom · FTPO";
  const date = n.model?.match(/Datakit-SFT-262K-2026\.09\.(\d+)$/);
  if (date) return "09." + date[1] + " · Datakit SFT";
  if (n.id.startsWith("raw-"))
    return n.title.replace("Raw math RL · ", "Raw · ").replace(/-rno2a.*$/, "");
  return n.title
    .replace(
      "Broad Datakit + Terminus, seven token rows · September 21",
      "09.21 · Datakit SFT",
    )
    .replace("2.7T • ", "")
    .replace("5.7T • ", "")
    .replace("September ", "09.")
    .replace("Relay continuation H9 · 999", "Relay H9 · 999")
    .replace("Relay + all Kimi H8 · 1,203", "Relay H8 · 1203")
    .replace("Mini-swe-agent relay SFT · 2,394", "MSA relay · 2394")
    .replace("GLM5.3 rollout SFT · September 23", "GLM5.3 SFT · 09.23");
}
function card(n, presentation = "map") {
  const reading = presentation === "read";
  const expanded = reading || expandedNode === n.id;
  return `<article class="node ${n.org === "community" ? "community" : ""} ${expanded ? "expanded" : "collapsed"} ${selected === n.id ? "selected" : ""}" data-node="${esc(n.id)}" ${reading ? "" : `id="node-${esc(n.id)}"`} aria-label="${esc(n.title)}">
 <h2>${reading ? esc(n.title) : `<button class="node-toggle" data-expand="${esc(n.id)}" aria-expanded="${expanded}" aria-label="${expanded ? "Collapse" : "Expand"} ${esc(n.title)}">${esc(expanded ? n.title : shortTitle(n))}</button>`}</h2>
 <div class="node-brief"><span>${esc(n.stage)}</span><span>${children.get(n.id).length ? "↳ " + children.get(n.id).length : "leaf"}</span></div>
 <div class="node-full"><div class="node-top"><span class="org-label">${esc(n.org)}</span><span class="kind">${esc(n.stage || "Experiment")}</span></div>${n.model ? `<span class="model">${esc(n.model)}</span>` : ""}${/failed|negative result|collapsed final/.test(n.status) ? '<div class="badge">NEGATIVE RESULT / FAILED TRIAL</div>' : ""}${n.confidence !== "documented" ? `<div class="badge">${esc(n.confidence || "Qualified provenance")}</div>` : ""}<p class="summary">${esc(n.summary)}</p><div class="tags">${n.algorithms.map((a) => `<span class="tag">${esc(a)}</span>`).join("")}</div><div class="compute">${esc(n.flops || "FLOPs unknown")}</div><div class="node-foot">${sourceLink(n.source)}${weightsLink(n)}<button type="button" data-select="${esc(n.id)}">Details</button></div>${n.parents.length ? `<div class="from">${n.edge_kind === "retained checkpoint" ? "Earlier checkpoint" : "Initialized from"} ${n.parents.map((p) => `<button data-jump="${esc(p)}">${esc(byId.get(p)?.title || p)}</button>`).join(" + ")}</div>` : ""}</div></article>`;
}
function ordered(list) {
  const result = [],
    seen = new Set();
  function add(n) {
    if (seen.has(n.id)) return;
    for (const p of n.parents) {
      const pn = list.find((x) => x.id === p);
      if (pn) add(pn);
    }
    seen.add(n.id);
    result.push(n);
  }
  list.forEach(add);
  return result;
}
function treeMembers() {
  const family = $("#family").value;
  const root = focusRoot || (family === "all" ? null : COOLDOWN_ROOTS[family]);
  if (!root) return nodes;
  const keep = descendants(root);
  for (const id of ancestors(root)) keep.add(id);
  return nodes.filter((n) => keep.has(n.id));
}
function render() {
  visibleNodes = treeMembers();
  $("#tree-nodes").innerHTML = visibleNodes.map((n) => card(n)).join("");
  $("#read-grid").innerHTML = ordered(nodes)
    .map((n) => card(n, "read"))
    .join("");

  const label = focusRoot
    ? byId.get(focusRoot).title
    : $("#family").value === "all"
      ? "Whole family tree"
      : $("#family").value + " cooldown branch";
  $("#tree-caption").textContent =
    `${label} · ${visibleNodes.length} nodes · all checkpoints shown · click a node for its full summary`;
  $("#collapse-node").disabled = !expandedNode;
  requestAnimationFrame(() => {
    detail(selected);
    sizeWorkspace();
    if (viewMode === "map") {
      layout();
      if (overviewMode) fitTree();
    }
    applyFilter();
  });
}
function edgePath(from, to, d) {
  const color =
    from.org === "community" ? "var(--community)" : "var(--athena)";
  return `<path class="edge ${to.confidence === "inferred" ? "inferred" : ""}" style="stroke:${color}" data-from="${esc(from.id)}" data-to="${esc(to.id)}" d="${d}" marker-end="url(#arrow)"><title>${esc(from.title)} → ${esc(to.title)}</title></path>`;
}
function layout() {
  const world = $("#world"),
    pad = 32,
    gap = 22,
    levelGap = 30;
  const visible = new Set(visibleNodes.map((n) => n.id));
  const localChildren = (id) =>
    (children.get(id) || []).filter((n) => visible.has(n.id));
  const blocks = new Map();
  function measure(n, depth) {
    $("#world").classList.toggle("overview-dense", !expandedNode);
    const el = document.getElementById("node-" + n.id),
      width = expandedNode === n.id ? 320 : 148;
    el.style.width = width + "px";
    const height = el.offsetHeight,
      kids = localChildren(n.id);
    kids.forEach((c) => measure(c, depth + 1));
    // Broad sibling sets wrap inside their parent's branch, keeping every node visible.
    const columns =
      n.id === PRETRAIN ? kids.length : Math.min(2, Math.max(1, kids.length));
    const rows = [];
    for (let i = 0; i < kids.length; i += columns)
      rows.push(kids.slice(i, i + columns));
    const columnWidths = Array(columns).fill(0);
    rows.forEach((row) =>
      row.forEach(
        (c, i) =>
          (columnWidths[i] = Math.max(columnWidths[i], blocks.get(c.id).width)),
      ),
    );
    const childrenWidth = kids.length
      ? columnWidths.reduce((a, b) => a + b, 0) + gap * (columns - 1)
      : 0;
    const rowHeights = rows.map((row) =>
      Math.max(...row.map((c) => blocks.get(c.id).height)),
    );
    const blockWidth = Math.max(width, childrenWidth) + BLOCK_BORDER;
    const blockHeight =
      height +
      (kids.length
        ? levelGap +
          rowHeights.reduce((a, b) => a + b, 0) +
          gap * (rows.length - 1)
        : 0);
    blocks.set(n.id, {
      width: blockWidth,
      height: blockHeight,
      nodeWidth: width,
      nodeHeight: height,
      rows,
      rowHeights,
      columnWidths,
      childrenWidth,
      depth,
    });
  }
  const roots = visibleNodes.filter(
    (n) => !n.parents.some((p) => visible.has(p)),
  );
  roots.forEach((n) => measure(n, 0));
  positions = new Map();
  const paths = [],
    crossEdges = [];
  function place(n, left, top) {
    const block = blocks.get(n.id),
      x = left + (block.width - BLOCK_BORDER - block.nodeWidth) / 2,
      el = document.getElementById("node-" + n.id);
    const pos = {
      x,
      y: top,
      width: block.nodeWidth,
      height: block.nodeHeight,
      depth: block.depth,
      subtreeWidth: block.width,
    };
    positions.set(n.id, pos);
    el.style.left = x + "px";
    el.style.top = top + "px";
    let rowTop = top + block.nodeHeight + levelGap;
    const childLeft = left + (block.width - BLOCK_BORDER - block.childrenWidth) / 2;
    block.rows.forEach((row, rowIndex) => {
      let colLeft = childLeft;
      row.forEach((c, col) => {
        const childBlock = blocks.get(c.id);
        // A node with several parents is placed once, under its first visible
        // parent; the other parents connect by cross-edge after every node
        // has its final position.
        if (c.parents.find((p) => visible.has(p)) !== n.id) {
          crossEdges.push([n, c]);
        } else {
          place(
            c,
            colLeft + (block.columnWidths[col] - childBlock.width) / 2,
            rowTop,
          );
          const target = positions.get(c.id),
            sx = x + pos.width / 2,
            sy = top + pos.height,
            tx = target.x + target.width / 2,
            ty = target.y;
          const firstBus = top + pos.height + levelGap / 2,
            bus = rowTop - levelGap / 2,
            rail = left + block.width - 10;
          const d =
            rowIndex === 0
              ? `M${sx},${sy} V${bus} H${tx} V${ty}`
              : `M${sx},${sy} V${firstBus} H${rail} V${bus} H${tx} V${ty}`;
          paths.push(edgePath(n, c, d));
        }
        colLeft += block.columnWidths[col] + gap;
      });
      rowTop += block.rowHeights[rowIndex] + gap;
    });
  }
  let cursor = pad;
  roots.forEach((n) => {
    place(n, cursor, pad);
    cursor += blocks.get(n.id).width + gap;
  });
  // Remaining merge-parent arrows, routed from each parent into the child's
  // final position with a bus just above the child.
  for (const [from, to] of crossEdges) {
    const a = positions.get(from.id),
      b = positions.get(to.id);
    if (!a || !b) continue;
    const d = `M${a.x + a.width / 2},${a.y + a.height} V${b.y - levelGap / 2} H${b.x + b.width / 2} V${b.y}`;
    paths.push(edgePath(from, to, d));
  }
  canvasWidth = cursor - gap + pad;
  canvasHeight =
    Math.max(...roots.map((n) => blocks.get(n.id).height)) + 2 * pad;
  world.style.width = canvasWidth + "px";
  world.style.height = canvasHeight + "px";
  $("#edges").setAttribute("width", canvasWidth);
  $("#edges").setAttribute("height", canvasHeight);
  $("#paths").innerHTML = paths.join("");
  applyZoom();
  highlight();
}
function applyZoom() {
  const view = $("#viewport");
  offsetX =
    Math.max(0, (view.clientWidth - canvasWidth * zoom) / 2) +
    (BLOCK_BORDER / 2) * zoom;
  offsetY = 18;
  $("#sizer").style.width =
    Math.max(view.clientWidth, canvasWidth * zoom + 2 * offsetX) + "px";
  $("#sizer").style.height =
    Math.max(view.clientHeight, canvasHeight * zoom + offsetY) + "px";
  $("#world").classList.toggle("overview-dense", !expandedNode);
  $("#world").style.setProperty(
    "--label-factor",
    Math.min(1.8, Math.max(1, 0.65 / zoom)),
  );
  $("#world").style.left = offsetX + "px";
  $("#world").style.top = offsetY + "px";
  $("#world").style.transform = `scale(${zoom})`;
  $("#zoom").textContent =
    zoom < 0.1 ? (zoom * 100).toFixed(1) + "%" : Math.round(zoom * 100) + "%";
}
function fitTree() {
  const view = $("#viewport");
  overviewMode = true;
  zoom = Math.min(
    1,
    (view.clientWidth - 28) / canvasWidth,
    (view.clientHeight - 36) / canvasHeight,
  );
  applyZoom();
  view.scrollTo({ left: 0, top: 0, behavior: "instant" });
}
function zoomAt(next, px, py) {
  const view = $("#viewport"),
    worldX = (view.scrollLeft + px - offsetX) / zoom,
    worldY = (view.scrollTop + py - offsetY) / zoom;
  overviewMode = false;
  zoom = Math.max(0.04, Math.min(2.4, next));
  applyZoom();
  view.scrollTo({
    left: worldX * zoom + offsetX - px,
    top: worldY * zoom + offsetY - py,
    behavior: "instant",
  });
}
function highlight() {
  const chain = ancestors(selected),
    offspring = descendants(selected);
  document.querySelectorAll("[data-node]").forEach((e) => {
    e.classList.toggle("selected", e.dataset.node === selected);
    e.classList.toggle(
      "descendant",
      offspring.has(e.dataset.node) && e.dataset.node !== selected,
    );
    e.classList.toggle(
      "ancestor",
      chain.has(e.dataset.node) && e.dataset.node !== selected,
    );
  });
  document.querySelectorAll(".edge").forEach((e) => {
    e.classList.toggle(
      "highlight",
      chain.has(e.dataset.from) && chain.has(e.dataset.to),
    );
    e.classList.toggle(
      "subtree",
      offspring.has(e.dataset.from) && offspring.has(e.dataset.to),
    );
    e.classList.toggle(
      "dim",
      !chain.has(e.dataset.to) && !offspring.has(e.dataset.from),
    );
  });
}
function detail(id) {
  const n = byId.get(id);
  if (!n) return;
  if (detailId !== id) $("#detail").scrollTop = 0;
  detailId = id;
  selected = id;
  const path = ordered(nodes.filter((x) => ancestors(id).has(x.id)));
  const evidence = n.evidence || [];
  const shortLabels = {
    ...NODE_LABELS,
    [PRETRAIN]: "Shared pretrain",
    [SEPT21]: "September 21 Datakit SFT",
  };
  $("#tree-path").innerHTML =
    "<span>Selected ancestry:</span>" +
    path
      .map(
        (x) =>
          `<button data-jump="${esc(x.id)}">${esc(shortLabels[x.id] || x.title)}</button>`,
      )
      .join('<span aria-hidden="true">→</span>');
  $("#detail-content").innerHTML =
    `<span class="kicker">Selected lineage / ${esc(n.lane)}</span><h2>${esc(n.title)}</h2><div class="detail-model">${esc(n.model || "Native training run / checkpoint")}</div><div class="tags">${n.algorithms.map((a) => `<span class="tag">${esc(a)}</span>`).join("")}</div><p>${esc(n.summary)}</p>${sourceLink(n.source, "source-link")}${weightsLink(n, "source-link", "Hugging Face ↗")}<section><h3>Direct children · ${children.get(id).length}</h3>${
      children.get(id).length
        ? `<ul>${children
            .get(id)
            .map(
              (c) =>
                `<li><button class="child-link" data-jump="${esc(c.id)}">${esc(c.title)}</button></li>`,
            )
            .join("")}</ul>`
        : "<p>No documented children in this record.</p>"
    }<button class="btn branch-button" data-focus="${esc(id)}">Focus this branch</button></section><section><h3>Compute / canonical checkpoint</h3><p><strong>${esc(n.flops || "FLOPs unknown")}</strong></p><p>${esc(n.notes || "No additional compute accounting was established in the available source.")}</p></section><section><h3>Weight lineage / saved-state chain</h3><div class="pathline">${path.map((x) => `<button data-jump="${esc(x.id)}">${esc(x.title)}</button>`).join("<br>↓<br>")}</div></section>${(n.retained || []).length ? `<section><h3>Retained checkpoints / aliases</h3><ul>${n.retained.map((x) => `<li><a target="_blank" rel="noopener noreferrer" href="${esc(x.url)}">${esc(x.label || x.model || x.url)}</a>${x.note ? "<br>" + esc(x.note) : ""}</li>`).join("")}</ul></section>` : ""}<section><h3>Evidence / ${esc(n.confidence || "documented")}</h3>${evidence.length ? `<ul>${evidence.map((x) => `<li><a href="${esc(x.url)}" target="_blank" rel="noopener noreferrer">${esc(x.label || sourceName(x.url))} ↗</a><br>${esc(x.text || x.note || "")}</li>`).join("")}</ul>` : "<p>The canonical experiment record above establishes this branch.</p>"}</section>`;
  highlight();
}
function centerNode(id, behavior = "instant") {
  const pos = positions.get(id);
  if (!pos) return;
  const view = $("#viewport");
  view.scrollTo({
    left: Math.max(
      0,
      (pos.x + pos.width / 2) * zoom + offsetX - view.clientWidth / 2,
    ),
    top: Math.max(0, pos.y * zoom + offsetY - 24),
    behavior,
  });
}
function sizeWorkspace() {
  const workspace = $(".workspace");
  workspace.style.height =
    innerWidth > 760
      ? Math.max(360, innerHeight - workspace.getBoundingClientRect().top) +
        "px"
      : "";
}
function expandNode(id) {
  selected = id;
  expandedNode = expandedNode === id ? null : id;
  overviewMode = false;
  zoom = Math.max(zoom, 0.95);
  $("#collapse-node").disabled = !expandedNode;
  render();
  requestAnimationFrame(() => centerNode(id));
}
function jump(id) {
  resultsDismissed = true;
  if (viewMode === "timeline") {
    selectTimelineNode(id);
    return;
  }
  if (viewMode === "map") {
    if (!positions.has(id)) {
      focusRoot = null;
      $("#family").value = "all";
    }
    expandedNode = null;
    expandNode(id);
  } else {
    detail(id);
    const el = [...document.querySelectorAll("#read-grid [data-node]")].find(
      (e) => e.dataset.node === id,
    );
    if (el) {
      el.hidden = false;
      el.scrollIntoView({ behavior: "smooth", block: "center" });
    }
  }
}
function focusBranch(id) {
  focusRoot = id;
  $("#family").value = "all";
  selected = id;
  expandedNode = null;
  overviewMode = true;
  render();
}
document.addEventListener("click", (e) => {
  const expand = e.target.closest("[data-expand]"),
    select = e.target.closest("[data-select]"),
    j = e.target.closest("[data-jump]"),
    focus = e.target.closest("[data-focus]");
  if (expand) expandNode(expand.dataset.expand);
  else if (
    viewMode === "map" &&
    e.target.closest("#tree-nodes .node.collapsed") &&
    !e.target.closest("a,button")
  )
    expandNode(e.target.closest("[data-node]").dataset.node);
  if (select) detail(select.dataset.select);
  if (j) jump(j.dataset.jump);
  if (focus) {
    setMode("map");
    focusBranch(focus.dataset.focus);
  }
});
$("#family").addEventListener("input", () => {
  focusRoot = null;
  expandedNode = null;
  overviewMode = true;
  selected =
    $("#family").value === "all"
      ? PRETRAIN
      : COOLDOWN_ROOTS[$("#family").value];
  render();
});
$("#collapse-node").onclick = () => {
  expandedNode = null;
  $("#collapse-node").disabled = true;
  render();
  requestAnimationFrame(() => centerNode(selected));
};
function setMode(mode) {
  stopTimeline();
  viewMode = mode;
  $("#pane").classList.toggle("mode-read", mode === "read");
  $("#pane").classList.toggle("mode-timeline", mode === "timeline");
  document.body.classList.toggle("timeline-mode", mode === "timeline");
  for (const [id, value] of [
    ["mapbutton", "map"],
    ["readbutton", "read"],
    ["timelinebutton", "timeline"],
  ]) {
    $("#" + id).classList.toggle("active", mode === value);
    $("#" + id).setAttribute("aria-pressed", mode === value);
  }
  applyFilter();
}
$("#mapbutton").onclick = () => {
  setMode("map");
  if (!visibleNodes.some((n) => n.id === selected)) {
    focusRoot = null;
    $("#family").value = "all";
    expandedNode = null;
    overviewMode = true;
  }
  render();
  requestAnimationFrame(() => {
    if (!overviewMode) centerNode(selected);
  });
};
$("#readbutton").onclick = () => {
  setMode("read");
  render();
};
function stepZoom(factor) {
  if (viewMode === "read") {
    setMode("map");
    layout();
    if (overviewMode) fitTree();
  }
  const view = $("#viewport");
  zoomAt(zoom * factor, view.clientWidth / 2, view.clientHeight / 2);
}
$("#minus").onclick = () => stepZoom(1 / 1.25);
$("#plus").onclick = () => stepZoom(1.25);
function overview() {
  setMode("map");
  expandedNode = null;
  $("#collapse-node").disabled = true;
  overviewMode = true;
  render();
}
$("#fit").onclick = overview;
$("#fit-side").onclick = overview;
$("#head").onclick = () => {
  setMode("map");
  detail(PRETRAIN);
  requestAnimationFrame(() => {
    layout();
    if (overviewMode) fitTree();
    centerNode(PRETRAIN);
  });
};
$("#reset-tree").onclick = () => {
  focusRoot = null;
  $("#family").value = "all";
  $("#search").value = "";
  $("#org").value = "all";
  selected = PRETRAIN;
  overview();
};
$("#viewport").addEventListener(
  "wheel",
  (e) => {
    e.preventDefault();
    const view = $("#viewport"),
      r = view.getBoundingClientRect();
    const delta =
      e.deltaY *
      (e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? view.clientHeight : 1);
    if (Math.abs(e.deltaX) > Math.abs(e.deltaY) && !e.ctrlKey) {
      view.scrollLeft += e.deltaX;
      return;
    }
    zoomAt(
      zoom * Math.exp(-delta * (e.ctrlKey ? 0.008 : 0.002)),
      e.clientX - r.left,
      e.clientY - r.top,
    );
  },
  { passive: false },
);
let drag = null;
$("#viewport").addEventListener("pointerdown", (e) => {
  if (e.button !== 0 || e.target.closest("button,a,input,select")) return;
  const view = $("#viewport");
  drag = {
    x: e.clientX,
    y: e.clientY,
    left: view.scrollLeft,
    top: view.scrollTop,
  };
  view.setPointerCapture(e.pointerId);
  view.classList.add("dragging");
});
$("#viewport").addEventListener("pointermove", (e) => {
  if (!drag) return;
  $("#viewport").scrollLeft = drag.left - (e.clientX - drag.x);
  $("#viewport").scrollTop = drag.top - (e.clientY - drag.y);
});
function endDrag() {
  drag = null;
  $("#viewport").classList.remove("dragging");
}
$("#viewport").addEventListener("pointerup", endDrag);
$("#viewport").addEventListener("pointercancel", endDrag);
window.addEventListener("resize", () => {
  sizeWorkspace();
  if (viewMode === "map") {
    if (overviewMode) fitTree();
    else applyZoom();
  }
});

$("#count").textContent = nodes.length;
$("#edgecount").textContent = nodes.reduce((n, x) => n + x.parents.length, 0);
for (const select of [$("#family"), $("#timeline-family")]) {
  for (const lane of FAMILIES) {
    const option = document.createElement("option");
    option.textContent = lane;
    select.append(option);
  }
}
$("#timeline-family").value = FAMILY_10T;
$("#coverage").textContent =
  "Evidence: GitHub issues + comments · Discord threads · model cards\nGraph data and token-count extracts packaged with this app; source links open the original records.";
$("#unplaced").innerHTML = (DATA.unplaced || []).length
  ? "<strong>Provenance still unresolved:</strong> " +
    DATA.unplaced
      .map(
        (x) =>
          `<a target="_blank" rel="noopener noreferrer" href="${esc(x.url)}">${esc(x.model || x.title)}</a> — ${esc(x.reason)}`,
      )
      .join("; ")
  : "";
render();
