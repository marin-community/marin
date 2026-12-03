// Copyright The Marin Authors
// SPDX-License-Identifier: Apache-2.0

// Verified retained archives from marin-logbooks #91.
const campaign = "s3://marin-us-east-08a/marin/users/benfeuer/mochi-long-loop/rl-data-campaign";
const runs = [
  ["v2-mix-009", "2026.11.27.712"],
  ["v2-mix-009", "2026.11.27.717"],
  ["v2-mix-017", "2026.11.28.728"],
  ["v2-mix-019", "2026.11.27.721"],
  ["v2-mix-026", "2026.11.27.715"],
  ["v2-mix-028", "2026.11.28.726"],
  ["v2-mix-033", "2026.11.27.719"],
  ["v2-mix-043", "2026.11.26.534"],
  ["v3-mix-007", "2026.11.26.533"],
  ["v3-mix-014", "2026.11.27.714"],
  ["v3-mix-036", "2026.11.26.540"],
  ["v3-mix-048", "2026.11.26.532"],
];

const form = document.querySelector("#source");
const run = document.querySelector("#run");
const path = document.querySelector("#path");
const results = document.querySelector("#results");
const status = document.querySelector("#status");
let pending;
const options = new Map(runs.map(([label, version]) => [
  `${campaign}/${label}/${version}/trajectories-retained/schema_v7/archives/`,
  `${label} · ${version}`,
]));
for (const [url, label] of options) {
  run.add(new Option(label, url));
}

function appLink(url, member) {
  const state = new URLSearchParams({ path: url });
  if (member) state.set("record", member);
  return `#${state}`;
}

function node(tag, text) {
  const element = document.createElement(tag);
  if (text !== undefined) element.textContent = text;
  return element;
}

function link(label, url, member) {
  const anchor = node("a", label);
  anchor.href = appLink(url, member);
  return anchor;
}

function directoryList(data, url, list) {
  for (const entry of data.entries) {
    const suffix = entry.directory ? "/" : "";
    const target = entry.directory ? entry.url.replace(/\/?$/, "/") : entry.url;
    const item = node("li");
    item.append(link(entry.name + suffix, target));
    list.append(item);
  }
  if (data.next_token) {
    const more = node("button", "Show more");
    more.addEventListener("click", () => {
      more.disabled = true;
      load(url, null, data.next_token, list, more);
    });
    results.append(more);
  }
}

function showRecord(text) {
  let record;
  try {
    record = JSON.parse(text);
  } catch {
    // JSONL can contain more than one object.
  }
  const messages = record?.response?.messages ?? record?.messages ?? [];
  const summary = [
    record?.trajectory?.instance_id ?? record?.uid,
    record?.step == null ? null : `Step ${record.step}`,
    record?.reward == null ? null : `Reward ${record.reward}`,
  ].filter(Boolean);
  if (summary.length) results.append(node("p", summary.join(" · ")));

  if (Array.isArray(messages)) {
    for (const message of messages) {
      if (!message || typeof message !== "object") continue;
      const turn = node("details");
      turn.open = message.role !== "system";
      turn.append(node("summary", message.role ?? "Message"));
      const content = typeof message.content === "string"
        ? message.content
        : JSON.stringify(message.content, null, 2);
      if (content) turn.append(node("pre", content));
      if (message.tool_calls?.length) turn.append(node("pre", JSON.stringify(message.tool_calls, null, 2)));
      results.append(turn);
    }
  }
  const raw = node("details");
  raw.open = !Array.isArray(messages) || !messages.length;
  raw.append(node("summary", "Raw record"), node("pre", record === undefined ? text : JSON.stringify(record, null, 2)));
  results.append(raw);
}

function render(data, url, member) {
  if (data.kind === "folder") {
    const list = node("ul");
    results.append(list);
    directoryList(data, url, list);
    if (!data.entries.length && !data.next_token) status.textContent = "No rollout files or folders found.";
    return;
  }
  if (data.kind === "archive") {
    if (!data.members.length) {
      status.textContent = "No rollout records found in this ZIP.";
      return;
    }
    const list = node("ul");
    for (const [index, name] of data.members.entries()) {
      const item = node("li");
      const recordLink = link(`Record ${index + 1}`, url, name);
      recordLink.title = name;
      item.append(recordLink);
      list.append(item);
    }
    results.append(list);
    return;
  }
  if (member) results.append(link("All records in this ZIP", url));
  showRecord(data.text);
}

async function load(url, member, token, list, more) {
  pending?.abort();
  const controller = new AbortController();
  pending = controller;
  status.textContent = "Loading…";
  try {
    const params = new URLSearchParams({ url });
    if (member) params.set("member", member);
    if (token) params.set("token", token);
    const response = await fetch(`./api/open?${params}`, { signal: controller.signal });
    const data = await response.json();
    if (controller.signal.aborted) return;
    if (!response.ok) throw new Error(data.detail ?? "Could not load the rollout path.");
    status.textContent = "";
    if (list) {
      more.remove();
      directoryList(data, url, list);
    } else {
      render(data, url, member);
    }
  } catch (error) {
    if (controller.signal.aborted) return;
    status.textContent = error.message;
    if (more) more.disabled = false;
  }
}

function openState() {
  pending?.abort();
  results.replaceChildren();
  status.textContent = "";
  const state = new URLSearchParams(location.hash.slice(1));
  const url = state.get("path") ?? "";
  path.value = url;
  run.value = options.has(url) ? url : "";
  if (!url) return;
  const member = state.get("record");
  const parent = url.replace(/\/$/, "").replace(/\/[^/]*$/, "/");
  if (/^(s3|gs):\/\/[^/]+\/.+/.test(parent)) {
    results.append(link("Parent folder", parent));
  }
  load(url, member);
}

function openPath(url) {
  const target = appLink(url);
  if (location.hash === target) openState();
  else location.hash = target;
}

run.addEventListener("change", () => {
  if (run.value) openPath(run.value);
});
form.addEventListener("submit", (event) => {
  event.preventDefault();
  openPath(path.value.trim());
});
window.addEventListener("hashchange", openState);
openState();
