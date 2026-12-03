// Copyright The Marin Authors
// SPDX-License-Identifier: Apache-2.0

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
const options = new Map(runs.map(([label, version]) => [
  [campaign, label, version, "trajectories-retained", "schema_v7", "archives", ""].join("/"),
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

function directoryList(data, url, list, signal) {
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
      load(url, { token: data.next_token }, signal, (nextPage) => {
        more.remove();
        directoryList(nextPage, url, list, signal);
      }).finally(() => { more.disabled = false; });
    });
    results.append(more);
  }
}

function thinkingParts(text) {
  const pattern = /<\|start_think\|>(.*?)(?:<\|end_think\|>|$)/gs;
  const thinking = [...text.matchAll(pattern)].map((match) => match[1].trim()).filter(Boolean);
  return { thinking, answer: text.replace(pattern, "").trim() };
}

function appendThinking(element, blocks) {
  if (!blocks.length) return;
  const details = node("details");
  details.append(node("summary", "Thinking"), node("pre", blocks.join("\n\n")));
  element.append(details);
}

function showRecord(text) {
  let record;
  try {
    record = JSON.parse(text);
  } catch {
    // JSONL can contain more than one object.
  }
  const step = record?.global_step ?? record?.step ?? record?.ordinal;
  const reward = record?.reward?.outcome ?? record?.reward;
  const summary = [
    record?.trajectory?.instance_id ?? record?.uid,
    step == null ? null : `Step ${step}`,
    typeof reward === "number" ? `Reward ${reward}` : null,
  ].filter(Boolean);
  if (summary.length) results.append(node("p", summary.join(" · ")));

  const prompt = record?.prompt?.messages;
  const storedResponse = record?.response?.messages ?? record?.messages;
  const promptMessages = Array.isArray(prompt) ? prompt : [];
  const response = Array.isArray(storedResponse) ? storedResponse : [];
  const containsPrompt = promptMessages.every((message, index) => (
    JSON.stringify(message) === JSON.stringify(response[index])
  ));
  const messages = containsPrompt ? [...response] : [...promptMessages, ...response];
  const responseText = record?.response?.text ?? record?.output_response;
  if (responseText && !messages.some((message) => message?.role === "assistant")) {
    messages.push({ role: "assistant", content: responseText });
  }
  const shownThinking = new Set();
  for (const message of messages) {
    if (!message || typeof message !== "object") continue;
    const turn = node("details");
    turn.open = message.role !== "system";
    turn.append(node("summary", message.role ?? "Message"));
    let content = typeof message.content === "string"
      ? message.content
      : JSON.stringify(message.content, null, 2);
    if (message.role === "assistant") {
      const { thinking, answer } = thinkingParts(content ?? "");
      const reasoning = typeof message.reasoning === "string" ? message.reasoning.trim() : "";
      const blocks = reasoning ? [...new Set([reasoning, ...thinking])] : thinking;
      blocks.forEach((block) => shownThinking.add(block));
      appendThinking(turn, blocks);
      content = answer;
    }
    if (content) turn.append(node("pre", content));
    if (message.tool_calls?.length) turn.append(node("pre", JSON.stringify(message.tool_calls, null, 2)));
    results.append(turn);
  }
  if (typeof responseText === "string") {
    const missing = thinkingParts(responseText).thinking.filter((block) => !shownThinking.has(block));
    appendThinking(results, missing);
  }
  const raw = node("details");
  raw.open = !messages.length;
  raw.append(node("summary", "Raw record"), node("pre", record === undefined ? text : JSON.stringify(record, null, 2)));
  results.append(raw);
}

function render(data, url, member, signal) {
  if (data.kind === "folder") {
    const list = node("ul");
    results.append(list);
    directoryList(data, url, list, signal);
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

async function load(url, parameters, signal, renderPage) {
  status.textContent = "Loading…";
  try {
    const params = new URLSearchParams({ url, ...parameters });
    const response = await fetch(`./api/open?${params}`, { signal });
    const data = await response.json();
    if (signal.aborted) return;
    if (!response.ok) throw new Error(data.detail ?? "Could not load the rollout path.");
    status.textContent = "";
    renderPage(data);
  } catch (error) {
    if (!signal.aborted) status.textContent = error.message;
  }
}

function parentFolder(url) {
  if (!/^(s3|gs):\/\/[^/]+\//.test(url)) return null;
  const segments = url.split("/");
  while (segments.at(-1) === "") segments.pop();
  if (segments.length <= 4) return null;
  return [...segments.slice(0, -1), ""].join("/");
}

function bindNavigation() {
  let pending;
  function openState() {
    pending?.abort();
    pending = new AbortController();
    const { signal } = pending;
    results.replaceChildren();
    status.textContent = "";
    const state = new URLSearchParams(location.hash.slice(1));
    const url = state.get("path") ?? "";
    path.value = url;
    run.value = options.has(url) ? url : "";
    if (!url) return;
    const member = state.get("record");
    const parent = parentFolder(url);
    if (parent) results.append(link("Parent folder", parent));
    load(url, member ? { member } : {}, signal, (data) => render(data, url, member, signal));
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
}

bindNavigation();

const sampleCharts = [...document.querySelectorAll("[data-sampled-chart]")];
fetch(sampleCharts[0].href, { method: "HEAD" }).then((response) => {
  if (response.ok) sampleCharts.forEach((chart) => { chart.hidden = false; });
}).catch(() => {
  // The dataset links are available even if the sampled chart revision is unavailable.
});
