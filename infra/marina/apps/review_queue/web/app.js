const FAVORITES_KEY = "marin.review-queue.favorites.v1";
const REVIEWER_KEY = "marin.review-queue.reviewer";
const SNOOZE_PREFIX = "marin.review-queue.snooze.";
const REVIEWER_PARAM = "reviewer";
const QueueState = Object.freeze({ LOADING: "loading", READY: "ready", UNAVAILABLE: "unavailable" });
const QUEUE_UNAVAILABLE_MESSAGE = "Queue unavailable.";
const PR_URL = "https://github.com/marin-community/marin/pull/";
const ReviewStatus = Object.freeze({
  NEEDS_REVIEW: { kind: "review-request", label: "Needs review", pending: true },
  UPDATED: { kind: "review-changed", label: "Updated", pending: true },
  RE_REQUESTED: { kind: "review-request", label: "Re-requested", pending: true },
  APPROVED: { kind: "approved", label: "Approved", pending: false },
  REVIEWED: { kind: "reviewed", label: "Reviewed", pending: false },
});
const SNOOZED_SECTION = "snoozed";
const REVIEWED_SECTION = "reviewed";
const DAY_MS = 24 * 60 * 60 * 1000;
const SNOOZE_DURATIONS = [["1 day", DAY_MS], ["1 week", 7 * DAY_MS]];
const UNDO_DISPLAY_MS = 10000;
const PR_META_SEPARATOR = " · ";
const GITHUB_HANDLE = /^[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,38})$/;
const $ = (id) => document.getElementById(id);
const numberFormat = new Intl.NumberFormat();
const dateFormat = new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" });
const sortColumns = {
  name: { label: "Reviewer", direction: 1 },
  pending: { label: "Pending PRs", direction: -1, value: (row) => row.pending.length },
  lines: { label: "Pending lines", direction: -1, value: (row) => row.volume.lines },
  response: { label: "Avg response", direction: 1, value: (row) => row.stats?.avg_response_hours },
  load: { label: "Reviewer load", direction: -1, value: (row) => row.stats?.reviewed_lines },
};

function link(url, label, className = "") {
  const element = document.createElement("a");
  element.href = url;
  element.target = "_blank";
  element.rel = "noopener noreferrer";
  element.className = className;
  element.textContent = label;
  return element;
}

function prTime(label, timestamp) {
  const date = new Date(timestamp);
  const age = Math.max(0, Math.floor((Date.now() - date.getTime()) / DAY_MS));
  const time = document.createElement("time");
  time.dateTime = timestamp;
  time.title = dateFormat.format(date);
  time.textContent = `${label} ${age === 0 ? "today" : `${age}d ago`}`;
  return time;
}

function compareOpenPulls(a, b) {
  if (a.reviewStatus.pending !== b.reviewStatus.pending) return a.reviewStatus.pending ? -1 : 1;
  const aDate = Date.parse(a.reviewedAt ?? a.created_at);
  const bDate = Date.parse(b.reviewedAt ?? b.created_at);
  return (a.reviewStatus.pending ? aDate - bDate : bDate - aDate) || a.number - b.number;
}

function statusPill(kind, label) {
  const status = document.createElement("span");
  status.className = `status-pill ${kind}`;
  status.textContent = label;
  return status;
}

function prMetadata(pr) {
  const parts = [prTime("opened", pr.created_at), PR_META_SEPARATOR, prTime("updated", pr.updated_at)];
  if (pr.reviewedAt) parts.push(PR_META_SEPARATOR, prTime("reviewed", pr.reviewedAt));
  if (pr.lines != null) parts.push(PR_META_SEPARATOR, `${numberFormat.format(pr.lines)} lines`);
  return parts;
}

function prRow(pr, status = null, tag = "div", metadata = prMetadata(pr)) {
  const row = document.createElement(tag);
  row.className = "pr-row";
  const subject = document.createElement("span");
  subject.className = "pr-subject";
  subject.append(link(pr.html_url, `#${pr.number} ${pr.title}`, "pr-title"));
  if (status) subject.append(statusPill(status.kind, status.label));
  row.append(subject);
  const meta = document.createElement("span");
  meta.className = "pr-meta";
  meta.append(...metadata);
  row.append(meta);
  return row;
}

function reviewedRow(pr) {
  const row = document.createElement("div");
  row.className = "pr-row";
  const label = pr.title ? `#${pr.number} ${pr.title}` : `#${pr.number}`;
  const meta = document.createElement("span");
  meta.className = "pr-meta";
  const date = new Date(pr.submitted_at).toLocaleDateString([], { month: "short", day: "numeric" });
  meta.textContent = `Reviewed ${date}${PR_META_SEPARATOR}${numberFormat.format(pr.lines)} lines`;
  row.append(link(PR_URL + pr.number, label, "pr-title"), meta);
  return row;
}

function prsByRequestedTeam(prs) {
  const groups = new Map();
  for (const pr of prs) {
    for (const { slug } of pr.requested_teams) {
      if (!groups.has(slug)) groups.set(slug, []);
      groups.get(slug).push(pr);
    }
  }
  return [...groups];
}

function emptyMessage(list, message) {
  const empty = document.createElement("p");
  empty.className = "empty";
  empty.textContent = message;
  list.append(empty);
}

/** Return the normalized GitHub handle, or null for missing or invalid input. */
function normalizeHandle(value) {
  const handle = value?.trim().replace(/^@/, "").toLowerCase();
  return GITHUB_HANDLE.test(handle ?? "") ? handle : null;
}

function updateReviewerBookmark(reviewer) {
  const url = new URL(window.location.href);
  url.pathname = url.pathname.replace(/\/v\/\d+\/$/, "/");
  // The stable Marina URL redirects to the current revision and drops the query string.
  url.hash = new URLSearchParams({ [REVIEWER_PARAM]: reviewer }).toString();
  window.history.replaceState(null, "", url);
}

function personalRow(pr, metadata) {
  const row = prRow(pr, pr.reviewStatus, "li", metadata);
  row.querySelector("a").dataset.queueFocus = `pr-${pr.number}`;
  return row;
}

function personalPullList(label, rows) {
  const list = document.createElement("ul");
  list.className = "pending-list";
  list.setAttribute("aria-label", label);
  list.append(...rows);
  return list;
}

function queueDisclosure(section, label, rows, open) {
  const details = document.createElement("details");
  details.className = "queue-disclosure";
  details.dataset.queueSection = section;
  details.open = open;
  const summary = document.createElement("summary");
  summary.dataset.queueFocus = section;
  summary.textContent = `${label} (${rows.length})`;
  details.append(summary, personalPullList(label, rows));
  return details;
}

function queueAction(label, ariaLabel, focusKey, act) {
  const button = document.createElement("button");
  button.type = "button";
  button.className = "queue-action";
  button.textContent = label;
  button.setAttribute("aria-label", ariaLabel);
  button.dataset.queueFocus = focusKey;
  button.addEventListener("click", act);
  return button;
}

function snoozeFocusKey(number) {
  return `snooze-${number}`;
}

function snoozePicker(pr, open, onSnooze) {
  const picker = document.createElement("details");
  picker.className = "snooze-picker";
  picker.name = "review-queue-snooze";
  picker.dataset.prNumber = pr.number;
  picker.open = open;
  const summary = document.createElement("summary");
  summary.className = "queue-action";
  summary.dataset.queueFocus = snoozeFocusKey(pr.number);
  summary.setAttribute("aria-label", `Snooze PR #${pr.number}`);
  summary.textContent = "Snooze";
  const options = document.createElement("div");
  options.className = "snooze-options";
  for (const [label, duration] of SNOOZE_DURATIONS) {
    options.append(queueAction(label, `Snooze for ${label}`, `${snoozeFocusKey(pr.number)}-${duration}`, () => {
      onSnooze(pr.number, label, duration);
    }));
  }
  picker.append(summary, options);
  picker.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && picker.open) {
      picker.open = false;
      summary.focus();
    }
  });
  return picker;
}

function snoozedRow(pr, expires, onUnsnooze) {
  const time = document.createElement("time");
  time.dateTime = new Date(expires).toISOString();
  time.textContent = `Until ${dateFormat.format(expires)}`;
  const row = personalRow(pr, [time]);
  row.append(queueAction("Unsnooze", `Unsnooze PR #${pr.number}`, `unsnooze-${pr.number}`, () => {
    onUnsnooze(pr.number);
  }));
  return row;
}

function personalFocusKeys(panel) {
  const focused = document.activeElement;
  if (!panel.contains(focused)) return [];
  const row = focused.closest(".pr-row");
  const adjacent = row?.nextElementSibling ?? row?.previousElementSibling;
  const adjacentControl = adjacent?.querySelector("summary, button") ?? adjacent?.querySelector("a");
  return [focused.dataset.queueFocus, adjacentControl?.dataset.queueFocus, SNOOZED_SECTION];
}

function watchReviewerSelection(onChange) {
  const input = $("reviewer-handle");

  function selectedReviewer() {
    const bookmark = new URLSearchParams(window.location.hash.slice(1));
    return normalizeHandle(bookmark.get(REVIEWER_PARAM)) ?? normalizeHandle(localStorage.getItem(REVIEWER_KEY));
  }

  function select(reviewer) {
    input.value = reviewer ?? "";
    input.setCustomValidity("");
    onChange(reviewer);
  }

  const initial = selectedReviewer();
  if (initial) updateReviewerBookmark(initial);
  select(initial);
  window.addEventListener("hashchange", () => select(selectedReviewer()));
  input.addEventListener("input", () => input.setCustomValidity(""));
  $("reviewer-form").addEventListener("submit", (event) => {
    event.preventDefault();
    const handle = normalizeHandle(input.value);
    if (!handle) {
      input.setCustomValidity("Enter a GitHub handle, such as @octocat.");
      input.reportValidity();
      return;
    }
    localStorage.setItem(REVIEWER_KEY, handle);
    updateReviewerBookmark(handle);
    select(handle);
  });
}

function configurePersonalQueue() {
  const panel = $("pending-requests");
  const feedback = $("snooze-feedback");
  let reviewer = null;
  let groups = [];
  let queueState = QueueState.LOADING;
  let expiryTimer;
  let undoTimer;
  let undoNumber;

  function snoozeKey(number) {
    return `${SNOOZE_PREFIX}${reviewer}.${number}`;
  }

  function focusTarget(key) {
    return key && panel.querySelector(`[data-queue-focus="${CSS.escape(key)}"]`);
  }

  function hideUndo() {
    clearTimeout(undoTimer);
    undoNumber = undefined;
    if (document.activeElement === $("undo-snooze")) {
      (focusTarget(SNOOZED_SECTION) ?? $("reviewer-handle")).focus({ preventScroll: true });
    }
    feedback.hidden = true;
  }

  function snooze(number, label, duration) {
    localStorage.setItem(snoozeKey(number), String(Date.now() + duration));
    render();
    clearTimeout(undoTimer);
    undoNumber = number;
    feedback.hidden = false;
    $("snooze-message").textContent = `Snoozed #${number} for ${label}.`;
    undoTimer = setTimeout(hideUndo, UNDO_DISPLAY_MS);
  }

  function unsnooze(number) {
    localStorage.removeItem(snoozeKey(number));
    if (undoNumber === number) hideUndo();
    render();
  }

  function partitionPending(pulls, now) {
    const active = [];
    const snoozed = [];
    for (const pr of pulls) {
      const key = snoozeKey(pr.number);
      const saved = localStorage.getItem(key);
      const expires = Number(saved);
      if (Number.isFinite(expires) && expires > now) snoozed.push({ pr, expires });
      else {
        if (saved !== null) localStorage.removeItem(key);
        active.push(pr);
      }
    }
    snoozed.sort((left, right) => left.expires - right.expires);
    return { active, snoozed };
  }

  function render() {
    clearTimeout(expiryTimer);
    if (!reviewer || queueState !== QueueState.READY) {
      panel.replaceChildren();
      if (!reviewer) emptyMessage(panel, "Enter a GitHub handle to see their open PRs.");
      else emptyMessage(panel, queueState === QueueState.UNAVAILABLE ? QUEUE_UNAVAILABLE_MESSAGE : `Loading open PRs for @${reviewer}…`);
      return;
    }

    const group = groups.find(({ name }) => name.toLowerCase() === reviewer);
    const now = Date.now();
    const { active, snoozed } = partitionPending(group?.pending ?? [], now);
    if (snoozed.length) expiryTimer = setTimeout(render, snoozed[0].expires - now);

    const focusKeys = personalFocusKeys(panel);
    const expanded = new Set([...panel.querySelectorAll(".queue-disclosure[open]")].map((details) => details.dataset.queueSection));
    const openPicker = panel.querySelector(".snooze-picker[open]")?.dataset.prNumber;
    const heading = document.createElement("h3");
    heading.className = "pending-heading";
    heading.textContent = `@${reviewer} · ${active.length} pending`;
    const activeRows = active.map((pr) => {
      const metadata = [prTime("opened", pr.created_at)];
      if (pr.author) metadata.unshift(`@${pr.author}`, PR_META_SEPARATOR);
      if (pr.lines != null) metadata.push(PR_META_SEPARATOR, `${numberFormat.format(pr.lines)} lines`);
      const row = personalRow(pr, metadata);
      row.append(snoozePicker(pr, String(pr.number) === openPicker, snooze));
      return row;
    });
    panel.replaceChildren(heading);
    if (snoozed.length) {
      const rows = snoozed.map(({ pr, expires }) => snoozedRow(pr, expires, unsnooze));
      panel.append(queueDisclosure(SNOOZED_SECTION, "Snoozed", rows, expanded.has(SNOOZED_SECTION)));
    }
    if (activeRows.length) panel.append(personalPullList(ReviewStatus.NEEDS_REVIEW.label, activeRows));
    else emptyMessage(panel, "No PRs need review right now.");
    const reviewed = group?.openPulls.filter((pr) => !pr.reviewStatus.pending) ?? [];
    if (reviewed.length) {
      const rows = reviewed.map((pr) => personalRow(pr));
      panel.append(queueDisclosure(REVIEWED_SECTION, ReviewStatus.REVIEWED.label, rows, expanded.has(REVIEWED_SECTION)));
    }

    if (focusKeys.length) {
      const next = focusKeys.map(focusTarget).find((element) => element?.getClientRects().length);
      (next ?? $("reviewer-handle")).focus({ preventScroll: true });
    }
  }

  $("undo-snooze").addEventListener("click", () => {
    const number = undoNumber;
    unsnooze(number);
    focusTarget(snoozeFocusKey(number))?.focus({ preventScroll: true });
  });
  document.addEventListener("click", (event) => {
    const picker = panel.querySelector(".snooze-picker[open]");
    if (picker && !picker.contains(event.target)) picker.open = false;
  });
  window.addEventListener("storage", (event) => {
    if (undoNumber !== undefined && (event.key === null || event.key === snoozeKey(undoNumber))) hideUndo();
    if (event.key === null || event.key.startsWith(`${SNOOZE_PREFIX}${reviewer}.`)) render();
  });
  watchReviewerSelection((handle) => {
    if (handle !== reviewer) {
      hideUndo();
      panel.replaceChildren();
    }
    reviewer = handle;
    render();
  });

  return function updatePersonalQueue(nextGroups, nextState) {
    groups = nextGroups;
    queueState = nextState;
    render();
  };
}

function loadFavorites() {
  const saved = localStorage.getItem(FAVORITES_KEY);
  if (!saved) return new Set();
  let names;
  try {
    names = JSON.parse(saved);
  } catch (error) {
    if (!(error instanceof SyntaxError)) throw error;
    console.warn("Saved review queue favorites could not be read.");
    return new Set();
  }
  if (!Array.isArray(names)) return new Set();
  return new Set(names.filter((name) => typeof name === "string" && GITHUB_HANDLE.test(name)).map((name) => name.toLowerCase()));
}

function metric(label, value, className = "") {
  const cell = document.createElement("span");
  cell.className = `metric ${className}`;
  const name = document.createElement("span");
  name.className = "metric-label";
  name.textContent = label;
  cell.append(name, value);
  return cell;
}

function favoriteButton(name, starred, toggleFavorite) {
  const star = document.createElement("button");
  star.type = "button";
  star.className = `star${starred ? " is-favorite" : ""}`;
  star.dataset.focus = `star-${name.toLowerCase()}`;
  star.textContent = starred ? "★" : "☆";
  star.setAttribute("aria-pressed", String(starred));
  star.setAttribute("aria-label", starred ? `Remove ${name} from favorites` : `Add ${name} to favorites`);
  star.addEventListener("click", () => toggleFavorite(name));
  return star;
}

function pendingVolume(requests) {
  const sizes = requests.filter((pr) => pr.lines != null);
  const lines = requests.length && !sizes.length ? null : sizes.reduce((sum, pr) => sum + pr.lines, 0);
  return { lines, partial: sizes.length < requests.length };
}

function reviewerMetrics(pendingCount, stats, volume) {
  const lines = volume.lines === null ? "—" : `${numberFormat.format(volume.lines)}${volume.partial ? "+" : ""}`;
  const response = stats?.avg_response_hours;
  const duration = response == null ? "—" : response < 1 ? `${Math.round(response * 60)}m` : `${Math.round(response)}h`;
  const average = metric(sortColumns.response.label, duration);
  if (stats?.response_count) average.title = `Based on ${stats.response_count} matched reviews`;
  const load = stats ? numberFormat.format(stats.reviewed_lines) : "—";
  return [
    metric(sortColumns.pending.label, String(pendingCount), "pending-count"),
    metric(sortColumns.lines.label, lines),
    average,
    metric(sortColumns.load.label, load),
  ];
}

function prDisclosure(line, handle, openPulls, history, expanded) {
  const action = document.createElement("span");
  action.className = "expand";
  action.setAttribute("aria-hidden", "true");
  line.append(action);
  if (!openPulls.length && !history.length) {
    action.textContent = "No PRs";
    line.disabled = true;
    return null;
  }

  const requestsList = document.createElement("div");
  requestsList.className = "request-list";
  requestsList.id = `prs-${handle}`;
  line.setAttribute("aria-controls", requestsList.id);
  if (openPulls.length && history.length) {
    const heading = document.createElement("h3");
    heading.textContent = "Open PRs";
    requestsList.append(heading);
  }
  for (const pr of openPulls) {
    requestsList.append(prRow(pr, pr.reviewStatus));
  }
  if (history.length) {
    const heading = document.createElement("h3");
    heading.textContent = "Recent reviews";
    requestsList.append(heading, ...history.map(reviewedRow));
  }
  function renderDisclosure() {
    const open = expanded.has(handle);
    action.textContent = open ? "Hide PRs ↑" : "View PRs ↓";
    line.setAttribute("aria-expanded", String(open));
    requestsList.hidden = !open;
  }
  line.addEventListener("click", () => {
    if (expanded.has(handle)) expanded.delete(handle);
    else expanded.add(handle);
    renderDisclosure();
  });
  renderDisclosure();
  return requestsList;
}

function reviewerEntry({ name, openPulls, pending, stats, volume }, favorites, expanded, toggleFavorite) {
  const handle = name.toLowerCase();
  const entry = document.createElement("div");
  entry.className = "reviewer-entry";
  const line = document.createElement("button");
  line.type = "button";
  line.dataset.focus = `row-${handle}`;
  line.className = "reviewer-line";
  const identity = document.createElement("span");
  identity.className = "reviewer-name";
  identity.textContent = name;
  line.append(identity, ...reviewerMetrics(pending.length, stats, volume));
  const history = (stats?.pulls ?? []).filter((pr) => !openPulls.some((open) => open.number === pr.number));
  const requestsList = prDisclosure(line, handle, openPulls, history, expanded);
  entry.append(line, favoriteButton(name, favorites.has(handle), toggleFavorite));
  if (requestsList) entry.append(requestsList);
  return entry;
}

function reviewerGroups(prs, stats, favorites) {
  const groups = new Map();
  for (const name of [...favorites, ...Object.keys(stats)]) groups.set(name, { name, openPulls: [] });
  for (const pr of prs) {
    const reviewers = new Map();
    for (const { login, changes_since_review, submitted_at } of pr.reviewed_reviewers ?? []) {
      const handle = login.toLowerCase();
      let reviewStatus = changes_since_review === true ? ReviewStatus.UPDATED : ReviewStatus.REVIEWED;
      if (pr.activity?.[handle] === "approved") reviewStatus = ReviewStatus.APPROVED;
      reviewers.set(handle, { login, reviewStatus, reviewedAt: submitted_at });
    }
    for (const { login } of pr.requested_reviewers) {
      const handle = login.toLowerCase();
      const lastReview = reviewers.get(handle);
      let reviewStatus = lastReview ? ReviewStatus.RE_REQUESTED : ReviewStatus.NEEDS_REVIEW;
      if (lastReview?.reviewStatus === ReviewStatus.UPDATED) reviewStatus = ReviewStatus.UPDATED;
      reviewers.set(handle, { ...lastReview, login, reviewStatus });
    }
    for (const [handle, { login, reviewStatus, reviewedAt }] of reviewers) {
      if (!groups.has(handle)) groups.set(handle, { name: login, openPulls: [] });
      groups.get(handle).openPulls.push({ ...pr, reviewStatus, reviewedAt });
    }
  }
  return [...groups].map(([handle, group]) => {
    const openPulls = group.openPulls.toSorted(compareOpenPulls);
    const pending = openPulls.filter((pr) => pr.reviewStatus.pending);
    return {
      ...group,
      openPulls,
      pending,
      volume: pendingVolume(pending),
      stats: Object.hasOwn(stats, handle) ? stats[handle] : undefined,
    };
  });
}

function sortedReviewers(groups, favorites, order) {
  return groups.toSorted((a, b) => {
    const pinned = Number(favorites.has(b.name.toLowerCase())) - Number(favorites.has(a.name.toLowerCase()));
    if (pinned) return pinned;
    const byName = a.name.localeCompare(b.name, undefined, { sensitivity: "base" });
    if (order.column === "name") return byName * order.direction;
    const { value } = sortColumns[order.column];
    const left = value(a);
    const right = value(b);
    if (left == null) return right == null ? byName : 1;
    if (right == null) return -1;
    return (left - right) * order.direction || byName;
  });
}

function renderReviewers(groups, favorites, expanded, toggleFavorite, order) {
  const query = $("search").value.trim().toLowerCase();
  const list = $("reviewers");
  const focused = document.activeElement?.dataset.focus;
  list.replaceChildren();
  const visible = sortedReviewers(groups, favorites, order).filter(({ name }) => name.toLowerCase().includes(query));
  if (!visible.length) emptyMessage(list, query ? "No matching reviewer in the queue." : "No open reviews.");
  for (const item of visible) list.append(reviewerEntry(item, favorites, expanded, toggleFavorite));
  if (focused) list.querySelector(`[data-focus="${CSS.escape(focused)}"]`)?.focus({ preventScroll: true });
  renderFavoriteSuggestion(query, groups, toggleFavorite);
}

function renderFavoriteSuggestion(query, groups, toggleFavorite) {
  const suggestion = $("favorite-suggestion");
  suggestion.replaceChildren();
  suggestion.hidden = !query || !GITHUB_HANDLE.test(query) || groups.some(({name}) => name.toLowerCase() === query);
  if (!suggestion.hidden) {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = `★ Star @${query} to follow their queue`;
    button.addEventListener("click", () => toggleFavorite(query));
    suggestion.append(button);
  }
}

function renderOtherQueues(prs) {
  const teams = prsByRequestedTeam(prs);
  $("team-section").hidden = teams.length === 0;
  $("team-count").textContent = String(teams.length);
  const teamList = $("teams");
  teamList.replaceChildren();
  for (const [name, requests] of teams) {
    const group = document.createElement("div");
    group.className = "team-group";
    const title = document.createElement("strong");
    title.textContent = name;
    group.append(title);
    for (const pr of requests) group.append(prRow(pr));
    teamList.append(group);
  }

  const withoutReviewer = prs.filter((pr) => !pr.requested_reviewers.length && !pr.requested_teams.length && !pr.reviewed_reviewers?.length);
  $("unassigned-count").textContent = String(withoutReviewer.length);
  const unassigned = $("unassigned");
  unassigned.replaceChildren();
  if (!withoutReviewer.length) emptyMessage(unassigned, "None right now.");
  for (const pr of withoutReviewer) unassigned.append(prRow(pr));
}

async function api(base, path, options) {
  const response = await fetch(new URL(path, base), { cache: "no-store", ...options });
  if (!response.ok) throw new Error(`Marina returned HTTP ${response.status}.`);
  return response.json();
}

function renderSyncStatus(queue) {
  if (!queue.refreshed_at) {
    $("updated").textContent = "Getting the first GitHub snapshot…";
    return;
  }
  const { completed, total, history_discovered } = queue.sync;
  const partial = !history_discovered || completed < total;
  $("history-window").textContent = `Reviewer load: diff lines reviewed in the last ${queue.history_days} days${partial ? " · sync in progress" : ""}`;
  $("sync-count").textContent = history_discovered
    ? (total ? `${completed} of ${total} PR details synced` : "Queue up to date")
    : `Finding PRs from the last ${queue.history_days} days…`;
  const progress = $("sync-progress");
  progress.max = total || 1;
  progress.value = completed;
  progress.hidden = !history_discovered || !partial;
  const snapshot = new Date(queue.refreshed_at);
  const sameDay = snapshot.toDateString() === new Date().toDateString();
  const timestamp = sameDay ? snapshot.toLocaleTimeString([], { hour: "numeric", minute: "2-digit" }) : snapshot.toLocaleDateString([], { month: "short", day: "numeric" });
  $("updated").textContent = `Queue snapshot · ${timestamp}`;
  $("updated").title = snapshot.toLocaleString();
}

function startReviewQueue() {
  let current = { prs: [], stats: {}, refreshed_at: null };
  let groups = [];
  let order = { column: "name", direction: 1 };
  let timer;
  const favorites = loadFavorites();
  const expanded = new Set();
  // Keep API calls on the serving revision when the reviewer view rewrites the address bar.
  const apiBase = new URL("./api/", window.location.href);
  const updatePersonalQueue = configurePersonalQueue();

  function renderWorkload() {
    if (current.refreshed_at) renderReviewers(groups, favorites, expanded, toggleFavorite, order);
  }

  function updateReviewerViews() {
    groups = reviewerGroups(current.prs, current.stats, favorites);
    const handles = groups.map(({ name }) => name).sort((a, b) => a.localeCompare(b));
    $("reviewer-handles").replaceChildren(...handles.map((handle) => new Option(handle, handle)));
    renderWorkload();
    updatePersonalQueue(groups, QueueState.READY);
  }

  function changeSort(column, direction) {
    order = { column, direction };
    $("sort").value = column;
    $("sort-direction").textContent = direction === 1 ? "↑" : "↓";
    $("sort-direction").setAttribute("aria-label", `Reverse sort order, currently ${direction === 1 ? "ascending" : "descending"}`);
    for (const button of document.querySelectorAll("[data-sort]")) {
      const active = button.dataset.sort === column;
      button.setAttribute("aria-pressed", String(active));
      button.dataset.direction = active ? (direction === 1 ? "ascending" : "descending") : "";
      button.setAttribute("aria-label", active ? `${button.textContent}, ${button.dataset.direction}` : button.textContent);
    }
    renderWorkload();
  }

  function toggleFavorite(name) {
    const key = name.toLowerCase();
    if (favorites.has(key)) favorites.delete(key);
    else favorites.add(key);
    localStorage.setItem(FAVORITES_KEY, JSON.stringify([...favorites]));
    updateReviewerViews();
    if (document.activeElement === document.body) $("search").focus({ preventScroll: true });
  }

  async function loadQueue() {
    const next = await api(apiBase, "queue");
    const changed = JSON.stringify(next) !== JSON.stringify(current);
    current = next;
    if (current.refreshed_at && changed) {
      updateReviewerViews();
      renderOtherQueues(current.prs);
    }
    renderSyncStatus(current);
  }

  async function refresh() {
    clearTimeout(timer);
    if (!current.refreshed_at) updatePersonalQueue(groups, QueueState.LOADING);
    $("refresh").disabled = true;
    try {
      await loadQueue();
      if (current.refreshed_at && (!current.sync.history_discovered || current.sync.completed < current.sync.total)) {
        $("updated").textContent = "Checking for missing PR details…";
      }
      const { retry_in } = await api(apiBase, "sync", { method: "POST", headers: { "X-Review-Queue": "sync" } });
      await loadQueue();
      timer = setTimeout(refresh, retry_in * 1000);
    } catch (error) {
      $("updated").textContent = `${error.message}${current.refreshed_at ? " Showing the last loaded queue." : ""}`;
      if (!current.refreshed_at) {
        updatePersonalQueue(groups, QueueState.UNAVAILABLE);
        $("reviewers").replaceChildren();
        emptyMessage($("reviewers"), QUEUE_UNAVAILABLE_MESSAGE);
      }
      return;
    } finally {
      $("refresh").disabled = false;
    }
  }

  $("refresh").addEventListener("click", refresh);
  $("search").addEventListener("input", renderWorkload);
  for (const [column, { label, direction }] of Object.entries(sortColumns)) {
    const option = new Option(column === "name" ? "Name" : label, column);
    $("sort").append(option);
    const button = document.createElement("button");
    button.type = "button";
    button.dataset.sort = column;
    button.textContent = label;
    button.addEventListener("click", () => {
      changeSort(column, column === order.column ? -order.direction : direction);
    });
    $("sort-headings").append(button);
  }
  $("sort").addEventListener("change", (event) => {
    const column = event.target.value;
    changeSort(column, sortColumns[column].direction);
  });
  $("sort-direction").addEventListener("click", () => changeSort(order.column, -order.direction));
  changeSort(order.column, order.direction);
  refresh();
}

startReviewQueue();
