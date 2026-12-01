const FAVORITES_KEY = "marin.review-queue.favorites.v1";
const REVIEWER_KEY = "marin.review-queue.reviewer";
const REVIEWER_PARAM = "reviewer";
const QueueState = Object.freeze({ LOADING: "loading", READY: "ready", UNAVAILABLE: "unavailable" });
const QUEUE_UNAVAILABLE_MESSAGE = "Queue unavailable.";
const PR_URL = "https://github.com/marin-community/marin/pull/";
const PENDING = "pending";
const FIRST_REVIEW = "first-review";
const GITHUB_HANDLE = /^[a-zA-Z0-9](?:[a-zA-Z0-9-]{0,38})$/;
const $ = (id) => document.getElementById(id);
const numberFormat = new Intl.NumberFormat();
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

function ageDays(pr) {
  return Math.max(0, Math.floor((Date.now() - Date.parse(pr.created_at)) / 86400000));
}

function queueActivity(pr, reviewer) {
  if (pr.activity == null) return ["checking", "Checking activity"];
  const others = Object.entries(pr.activity).filter(([login]) => login !== reviewer);
  if (others.some(([, kind]) => kind === "approved")) return ["other-approval", "Approved by someone else"];
  if (others.length) return ["other-feedback", "Feedback from someone else"];
  if (!Object.keys(pr.activity).length && pr.reviewStatus === PENDING) return [FIRST_REVIEW, "Needs first review"];
  return null;
}

function statusPill(kind, label) {
  const status = document.createElement("span");
  status.className = `status-pill ${kind}`;
  status.textContent = label;
  return status;
}

function prRow(pr, statuses = [], tag = "div") {
  const row = document.createElement(tag);
  row.className = "pr-row";
  const subject = document.createElement("span");
  subject.className = "pr-subject";
  subject.append(link(pr.html_url, `#${pr.number} ${pr.title}`, "pr-title"));
  for (const status of statuses) subject.append(statusPill(...status));
  if (pr.changesSinceReview != null) {
    const badge = pr.changesSinceReview
      ? statusPill("review-changed", "Changed since review")
      : statusPill("review-unchanged", "Unchanged since review");
    subject.append(badge);
  }
  row.append(subject);
  const meta = document.createElement("span");
  meta.className = "pr-meta";
  const age = ageDays(pr);
  const size = pr.lines == null ? "" : ` · ${numberFormat.format(pr.lines)} lines`;
  meta.textContent = `${age === 0 ? "opened today" : `opened ${age}d ago`}${size}`;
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
  meta.textContent = `Reviewed ${date} · ${numberFormat.format(pr.lines)} lines`;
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

function renderPendingReviews(reviewer, pending, queueState) {
  const panel = $("pending-requests");
  if (!reviewer) {
    panel.replaceChildren();
    emptyMessage(panel, "Enter a GitHub handle to see open PRs awaiting their review.");
    return;
  }
  if (queueState !== QueueState.READY) {
    panel.replaceChildren();
    emptyMessage(panel, queueState === QueueState.UNAVAILABLE ? QUEUE_UNAVAILABLE_MESSAGE : `Loading review requests for @${reviewer}…`);
    return;
  }

  const focusedLink = panel.contains(document.activeElement) ? document.activeElement.href : null;
  panel.replaceChildren();
  if (!pending.length) {
    emptyMessage(panel, `No open PRs awaiting review from @${reviewer}.`);
  } else {
    const heading = document.createElement("h3");
    heading.className = "pending-heading";
    heading.textContent = `@${reviewer} · ${pending.length} pending ${pending.length === 1 ? "PR" : "PRs"}`;
    const list = document.createElement("ul");
    list.className = "pending-list";
    for (const pr of pending) {
      const activity = queueActivity(pr, reviewer);
      list.append(prRow(pr, activity ? [activity] : [], "li"));
    }
    panel.append(heading, list);
  }
  if (focusedLink) {
    const nextFocus = [...panel.querySelectorAll("a")].find((link) => link.href === focusedLink);
    (nextFocus ?? $("reviewer-handle")).focus({ preventScroll: true });
  }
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

function configurePendingReviews() {
  let reviewer = null;
  let groups = [];
  let queueState = QueueState.LOADING;

  function render() {
    const group = groups.find(({ name }) => name.toLowerCase() === reviewer);
    renderPendingReviews(reviewer, group?.pending ?? [], queueState);
  }

  watchReviewerSelection((handle) => {
    reviewer = handle;
    render();
  });

  return function updatePendingReviews(nextGroups, nextState) {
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
  for (const pr of openPulls.toSorted((a, b) => (
    Number(b.reviewStatus === PENDING) - Number(a.reviewStatus === PENDING) || a.created_at.localeCompare(b.created_at)
  ))) {
    const activity = queueActivity(pr, handle);
    const status = [pr.reviewStatus, pr.reviewStatus === PENDING ? "Pending" : "Reviewed"];
    const statuses = activity?.[0] === FIRST_REVIEW ? [] : [status];
    if (activity) statuses.push(activity);
    requestsList.append(prRow(pr, statuses));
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
    for (const { login, changes_since_review } of pr.reviewed_reviewers ?? []) {
      reviewers.set(login.toLowerCase(), { login, status: "reviewed", changesSinceReview: changes_since_review });
    }
    for (const { login } of pr.requested_reviewers) {
      const handle = login.toLowerCase();
      reviewers.set(handle, { ...reviewers.get(handle), login, status: PENDING });
    }
    for (const [handle, { login, status, changesSinceReview }] of reviewers) {
      if (!groups.has(handle)) groups.set(handle, { name: login, openPulls: [] });
      groups.get(handle).openPulls.push({ ...pr, reviewStatus: status, changesSinceReview });
    }
  }
  return [...groups].map(([handle, group]) => {
    const pending = group.openPulls.filter((pr) => pr.reviewStatus === PENDING)
      .sort((a, b) => a.created_at.localeCompare(b.created_at));
    return {
      ...group,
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
  progress.hidden = !history_discovered || !total;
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
  const updatePendingReviews = configurePendingReviews();

  function renderWorkload() {
    if (current.refreshed_at) renderReviewers(groups, favorites, expanded, toggleFavorite, order);
  }

  function updateReviewerViews() {
    groups = reviewerGroups(current.prs, current.stats, favorites);
    const handles = groups.map(({ name }) => name).sort((a, b) => a.localeCompare(b));
    $("reviewer-handles").replaceChildren(...handles.map((handle) => new Option(handle, handle)));
    renderWorkload();
    updatePendingReviews(groups, QueueState.READY);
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
    if (!current.refreshed_at) updatePendingReviews(groups, QueueState.LOADING);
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
        updatePendingReviews(groups, QueueState.UNAVAILABLE);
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
