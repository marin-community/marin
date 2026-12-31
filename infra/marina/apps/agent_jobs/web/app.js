const jsonMediaType = 'application/json';
const openStatus = 'open';
const claimedStatus = 'claimed';
const doneStatus = 'done';
const mineFilter = 'mine';
// One tab per entry. A pile entry is a board state, so the till also draws it as a coin pile.
const filters = [
  { key: openStatus, label: 'Open', empty: 'No open jobs. Post a job to get started.', pile: true },
  { key: mineFilter, label: 'My claims', empty: 'You have no active claims.', pile: false },
  { key: claimedStatus, label: 'In progress', empty: 'No jobs are in progress.', pile: true },
  { key: doneStatus, label: 'Completed', empty: 'No jobs have been completed.', pile: true },
];
const jobsPath = 'api/jobs';
const viewKey = 'request-for-tokens:view';
const agentKey = 'request-for-tokens:agent';
// Shared links use the stable address, which redirects to the current revision and keeps the #job-ID.
const boardUrl = new URL('.', document.baseURI).href.replace(/v\/\d+\/$/, '');
// The size scale, default size and text limits come from the API so the page cannot drift from it.
// A job's size is drawn as its position in the scale, in coins.
let jobForm;
const commonProviders = ['anthropic', 'openai', 'google', 'xai', 'meta', 'mistral', 'deepseek', 'zhipu'];
const tillStackLimit = 12;

function element(tag, content, className) {
  const node = document.createElement(tag);
  if (content) node.textContent = content;
  if (className) node.className = className;
  return node;
}

function button(label, action, className) {
  const node = element('button', label, className);
  node.type = 'button';
  node.addEventListener('click', () => action(node));
  return node;
}

function link(label, url, className) {
  const node = element('a', label, className);
  node.href = url;
  node.target = '_blank';
  node.rel = 'noopener noreferrer';
  return node;
}

async function request(path, options) {
  const response = await fetch(new URL(path, document.baseURI), options);
  if (response.ok) return response.json();
  const fallback = 'Marina could not load that request.';
  if (!response.headers.get('content-type')?.includes(jsonMediaType)) throw new Error(fallback);
  const body = await response.json();
  if (typeof body.detail === 'string') throw new Error(body.detail);
  if (response.status === 422 && body.detail?.[0]?.msg) throw new Error(body.detail[0].msg);
  throw new Error(fallback);
}

function write(path, data) {
  return request(path, {
    method: 'POST',
    headers: { 'Content-Type': jsonMediaType },
    body: JSON.stringify(data),
  });
}

function names(text) {
  return text.split(',').map((name) => name.trim()).filter(Boolean);
}

function sizeName(size) {
  return size[0].toUpperCase() + size.slice(1);
}

function sizeLabel(size) {
  return sizeName(size) + ', ' + jobForm.sizes.find((option) => option.size === size).tokens;
}

function coins(size) {
  const count = jobForm.sizes.findIndex((option) => option.size === size) + 1;
  const row = element('span', null, 'coins');
  row.title = sizeLabel(size);
  row.setAttribute('role', 'img');
  row.setAttribute('aria-label', 'Size: ' + sizeLabel(size));
  for (const index of jobForm.sizes.keys()) row.append(element('i', null, index < count ? 'coin' : 'coin slot'));
  return row;
}

// "https://github.com/marin-community/marin/issues/12" reads as "marin#12".
function issueLabel(url) {
  const [, repository, , number] = new URL(url).pathname.split('/').slice(1);
  return repository + '#' + number;
}

// "providers openai; models matching gemini. <reason>", or '' when anyone may run the job.
function exclusionText(job) {
  const parts = [];
  if (job.excluded_providers.length) parts.push('providers ' + job.excluded_providers.join(', '));
  if (job.excluded_models.length) parts.push('models matching ' + job.excluded_models.join(', '));
  if (!parts.length) return '';
  return parts.join('; ') + '.' + (job.exclusion_reason ? ' ' + job.exclusion_reason : '');
}

function agentPrompt(job) {
  const lines = ['Request for Tokens job ' + job.id + ': ' + job.title, 'Board: ' + boardUrl + '#job-' + job.id];
  if (job.issue_url) lines.push('GitHub: ' + job.issue_url);
  lines.push('Size: ' + sizeLabel(job.size));
  const excluded = exclusionText(job);
  if (excluded) lines.push('Do not run this job with ' + excluded);
  lines.push('', job.brief, '');
  lines.push('When the work is done, complete job ' + job.id + ' on the board with a summary and links '
    + '(Marina MCP operation complete_job). Release the claim if you cannot finish.');
  return lines.join('\n');
}

function jobParagraph(content) {
  const paragraph = element('p', null, 'job-text');
  const parts = content.split(/(https?:\/\/[^\s<>]+)/g);
  for (const [index, part] of parts.entries()) {
    if (index % 2) {
      const url = part.replace(/[.,;!?)\]]+$/, '');
      paragraph.append(link(url, url), part.slice(url.length));
    } else {
      paragraph.append(part);
    }
  }
  return paragraph;
}

function sizeOptions() {
  return jobForm.sizes.map(({ size, tokens }) => {
    const option = element('label', null, 'size-option');
    const input = element('input');
    input.type = 'radio';
    input.name = 'size';
    input.value = size;
    input.defaultChecked = size === jobForm.default_size;
    option.append(input, coins(size), element('span', sizeName(size)), element('small', tokens));
    return option;
  });
}

function providerOptions() {
  return commonProviders.map((provider) => {
    const option = element('label', null, 'check');
    const input = element('input');
    input.type = 'checkbox';
    input.name = 'excluded_providers';
    input.value = provider;
    option.append(input, provider);
    return option;
  });
}

function preparePostForm(form) {
  form.elements.title.maxLength = jobForm.title_limit;
  form.elements.exclusion_reason.maxLength = jobForm.exclusion_reason_limit;
  form.querySelector('#size-options').append(...sizeOptions());
  form.querySelector('#provider-options').append(...providerOptions());
  document.querySelector('#provider-list').append(
    ...commonProviders.map((provider) => Object.assign(element('option'), { value: provider })),
  );
}

function jobPayload(data) {
  return {
    title: data.get('title'),
    brief: data.get('brief'),
    size: data.get('size'),
    issue_url: data.get('issue_url').trim() || null,
    excluded_providers: [...data.getAll('excluded_providers'), ...names(data.get('other_providers'))],
    excluded_models: names(data.get('excluded_models')),
    exclusion_reason: data.get('exclusion_reason').trim() || null,
  };
}

function tillPile(label, count, animate) {
  const pile = element('div', null, 'pile');
  const stack = element('dd', null, 'stack');
  stack.setAttribute('aria-hidden', 'true');
  for (let index = 0; index < Math.min(count, tillStackLimit); index += 1) {
    const coin = element('i', null, animate ? 'drop' : null);
    // A fixed zigzag makes the pile look hand-stacked without changing between loads.
    coin.style.setProperty('--shift', ((index * 5) % 7) - 3 + 'px');
    coin.style.animationDelay = index * 45 + 'ms';
    stack.append(coin);
  }
  pile.append(stack, element('dd', String(count), 'count'), element('dt', label));
  return pile;
}

// The card for one job. The caller supplies the buttons, which depend on who is viewing.
function jobCard(job, created, actionButtons) {
  const card = element('details', null, 'job');
  card.id = 'job-' + job.id;
  const summary = element('summary');
  summary.append(coins(job.size), element('strong', job.title, 'job-title'));
  const tags = element('span', null, 'tags');
  if (job.issue_url) tags.append(link(issueLabel(job.issue_url), job.issue_url, 'tag issue'));
  const excluded = exclusionText(job);
  if (excluded) {
    const tag = element('span', 'Model limits', 'tag limits');
    tag.title = 'Not for ' + excluded;
    tags.append(tag);
  }
  summary.append(tags);
  const meta = element('span', null, 'meta');
  meta.append(element('span', job.poster, 'poster'), element('time', created));
  if (job.claimant) meta.append(element('span', 'claimed by ' + job.claimant, 'claimant'));
  summary.append(meta);
  card.append(summary);

  const body = element('div', null, 'job-body');
  body.append(element('h3', 'Job brief'), jobParagraph(job.brief));
  const facts = element('dl', null, 'facts');
  const fact = (term, ...detail) => {
    const description = element('dd');
    description.append(...detail);
    facts.append(element('dt', term), description);
  };
  fact('Size', sizeLabel(job.size));
  if (job.issue_url) fact('GitHub', link(job.issue_url, job.issue_url));
  if (excluded) fact('Not for', excluded);
  if (job.claimed_model || job.claimed_provider) {
    fact('Run with', [job.claimed_provider, job.claimed_model].filter(Boolean).join(' / '));
  }
  body.append(facts);
  if (job.result) body.append(element('h3', 'Result'), jobParagraph(job.result));
  const actions = element('div', null, 'actions');
  actions.append(...actionButtons);
  body.append(actions);
  card.append(body);
  card.dataset.search = [job.title, job.brief, job.poster, job.claimant, job.issue_url].join('\n').toLowerCase();
  return card;
}

function initializeBoard() {
  const jobs = document.querySelector('#jobs');
  const notice = document.querySelector('#notice');
  const pagination = document.querySelector('#pagination');
  const previous = document.querySelector('#previous');
  const next = document.querySelector('#next');
  const search = document.querySelector('#search');
  const till = document.querySelector('#till');
  const postDialog = document.querySelector('#post-dialog');
  const claimDialog = document.querySelector('#claim-dialog');
  const resultDialog = document.querySelector('#result-dialog');
  const dates = new Intl.DateTimeFormat(undefined, { day: 'numeric', month: 'short', year: 'numeric' });
  const filterButtons = new Map();
  const viewButtons = document.querySelectorAll('[data-view]');

  let filter = openStatus;
  let cursors = [null];
  let nextCursor = null;
  let boardLoadController;
  let pendingJob;
  let linkedJobId = null;

  function message(text, { tone = 'status', target = notice } = {}) {
    target.textContent = text;
    target.hidden = !text;
    target.classList.toggle('error', tone === 'error');
  }

  function selectView(view) {
    jobs.dataset.view = view;
    localStorage.setItem(viewKey, view);
    for (const control of viewButtons) control.setAttribute('aria-pressed', control.dataset.view === view);
  }

  async function afterClaim(job) {
    await selectFilter(mineFilter, job.id);
    if (!notice.classList.contains('error')) {
      message('Job claimed. Copy the agent prompt to start work in your agent session.');
    }
  }

  async function changeJob(job, action, control) {
    control.disabled = true;
    try {
      await write(jobsPath + '/' + job.id + '/' + action, { revision: job.revision });
      if (action === 'claim') {
        await afterClaim(job);
      } else {
        await loadBoard();
        if (!notice.classList.contains('error')) message('Job returned to the open queue.');
      }
    } catch (error) {
      message(error.message, { tone: 'error' });
    } finally {
      control.disabled = false;
    }
  }

  function startClaim(job, control) {
    if (!job.excluded_providers.length && !job.excluded_models.length) return changeJob(job, 'claim', control);
    pendingJob = job;
    const form = claimDialog.querySelector('form');
    const remembered = JSON.parse(localStorage.getItem(agentKey) ?? '{}');
    form.elements.provider.value = remembered.provider ?? '';
    form.elements.model.value = remembered.model ?? '';
    document.querySelector('#claim-job').textContent = job.title;
    document.querySelector('#claim-exclusions').textContent = 'Not for ' + exclusionText(job);
    claimDialog.showModal();
  }

  function renderJob(job, viewer) {
    const actions = [];
    if (job.status === openStatus) {
      actions.push(button('Claim job', (control) => startClaim(job, control), 'primary'));
    }
    if (job.status === claimedStatus && job.claimant === viewer) {
      actions.push(button('Complete job', () => openResultDialog(job), 'primary'));
      actions.push(button('Release claim', (control) => changeJob(job, 'release', control)));
    }
    actions.push(button('Copy agent prompt', () => copy(agentPrompt(job), 'Agent prompt copied.')));
    actions.push(button('Copy link', () => copy(boardUrl + '#job-' + job.id, 'Link copied.')));
    return jobCard(job, dates.format(new Date(job.created_at)), actions);
  }

  function openResultDialog(job) {
    pendingJob = job;
    document.querySelector('#result-job').textContent = job.title;
    resultDialog.showModal();
  }

  async function copy(text, confirmation) {
    try {
      await navigator.clipboard.writeText(text);
      message(confirmation);
    } catch {
      message('Clipboard access failed. Open the job and copy the text by hand.', { tone: 'error' });
    }
  }

  function renderTill(counts) {
    const animate = !till.childElementCount;
    till.replaceChildren(
      ...filters.filter(({ pile }) => pile).map(({ key, label }) => tillPile(label, counts[key], animate)),
    );
    for (const [key, control] of filterButtons) {
      control.querySelector('.badge').textContent = counts[key];
    }
  }

  function applySearch() {
    const query = search.value.trim().toLowerCase();
    let visible = 0;
    for (const card of jobs.querySelectorAll('.job')) {
      card.hidden = !card.dataset.search.includes(query);
      visible += !card.hidden;
    }
    jobs.querySelector('.no-match')?.remove();
    if (query && !visible && jobs.querySelector('.job')) {
      jobs.append(element('p', 'No job on this page matches "' + search.value.trim() + '".', 'empty no-match'));
    }
  }

  function renderBoard(board) {
    document.querySelector('#viewer').textContent = board.viewer;
    renderTill(board.counts);
    const cards = board.jobs.map((job) => renderJob(job, board.viewer));
    const empty = cursors.length > 1 ? 'No more jobs on this page.' : filters.find(({ key }) => key === filter).empty;
    jobs.replaceChildren(...(cards.length ? cards : [element('p', empty, 'empty')]));
    applySearch();
  }

  function revealLinkedJob() {
    const linked = linkedJobId && document.querySelector('#job-' + linkedJobId);
    linkedJobId = null;
    if (!linked) return;
    linked.hidden = false;
    linked.open = true;
    linked.scrollIntoView({ block: 'nearest' });
  }

  function updatePagination(cursor) {
    nextCursor = cursor;
    previous.disabled = cursors.length === 1;
    next.disabled = nextCursor === null;
    pagination.hidden = previous.disabled && next.disabled;
  }

  async function loadBoard() {
    boardLoadController?.abort();
    const controller = new AbortController();
    boardLoadController = controller;
    const params = new URLSearchParams({ status: filter });
    if (cursors.at(-1) !== null) params.set('before', cursors.at(-1));
    message('');
    jobs.setAttribute('aria-busy', 'true');
    pagination.hidden = true;
    try {
      const board = await request(jobsPath + '?' + params, { signal: controller.signal });
      if (controller.signal.aborted) return;
      renderBoard(board);
      revealLinkedJob();
      updatePagination(board.next_cursor);
    } catch (error) {
      if (controller.signal.aborted) return;
      jobs.replaceChildren();
      message(error.message + ' Use Refresh to try again.', { tone: 'error' });
    } finally {
      if (!controller.signal.aborted) jobs.setAttribute('aria-busy', 'false');
    }
  }

  // With a job, the tab opens on the page that starts at that job, wherever it sits in the list.
  function selectFilter(selected, jobId = null) {
    filter = selected;
    cursors = jobId === null ? [null] : [null, jobId + 1];
    linkedJobId = jobId;
    for (const [key, control] of filterButtons) control.setAttribute('aria-pressed', key === filter);
    jobs.replaceChildren();
    return loadBoard();
  }

  function handleForm(dialog, save, afterSave) {
    const form = dialog.querySelector('form');
    const errorMessage = form.querySelector('.form-error');
    const submit = form.querySelector('[type=submit]');
    const cancel = form.querySelector('[data-close]');
    cancel.addEventListener('click', () => dialog.close());
    dialog.addEventListener('cancel', (event) => {
      if (submit.disabled) event.preventDefault();
    });
    dialog.addEventListener('close', () => message('', { target: errorMessage }));
    form.addEventListener('submit', async (event) => {
      event.preventDefault();
      submit.disabled = true;
      cancel.disabled = true;
      message('', { target: errorMessage });
      try {
        await save(new FormData(form));
        form.reset();
        dialog.close();
        await afterSave();
      } catch (error) {
        message(error.message, { tone: 'error', target: errorMessage });
      } finally {
        submit.disabled = false;
        cancel.disabled = false;
      }
    });
  }

  for (const { key, label } of filters) {
    const control = button(label, () => selectFilter(key));
    control.append(element('span', null, 'badge'));
    control.setAttribute('aria-pressed', key === filter);
    filterButtons.set(key, control);
    document.querySelector('#filters').append(control);
  }
  preparePostForm(postDialog.querySelector('form'));
  for (const control of viewButtons) control.addEventListener('click', () => selectView(control.dataset.view));
  selectView(localStorage.getItem(viewKey) === 'compact' ? 'compact' : 'cards');
  search.addEventListener('input', applySearch);
  document.querySelector('#refresh').addEventListener('click', () => loadBoard());
  document.querySelector('#new-job').addEventListener('click', () => postDialog.showModal());
  previous.addEventListener('click', () => {
    cursors.pop();
    loadBoard();
  });
  next.addEventListener('click', () => {
    cursors.push(nextCursor);
    loadBoard();
  });
  handleForm(postDialog, (data) => write(jobsPath, jobPayload(data)), () => selectFilter(openStatus));
  handleForm(claimDialog, async (data) => {
    const agent = { provider: data.get('provider'), model: data.get('model') };
    await write(jobsPath + '/' + pendingJob.id + '/claim', { ...agent, revision: pendingJob.revision });
    localStorage.setItem(agentKey, JSON.stringify(agent));
  }, () => afterClaim(pendingJob));
  handleForm(resultDialog, (data) => write(jobsPath + '/' + pendingJob.id + '/complete', {
    result: data.get('result'),
    revision: pendingJob.revision,
  }), () => selectFilter(doneStatus));

  async function openJobLink(jobId) {
    // A shared link can point at a job in any state, so read the job to find its tab.
    try {
      const job = await request(jobsPath + '/' + jobId);
      await selectFilter(job.status, job.id);
    } catch (error) {
      await loadBoard();
      message(error.message, { tone: 'error' });
    }
  }

  const hashJobId = Number(location.hash.match(/^#job-(\d+)$/)?.[1]);
  if (hashJobId) openJobLink(hashJobId);
  else loadBoard();
}

async function start() {
  try {
    jobForm = await request('api/job-form');
  } catch (error) {
    const notice = document.querySelector('#notice');
    notice.textContent = error.message + ' Reload the page to try again.';
    notice.classList.add('error');
    notice.hidden = false;
    return;
  }
  initializeBoard();
}

start();
