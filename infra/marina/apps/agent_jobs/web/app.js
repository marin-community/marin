const jsonMediaType = 'application/json';
const openStatus = 'open';
const viewKey = 'request-for-tokens:view';
const agentKey = 'request-for-tokens:agent';
// Shared links use the stable address, which redirects to the current revision and keeps the #job-ID.
const boardUrl = new URL('.', document.baseURI).href.replace(/v\/\d+\/$/, '');
// Order matters: a job's size is drawn as this many coins.
const sizes = [
  ['small', 'Small', 'under 1M tokens'],
  ['medium', 'Medium', '1M to 10M tokens'],
  ['large', 'Large', '10M to 100M tokens'],
  ['huge', 'Huge', 'over 100M tokens'],
];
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

function sizeLabel(size) {
  const [, label, range] = sizes.find(([key]) => key === size);
  return label + ', ' + range;
}

function coins(size) {
  const count = sizes.findIndex(([key]) => key === size) + 1;
  const row = element('span', null, 'coins');
  row.title = sizeLabel(size);
  row.setAttribute('role', 'img');
  row.setAttribute('aria-label', 'Size: ' + sizeLabel(size));
  for (const [index] of sizes.entries()) row.append(element('i', null, index < count ? 'coin' : 'coin slot'));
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
  const filterOptions = {
    [openStatus]: ['Open', 'No open jobs. Post a job to get started.'],
    mine: ['My claims', 'You have no active claims.'],
    claimed: ['In progress', 'No jobs are in progress.'],
    done: ['Completed', 'No jobs have been completed.'],
  };
  const jobsPath = 'api/jobs';
  const filterButtons = new Map();
  const viewButtons = document.querySelectorAll('[data-view]');

  let filter = openStatus;
  let cursors = [null];
  let nextCursor = null;
  let boardLoadController;
  let pendingJob;
  let linkedJobId = Number(location.hash.match(/^#job-(\d+)$/)?.[1]) || null;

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
    linkedJobId = job.id;
    await selectFilter('mine');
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
    meta.append(element('span', job.poster, 'poster'), element('time', dates.format(new Date(job.created_at))));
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
    if (job.status === openStatus) {
      actions.append(button('Claim job', (control) => startClaim(job, control), 'primary'));
    }
    if (job.status === 'claimed' && job.claimant === viewer) {
      actions.append(button('Complete job', () => openResultDialog(job), 'primary'));
      actions.append(button('Release claim', (control) => changeJob(job, 'release', control)));
    }
    actions.append(button('Copy agent prompt', () => copy(agentPrompt(job), 'Agent prompt copied.')));
    actions.append(button('Copy link', () => copy(boardUrl + '#job-' + job.id, 'Link copied.')));
    body.append(actions);
    card.append(body);
    card.dataset.search = [job.title, job.brief, job.poster, job.claimant, job.issue_url].join('\n').toLowerCase();
    return card;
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
    till.replaceChildren();
    for (const [key, label] of [[openStatus, 'Open'], ['claimed', 'In progress'], ['done', 'Completed']]) {
      const pile = element('div', null, 'pile');
      const stack = element('dd', null, 'stack');
      stack.setAttribute('aria-hidden', 'true');
      const height = Math.min(counts[key], tillStackLimit);
      for (let index = 0; index < height; index += 1) {
        const coin = element('i', null, animate ? 'drop' : null);
        // A fixed zigzag makes the pile look hand-stacked without changing between loads.
        coin.style.setProperty('--shift', ((index * 5) % 7) - 3 + 'px');
        coin.style.animationDelay = index * 45 + 'ms';
        stack.append(coin);
      }
      pile.append(stack, element('dd', String(counts[key]), 'count'), element('dt', label));
      till.append(pile);
    }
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
      document.querySelector('#viewer').textContent = board.viewer;
      renderTill(board.counts);
      const cards = board.jobs.map((job) => renderJob(job, board.viewer));
      jobs.replaceChildren(...(cards.length ? cards : [
        element('p', cursors.length > 1 ? 'No more jobs on this page.' : filterOptions[filter][1], 'empty'),
      ]));
      applySearch();
      const linked = linkedJobId && document.querySelector('#job-' + linkedJobId);
      if (linkedJobId && !linked && cursors.length === 1) {
        // The linked job is older than the first page, so start a page at it.
        cursors.push(linkedJobId + 1);
        return loadBoard();
      }
      if (linked) {
        linked.hidden = false;
        linked.open = true;
        linked.scrollIntoView({ block: 'nearest' });
      }
      linkedJobId = null;
      nextCursor = board.next_cursor;
      previous.disabled = cursors.length === 1;
      next.disabled = nextCursor === null;
      pagination.hidden = previous.disabled && next.disabled;
    } catch (error) {
      if (controller.signal.aborted) return;
      jobs.replaceChildren();
      message(error.message + ' Use Refresh to try again.', { tone: 'error' });
    } finally {
      if (!controller.signal.aborted) jobs.setAttribute('aria-busy', 'false');
    }
  }

  function selectFilter(selected) {
    filter = selected;
    cursors = [null];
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

  function postedJob(data) {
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

  for (const [key, [label]] of Object.entries(filterOptions)) {
    const control = button(label, () => selectFilter(key));
    control.append(element('span', null, 'badge'));
    control.setAttribute('aria-pressed', key === filter);
    filterButtons.set(key, control);
    document.querySelector('#filters').append(control);
  }
  for (const [key, label, range] of sizes) {
    const option = element('label', null, 'size-option');
    const input = element('input');
    input.type = 'radio';
    input.name = 'size';
    input.value = key;
    input.defaultChecked = key === 'medium';
    option.append(input, coins(key), element('span', label), element('small', range));
    document.querySelector('#size-options').append(option);
  }
  for (const provider of commonProviders) {
    const option = element('label', null, 'check');
    const input = element('input');
    input.type = 'checkbox';
    input.name = 'excluded_providers';
    input.value = provider;
    option.append(input, provider);
    document.querySelector('#provider-options').append(option);
    document.querySelector('#provider-list').append(Object.assign(element('option'), { value: provider }));
  }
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
  handleForm(postDialog, (data) => write(jobsPath, postedJob(data)), () => selectFilter(openStatus));
  handleForm(claimDialog, async (data) => {
    const agent = { provider: data.get('provider'), model: data.get('model') };
    await write(jobsPath + '/' + pendingJob.id + '/claim', { ...agent, revision: pendingJob.revision });
    localStorage.setItem(agentKey, JSON.stringify(agent));
  }, () => afterClaim(pendingJob));
  handleForm(resultDialog, (data) => write(jobsPath + '/' + pendingJob.id + '/complete', {
    result: data.get('result'),
    revision: pendingJob.revision,
  }), () => selectFilter('done'));

  async function openLinkedJob() {
    // A shared link can point at a job in any state, so find its tab first.
    try {
      const job = await request(jobsPath + '/' + linkedJobId);
      await selectFilter(job.status);
    } catch (error) {
      linkedJobId = null;
      await loadBoard();
      message(error.message, { tone: 'error' });
    }
  }

  if (linkedJobId) openLinkedJob();
  else loadBoard();
}

initializeBoard();
