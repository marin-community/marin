function initializeBoard() {
  const jobs = document.querySelector('#jobs');
  const notice = document.querySelector('#notice');
  const pagination = document.querySelector('#pagination');
  const previous = document.querySelector('#previous');
  const next = document.querySelector('#next');
  const refresh = document.querySelector('#refresh');
  const postDialog = document.querySelector('#post-dialog');
  const resultDialog = document.querySelector('#result-dialog');
  const dates = new Intl.DateTimeFormat(undefined, { dateStyle: 'medium' });
  const filterOptions = {
    open: ['Open', 'No open jobs. Post a job to get started.'],
    mine: ['My claims', 'You have no active claims.'],
    claimed: ['In progress', 'No jobs are in progress.'],
    done: ['Completed', 'No jobs have been completed.'],
  };
  const jobsPath = 'api/jobs';
  const filterButtons = new Map();

  let filter = 'open';
  let cursors = [null];
  let nextCursor = null;
  let boardRequest;
  let completingJob;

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

  function message(text, error = false, target = notice) {
    target.textContent = text;
    target.hidden = !text;
    target.classList.toggle('error', error);
  }

  async function request(path, options) {
    const response = await fetch(new URL(path, document.baseURI), options);
    if (response.ok) return response.json();
    const fallback = 'Marina could not load that request.';
    if (!response.headers.get('content-type')?.includes('application/json')) throw new Error(fallback);
    const body = await response.json();
    if (typeof body.detail === 'string') throw new Error(body.detail);
    if (response.status === 422 && body.detail?.[0]?.msg) throw new Error(body.detail[0].msg);
    throw new Error(fallback);
  }

  function write(path, data) {
    return request(path, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json', 'X-Agent-Jobs': '1' },
      body: JSON.stringify(data),
    });
  }

  async function changeJob(job, action, control) {
    control.disabled = true;
    try {
      await write(jobsPath + '/' + job.id + '/' + action, { revision: job.revision });
      if (action === 'claim') {
        await selectFilter('mine');
        document.querySelector('#job-' + job.id)?.setAttribute('open', '');
        if (!notice.classList.contains('error')) {
          message('Job claimed. Copy the brief to start work in your agent session.');
        }
      } else {
        await loadBoard();
        if (!notice.classList.contains('error')) message('Job returned to the open queue.');
      }
    } catch (error) {
      message(error.message, true);
    } finally {
      control.disabled = false;
    }
  }

  function jobText(content) {
    const paragraph = element('p', null, 'job-text');
    const parts = content.split(/(https?:\/\/[^\s<>]+)/g);
    for (const [index, part] of parts.entries()) {
      if (index % 2) {
        const url = part.replace(/[.,;!?)\]]+$/, '');
        const link = element('a', url);
        link.href = url;
        link.target = '_blank';
        link.rel = 'noopener noreferrer';
        paragraph.append(link, part.slice(url.length));
      } else {
        paragraph.append(part);
      }
    }
    return paragraph;
  }

  function renderJob(job, viewer) {
    const card = element('details', null, 'job');
    card.id = 'job-' + job.id;
    const summary = element('summary');
    summary.append(element('strong', job.title));
    const posted = 'Posted by ' + job.poster + ' · ' + dates.format(new Date(job.created_at));
    const assigned = job.claimant ? ' · Claimed by ' + job.claimant : '';
    summary.append(element('span', posted + assigned, 'meta'));
    card.append(summary);
    card.append(element('h3', 'Job brief'), jobText(job.brief));
    if (job.result) {
      card.append(element('h3', 'Result'), jobText(job.result));
    }

    const actions = element('div', null, 'actions');
    if (job.status === 'open') {
      actions.append(button('Claim job', (control) => changeJob(job, 'claim', control), 'primary'));
    }
    if (job.status === 'claimed' && job.claimant === viewer) {
      actions.append(button('Complete job', () => openResultDialog(job), 'primary'));
      actions.append(button('Release claim', (control) => changeJob(job, 'release', control)));
    }
    actions.append(button('Copy brief', () => copyBrief(job.brief)));
    card.append(actions);
    return card;
  }

  function openResultDialog(job) {
    completingJob = job;
    document.querySelector('#result-job').textContent = job.title;
    resultDialog.showModal();
  }

  async function copyBrief(brief) {
    try {
      await navigator.clipboard.writeText(brief);
      message('Job brief copied.');
    } catch {
      message('Clipboard access failed. You can select the brief and copy it.', true);
    }
  }

  async function loadBoard() {
    boardRequest?.abort();
    const controller = new AbortController();
    boardRequest = controller;
    const params = new URLSearchParams({ status: filter });
    if (cursors.at(-1) !== null) params.set('before', cursors.at(-1));
    message('');
    jobs.setAttribute('aria-busy', 'true');
    pagination.hidden = true;
    try {
      const board = await request(jobsPath + '?' + params, { signal: controller.signal });
      if (controller.signal.aborted) return;
      document.querySelector('#viewer').textContent = board.viewer;
      const cards = board.jobs.map((job) => renderJob(job, board.viewer));
      jobs.replaceChildren(...(cards.length ? cards : [
        element('p', cursors.length > 1 ? 'No more jobs on this page.' : filterOptions[filter][1], 'empty'),
      ]));
      nextCursor = board.next_cursor;
      previous.disabled = cursors.length === 1;
      next.disabled = nextCursor === null;
      pagination.hidden = previous.disabled && next.disabled;
    } catch (error) {
      if (controller.signal.aborted) return;
      jobs.replaceChildren();
      message(error.message + ' Use Refresh to try again.', true);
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

  function handleForm(dialog, save, filterAfterSave) {
    const form = dialog.querySelector('form');
    const errorMessage = form.querySelector('.form-error');
    const submit = form.querySelector('[type=submit]');
    const cancel = form.querySelector('[data-close]');
    cancel.addEventListener('click', () => dialog.close());
    dialog.addEventListener('cancel', (event) => {
      if (submit.disabled) event.preventDefault();
    });
    dialog.addEventListener('close', () => message('', false, errorMessage));
    form.addEventListener('submit', async (event) => {
      event.preventDefault();
      submit.disabled = true;
      cancel.disabled = true;
      message('', false, errorMessage);
      try {
        await save(Object.fromEntries(new FormData(form)));
        form.reset();
        dialog.close();
        await selectFilter(filterAfterSave);
      } catch (error) {
        message(error.message, true, errorMessage);
      } finally {
        submit.disabled = false;
        cancel.disabled = false;
      }
    });
  }

  for (const [key, [label]] of Object.entries(filterOptions)) {
    const control = button(label, () => selectFilter(key));
    control.setAttribute('aria-pressed', key === filter);
    filterButtons.set(key, control);
    refresh.before(control);
  }
  refresh.addEventListener('click', () => loadBoard());
  document.querySelector('#new-job').addEventListener('click', () => postDialog.showModal());
  previous.addEventListener('click', () => {
    cursors.pop();
    loadBoard();
  });
  next.addEventListener('click', () => {
    cursors.push(nextCursor);
    loadBoard();
  });
  handleForm(postDialog, (data) => write(jobsPath, data), 'open');
  handleForm(resultDialog, (data) => write(jobsPath + '/' + completingJob.id + '/complete', {
    ...data,
    revision: completingJob.revision,
  }), 'done');

  loadBoard();
}

initializeBoard();
