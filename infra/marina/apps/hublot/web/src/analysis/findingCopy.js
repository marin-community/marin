import { count, share } from './findingLabels.js';

const COPY = {
  all_pass: ['passed along with their whole group, leaving no reward differences for training', 'Filter or down-weight prompts the model already solves.'],
  all_fail: ['failed along with their whole group, leaving no reward differences for training', 'Check task difficulty and grade a sample by hand.'],
  all_equal: ['received the same score as every other attempt in their group, leaving no differences to learn from', 'Check whether the grader gives the same score to different answers.'],
  total_turn_timeout: ['ran out of time across the conversation before reaching training', 'Check inference and sandbox speeds around resumes.'],
  model_turn_timeout: ['waited too long for one model response and never reached training', 'Check inference queue and response latency.'],
  tool_turn_timeout: ['waited too long for a tool call and never reached training', 'Inspect the slow tool calls and their sandbox logs.'],
  attempt_timeout: ['ran out of time for the whole attempt and never reached training', 'Separate setup, generation and grading times to find the slow stage.'],
  sandbox_start_timeout: ['waited too long for a sandbox to start and never reached training', 'Check image pulls and sandbox startup.'],
  grader_timeout: ['waited too long for grading and could not enter training', 'Inspect the slow grader runs and their logs.'],
  sandbox_error: ['failed to start their sandbox and never reached training', 'Check the first sandbox error and the image used.'],
  stale: ['were generated with an older model version and were rejected by the trainer', 'Check rollout queue time and the allowed version gap.'],
  nonfinite: ['had invalid numeric values during training and were rejected', 'Open a rollout and inspect the flagged token’s values.'],
  rejected_update: ['were rejected during a training update with invalid numeric values', 'Inspect the rejected update and its gradients.'],
  below_minimum_group_size: ['were in groups with too few usable attempts to train on', 'Check which attempts in the same group failed and review the minimum group size.'],
  duplicate_uid: ['repeated an attempt ID the trainer had already seen and were rejected', 'Check prompt IDs and how retries reuse them.'],
  dynamic_sampling: ['were skipped by the rule that selects groups for training', 'Check the skipped groups’ rewards against the selection rule.'],
  fully_masked: ['had every token excluded from the training loss', 'Inspect the loss mask and trainer-to-sampler probability differences.'],
  grader_error: ['hit a grader error and never reached training', 'Read the first grader error and check its expected output.'],
  tool_error: ['hit a tool error and never reached training', 'Inspect the failed tool call and its sandbox logs.'],
  model_error: ['hit a model serving error and never reached training', 'Check inference errors during these attempts.'],
  cancelled: ['were cancelled before they could train', 'Compare cancellation times with shutdowns and resume boundaries.'],
  prompt_too_long: ['had prompts that exceeded the input size limit and were dropped', 'Compare prompt sizes with the configured context window.'],
  length: ['hit the response length limit and were dropped', 'Check whether typical answers fit the response budget.'],
  max_turns: ['hit the allowed number of turns and were dropped', 'Inspect why the task needed more turns before adjusting the cap.'],
  repetition: ['repeated their output and were dropped', 'Read the repeated responses and check the stopping rule.'],
  repeat_stall: ['were dropped after getting stuck repeating actions', 'Inspect repeated tool calls and their results.'],
};

const compact = new Intl.NumberFormat('en-US', { notation: 'compact', maximumFractionDigits: 1 });
const round = new Intl.NumberFormat('en-US', { maximumFractionDigits: 1 });
const rate = (value) => share(value, 1);

function timingCopy(evidence) {
  const { limits = [], deadline_p90: deadline, attempt_p90: attempt } = evidence;
  const limit = limits.length ? count(limits[0]) + (limits.length > 1 ? `–${count(limits.at(-1))}` : '') + ' s' : null;
  if (deadline != null) return `${limit ? `Recorded limit ${limit}. ` : ''}Deadline P90 ${count(Math.round(deadline))} s.`;
  if (attempt != null) return `${limit ? `Recorded limit ${limit}. ` : ''}Whole-attempt P90 ${count(Math.round(attempt))} s. Measure deadline time.`;
  return limit ? `Record elapsed time against the ${limit} limit.` : 'Record the limit and elapsed time.';
}

export function changeSinceResume({ before, after }, resume) {
  if (before == null || after == null || resume == null || rate(before) === rate(after)) return '';
  if (before > 0 && after / before >= 1.5) return `${round.format(after / before)}× higher after resume ${resume}`;
  return `${after > before ? 'Rose' : 'Fell'} from ${rate(before)} to ${rate(after)} after resume ${resume}`;
}

export function cardCopy(issue, { total, generatedTokens, metric, resume, window, sourceLabel }) {
  const { reason, rollouts, tokens, token_count: tokenCount, seconds, sources, trend, decision = {} } = issue;
  const [event, action] = COPY[reason] ?? ['were lost before the trainer could use them', 'Inspect the recorded failures.'];
  const named = sources.filter(({ name }) => name != null).slice(0, 2);
  const namedRate = ({ name, rollouts: lost, generated }) => `${sourceLabel(name)} (${share(lost, generated)})`;
  const happened = `${count(rollouts)} rollouts${metric === 'rollouts' ? '' : ` (${share(rollouts, total)})`} ${event}.`;
  const cost = metric === 'rollouts' ? `${share(rollouts, total)} of generated rollouts.`
    : metric === 'seconds' ? seconds == null ? 'Rollout time unrecorded.' : `${compact.format(seconds / 3600)} recorded rollout hours.`
    : tokenCount ? `${compact.format(tokens)} recorded response tokens (${share(tokens, generatedTokens)} of generation).` : 'Response token cost unrecorded.';
  const shift = changeSinceResume(trend, resume);
  const matters = cost + (shift ? ` ${shift}.` : trend.recent > 0 ? ` ${rate(trend.recent)} in the last ${window} steps.` : '');
  let next = named.length ? `${share(named[0].rollouts, named[0].generated)} affected in ${sourceLabel(named[0].name)}. ${action}` : action;
  if (reason === 'all_pass' && named.length) next = `Filter or down-weight prompts already solved in ${named.map(namedRate).join(' and ')}.`;
  if (reason.endsWith('_timeout')) {
    const timing = timingCopy(decision);
    const context = named.length ? `${namedRate(named[0])} timed out. ` : '';
    next = `${context}${timing} ${action}`;
  }
  if (reason === 'stale' && decision.rejection_p90 != null) {
    next = `${named.length ? `${namedRate(named[0])} rejected. ` : ''}9 in 10 were logged within ${round.format(decision.rejection_p90)} updates of sampling. Check queue time and the configured version gap.`;
  }
  if (reason === 'below_minimum_group_size' && decision.median_group_size != null) {
    next = `${named.length ? `${namedRate(named[0])} rejected. ` : ''}Median recorded group size ${round.format(decision.median_group_size)}. Check sibling failures and the admission minimum.`;
  }
  return { happened, matters, next };
}

export function verdictContext(issue, resume) {
  const { trend, verdict } = issue;
  if (verdict.reference === 'length') return `${rate(verdict.rate)} length stops`;
  if (verdict.median == null) return 'limited records';
  if (verdict.level === 'ok') return 'below alerts';
  const shift = changeSinceResume(trend, resume);
  return trend.after > trend.before && shift && shift.length < 29 ? shift : `${rate(trend.recent)} lately`;
}
