export const STAGES = {
  sandbox: ['Sandbox start', '#9b4029'],
  generation: ['Generation', '#006ba6'],
  reward: ['Reward', '#83529b'],
  admission: ['Batch admission', '#a05e00'],
  group_signal: ['Group signal', '#007f68'],
  trainer: ['Trainer', '#a13765'],
  unknown: ['Unknown stage', '#657282'],
  trained: ['Trained', '#166645'],
};
export const LOSS_STAGES = Object.keys(STAGES).slice(0, 6);
export const stageName = (stage) => STAGES[stage]?.[0];
export const lossReason = (key) => ({
  incomplete_rewards: 'Incomplete group rewards', no_disposition: 'Finelog disposition missing',
  ambiguous_eligibility: 'Training eligibility unclear', retry: 'Retry without a disposition',
  in_flight: 'Groups still in flight at capture', other_drop: 'Drop stage unrecorded',
  timeout_scope_missing: 'Timeout scope unrecorded', all_pass: 'All pass', all_fail: 'All fail',
  all_equal: 'All equal', generation_timeouts: 'Generation timeouts',
})[key] ?? (key == null ? 'Unrecorded' : key.replaceAll('_', ' '));
export const trendName = (key) => stageName(key) ?? lossReason(key);

const integer = new Intl.NumberFormat('en-US');
export const count = (number) => integer.format(number);
export const share = (part, total) => !total ? '—' : part && part / total < .001 ? '<0.1%' : (100 * part / total).toFixed(1) + '%';

const timeout = 'Compare the limit with elapsed P90, then check inference throughput and sandbox latency around the resume.';
const numeric = 'Open a matching rollout in Inspector and trace the flagged token or rejected update.';
const groupSize = 'Check which sibling rollouts failed and whether the group size matches the admission rule.';
const lengths = 'Check response budgets and the named sources’ completion lengths.';
const levers = {
  all_pass: 'Review the pass-rate curriculum for sources the policy already solves.',
  all_fail: 'Check task difficulty and grader results on the sources the policy fails.',
  all_equal: 'Check reward variance and grader outputs within these groups.',
  total_turn_timeout: timeout, model_turn_timeout: timeout, tool_turn_timeout: timeout, attempt_timeout: timeout,
  sandbox_error: 'Check the environment and image used by these sources.',
  sandbox_start_timeout: 'Check startup latency and the image for these sources.',
  stale: 'Check the staleness window and rollout throughput for these sources.',
  nonfinite: numeric, rejected_update: numeric,
  below_minimum_group_size: groupSize,
  duplicate_uid: 'Check prompt identity and retries for duplicate admissions.',
  dynamic_sampling: 'Check the reward and sampling rule that rejects these groups.',
  fully_masked: 'Check the loss masks and recorded trainer-to-rollout mismatch.',
  grader_error: 'Check grader errors and output parsing on the named sources.',
  grader_timeout: 'Compare grader runtime with its configured limit.',
  tool_error: 'Check the failing tool calls and the environment used by these sources.',
  model_error: 'Check the serving errors for the named sources.',
  cancelled: 'Check cancellation events around this run segment.',
  prompt_too_long: 'Compare prompt sizes for these sources with the configured context limit.',
  length: lengths, max_turns: lengths,
  repetition: 'Inspect repeated responses and the stopping rule for these sources.',
  repeat_stall: 'Inspect repeated tool calls and the stopping rule for these sources.',
};

export const leverFor = (reason) => levers[reason] ?? 'Inspect the recorded failures and their source mix.';
