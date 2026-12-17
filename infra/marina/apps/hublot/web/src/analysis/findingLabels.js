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
