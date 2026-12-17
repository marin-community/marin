export const STAGES = {
  sandbox: ['Sandbox start', '#9b4029'],
  generation: ['Generation', '#006ba6'],
  reward: ['Reward', '#83529b'],
  admission: ['Batch admission', '#a05e00'],
  group_signal: ['No learning signal', '#7651a7'],
  trainer: ['Trainer', '#a13765'],
  unknown: ['Missing records', '#657282'],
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
export function groupLabel(name) {
  if (name == null) return 'Missing records';
  if (name.startsWith('hf://datasets/')) {
    const [, repository] = name.slice('hf://datasets/'.length).split('/');
    const [source, revision] = (repository ?? name).split('@');
    return revision ? `${source} @${revision.slice(0, 8)}` : source;
  }
  return name.split('/').at(-1);
}
export const compactCount = new Intl.NumberFormat('en-US', { notation: 'compact', maximumFractionDigits: 1 });

const integer = new Intl.NumberFormat('en-US');
export const count = (number) => integer.format(number);
export const share = (part, total) => !total ? '—' : part > 0 && part / total < .001 ? '<0.1%' : Number((100 * part / total).toFixed(1)) + '%';

export function largestExcess(candidates, limit = 2) {
  return candidates.filter(({ total, fraction, baseline }) => total >= 500 && (fraction - baseline) * total >= 5)
    .sort((a, b) => (b.fraction - b.baseline) * b.total - (a.fraction - a.baseline) * a.total)
    .slice(0, limit);
}
