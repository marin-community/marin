import { share } from './findingLabels.js';

export const GRAD_SPIKE_Z = 6;
const RECENT_STEPS = 8;
export const VERL_KL = 0.1;
export const VERL_ESS = 0.3;
const age = new Intl.NumberFormat('en-US', { maximumFractionDigits: 1 });
const klText = new Intl.NumberFormat('en-US', { maximumSignificantDigits: 3 });

export const GRAD_DEFINITION = `A gradient spike has robust z > ${GRAD_SPIKE_Z}. Spikes in the last ${RECENT_STEPS} optimizer steps and invalid gradients need attention.`;
export const POLICY_DEFINITION = `Token age is the difference in policy steps (mean of update means and run maximum). Latest pooled mismatch uses verl’s |KL| > ${VERL_KL} or ESS < ${VERL_ESS} references.`;

export function optimizerHealth(updates) {
  const spikes = updates.filter((row) => row.grad_norm_z > GRAD_SPIKE_Z);
  const lastSpike = spikes.at(-1)?.step;
  const scored = updates.some((row) => Number.isFinite(row.grad_norm_z));
  const invalid = updates.findLast((row) => typeof row.raw_grad_norm === 'string');
  const clip = updates.findLast((row) => row.grad_clip_threshold != null || row.grad_clipped != null);
  const clipping = clip?.grad_clip_threshold != null || clip?.grad_clipped === true ? 'clipping on'
    : clip?.grad_clipped === false ? 'clipping off' : 'clipping unrecorded';
  const level = invalid || (lastSpike != null && updates.at(-1).step - lastSpike < RECENT_STEPS) ? 'act'
    : lastSpike != null ? 'watch' : scored ? 'ok' : 'unknown';
  return {
    value: lastSpike != null ? `${spikes.length} gradient spike${spikes.length === 1 ? '' : 's'} · last at step ${lastSpike}`
      : invalid ? `Invalid gradient at step ${invalid.step}` : scored ? 'No gradient spikes' : 'Gradient scores unrecorded',
    details: lastSpike != null && invalid ? [clipping, `Invalid gradient at step ${invalid.step}`] : [clipping],
    level,
  };
}

export function policyHealth({ token_age_mean: mean, token_age_max: max, kl_k1: kl, ess_fraction: ess }) {
  const hasKl = Number.isFinite(kl);
  const hasEss = Number.isFinite(ess);
  const outside = (hasKl && Math.abs(kl) > VERL_KL) || (hasEss && ess < VERL_ESS);
  const ageText = Number.isFinite(mean) || Number.isFinite(max)
    ? `Age ${Number.isFinite(mean) ? age.format(mean) : '—'} mean · ${Number.isFinite(max) ? age.format(max) : '—'} max`
    : 'Token age unrecorded';
  return {
    value: ageText,
    details: [
      `KL ${hasKl ? klText.format(kl) : '—'} · ESS ${hasEss ? share(ess, 1) : '—'}`,
      outside ? 'Outside verl guide' : hasKl && hasEss ? 'Within verl guide' : 'Incomplete mismatch records',
    ],
    level: outside ? 'act' : hasKl && hasEss ? 'ok' : 'unknown',
  };
}
