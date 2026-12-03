"""Metric names shared by training and offline analysis."""

from rolloutengine.models import TASK_TIMING_KEYS as TASK_TIMING_KEYS

ROLLOUT_FAILURE_FRACTION_METRIC = "generate/failed_trajectory_fraction"
ENVIRONMENT_METRIC_PREFIX = "environment/"
GENERATE_OUTCOME_METRIC_PREFIX = "generate/outcome/"
EVAL_OUTCOME_METRIC_PREFIX = "eval/all/outcome/"
IDENTITY_AWARE_REWARD_METRIC_PREFIX = "generate/reward_shaping/identity_aware"
LOOP_JUDGE_METRIC_PREFIX = "generate/loop_judge/"
TASK_ROLLOUT_METRIC_PREFIX = "generate/task_rollout/"
# Masked-timeout counts and their ratio: the counts sum across batches, and
# the fraction is recomputed from them after aggregation. Emitting the counts
# and the fraction under the same prefix keeps them discoverable together.
MASKED_TIMEOUTS_METRIC = f"{TASK_ROLLOUT_METRIC_PREFIX}masked_timeouts"
TIMEOUTS_METRIC = f"{TASK_ROLLOUT_METRIC_PREFIX}timeouts"
MASKED_TIMEOUT_FRACTION_METRIC = f"{TASK_ROLLOUT_METRIC_PREFIX}masked_timeout_fraction"
TIS_ALIGNED_TOKENS_METRIC = "generate/tis/aligned_tokens"
TIS_METRIC_PREFIX = TIS_ALIGNED_TOKENS_METRIC.removesuffix("aligned_tokens")
TIS_EXACT_MATCH_FRACTION_METRIC = "generate/tis/exact_match_fraction"
TIS_UNALIGNED_FRACTION_METRIC = "generate/tis/unaligned_fraction"
TIS_ALIGNMENT_FAIL_COUNT_METRIC = "generate/tis/alignment_fail_count"
TIS_ALIGNMENT_ALERT_METRIC = "generate/tis/alignment_alert"
TIS_TITO_FULL_ATTEMPTS_METRIC = "generate/tis/tito_full/attempts"
TIS_TITO_FULL_SUCCESS_FRACTION_METRIC = "generate/tis/tito_full/success_fraction"
TIS_TITO_FULL_DECLINE_COUNT_METRIC = "generate/tis/tito_full/decline_count"
TIS_TITO_FULL_DECLINE_METRIC_PREFIX = "generate/tis/tito_full/decline/"

CORRECTION_WEIGHT_MEAN_METRIC = "policy/correction/weight_mean"
CORRECTION_TRUNCATED_FRACTION_METRIC = "policy/correction/truncated_fraction"
CORRECTION_MASKED_FRACTION_METRIC = "policy/correction/masked_fraction"

PROMPTS_DROPPED_TOO_LONG_METRIC = "generate/prompts_dropped_too_long"
