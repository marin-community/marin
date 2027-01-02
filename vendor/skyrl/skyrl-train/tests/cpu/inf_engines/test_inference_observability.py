from skyrl_train.inference_engines.vllm.stats import (
    InferenceStatsSnapshot,
    VLLMCumulativeStats,
    VLLMCurrentStats,
    VLLMEngineStatsSnapshot,
    VLLMIntervalStats,
)
from skyrl_train.inference_observability import trainer_metrics


def test_engine_activity_weights_observed_intervals_and_skips_missing_samples():
    def snapshot(*counts: tuple[int, int]) -> InferenceStatsSnapshot:
        return InferenceStatsSnapshot(
            tuple(
                VLLMEngineStatsSnapshot(
                    engine_id=str(index),
                    timestamp=1,
                    current=VLLMCurrentStats(),
                    cumulative=VLLMCumulativeStats(),
                    interval=VLLMIntervalStats(active_samples=active, samples=total),
                )
                for index, (active, total) in enumerate(counts)
            )
        )

    assert trainer_metrics(snapshot((1, 1), (0, 3)))["vllm/active_sample_fraction"] == 0.25
    assert trainer_metrics(snapshot((0, 4)))["vllm/active_sample_fraction"] == 0.0
    assert "vllm/active_sample_fraction" not in trainer_metrics(snapshot((0, 0)))
