# Hero training loss-spike alert

`TrainingLossSpike` is a critical Grafana alert for active Iris hero roots. It posts one Slack message per logical run. It uses the same `notification=hero-run` route as [`TrainingProgressStalled`](training-stall-alert-contract.md). The alert does not kick, restart, or configure a job. An operator decides whether to continue training or resume from an earlier checkpoint.

It pages because a hero run diverging unwatched costs more than a false page does, and a silence answers a false page. Expect benign firings at mixture stage boundaries; silence the run for that window rather than widening the band for every run.

Enrollment uses the [`TrainingProgressStalled`](training-stall-alert-contract.md) contract. A root matches `/marin/hero-%-coord` or `/marin/hero-%-coord-%`. The two rules share one `iris.task_state` query in each bridge cache interval.

## What fires it

The bridge reads `train_loss` from `levanter.metrics` for the enrolled run IDs over one bounded hour and reduces it, in SQL, to two windows per run: a baseline covering `[now-60m, now-5m)` and a recent window covering the last five minutes.

With at least 20 baseline samples and 5 recent samples, the run alerts when either condition holds:

- The lowest `train_loss` in the recent window exceeds `mean(baseline) + max(0.05, 6 * stddev(baseline))`. The baseline mean must be finite. A missing or non-finite standard deviation counts as zero. Labeled `spiking`.
- The mean or maximum loss in the recent window is NaN or infinite. Labeled `not_finite`.

The alert uses the same sigma factor as Levanter's default `SkipStepConfig`. The optimizer applies that factor to its own step history. The alert always uses its configured time windows and a minimum rise of 0.05.

Reducing the recent window to its floor is the load-bearing choice. A single excursion, which skip-step already handles by discarding the step, raises the window's peak and its mean and leaves its minimum where it was. A level that shifts up and stays raises all three. The alert is therefore quiet for transients and fires for sustained divergence, at the cost of staying quiet for a loss that oscillates in and out of the band.

The baseline is the run's own trailing history, so the band moves with training. Early in a run, loss falls quickly and its trailing standard deviation is wide, which is when a lone excursion means least. Late in a run the band tightens and a smaller persistent rise clears it.

A run reports `warming_up` if it has too few samples, or if the spike comparison lacks a recent minimum or a finite baseline mean. It reports `healthy` when the comparison succeeds without a spike. Both are zero-valued rows, which resolves a firing instance. With no eligible roots the bridge returns an explicit zero-valued `fleet` row. A retryable Finelog query failure also returns a non-firing row; `FinelogFleetUnhealthy` reports the shared query-path failure. Grafana's `noDataState: Alerting` and `execErrState: Alerting` cover empty and invalid bridge responses.

`spiking` and `not_finite` are separate alert instances. The route groups by logical run. Thus, retries and reason changes use one notification group.

## When it fires

1. Open the [Training run dashboard](https://grafana.oa.dev/d/marin-training) and select the run in the alert. **Training loss by step** shows the continuous curve. **Training loss by attempt** shows restart gaps. **Loss spikes and skipped steps** compares the peak, rejection threshold, and skipped-step count.
2. Separate a data cause from a numerical one. A mixture stage boundary, a resumed run reading a different config, or a checkpoint restore all shift the level legitimately, and the run progress and optimizer panels date the change. A gradient norm climbing into the spike points at the optimizer.
3. If the run uses skip-step, compare the loss peak and rejection threshold with the skipped-step count. The count records updates the optimizer rejected.
4. Decide whether to resume from the last checkpoint before the rise. See [manage-hero-run](https://github.com/marin-community/marin/blob/main/.agents/skills/manage-hero-run/SKILL.md) for recovery.

Compute the current baseline and recent windows for the alert's cluster and run ID:

```sql
WITH samples AS (
  SELECT
    value,
    timestamp_ms,
    CAST(EXTRACT(EPOCH FROM now() - INTERVAL '5 minutes') * 1000 AS BIGINT) AS recent_start
  FROM "levanter.metrics"
  WHERE name = 'train_loss'
    AND run_id = '<hero-run-id>'
    AND COALESCE(NULLIF(cluster, ''), 'unknown') = '<cluster>'
    AND timestamp_ms >= CAST(EXTRACT(EPOCH FROM now() - INTERVAL '60 minutes') * 1000 AS BIGINT)
    AND timestamp_ms < CAST(EXTRACT(EPOCH FROM now()) * 1000 AS BIGINT)
)
SELECT
  SUM(CASE WHEN timestamp_ms < recent_start THEN 1 ELSE 0 END) AS baseline_samples,
  AVG(CASE WHEN timestamp_ms < recent_start THEN value END) AS baseline_mean,
  STDDEV(CASE WHEN timestamp_ms < recent_start THEN value END) AS baseline_stddev,
  SUM(CASE WHEN timestamp_ms >= recent_start THEN 1 ELSE 0 END) AS recent_samples,
  AVG(CASE WHEN timestamp_ms >= recent_start THEN value END) AS recent_mean,
  MIN(CASE WHEN timestamp_ms >= recent_start THEN value END) AS recent_floor,
  MAX(CASE WHEN timestamp_ms >= recent_start THEN value END) AS recent_peak
FROM samples;
```

Retries keep the same run ID, so these windows can include samples from multiple attempts within the hour.

## Tuning

Changing an alert threshold or window takes a redeploy of the Grafana service. The windows, sigma
factor, absolute floor, and sample minimums are [constants at the top of `loss_spikes.py`](https://github.com/marin-community/marin/blob/main/infra/grafana/src/loss_spikes.py).

A benign firing that repeats across runs, rather than at one run's stage boundary, is the case for changing a constant. One run's boundary is a case for silencing that run.
