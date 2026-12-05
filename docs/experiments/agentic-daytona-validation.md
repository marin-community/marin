# Agentic Daytona validation

A capped Terminal-Bench 2 smoke test validated the evaluation launcher, Iris
capability URL, Daytona and evaldash integration after the fixes in
[PR #7575](https://github.com/marin-community/marin/pull/7575). The changes
materialized pinned Hugging Face task repositories, registered the serving
endpoint with link access, and used a run-local sample filename.

## Final validation

Run `20260724-004403-qwen3-0.6b-tb2-lite-8f6f` completed successfully on commit
`954f7cd8798f4a2be75b872828300bc0b186bdfc`. The group launcher served `qwen3-0.6b`
on a `v5litepod-4`, registered `/serve/inference-6f9ecea3` with link access, and minted a scoped
capability URL. Both Daytona trials made repeated model requests through that URL with HTTP 200
responses.

Harbor ran two Terminal-Bench 2 tasks, `adaptive-rejection-sampler` and `bn-fit-modify`. The
0.6-billion-parameter smoke model solved neither task, so the recorded accuracy and mean reward are
both 0.0. This validation measures plumbing rather than model quality: both trial directories,
verifier outputs, and normalized trajectories were uploaded, and the launcher wrote a successful
`EvalRunRecord`.

The run's `samples_harbor.parquet` contains two schema-v2 rows. Both have `kind=agentic`,
`Grading(method="harbor:verifier")`, and trajectory URIs for the corresponding task. Evaldash indexes
the run at
`https://evaldash.oa.dev/runs/20260724-004403-qwen3-0.6b-tb2-lite-8f6f`.

