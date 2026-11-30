# Iris job tags

Tag every root Iris job with `--tracking-category` and `--description`, and
with `--tracking-gh-issue` when the job is for a GitHub issue (SDK: `IrisClient.submit(tags=job_pb2.JobTags(...))`). The tags go to Finelog
`iris.controller_db__job_config.tags` and are kept permanently: never put credentials
or sensitive content in them.

## Category

The kind of work, from a fixed list; `iris job run` and the controller refuse
any other value. On a root job it is what the whole job tree is for. A child job
that sets no category takes its parent's.

- `pre-training`: base or MoE language-model training.
- `sft`: supervised and preference fine-tuning (SFT, DPO).
- `rl`: reinforcement learning runs.
- `evaluation`: benchmark and eval runs, and the harness or scoring job itself.
- `data-processing`: download, normalization, dedup, decontamination,
  tokenization and synthetic data pipelines.
- `inference`: inference servers and their workers; on a root job, a standing
  service.
- `training`: a training job under a pre-training or SFT root.
- `testing`: canaries, ferries, CI and smoke runs.
- `development`: dev sessions, interactive and one-off engineering runs, ad hoc
  benchmarks.
- `infrastructure`: platform services, dashboards and maintenance jobs.

A canary or ferry that runs an evaluation is `testing` at the root; the
evaluation job under it is `evaluation`.

## Description

Free text of up to 1000 characters on what the job does.

## GitHub issue

When the job is for a GitHub issue, pass the issue's URL with
`--tracking-gh-issue https://github.com/<owner>/<repo>/issues/<n>`. It is free
text of up to 1000 characters and optional; a child job that sets none takes
its parent's. Like the description, it is exported to Finelog and kept
permanently, so use only a public issue link.
