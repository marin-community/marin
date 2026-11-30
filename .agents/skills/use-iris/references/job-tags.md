# Iris job tags

Tag every root Iris job with `--tracking-category` and `--tracking-description`, and
with `--tracking-gh-issue` when the job is for a GitHub issue (SDK:
`IrisClient.submit(tags=job_pb2.JobTags(...))`). The tags go to Finelog
`iris.controller_db__job_config.tags` and are kept permanently: never put
credentials or sensitive content in them.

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
- `training`: a training job, usually a child job of a pre-training, SFT, or RL
  job.
- `ci-testing`: canaries, ferries, CI and smoke runs.
- `development`: dev sessions, interactive and one-off engineering runs, ad hoc
  benchmarks.
- `infrastructure`: platform services, dashboards and maintenance jobs.

A canary or ferry that runs an evaluation is `ci-testing` at the root; the
evaluation job under it is `evaluation`.

## Description

Free text of up to 1000 characters on what the job does.

## GitHub issue

When the job is for a GitHub issue, pass it with
`--tracking-gh-issue https://github.com/<owner>/<repo>/issues/<n>` or the short
form `--tracking-gh-issue <owner>/<repo>#<n>`, which the CLI stores as the URL.
The controller refuses any other form, such as `#1234` or a pull request link.
The SDK (`JobTags(gh_issue=...)`) takes only the URL form, with the owner
and repository in lowercase; the CLI lowercases them for you. It is optional;
a child job that sets none takes its parent's. Like the description, it is
exported to Finelog and kept permanently, so use only a public issue link.
