# Iris job tags

Tag every root Iris job with `--tracking-category`, and with
`--tracking-gh-issue` when the job is for a GitHub issue, and say what it does
with `--description` (SDK:
`IrisClient.submit(tags=job_pb2.JobTags(...), description=...)`). The tags go
to Finelog `iris.controller_db__job_config.tags` and the description to its
`description` column. Both are kept permanently: never put credentials or
sensitive content in them.

## Category

Choose one of the categories below; `iris job run` and the controller refuse
any other value. Child jobs inherit the category of their parent if one isn't
provided.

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

The list is `iris.cluster.types.JobCategory`, and the SDK takes a member or its
value (`JobTags(category="rl")`). To add a category, add a member there and a
line above; jobs can use it once a controller with it is deployed.

### Set by libraries

Some libraries tag the jobs they start, so their category is the kind of work
whatever the root says. An evaluation root's vLLM servers are therefore
`inference`, and a pre-training pipeline's tokenization is `data-processing`: to
group compute by purpose, group by the root job's category, not each job's own.

Fray jobs take `JobRequest(tags=JobTags(category=..., gh_issue=...))` and
`ActorConfig(tags=...)`, with `JobTags` from `fray.types`, and
`JobRequest(description=...)` for the job's own description; only the Iris
backend uses them.

### Names

A tag has two spellings. As a command-line flag, among unrelated options, it
carries the `tracking` prefix: `--tracking-category`, `--tracking-gh-issue`. In
Python it is a field of `JobTags`, passed as `tags=`, and there and in the JSON
stored from it it is the plain `category` or `gh_issue`. The description is not
a tag and is `description` everywhere.

The flags are declared once, in `iris.cli.tracking` (`tracking_options` for the
two tags, `description_option` for `--description`). `iris job run` uses them,
and a launcher that submits Iris jobs adds them to its command instead of
declaring its own.

## Description

`--description` takes free text of up to 1000 characters on what the job does.
It is not a tag: it belongs to the one job, and a child job does not take its
parent's. To read a job tree's purpose, read the root job's description.

## GitHub issue

When a GitHub issue is being used to track the work for a job, pass it with
`--tracking-gh-issue https://github.com/<owner>/<repo>/issues/<n>` or the short
form `--tracking-gh-issue <owner>/<repo>#<n>`, which the CLI stores as the URL.
`IrisClient.submit(tags=JobTags(gh_issue=...))` takes the same two forms and
sends the URL with the owner and repository in lowercase. Any other form, such
as `#1234` or a pull request link, is refused. It is optional;
a child job that sets none takes its parent's. Like the description, it is
exported to Finelog and kept permanently, so use only a public issue link.
