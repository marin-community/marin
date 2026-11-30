# Iris job tags

Tag every root Iris job with `--tracking-category` and `--description`, and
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
- `training`: a training job under a pre-training or SFT root.
- `testing`: canaries, ferries, CI and smoke runs.
- `development`: dev sessions, interactive and one-off engineering runs, ad hoc
  benchmarks.
- `infrastructure`: platform services, dashboards and maintenance jobs.

A canary or ferry that runs an evaluation is `testing` at the root; the
evaluation job under it is `evaluation`.

### Set by libraries

Some libraries tag the jobs they start, so their category is the kind of work
whatever the root says. An evaluation root's vLLM servers are therefore
`inference`, and a pre-training pipeline's tokenization is `data-processing`: to
group compute by purpose, group by the root job's category, not each job's own.

- Zephyr: a pipeline's coordinator is `data-processing`; its workers inherit it.
- The inference launcher (`marin.inference`, including the standalone service
  CLI): servers, broker workers, the broker and weight preparation are
  `inference`.
- `marin.experiment.train.train_job`: `training` by default; pass
  `tracking_category="pre-training"` or `"sft"` when the training job is itself
  the root.
- RL launchers (`marin.rl.cli`): the coordinator is `rl`, unless the launcher
  names its own kind of work with `rl_build_options(tracking_category=...)`, as
  the Micro210 evaluation does (`evaluation`). The shared RL runner
  `experiments/post_training/rl.py`, used by `snowball_rl.py` and `mochi_rl.py`,
  also tags it with `--issue N`'s issue. The SkyRL job inherits both. Run from
  inside an Iris job, a launcher runs its graph in place and submits no
  coordinator, so the jobs take the enclosing job's tags.

Fray jobs take `JobRequest(tracking_category=..., tracking_gh_issue=...)` and
`ActorConfig(tracking_category=...)`; only the Iris backend uses them.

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
