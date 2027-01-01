# Eval policy

An eval policy fixes a reproducible benchmark matrix—baseline models, curated
benchmarks, settings, and compliance thresholds—so model comparisons stay
comparable over time. Policies move through three stages across three layers:

- **Declare and run** (`experiments/evaluation/policy/`): define policy
  versions, plan baseline and candidate launches, and verify run compliance.
- **Release and freeze** (`lib/evalrecords/src/evalrecords/policy_release.py`):
  write immutable `PolicyRelease` manifests and share policy admission rules.
- **Serve verified policies** (`infra/marina/apps/evaldash/`): ingest release
  manifests into Postgres and expose released versions as verified policies.

## Releases and patch chains

Every policy run uses a deterministic run ID carrying the version, model,
evaluation, `inputs_digest`, and commit SHA:

- **`inputs_digest`** hashes the model config, resolved evaluation settings,
  runtime, inference build pins, accelerator, and checkpoint digest, excluding
  the policy version. Because it is version-independent, a patch policy
  (`base="<released-version>"`) can carry forward unchanged baseline runs from
  its base release instead of re-running them.
- **Dirty checkouts** carry a `-dirty<tree>` suffix for local testing and
  cannot be pinned into a release.

Once every non-excluded baseline evaluation has a compliant full run,
`policy release` publishes from a clean commit on `origin/main` in two steps:

1. Push an annotated Git tag `eval-policy-<version>` embedding the manifest
   JSON and its SHA-256.
2. Write the immutable manifest to `policy-releases/<version>.json`. Each
   pinned run records its `run_id`, `records_prefix`, `record_sha256`,
   `inputs_digest`, `commit`, `archive_version`, and optional `carried_from`,
   alongside the frozen per-evaluation specs used to verify post-release runs.

If the object-storage upload is interrupted after the tag is pushed, retrying
`policy release` recovers the exact manifest from the tag. Once released, new
checkpoints are evaluated from the tagged commit `eval-policy-<version>`.

## Policy release admission in EvalDash

In production (`EVALDASH_STORE=postgres`), the EvalDash web service reads only
Postgres and never touches object storage. The scheduled `ingest` job reads
`policy-releases/*.json` from S3 and appends new manifests into Postgres under
the catalog lock, bumping the serving generation when stored manifests change.
Scheduled sync never deletes stored releases, so an empty or misconfigured
listing cannot wipe published policy releases.

EvalDash admits runs to a released policy in two ways:

- **Pinned and carried baselines**: a manifest pin admits the ingested run when
  its `run_id`, `records_prefix`, and raw `record.json` SHA-256 all match.
  Carried runs appear under the patch policy version in memory without mutating
  the stored record or base policy release, and every view displays the record's own
  metrics.
- **Post-release runs**: runs launched against a released policy commit are
  verified directly against the manifest's frozen evaluation specs (commit,
  clean tree, eval runtime, evaluation identity, served context window, and
  archive completeness).

Versions without a published release are not marked as verified policies; legacy
Evalchemy policies continue to use the existing admission rules until retired.

See also [evaluation overview](evaluation.md) and
`experiments/evaluation/policy/README.md`.
