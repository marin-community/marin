# Atlas v2

Atlas v2 records RL data ingestion in separate `atlas_v2_*` tables. Each source
resumes from its earliest missing valid receipt. Changes to a declaration,
upstream pin, converter, or grader can invalidate dependent stages.

## Ingestion

The pipeline checks the source license, archives pinned input files, converts
and deduplicates tasks, validates execution environments, and runs grader
controls. It reviews retained tasks for quality and checks lexical overlap
against pinned evaluation corpora. A successful commit records the final task
artifact and marks the source Available. Production workers require the
checkout commit to be on the locally tracked `origin/main`.

The Iris entry point is `python -m experiments.post_training.atlas_v2.iris_worker`.
It takes explicit source IDs and requires LLM and Daytona credentials for
production. Use `--dry-run` with a local SQLite database and fixture files for
a local smoke test.

## Catalog releases

A release freezes source rows into a load and checks the v2 API and pages on a
local preview server. A live flip updates `atlas_v2_current` and rolls back if
the post-flip checks fail. A production cutover requires a deployed app that
reads the v2 pointer. The current Atlas app reads the existing catalog tables.

A source can be reprocessed while a previous catalog load keeps serving its
frozen rows. The QC-drop command prunes defective tasks using stored panel
verdicts or per-task math grader controls. It reopens the downstream stages
over the retained tasks. Other enrichment commands report shared graders,
calculate cross-source overlap, or derive a source with a smaller environment.

## Local commands

Run a smoke against SQLite and temporary object storage:

```bash
uv run python -m experiments.post_training.atlas_v2.cli run-source --source AI-MO:numina_math --playwright
```

Use the same SQLite database for commands that inspect or change an existing catalog:

```bash
atlas_db=/tmp/atlas_v2.db

# Plan work and inspect one source in an existing catalog.
uv run python -m experiments.post_training.atlas_v2.cli plan --dsn "$atlas_db" --all
uv run python -m experiments.post_training.atlas_v2.cli status --dsn "$atlas_db" --source AI-MO:numina_math

# Revoke from one stage or prune tasks flagged by a stored QC panel.
uv run python -m experiments.post_training.atlas_v2.cli revoke --dsn "$atlas_db" --source AI-MO:numina_math --stage convert --reason "converter update"
uv run python -m experiments.post_training.atlas_v2.cli qc-drop --dsn "$atlas_db" --source AI-MO:numina_math
```

Use `project-load --load-id` with a frozen load ID to inspect its API projection.
The `verify-parity` command replays recorded catalog outcomes into local SQLite
to check schema mapping. It uses recorded verdicts as inputs to the replay.
