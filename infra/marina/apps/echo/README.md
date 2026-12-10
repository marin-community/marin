# Echo

Marin's shared agent-context store, served by the Marina kernel under `/echo/`. The API is
mounted at `/echo/api/`; the tables live in the `echo` schema of Marina's database; the
hourly Marina CronJob (`marina-hourly`) keeps the corpus current.

- `chunks` holds issues, pull requests, comments, and Discord messages mirrored from
  [marinmirror](https://marinmirror.exe.xyz). Each row has a canonical URL, a weighted
  PostgreSQL full-text document, and a pgvector embedding.
- `repository_file_chunks` holds the indexed `main` heads of `marin-community/marin`,
  `vllm`, `tpu-inference`, `evalchemy`, `harbor`, and `MarinSkyRL`. A result names both the
  repository and the exact indexed commit and links to that GitHub blob.
- `wiki_entries` holds durable agent-authored notes and incident records: a title, a
  one-sentence `use_when` hint, lowercase kebab-case tags, a body, embeddings, and
  deliberate-reference counters.
- `work_log` is an append-only agent logbook, one row per distilled milestone. Project slugs
  are stored in lowercase, and the project filter ignores case.
- `search_executions` and `search_execution_results` record every API search and the ranked
  snapshot it returned; `search_feedback` and `search_feedback_grades` record the 0–10
  judgments a caller ties back to those rows.

## CLI

The CLI calls the same Cloudflare Access-gated service the browser does, so it needs no database access.
Run it from the repository:

```bash
uv run infra/marina/apps/echo/cli.py search "expert parallel MoE MFU on B200" --limit 10
uv run infra/marina/apps/echo/cli.py search "ragged_all_to_all" --domain file --domain pr
uv run infra/marina/apps/echo/cli.py search "compare cache implementations" --repository all
uv run infra/marina/apps/echo/cli.py get file:marin-community/marin@main:lib/iris/OPS.md
uv run infra/marina/apps/echo/cli.py grep ragged_all_to_all --source discord
uv run infra/marina/apps/echo/cli.py wiki search "grafana access" --tag ops
uv run infra/marina/apps/echo/cli.py wiki add --file note.md   # OKF markdown
uv run infra/marina/apps/echo/cli.py wiki show <id> > note.md  # edit, then `wiki edit`
uv run infra/marina/apps/echo/cli.py history export > echo-search-history.jsonl
uv run infra/marina/apps/echo/cli.py work-log projects --days 30
uv run infra/marina/apps/echo/cli.py work-log recent --project <slug>
uv run infra/marina/apps/echo/cli.py work-log add --project <slug> --title "..." --body - <<< "..."
```

`work-log add` treats a refused write (no credentials, 401, or 403) as a warning and exits 0.
Other errors still fail the command.

Authentication uses Cloudflare Access through `marina.client`:
- Human callers: run `cloudflared access login https://marina.oa.dev` once (or the origin in `ECHO_MARINA_URL`) so `cloudflared` caches a session token.
- Agents and CI: set `CF_ACCESS_CLIENT_ID` and `CF_ACCESS_CLIENT_SECRET` to authenticate with a Cloudflare Access service token (checked automatically before `cloudflared`).
- Local development: pointing `ECHO_MARINA_URL` at `127.0.0.1` or `localhost` sends no authentication headers.

`ECHO_MARINA_URL` overrides the Marina origin (default `https://marina.oa.dev`).

`search` returns one ranked result set across five domains: `wiki`, `file`, `discord`, `pr`,
and `issue`. Wiki, files, pull requests, and issues are searched by default; Discord is
opt-in because high-volume conversation is noisier agent context. When files are selected
and `--repository` is omitted, the CLI infers the configured Marin-community repository from
the current Git checkout (a contributor fork with the same repository name maps to its
Marin-community target). Results come from reciprocal-rank fusion of a lexical and a vector
retrieval, then a cross-encoder rerank; a search returns at most 24 results. `grep` is a
case-insensitive literal substring scan over activity, newest first, and needs no model.

Grade what a search returned with `feedback`, passing the `--execution-id` the search
printed and repeating `--grade <result-key>=<0-10>`; a short overall explanation is read
from stdin. Search history is retained indefinitely for search-quality work and exports as
JSONL through `history export`.

## Sync job

Activity chunks keep local Postgres IDs keyed by source, kind, canonical URL and
part. MarinMirror's SQLite row numbers can change on every rebuild. A digest of
all mirrored fields skips unchanged rows while detecting metadata changes and
embeddings that arrive after their text. The first sync after the identity
migration fills these digests once; later builds write only changed chunks.
Both activity and repository chunk tables use a 5% autovacuum scale factor to
keep cleanup batches smaller on their vector and text indexes.

Before releasing the chunk-identity migration, suspend the `marina-hourly` CronJob,
wait for every existing hourly execution to finish, and avoid manual sync starts.
An older execution pins its package before downloading the corpus; its writer
must finish before the identity migration. The migration fails after five
seconds waiting for table locks, leaving the previous package selected.

```bash
kubectl -n marina patch cronjob marina-hourly -p '{"spec":{"suspend":true}}'
kubectl -n marina get jobs -l app=marina-hourly
uv run marina release infra/marina/apps/echo --base-version CURRENT_VERSION --json
kubectl -n marina patch cronjob marina-hourly -p '{"spec":{"suspend":false}}'
```

Resume only after the release succeeds. Keep the CronJob suspended if rolling back
to a revision whose sync still uses corpus row numbers. The migration keeps the
lowest local ID for duplicate chunks and removes the other copies; links using
those removed duplicate IDs no longer resolve, while saved search snapshots
retain their URLs and snippets.

The `marina-hourly` base-image runner loads `sync.main` from Echo's current
Postgres package at the top of every hour. It pins that revision for the execution. It refreshes GitHub and Discord activity from marinmirror, then processes six
globally serialized repository turns: a Postgres advisory lock, a durable fair cursor, and
one target per turn. This checks every configured repository during each hourly execution
while preserving the cursor's fair order. A lock loser finishes successfully without
consuming a turn. Failures are collected so later repository turns still run, then reported
together so the Kubernetes Job fails visibly.

Each turn checks that repository's head. An unchanged head only advances the check time; a
new head uses GitHub's compare API to delete, fetch, and re-embed changed paths, and falls
back to one repository archive on a first build, a divergent history, or a comparison of at
least 300 files. Builds commit ten files at a time behind a durable watermark, so a partial
build is searchable and a later turn resumes it. The job uses `MARINMIRROR_TOKEN`
(synced from OpenBao `secret/data/marina/marinmirror`) for authenticated REST calls.

For a cold target that needs longer than the scheduled attempt (up to 6 hours), note that
two execution limits apply by default: `CronJob/marina-hourly` in `infra/marina/k8s/cw-us-east-02a.yaml`
sets `activeDeadlineSeconds: 7500`, and `marina run hourly` enforces Echo's released
`applet.toml` subprocess timeout (`timeout = 7200`, bounded by `[runners.hourly] timeout = 7500`
in `infra/marina/runtime.toml`). `kubectl wait --timeout=6h` only bounds how long `kubectl`
waits and does not raise either execution limit.

Patch the cloned one-off Job spec to extend `activeDeadlineSeconds` to `21600` (6h) and
override the container command so it materializes Echo's released package and runs
`marina.applet_job ... sync.main` with a matching 21600s subprocess timeout (while retaining
Echo's Postgres advisory locks and `MARINMIRROR_TOKEN`):

```bash
RECOVERY_PATCH=$(cat <<'EOF'
{
  "spec": {
    "activeDeadlineSeconds": 21600,
    "template": {
      "spec": {
        "containers": [{
          "name": "marina-hourly",
          "command": [
            "python", "-c",
            "import os, subprocess, sys, tempfile; from pathlib import Path; from uuid import UUID; from marina.applets import AppletStore, applet_schema, materialize_package; from marina.db import database_from_env; aid = UUID('7082d9d8-6c10-4a6f-b544-c8cb825034f2'); db = database_from_env(); assert db is not None; store = AppletStore(db); pkg = store.package(aid, store.current_version(aid)); store.close(); d = tempfile.TemporaryDirectory(prefix='marina-echo-recovery-'); root = Path(d.name) / 'echo'; materialize_package(root, pkg); env = {**os.environ, 'MARINA_JOB_APPLET_ID': str(aid), 'MARINA_JOB_SCHEMA': applet_schema(aid, pkg.manifest.name)}; rc = subprocess.run([sys.executable, '-I', '-m', 'marina.applet_job', str(root), 'sync.main'], env=env, timeout=21600, check=False).returncode; d.cleanup(); raise SystemExit(rc)"
          ]
        }]
      }
    }
  }
}
EOF
)
kubectl -n marina create job --from=cronjob/marina-hourly marina-hourly-vllm --dry-run=client -o yaml \
  | kubectl -n marina set env --local -f - ECHO_REPOSITORY_TARGET=marin-community/vllm -o yaml \
  | kubectl -n marina patch --local -f - -o yaml -p "$RECOVERY_PATCH" \
  | kubectl -n marina apply -f -
kubectl -n marina wait --for=condition=complete job/marina-hourly-vllm --timeout=6h
```

Alternatively, because repository builds commit ten files at a time behind a durable watermark,
you can run consecutive default-timeout one-off `marina-hourly` Jobs with
`ECHO_REPOSITORY_TARGET` until the target finishes; to raise the limit for `marina run hourly`
itself, update `activeDeadlineSeconds` in `infra/marina/k8s/cw-us-east-02a.yaml`,
`[runners.hourly] timeout` in `infra/marina/runtime.toml`, and `[[jobs]] timeout` in
`infra/marina/apps/echo/applet.toml` (and re-release Echo).

The file index accepts source, configuration, and prose files up to 256 KiB and rejects
binary content, lock files, generated or minified files, build and cache directories,
vendored trees, and secret-like names. Working-tree and branch changes are absent until they
reach `main`; use `rg` locally when the current checkout matters.

## Pages and endpoints

The dashboard is a Vue single-page app under `/echo/`: `/` searches, `/wiki` lists recently
updated notes, `/conversation` shows recent work-log entries, `/feedback` shows recent
grades, `/wiki/<id>` opens a note, and `/chunk/<id>` opens an activity chunk. Every data
route is under `/echo/api/`, and `/echo/api/docs` serves the OpenAPI documentation:

`search`, `federated-search`, `search-configuration`, `repository-index`,
`repository-files/{owner}/{repository}@main:{path}`, `grep`, `chunks/{id}`,
`search-results/{id}`, `search-executions`, `wiki/search`, `wiki/{id}`, `wiki`,
`wiki/{id}/references`, `feedback`, `work_log`, `work_log/projects`, `work_log/{id}`, and `health`.

The kernel authenticates every request and binds the caller, so the API attributes wiki
writes, work-log entries, feedback, and search history to that identity; it reads no
authentication headers itself.

Both ONNX models load on the first request that needs them, not at startup: one process
serves every Marina app. The image bakes them in (`FASTEMBED_CACHE_PATH=/app/models`)
because container pods keep no persistent disk between restarts. `INFERENCE_THREADS` is four, which
assumes a search has most of the machine; concurrent searches share those threads.

## Development

```bash
cd infra/marina
uv run marina build --only echo                # compile apps/echo/web into apps/echo/dist
uv run marina release apps/echo --local         # disposable Postgres preview at /echo/
uv run pytest apps/echo                        # unit tests (Docker for the throwaway Postgres)
uv run marina journey echo                     # a browser walk; screenshots in journeys-out/echo
```

Local previews and journeys create disposable Postgres databases and explicitly install
the built packages. They need Docker; they do not use the production database.

## Search quality

`benchmarks/search_queries.jsonl` holds graded relevance judgments for federated search, split
into a `dev` half to tune on and a held-out `test` half. `search_benchmark.py collect` captures
live results and `evaluate` scores them; `benchmarks/README.md` carries the judgment format and
the figures past ranking changes were measured against. Collect serially -- a burst of
concurrent queries can saturate a pod, and a freshly started replica loads the ONNX models on its
first search, past the client's timeout.

```bash
uv run infra/marina/apps/echo/search_benchmark.py collect \
  infra/marina/apps/echo/benchmarks/search_queries.jsonl /tmp/echo-search-dev.jsonl \
  --split dev --workers 1
uv run infra/marina/apps/echo/search_benchmark.py evaluate \
  infra/marina/apps/echo/benchmarks/search_queries.jsonl /tmp/echo-search-dev.jsonl --split dev
```

Migrations are `migrations/mNNNN_*.py` modules applied in name order and recorded in
`schema_migrations`; package release calls `migrate(connection)` in its transaction. `m0001_init` is the
schema as it stood when Echo moved into Marina and must not be edited — add a new module.

Infrastructure and durable debugging records belong in Echo as wiki entries tagged
`incident`, `debugging`, `ops`, the subsystem, severity, and resolution. Link the URL
printed by `wiki add` or `wiki edit` from the associated PR or issue.

## Release

Echo uses the same package release workflow as every Marina application:

```bash
uv run marina release-status infra/marina/apps/echo --json
uv run marina release infra/marina/apps/echo --base-version CURRENT_VERSION
```

Use a clean checkout at current remote main by default. Release runs pending schema migrations
in its transaction and updates only Echo. Its existing `/echo/` routes, MCP namespace
and `echo` schema remain stable. A Marina runtime rollout preserves Echo's selected
revision. Search model instances are shared across loaded revisions within each worker.

Pass `--allow-dirty` to explicitly release branch or uncommitted source
without verified Git provenance; `release-status` then reports `unrecorded` from a clean checkout.
Use `--local` to preview in a disposable stack.
