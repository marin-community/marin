# Marina

Marina serves independently released applications behind Cloudflare Access. Each application has a
stable UUID, immutable frontend/Python packages, a current revision in Postgres, and
an owned database schema. `marina release` is the application release command.

A Kubernetes rollout (`infra/marina/k8s/cw-us-east-02a.yaml`) updates Marina and its installed dependencies. It does not
release application code, run application migrations, load datasets, or change
current application revisions. The production image contains no application source
or frontend bundles. A restart loads the same selected packages from Postgres.

See [Building Marina apps](../../docs/references/marina.md) for product guidance and
[RL Data Atlas](../../docs/references/rl-data-atlas.md) for Atlas's separate data loader.

The [Python playground](apps/python_playground/README.md) provides trusted Python
execution with saved files and report previews. Its README covers local previews,
storage limits, examples, the agent pane and project uploads.

## Source and package layout

If you expect to change an app again, check its source into `apps/<name>/` for
review and maintenance. Ad hoc means no future changes are expected; release
that app from any local directory without checking in its source. Ad hoc apps
remain available after release. Every app's released frontend, Python code and
selected revision live in Postgres and use the same `marina release` lifecycle.

Named apps add stable routes and infrastructure-approved capabilities to this
same package model. Source location does not grant those capabilities.
The package filename `applet.toml`, field `applet_id`, and runtime API/database
identifiers retain their existing spellings so stored revisions remain valid;
they do not identify a separate kind of app. Use `marina apps` to inspect and
manage all released apps.

```text
my-app/
  applet.toml       # package metadata, optional stable UUID and shared source inputs
  dist/index.html   # built frontend
  server/app.py     # optional backend; root app.py and backend/app.py also work
  web/              # optional frontend source
```

A minimal manifest is:

```toml
title = "My app"
description = "Browse a small report."
python_entrypoint = "server.app:create_api"  # omit for a static application
build_command = "cd web && npm ci && npm run build"  # omit for tracked static files
connect_src = []
```

`marina release` sets `MARINA_PRODUCTION_RELEASE=1` for `build_command` when
publishing. A build can use it to enforce inputs required for a published app.
Local builds and `marina release --dry-run` run without this flag.

The archive contains `applet.toml`, files below `dist/`, and application Python
modules. Python files below tests, journeys, web, dependencies and caches are
excluded. Only `dist/` is browser-readable. Limits are 25 MiB total, 8 MiB per file,
and 2,000 regular files; large payloads belong in object storage.

Most apps use `/a/<uuid>/` on the isolated authenticated app origin. A manifest
with `name = "echo"` registers the stable authenticated route `/echo/`. Initial named
registration requires an operator, and names cannot change on later releases.
Echo, EvalDash, TaskTrove and Zephyr keep their existing names, UUID
bindings in `applet.toml`, data locations and database schemas.

Named applications can declare an allowed `data_url`, scheduled jobs and an agent
panel. These capabilities are checked by the server against `runtime.toml`.
Ordinary unnamed apps cannot request them. Named applications remain private.

## Release an application

Add a maintained application's stable identity to its `applet.toml`:

```toml
# applet.toml (alongside title, description and other package fields)
applet_id = "01234567-89ab-cdef-0123-456789abcdef"
source_paths = ["infra/marina/web"]  # shared inputs, relative to the repository root
```

From a clean checkout at the current remote main:

```bash
uv run marina release-status my-app --json
uv run marina apps versions 01234567-89ab-cdef-0123-456789abcdef --json
uv run marina release my-app --base-version CURRENT_VERSION --json
```

Use `--base-version 0` for the first release of the declared UUID. It succeeds only
if that UUID is absent. Updates require the exact inspected current revision and
internal Marina authentication; concurrent changes return a conflict. A successful
release builds, validates imports, uploads the package, runs its migration and
atomically selects the new revision. A failed migration rolls back its database
changes and leaves the previous revision current.

Any user admitted by Marina's Cloudflare Access authentication can update, change the
access mode, roll back or archive an existing application. Releases, mode changes
and rollback require the inspected current revision; archive does not take a
revision. Production releases attribute each revision to the verified caller.
The directory shows the selected revision's publisher. Publisher identity does
not restrict access. The registry retains its original-publisher `owner` column
as historical metadata, avoiding a destructive schema migration during rollout.

The application directory on Marina's home page lists every active application in
a compact table, with 50 apps per page and a visible range, total and Previous/Next
links. Click Name or Released to sort in either direction; the default shows newest
releases first. Release times are UTC and refer to the currently deployed revision,
including after rollback.
The directory APIs (`/api/marina/apps` and `/api/marina/applets`) return all active
applications without pagination and include `published_at` for the currently
deployed revision.

Frontend builds start with empty `dist/`. The builder restores existing local
output after packaging, including on failure. Production releases always build;
there is no `--no-build` release path. Backend files and unbuilt static files must
be tracked by default. When `applet_id` is set, the default release checks clean
current main before and after the build and records its commit, source path and
hashes of the app and declared shared inputs in `dist/marina-release.json`.
The metadata contains no publisher identity and is
public when the app is public.

`--release-branch <name>` cuts from a clean checkout landed on a declared branch
instead: the guard verifies that origin's branch contains the checkout's commit
(its tip or any merged commit) and the metadata records the branch beside the
commit. Use it for integration-branch releases such as Atlas's.

Use `--allow-dirty` to explicitly release from a branch or uncommitted checkout.
It bypasses the Git and tracked-file checks and omits verified source metadata;
`release-status` reports `unrecorded` from a clean checkout. It cannot combine
with `--release-branch`. Package validation, expected-revision checks and server
authorization still apply. Use `--local` for a disposable preview that leaves
production unchanged.

`release-status` compares the published source with the checkout. It reports
`current`, `different`, `modified`, or `unrecorded` for packages without provenance.
Local edits take precedence: a dirty checkout reports `modified` even if the
released package has no source metadata.
Fetch main before assessing freshness. Declare repository-relative shared build inputs in `source_paths`; the four named
apps include `infra/marina/web`. Runtime dependencies can also affect behavior.

An ad hoc app can use the same command without a Git repository or declared `applet_id`:

```bash
uv run marina release my-report --base-version 0 --json
uv run marina release my-report --id RETURNED_UUID --base-version CURRENT_VERSION
```

The first command allocates a UUID. Record it before updating. If you later
decide to maintain the app, check its source into `apps/<name>/` and declare that
existing UUID as `applet_id` in `applet.toml` so ordinary releases cannot
accidentally select another application. A declared UUID must match the upload
target, including direct API uploads. Source checks are client safeguards; server
authentication and version checks still apply to direct uploads and older clients.

Merging source does not release it. Changing shared browser components requires
releasing the applications that consume them. Dataset loading is a separate
operation; an application release must not scan storage or rebuild a catalog.

## Validate and preview

```bash
uv run marina validate my-app
uv run marina release my-app --dry-run --json
uv run marina release my-app --local --json
```

Validation builds the package and imports its backend and job modules in Marina's
installed environment. It does not call the backend factory, run migrations,
connect to Postgres, or drive a browser. Keep module imports free of operational
side effects. Inline executable scripts are rejected by the package validator;
load JavaScript from relative packaged files.

`release --local` starts disposable Postgres and a loopback kernel, releases the
package through the registry, and prints its revision URL. Stop it with Ctrl-C;
Marina and the container are removed. For another edit, rerun the preview. Omitting
`--url` from data commands targets production even while a preview runs.

To preview all maintained named source apps together:

```bash
uv run marina build
uv run marina dev
uv run marina journey evaldash
```

`dev` uses disposable Postgres and explicitly installs built source packages.
Production `serve` has no source-directory option and never installs packages.
Journeys explicitly install packages into their local test database as well.

## Frontends

Use relative asset/API URLs for UUID apps so both the stable URL and
`/a/<uuid>/v/<revision>/` work. Vite applications use `base: "./"` and hash routing.
Named applications can retain their existing `/<name>/` router base and API paths.
Their stable frontend routes use revalidation; immutable revision URLs retain
immutable caching. Missing named frontend assets are searched in retained revisions
so an open page can fetch an older hashed chunk after a release.

Dependencies must be bundled into `dist/`; third-party script CDNs and executable
inline scripts are blocked. Set `connect_src` for required browser fetch origins.
Use the shared [Marina browser components](web/README.md) at build time. The
application package includes their compiled output; a runtime rollout does not
replace it.

## Python backends and migrations

Declare an importable module and factory, for example
`python_entrypoint = "server.app:create_api"`. Relative imports stay within the
revision's private package namespace. Do not import another application's source
package by its global name. Shared helpers belong in installed `lib/*` packages.
Application releases cannot install dependencies; dependency changes require a
base-runtime rollout.

`create_api(services)` returns an ASGI application. To expose MCP tools, return
`registered_api(api)` with a FastAPI API:

```python
from fastapi import FastAPI
from marina.apps import registered_api
from marina.mcp import OperationRisk, operation_extension


def create_api(services):
    api = FastAPI()

    @api.get(
        "/summary",
        operation_id="summary",
        description="Read the current report summary.",
        openapi_extra=operation_extension(OperationRisk.READ),
    )
    def summary() -> dict[str, str]:
        return {"application": services.name}

    return registered_api(api)
```

Services provide `applet_id`, `version`, `name`, `data_url`, and `engine()`. The
engine assumes the application's role and searches its schema. Read the caller
through `rigging.server_auth.get_verified_identity()`.

Registry and Python backend engines retain up to two idle connections and allow
two additional connections while busy. The generic app SQL endpoint retains up
to four role/schema pools per worker, each with one idle connection and one overflow
connection. It resets session settings, temporary objects and advisory locks after
each SQL request. Eviction and shutdown dispose idle pools; active queries finish
before their pool closes. Evicted active pools can coexist
with their replacements. These limits apply per engine
and worker, so include replicas, retained backend revisions and scheduled jobs
when budgeting against the database connection limit.

An optional `migrate(connection)` runs on the release transaction's SQLAlchemy
Connection, before the revision becomes current. It must not commit independently,
start workers, install extensions, or perform remote scans. Keep schema changes
compatible with retained revisions and requests/jobs already running old code.
`marina migrate` upgrades only Marina's registry and base database provisioning.

Named applications adopt their existing schema in place on first release. Tables
and their dependent sequences move to the app role; data is neither copied nor
reloaded. Existing reader grants on the four maintained schemas are retained.
Ordinary apps own `applet_<uuid-without-hyphens>`. Every application role inherits
`marina_reader` for cross-application reads and writes only its own schema.

Backends are trusted Python plugins sharing Marina's process, installed packages,
network and service identity. They are not security or failure sandboxes. The
backend factory must not depend on lifespan events or persistent local files.
Factories that fail are retried on the next request. Shared model instances belong
in `marina.process_cache.process_cache`. Applications own construction and choose
a namespace and key containing all resource settings. The cache serializes
initialization, retries failed factories and retains values until worker exit.
Echo uses it for ONNX models shared by retained revisions.

```python
from functools import partial
from marina.process_cache import process_cache

model = process_cache.get_or_create(
    "my-app.embedding", (model_name, threads), partial(load_model, model_name, threads)
)
```

Retained revisions using the same namespace and settings receive the same object.
Include a format version in the key if a new revision changes the resource's type
or construction contract. Resource construction functions passed to
`get_or_create` must not call the process cache.

## MCP and agent panels

`/api/marina/mcp/` exposes authenticated Streamable HTTP MCP. Clients discover
operations with `find_tool` and execute them through `call_tool`. Only explicitly
annotated operations are visible; operation IDs must match `[a-z][a-z0-9_]*` and
have descriptions. Tools retain application namespaces such as `echo_search`.
`/api/marina/mcp/read/` exposes only `OperationRisk.READ` operations.

Discovery and tool lookup resolve the current Postgres revisions. An app release
changes its tools without restarting Marina. HTTP and MCP calls carry the verified
Marina identity. Ordinary ASGI backends can omit the MCP projection.

A named application's released manifest can enable the Loom panel:

```toml
[agent]
profile = "marina"
repository = "marin-community/marin"
starters = ["What is on this page?"]
```

For an application named `my-app`, `/api/marina/agent/config?app=my-app` reads
its current released metadata. The base runtime supplies `MARINA_AGENT_ORIGIN`;
the page supplies bounded, versioned context through the shared `AgentPanel`
component. `MARINA_AGENT_ORIGIN` is added to that app's CSP.

## Scheduled jobs

`runtime.toml` declares scheduled runners, schedules, capacity, available secrets,
per-application permissions and job-trigger environment names. `infra/marina/k8s/cw-us-east-02a.yaml`
deploys those base-image Kubernetes CronJobs independently of application source. A package
can bind a module to a permitted runner:

```toml
[[jobs]]
name = "sync"
runner = "hourly"
module = "sync.main"
timeout = 7200
secrets = ["MARINMIRROR_TOKEN"]
```

The module exports `main()` and invokes it under an `if __name__ == "__main__"`
guard. Use `marina.jobs.job_engine()` for the selected package's schema and role.
The server rejects unknown runners, excess timeouts, and secrets outside both
the runner's and application's configured permissions. New capacity or credential
access requires an infrastructure change.

`marina run hourly` leases the runner, snapshots current packages in one database
statement, materializes them, and executes their modules in child processes.
Each child receives only its declared runner secrets. Running jobs keep their
snapshot through releases and revision pruning; the next execution selects the
new revision. Jobs do not apply application migrations.
Children retain Marina's working directory so shared libraries can find runtime
configuration. Locate files bundled in the package relative to `__file__`.

Echo's `sync.main` runs hourly (`CronJob/marina-hourly`); EvalDash's `ingest` runs every
ten minutes (`CronJob/marina-evaldash`) on CoreWeave.

## Data and lifecycle operations

Use an application's Postgres schema for mutable state, serving catalogs and
reusable indexes. Keep large payloads in object storage. Load remote data separately
and select complete snapshots atomically; preserve the last good snapshot on failure.
For small scalar tables:

```bash
uv run marina apps table load UUID observations rows.parquet --url ORIGIN
uv run marina apps sql UUID 'SELECT * FROM observations LIMIT 20' --url ORIGIN
uv run marina apps versions UUID --json
uv run marina apps rollback UUID RETAINED_REVISION
uv run marina apps archive UUID
```

Table loading accepts JSON arrays, JSONL, CSV and Parquet scalar columns. Repeated
loads append. `--replace` drops the table before separate insert requests; use a
staged load and atomic pointer change for a live catalog. Query responses are
limited to 10,000 rows and 5 MiB with a ten-second timeout. Transaction/role control,
data-modifying `WITH`, and mutations with `RETURNING` are rejected.

The registry retains the current revision and four other recent revisions.
Rollback explicitly selects a retained revision; it does not reverse database
migrations. Archival hides an application while preserving its schema and revisions.

Apps default to private. Use `release --mode public` or `apps mode UUID public`
only for data and trusted GET handlers intended for the internet. Public apps
use `https://public.applets.marina.oa.dev`; that service admits only GET and HEAD
and exposes no SQL, publication, MCP or named-app routes. It also serves the
public hostnames in [Named app hosts](#named-app-hosts). Marina cannot prove that
a GET handler is free of side effects.

## Named app hosts

Named app hosts are stored in `marina.applet_hosts` in Postgres. Every request
resolves the hostname there, so rebinding a host reaches all serving Marina pods
without a deployment. Each bound host serves only its assigned app
behind the same authentication. Its root redirects to `/v/<current>/`; assets,
queries, and Python APIs remain pinned to that app revision. Existing URLs on
`MARINA_APPLET_ORIGIN` remain valid.
Named-host files require cache revalidation because a different app can reuse
the same `/v/<revision>/` paths after a binding changes.

Provisioned named hosts are declared in `infra/marina/k8s/cw-us-east-02a.yaml`
(as `MARINA_APPLET_DOMAINS` and Ingress hosts/TLS SANs) and wired to Cloudflare
DNS and Access in `infra/control-plane/cloudflare_access.py`. Authenticated applet
hosts (such as `filer.marina.oa.dev`) route through `Ingress/marina-auth` to the
authenticated `marina` Deployment; public applet hosts (such as `atlas.oa.dev`)
route through `Ingress/marina-public` to `marina-public-applets`. After
provisioning a hostname, bind it with an identity listed in `MARINA_APPLET_OPERATORS`:

```bash
uv run marina apps hosts list
uv run marina apps hosts bind filer.marina.oa.dev 7f536ce3-0562-40f1-b209-e6110d8ab4e8
uv run marina apps hosts unbind filer.marina.oa.dev
```

The operator list is configured via `MARINA_APPLET_OPERATORS` on the `marina`
Deployment. An empty list disables host management through the API. The commands use
`/api/marina/applet-hosts` on the canonical Marina origin. Rebinding and unbinding
do not change DNS. Unbinding retains a disabled hostname record that returns 404,
so the hostname cannot expose Marina's control routes. Marina's canonical, shared
app, public app, and legacy app hosts cannot be rebound through this API.

Public applet hosts serve their bound app without sign-in, with the same
GET and HEAD routes as the app's `https://public.applets.marina.oa.dev` URL. The reader
checks the app's stored mode on each request. If the bound app is private or archived,
or the hostname has no binding, the hostname returns 404. Thus `apps mode UUID private`
stops public service through the hostname without a deployment. The hostname does not
fall back to the authenticated service. To serve a private app on that hostname, move
it from `Ingress/marina-public` and `marina-public-applets`'s `MARINA_APPLET_DOMAINS`
to `Ingress/marina-auth` (and put it behind Cloudflare Access). A hostname cannot
be served by both Ingresses.

The authenticated `marina` Deployment lists every provisioned applet hostname in
`MARINA_APPLET_DOMAINS` (including public hosts such as `atlas.oa.dev`) so operators
can bind public hostnames through `/api/marina/applet-hosts`; `marina-public-applets`
lists only the public hostnames it serves. A listed hostname returns 404 until it has
an enabled database binding. Other hosts bypass the registry lookup. Binding an
unprovisioned hostname is rejected; unbinding an unknown binding returns 404.

The deployment migration imports the existing Filer binding once, before the
new service takes traffic. It leaves subsequent rebindings and deletions alone.
Fresh databases without the production Filer app start with no bindings.

## Base runtime deployment

On CoreWeave (`cw-us-east-02a`), `infra/marina/k8s/cw-us-east-02a.yaml` deploys the
authenticated `marina` Deployment, the read-only `marina-public-applets` Deployment,
the `marina-hourly` and `marina-evaldash` CronJobs, the namespace-scoped `cert-manager`
OpenBao PKI `Issuer`/`Certificate` objects for passwordless Postgres mTLS, VSO
`VaultStaticSecret`s, and the Traefik Ingresses. Apply the manifest with a digest-pinned
image (or, once PR #13071 lands, use `marin-deploy marina cw-rollout --image ...`).
The Postgres cluster lives in `infra/postgres/`, and the `marina` namespace,
NetworkPolicies, OpenBao policies, and Cloudflare Access / DNS records live in
`infra/control-plane/`. The legacy GCP Cloud Run Pulumi stack in `infra/marina/Pulumi.yaml`
has its state backend disabled (`file:///dev/null/marin-iac-disabled`) and is retained only
until post-DNS-cutover retirement. Application package releases use `marina release`.

The image carries Marina, installed shared libraries, `runtime.toml` and model disk
caches. Before cutting over a database, run `marina migrate --require-apps`;
authenticated startup with `MARINA_REQUIRE_REGISTERED_APPS=true` also verifies that
the required named UUIDs are registered. Neither step publishes packages.

### Administrator database provisioning (CNPG prerequisite)

CNPG creates the `marina` application role with `createrole: false`, so `marina migrate`
cannot install `marina.provision_applet` or the Marina-owned `NOLOGIN` group roles
(`marina_applets`, `marina_reader`, and `marina_public_reader`). Run
`applet_provisioning_statements("marina")` once as the `postgres` superuser before
applying `infra/postgres`'s CNPG `inRoles` configuration (so the unmanaged
`marina_applets` role exists when CNPG reconciles `marina`'s `inRoles`), and before
running `marina migrate` on a fresh CNPG database or after upgrading a restored database
that predates `marina_applets` or `marina_public_reader`:

```bash
uv run python3 -c \
  'from marina.database_setup import applet_provisioning_statements; print(";\n".join(applet_provisioning_statements("marina")) + ";")' \
  | kubectl -n postgres exec -i marin-postgres-1 -- psql -v ON_ERROR_STOP=1 -U postgres -d marina
```

CNPG adds `marina` to `marina_applets` and `marina_public_ro` to `marina_public_reader`
(`infra/postgres/cluster.py`); `marina migrate` then grants registry and public-applet
schema reads to `marina_public_reader`.

### Fresh CoreWeave database setup vs. Cloud SQL restore handover

- **Fresh CNPG database**: starts empty with no pre-existing Atlas or Filer packages or
  host bindings. Run the administrator provisioning step above, run `marina migrate`,
  bootstrap the four named applications (`echo`, `evaldash`, `tasktrove`, `zephyr`) via the
  loopback operator kernel below, and publish/bind any additional applets separately.
- **Cloud SQL restore handover**: restores existing application schemas (`echo`, `evaldash`,
  `tasktrove`, `zephyr`) plus Atlas and Filer into CNPG. Verify schema and relation
  ownership below, re-run the administrator provisioning step so `marina.provision_applet`
  and `marina_public_reader` are current, suspend CronJobs, run `marina migrate` (which
  installs `marina_public_reader` grants on the registry tables and every currently public
  applet schema), adopt/verify the named registrations, roll out the manifest, and resume
  CronJobs. Atlas and Filer keep their existing pointers throughout; no dataset load is
  part of a restore handover.

### Handover and bootstrap procedure

- Copy the `user` value from `/api/marina/me` on the deployed authenticated
  service for `PUBLISHER_ID`. This records attribution for the bootstrap releases.
  After registration, any authenticated internal Marina user can update or
  archive these apps. `MARINA_APPLET_OPERATORS` controls initial named registration
  and host bindings; it does not restrict updates to existing applications.
- On a **Cloud SQL restore**, inspect schema and relation ownership through an
  administrative SQL connection. The following query must return no rows; resolve any
  other owners explicitly before release:

```sql
WITH application_schemas AS (
    SELECT oid, nspname, nspowner FROM pg_namespace
    WHERE nspname IN ('echo', 'evaldash', 'tasktrove', 'zephyr')
)
SELECT nspname AS schema, 'schema' AS kind, nspname AS object,
       pg_get_userbyid(nspowner) AS owner
FROM application_schemas
WHERE pg_get_userbyid(nspowner) <> 'marina'
UNION ALL
SELECT n.nspname, c.relkind::text, c.relname, pg_get_userbyid(c.relowner)
FROM pg_class c JOIN application_schemas n ON n.oid = c.relnamespace
WHERE c.relkind IN ('r', 'p', 'v', 'm', 'S', 'f')
  AND pg_get_userbyid(c.relowner) <> 'marina';
```

Also inspect custom functions, enum types and domains in these schemas. Automatic
adoption covers schemas, tables, views and sequences; other application objects
need an explicit ownership plan. A failed adoption rolls back the registration.

Suspend both CronJobs and wait for any running jobs to finish before running the
handover:

```bash
kubectl -n marina patch cronjob marina-hourly -p '{"spec":{"suspend":true}}'
kubectl -n marina patch cronjob marina-evaldash -p '{"spec":{"suspend":true}}'
kubectl -n marina get jobs
```

Run the following commands from the repository root in a clean current-main checkout with
mTLS credentials for the `marina` database role. Because `rigging/postgres_tls.py` enables
TLS `check_hostname` whenever a CA bundle is provided and the CNPG server certificate lists
only `marin-postgres-{rw,ro,r}` service SANs (not `127.0.0.1`), either run `marina migrate`
inside a cluster pod/Job or port-forward `svc/marin-postgres-rw` locally and map
`127.0.0.1 marin-postgres-rw.postgres.svc.cluster.local` in `/etc/hosts`. Replace
`PUBLISHER_ID` with the verified value collected above:

```bash
export MARINA_DATABASE_URL="postgresql://marina@marin-postgres-rw.postgres.svc.cluster.local:5432/marina"
export MARINA_DATABASE_SSLROOTCERT=/path/to/ca.crt
export MARINA_DATABASE_SSLCERT=/path/to/marina-tls.crt
export MARINA_DATABASE_SSLKEY=/path/to/marina-tls.key
export MARINA_DATA_ROOT=s3://marin-us-east-02a/marin/marina-data
uv run marina migrate
uv run marina serve --host 127.0.0.1 --local-publisher PUBLISHER_ID
```

The Postgres connection must use the `marina` service role, which owns the existing
schemas; a read-only login cannot adopt them. Do not run the bootstrap with
`MARINA_CF_ACCESS_TEAM_DOMAIN` or `MARINA_CF_ACCESS_AUDIENCE` set: `--local-publisher`
is rejected when Cloudflare Access is enabled or on a non-loopback bind. The local
kernel admits loopback callers only; the publisher ID records the operator's explicit
attribution. Ownership changes wait at most five seconds for database locks.

Leave that server running. In a second terminal at the same clean checkout's root,
release each named app through the local kernel (skip any app already registered on a
restored database):

```bash
uv run marina release infra/marina/apps/echo --base-version 0 --url http://127.0.0.1:8080
uv run marina release infra/marina/apps/evaldash --base-version 0 --url http://127.0.0.1:8080
uv run marina release infra/marina/apps/tasktrove --base-version 0 --url http://127.0.0.1:8080
uv run marina release infra/marina/apps/zephyr --base-version 0 --url http://127.0.0.1:8080
```

Verify existing records, named APIs, MCP discovery and job-module imports. In the
first terminal, stop the local kernel with Ctrl-C, verify registrations, and roll out the
CoreWeave manifest with a verified digest-pinned image (never `:latest`):

```bash
uv run marina migrate --require-apps
sed -E "s|ghcr\.io/marin-community/marina[^[:space:]]*|ghcr.io/marin-community/marina@sha256:<digest>|g" \
  infra/marina/k8s/cw-us-east-02a.yaml | kubectl apply -f -
```

Once PR #13071 (`marin-deploy marina cw-rollout`) is available, you can apply and pin the
manifest directly with:

```bash
uv run marin-deploy marina cw-rollout --image ghcr.io/marin-community/marina@sha256:<digest> --pin-manifest
```

Verify the deployed named routes and scheduled runners, then resume both CronJobs:

```bash
kubectl -n marina patch cronjob marina-hourly -p '{"spec":{"suspend":false}}'
kubectl -n marina patch cronjob marina-evaldash -p '{"spec":{"suspend":false}}'
```

Keep the previous service serving until the handover and runtime rollout succeed.
Application migrations must support that overlap. Prefer an explicit app rollback
for an application fault. A runtime downgrade must remain compatible with the
active package format, services and installed dependencies; it must not select
application revisions as a side effect.

## Verification

```bash
uv run pytest infra/marina
./infra/pre-commit.py --changed-files --fix
```

The HTTP/MCP, package registry, schema-adoption, job-snapshot and source-app suites
use disposable databases. Browser journeys run explicitly with `marina journey`.
