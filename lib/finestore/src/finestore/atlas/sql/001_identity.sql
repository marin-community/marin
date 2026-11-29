-- Namespace and migration ledger are created under the installer lock.

CREATE DOMAIN atlas_ledger.sha256 AS TEXT
    CHECK (VALUE ~ '^[0-9a-f]{64}$');

CREATE TABLE atlas_ledger.definition (
    id UUID PRIMARY KEY,
    kind TEXT NOT NULL CHECK (kind IN (
        'converter','grader','environment_image','reviewer','solver','judge',
        'policy','taxonomy','config','backend_profile','output_contract','protocol','rubric','sampling'
    )),
    name TEXT NOT NULL CHECK (name <> ''),
    version TEXT NOT NULL CHECK (version <> ''),
    digest atlas_ledger.sha256 NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (kind, name, version),
    UNIQUE (id, kind)
);

CREATE TABLE atlas_ledger.source (
    id UUID PRIMARY KEY,
    canonical_id TEXT NOT NULL UNIQUE CHECK (canonical_id <> ''),
    display_name TEXT NOT NULL,
    upstream_url TEXT NOT NULL,
    publisher TEXT,
    parent_source_id UUID REFERENCES atlas_ledger.source,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE atlas_ledger.source_alias (
    alias TEXT PRIMARY KEY CHECK (alias <> ''),
    source_id UUID NOT NULL REFERENCES atlas_ledger.source
);

CREATE TABLE atlas_ledger.source_tag (
    source_id UUID NOT NULL REFERENCES atlas_ledger.source,
    tag TEXT NOT NULL,
    PRIMARY KEY (source_id, tag)
);

CREATE TABLE atlas_ledger.source_version (
    id UUID PRIMARY KEY,
    source_id UUID NOT NULL REFERENCES atlas_ledger.source,
    intended_use TEXT NOT NULL CHECK (intended_use IN ('train','eval')),
    upstream_repository TEXT NOT NULL,
    full_revision TEXT NOT NULL CHECK (full_revision ~ '^[0-9a-f]{40,64}$'),
    identity_sha256 atlas_ledger.sha256 NOT NULL,
    files_manifest_sha256 atlas_ledger.sha256 NOT NULL,
    derived_from_version_id UUID REFERENCES atlas_ledger.source_version,
    created_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP,
    UNIQUE (source_id, intended_use, identity_sha256),
    UNIQUE (id, source_id),
    UNIQUE (id, source_id, intended_use)
);

CREATE TABLE atlas_ledger.version_definition (
    source_version_id UUID NOT NULL REFERENCES atlas_ledger.source_version,
    role TEXT NOT NULL CHECK (role IN ('converter','grader','environment_image','output_contract')),
    definition_id UUID NOT NULL,
    PRIMARY KEY (source_version_id, role, definition_id),
    FOREIGN KEY (definition_id, role) REFERENCES atlas_ledger.definition (id, kind)
);

-- Catalog loads contain unpinned intake and excluded metadata. They are not data releases.
CREATE TABLE atlas_ledger.catalog_snapshot (
    id UUID PRIMARY KEY,
    legacy_load_id TEXT NOT NULL UNIQUE,
    snapshot_sha256 atlas_ledger.sha256 NOT NULL,
    imported_by_run_id UUID NOT NULL,
    imported_at TIMESTAMPTZ NOT NULL DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE atlas_ledger.catalog_entry (
    snapshot_id UUID NOT NULL REFERENCES atlas_ledger.catalog_snapshot,
    source_id UUID NOT NULL REFERENCES atlas_ledger.source,
    status TEXT NOT NULL CHECK (status IN ('Available','Pending','Excluded','Deprecated')),
    pending_stage TEXT,
    owner TEXT,
    source_version_id UUID REFERENCES atlas_ledger.source_version,
    original_row_uri TEXT NOT NULL,
    original_row_sha256 atlas_ledger.sha256 NOT NULL,
    PRIMARY KEY (snapshot_id, source_id),
    CHECK ((status = 'Pending' AND pending_stage IS NOT NULL) OR
           (status <> 'Pending' AND pending_stage IS NULL))
);
