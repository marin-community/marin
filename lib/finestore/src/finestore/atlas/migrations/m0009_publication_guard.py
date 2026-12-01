# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Ground-truth publication: prepared bindings sealed in one transaction.

The release pointer flips only through a prepared binding whose catalog and
curriculum loads are BOTH sealed in the catalog app's ``atlas_load_seals``
(+#12559; the qualified relation is deployment configuration, validated
strictly). The binding is immutable and its outcome append-only; a re-prepare
supersedes the pending binding. No runtime delete path exists — sealed loads
leave only through a deliberate retention migration after the archive check.
The serving writer privileges are the manifest §8 production change and are
not created here.

Frozen snapshot: immutable once applied; later changes are new numbered
migrations recorded in `atlas_ledger.schema_migrations`.
"""

from sqlalchemy import Connection

STATEMENTS = (
    """
CREATE TABLE atlas_ledger.release_pointer (
    singleton BOOLEAN PRIMARY KEY DEFAULT TRUE CHECK (singleton),
    current_load_id TEXT NOT NULL,
    revision BIGINT NOT NULL CHECK (revision>0),
    manifest_sha256 atlas_ledger.authority_digest NOT NULL,
    current_binding_id UUID,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT atlas_ledger.dispatch_clock()
);
INSERT INTO atlas_ledger.release_pointer (singleton,current_load_id,revision,manifest_sha256)
    VALUES (TRUE,'',1,repeat('0',64));

CREATE TABLE atlas_ledger.release_binding (
    binding_id UUID PRIMARY KEY,
    catalog_load_id TEXT NOT NULL CHECK (btrim(catalog_load_id)<>''),
    curriculum_load_id TEXT NOT NULL CHECK (btrim(curriculum_load_id)<>''),
    expected_pointer_revision BIGINT NOT NULL CHECK (expected_pointer_revision>0),
    manifest_sha256 atlas_ledger.authority_digest NOT NULL,
    prepared_by TEXT NOT NULL CHECK (btrim(prepared_by)<>''),
    prepared_at TIMESTAMPTZ NOT NULL DEFAULT atlas_ledger.dispatch_clock()
);
CREATE TRIGGER immutable_release_binding BEFORE UPDATE OR DELETE ON atlas_ledger.release_binding
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.reject_mutation();
CREATE TABLE atlas_ledger.release_binding_outcome (
    binding_id UUID PRIMARY KEY REFERENCES atlas_ledger.release_binding,
    outcome TEXT NOT NULL CHECK (outcome IN ('committed','invalidated')),
    actor TEXT NOT NULL CHECK (btrim(actor)<>''),
    closed_at TIMESTAMPTZ NOT NULL DEFAULT atlas_ledger.dispatch_clock()
);
CREATE TRIGGER immutable_release_outcome BEFORE UPDATE OR DELETE ON atlas_ledger.release_binding_outcome
    FOR EACH ROW EXECUTE FUNCTION atlas_ledger.reject_mutation();

-- The deployment sets the strictly validated, schema-qualified seal relation
-- once (a manifest §8 production change); the identifier is re-validated on
-- every use and interpolated only through %I.
CREATE TABLE atlas_ledger.authority_seal_relation (
    singleton BOOLEAN PRIMARY KEY DEFAULT TRUE CHECK (singleton),
    seal_schema TEXT NOT NULL,
    seal_table TEXT NOT NULL
);
CREATE FUNCTION atlas_ledger.set_authority_seal_relation(in_schema TEXT, in_table TEXT)
RETURNS VOID LANGUAGE plpgsql AS $$
BEGIN
    IF in_schema IS NULL OR in_table IS NULL
       OR in_schema !~ '^[a-z_][a-z0-9_]*$' OR in_table !~ '^[a-z_][a-z0-9_]*$'
       OR to_regclass(format('%I.%I',in_schema,in_table)) IS NULL THEN
        RAISE EXCEPTION 'seal relation must be an existing qualified table' USING ERRCODE='23514';
    END IF;
    INSERT INTO atlas_ledger.authority_seal_relation (singleton,seal_schema,seal_table)
        VALUES (TRUE,in_schema,in_table)
        ON CONFLICT (singleton) DO UPDATE SET seal_schema=EXCLUDED.seal_schema,seal_table=EXCLUDED.seal_table;
END;
$$;

CREATE FUNCTION atlas_ledger.prepare_publication(
    in_catalog_load TEXT, in_curriculum_load TEXT,
    in_expected_revision BIGINT, in_manifest_digest TEXT, in_actor TEXT
) RETURNS UUID LANGUAGE plpgsql AS $$
DECLARE binding UUID;
BEGIN
    -- Serialize prepares on the pointer row: two prepared bindings for the
    -- same revision cannot coexist; the older one is invalidated.
    PERFORM 1 FROM atlas_ledger.release_pointer WHERE singleton FOR UPDATE;
    IF EXISTS (SELECT 1 FROM atlas_ledger.release_binding b
        LEFT JOIN atlas_ledger.release_binding_outcome o ON o.binding_id=b.binding_id
        WHERE b.expected_pointer_revision=in_expected_revision AND o.binding_id IS NULL) THEN
        INSERT INTO atlas_ledger.release_binding_outcome (binding_id,outcome,actor)
            SELECT b.binding_id,'invalidated',in_actor FROM atlas_ledger.release_binding b
            LEFT JOIN atlas_ledger.release_binding_outcome o ON o.binding_id=b.binding_id
            WHERE b.expected_pointer_revision=in_expected_revision AND o.binding_id IS NULL
            ON CONFLICT (binding_id) DO NOTHING;
    END IF;
    INSERT INTO atlas_ledger.release_binding
        (binding_id,catalog_load_id,curriculum_load_id,expected_pointer_revision,manifest_sha256,prepared_by)
        VALUES (gen_random_uuid(),in_catalog_load,in_curriculum_load,
            in_expected_revision,in_manifest_digest,in_actor)
        RETURNING binding_id INTO binding;
    RETURN binding;
END;
$$;

CREATE FUNCTION atlas_ledger.invalidate_publication(in_binding UUID, in_actor TEXT)
RETURNS BOOLEAN LANGUAGE plpgsql AS $$
BEGIN
    IF NOT EXISTS (SELECT 1 FROM atlas_ledger.release_binding WHERE binding_id=in_binding) THEN
        RAISE EXCEPTION 'invalidation cites an unknown binding' USING ERRCODE='23514';
    END IF;
    INSERT INTO atlas_ledger.release_binding_outcome (binding_id,outcome,actor)
        VALUES (in_binding,'invalidated',in_actor) ON CONFLICT (binding_id) DO NOTHING;
    RETURN FOUND;
END;
$$;
""",
    """
-- The sole authoritative pointer update: prepared binding + both loads sealed
-- + expected revision, one transaction. An unsealed pair is a typed refusal.
CREATE FUNCTION atlas_ledger.flip_release_pointer(
    in_binding UUID, in_actor TEXT
) RETURNS BIGINT LANGUAGE plpgsql AS $$
DECLARE
    binding atlas_ledger.release_binding%ROWTYPE;
    pointer atlas_ledger.release_pointer%ROWTYPE;
    cfg_seal_schema TEXT; cfg_seal_table TEXT; sealed INTEGER; new_revision BIGINT;
BEGIN
    -- The pointer row is locked first (prepare_publication's lock order), so a
    -- concurrent re-prepare cannot invalidate the binding behind the flip.
    SELECT * INTO pointer FROM atlas_ledger.release_pointer WHERE singleton FOR UPDATE;
    SELECT * INTO STRICT binding FROM atlas_ledger.release_binding WHERE binding_id=in_binding FOR UPDATE;
    IF EXISTS (SELECT 1 FROM atlas_ledger.release_binding_outcome o WHERE o.binding_id=in_binding) THEN
        RAISE EXCEPTION 'binding is already committed or invalidated' USING ERRCODE='23514';
    END IF;
    SELECT r.seal_schema,r.seal_table INTO cfg_seal_schema,cfg_seal_table FROM atlas_ledger.authority_seal_relation r;
    IF cfg_seal_schema IS NULL THEN
        RAISE EXCEPTION 'the seal relation is not configured' USING ERRCODE='55000';
    END IF;
    IF cfg_seal_schema !~ '^[a-z_][a-z0-9_]*$' OR cfg_seal_table !~ '^[a-z_][a-z0-9_]*$' THEN
        RAISE EXCEPTION 'configured seal relation is not a valid identifier' USING ERRCODE='55000';
    END IF;
    -- Exact kind/load pairs: a swapped kind or one load sealed under both
    -- kinds cannot stand in for the other load's seal.
    EXECUTE format(
        'SELECT count(*) FROM %I.%I WHERE sealed AND '
        '((kind = %L AND load_id = $1) OR (kind = %L AND load_id = $2))',
        cfg_seal_schema,cfg_seal_table,'catalog','curriculum'
    ) INTO sealed USING binding.catalog_load_id, binding.curriculum_load_id;
    IF sealed IS DISTINCT FROM 2 THEN
        RAISE EXCEPTION 'publication requires both loads sealed' USING ERRCODE='28000';
    END IF;
    IF pointer.revision<>binding.expected_pointer_revision THEN
        RAISE EXCEPTION 'pointer revision differs from the prepared binding' USING ERRCODE='40001';
    END IF;
    new_revision := pointer.revision+1;
    UPDATE atlas_ledger.release_pointer SET
        current_load_id=binding.catalog_load_id,revision=new_revision,
        manifest_sha256=binding.manifest_sha256,current_binding_id=binding.binding_id,
        updated_at=atlas_ledger.dispatch_clock()
        WHERE singleton;
    INSERT INTO atlas_ledger.release_binding_outcome (binding_id,outcome,actor)
        VALUES (binding.binding_id,'committed',in_actor);
    RETURN new_revision;
END;
$$;
""",
)


def upgrade(connection: Connection) -> None:
    for statement in STATEMENTS:
        connection.exec_driver_sql(statement)
