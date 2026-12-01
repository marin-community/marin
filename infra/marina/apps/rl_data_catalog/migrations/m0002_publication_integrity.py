# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Enforce Atlas publication integrity in Postgres."""

from sqlalchemy import Connection, text

from ..server.load_seals import SEALED_LOAD_SQLSTATE, SELECTED_LOAD_NAME, LoadKind  # noqa: TID252

OLD_ROWS = "old_rows"
NEW_ROWS = "new_rows"

CATALOG_TABLES = (
    "atlas_loads",
    "atlas_sources",
    "atlas_identity_surveys",
    "atlas_duplicate_reviews",
    "atlas_assessments",
    "atlas_packets",
    "atlas_review_current",
    "atlas_source_lifecycle",
    "atlas_source_count_evidence",
)
CURRICULUM_TABLES = (
    "curriculum_loads",
    "curriculum_sources",
    "curriculum_nodes",
    "curriculum_ancestors",
    "curriculum_tasks",
    "curriculum_matches",
    "curriculum_statistics",
    "curriculum_confidence",
)
PUBLICATION_FOREIGN_KEYS = (
    ("atlas_published_releases", "atlas_published_catalog_fk", "(catalog_load_id) REFERENCES atlas_loads(load_id)"),
    (
        "atlas_published_releases",
        "atlas_published_curriculum_fk",
        "(curriculum_load_id) REFERENCES curriculum_loads(load_id)",
    ),
    (
        "atlas_publication_current",
        "atlas_current_manifest_fk",
        "(manifest_sha256) REFERENCES atlas_published_releases(manifest_sha256)",
    ),
)

LOAD_SEAL_STATEMENTS = (
    f"""
    CREATE TABLE atlas_load_seals (
        kind TEXT NOT NULL CHECK (kind IN ('{LoadKind.CATALOG}', '{LoadKind.CURRICULUM}')),
        load_id TEXT NOT NULL,
        sealed BOOLEAN NOT NULL DEFAULT FALSE,
        PRIMARY KEY (kind, load_id)
    )
    """,
    """
    CREATE FUNCTION atlas_seal_load(kind TEXT, load_id TEXT)
    RETURNS void LANGUAGE sql STRICT SET search_path FROM CURRENT AS $$
        INSERT INTO atlas_load_seals VALUES ($1, $2, TRUE)
        ON CONFLICT ON CONSTRAINT atlas_load_seals_pkey
        DO UPDATE SET sealed = TRUE WHERE NOT atlas_load_seals.sealed
    $$
    """,
    f"""
    CREATE FUNCTION atlas_guard_load_write()
    RETURNS trigger LANGUAGE plpgsql SET search_path FROM CURRENT AS $$
    DECLARE
        affected TEXT[];
        affected_load TEXT;
        is_sealed BOOLEAN;
    BEGIN
        IF TG_OP = 'INSERT' THEN
            affected := ARRAY(SELECT DISTINCT load_id FROM {NEW_ROWS} ORDER BY load_id);
        ELSIF TG_OP = 'DELETE' THEN
            affected := ARRAY(SELECT DISTINCT load_id FROM {OLD_ROWS} ORDER BY load_id);
        ELSE
            affected := ARRAY(SELECT load_id FROM {OLD_ROWS} UNION SELECT load_id FROM {NEW_ROWS} ORDER BY load_id);
        END IF;
        FOREACH affected_load IN ARRAY affected LOOP
            INSERT INTO atlas_load_seals(kind, load_id) VALUES (TG_ARGV[0], affected_load)
            ON CONFLICT DO NOTHING;
            -- Readers of the seal row can load batches concurrently. Sealing
            -- updates the same row and waits for writes already in progress.
            SELECT sealed INTO STRICT is_sealed FROM atlas_load_seals
            WHERE kind = TG_ARGV[0] AND load_id = affected_load FOR SHARE;
            IF is_sealed THEN
                RAISE EXCEPTION 'Atlas % load % is sealed', TG_ARGV[0], affected_load
                    USING ERRCODE = '{SEALED_LOAD_SQLSTATE}';
            END IF;
        END LOOP;
        RETURN NULL;
    END;
    $$
    """,
    f"""
    CREATE FUNCTION atlas_guard_seal_update()
    RETURNS trigger LANGUAGE plpgsql AS $$
    BEGIN
        IF OLD.sealed OR NEW.kind <> OLD.kind OR NEW.load_id <> OLD.load_id THEN
            RAISE EXCEPTION 'Atlas load seals are permanent' USING ERRCODE = '{SEALED_LOAD_SQLSTATE}';
        END IF;
        RETURN NEW;
    END;
    $$
    """,
    f"""
    CREATE FUNCTION atlas_reject_evidence_mutation()
    RETURNS trigger LANGUAGE plpgsql AS $$
    BEGIN
        RAISE EXCEPTION 'Atlas evidence in % rejects %', TG_TABLE_NAME, TG_OP
            USING ERRCODE = '{SEALED_LOAD_SQLSTATE}';
    END;
    $$
    """,
    f"""
    CREATE FUNCTION atlas_seal_release_selection(catalog_id TEXT, curriculum_id TEXT)
    RETURNS void LANGUAGE plpgsql SET search_path FROM CURRENT AS $$
    BEGIN
        PERFORM FROM atlas_current c JOIN atlas_loads l USING (load_id)
        WHERE c.name = '{SELECTED_LOAD_NAME}' AND c.load_id = catalog_id FOR SHARE OF c;
        IF NOT FOUND THEN
            RAISE EXCEPTION 'Atlas catalog selection changed before sealing'
                USING ERRCODE = '{SEALED_LOAD_SQLSTATE}';
        END IF;
        PERFORM FROM curriculum_current c JOIN curriculum_loads l USING (load_id)
        WHERE c.name = '{SELECTED_LOAD_NAME}' AND c.load_id = curriculum_id FOR SHARE OF c;
        IF NOT FOUND THEN
            RAISE EXCEPTION 'Atlas curriculum selection changed before sealing'
                USING ERRCODE = '{SEALED_LOAD_SQLSTATE}';
        END IF;
        PERFORM atlas_seal_load('{LoadKind.CATALOG}', catalog_id);
        PERFORM atlas_seal_load('{LoadKind.CURRICULUM}', curriculum_id);
    END;
    $$
    """,
    f"""
    CREATE FUNCTION atlas_require_publication_seals()
    RETURNS trigger LANGUAGE plpgsql SET search_path FROM CURRENT AS $$
    BEGIN
        IF EXISTS (
            SELECT FROM (
                VALUES ('{LoadKind.CATALOG}', NEW.catalog_load_id), ('{LoadKind.CURRICULUM}', NEW.curriculum_load_id)
            ) AS expected(kind, load_id)
            LEFT JOIN atlas_load_seals s USING (kind, load_id)
            WHERE s.sealed IS DISTINCT FROM TRUE
        ) THEN
            RAISE EXCEPTION 'Atlas publication requires sealed catalog and curriculum loads'
                USING ERRCODE = '{SEALED_LOAD_SQLSTATE}';
        END IF;
        RETURN NULL;
    END;
    $$
    """,
    """
    CREATE TRIGGER atlas_guard_seal_update BEFORE UPDATE ON atlas_load_seals
    FOR EACH ROW EXECUTE FUNCTION atlas_guard_seal_update()
    """,
    """
    CREATE TRIGGER atlas_require_publication_seals AFTER INSERT ON atlas_published_releases
    FOR EACH ROW EXECUTE FUNCTION atlas_require_publication_seals()
    """,
    f"""
    SELECT atlas_seal_load(kind, load_id) FROM (
        SELECT '{LoadKind.CATALOG}' AS kind, catalog_load_id AS load_id FROM atlas_published_releases
        UNION SELECT '{LoadKind.CURRICULUM}', curriculum_load_id FROM atlas_published_releases
    ) AS published ORDER BY kind, load_id
    """,
)


def upgrade(connection: Connection) -> None:
    """Install foreign keys and protect existing publications."""
    for table, name, reference in PUBLICATION_FOREIGN_KEYS:
        connection.execute(text(f"ALTER TABLE {table} ADD CONSTRAINT {name} FOREIGN KEY {reference}"))
    for statement in LOAD_SEAL_STATEMENTS:
        connection.execute(text(statement))
    for kind, tables in ((LoadKind.CATALOG, CATALOG_TABLES), (LoadKind.CURRICULUM, CURRICULUM_TABLES)):
        for table in tables:
            for event, transition in (
                ("INSERT", f"NEW TABLE AS {NEW_ROWS}"),
                ("UPDATE", f"OLD TABLE AS {OLD_ROWS} NEW TABLE AS {NEW_ROWS}"),
                ("DELETE", f"OLD TABLE AS {OLD_ROWS}"),
            ):
                connection.execute(
                    text(
                        f"CREATE TRIGGER atlas_guard_load_{event.lower()} AFTER {event} ON {table} "
                        f"REFERENCING {transition} FOR EACH STATEMENT EXECUTE FUNCTION atlas_guard_load_write('{kind}')"
                    )
                )
    for events, tables in (
        ("DELETE OR TRUNCATE", ("atlas_load_seals",)),
        (
            "UPDATE OR DELETE OR TRUNCATE",
            (
                "atlas_lifecycle_loads",
                "atlas_published_releases",
                "atlas_derived_contracts",
            ),
        ),
        ("TRUNCATE", (*CATALOG_TABLES, *CURRICULUM_TABLES)),
    ):
        for table in tables:
            connection.execute(
                text(
                    f"CREATE TRIGGER atlas_reject_evidence_mutation BEFORE {events} ON {table} "
                    "FOR EACH STATEMENT EXECUTE FUNCTION atlas_reject_evidence_mutation()"
                )
            )
