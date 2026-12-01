# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Enforce the lifetime of Atlas release evidence in Postgres."""

from sqlalchemy import Connection, text

CATALOG_TABLES = (
    "atlas_loads",
    "atlas_sources",
    "atlas_identity_surveys",
    "atlas_duplicate_reviews",
    "atlas_assessments",
    "atlas_packets",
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

LOAD_SEAL_STATEMENTS = (
    """
    CREATE TABLE IF NOT EXISTS atlas_load_seals (
        kind TEXT NOT NULL CHECK (kind IN ('catalog', 'curriculum')),
        load_id TEXT NOT NULL,
        sealed BOOLEAN NOT NULL DEFAULT FALSE,
        PRIMARY KEY (kind, load_id)
    )
    """,
    """
    CREATE OR REPLACE FUNCTION atlas_seal_load(kind TEXT, load_id TEXT)
    RETURNS void LANGUAGE sql STRICT SET search_path FROM CURRENT AS $$
        INSERT INTO atlas_load_seals VALUES ($1, $2, TRUE)
        ON CONFLICT ON CONSTRAINT atlas_load_seals_pkey
        DO UPDATE SET sealed = TRUE WHERE NOT atlas_load_seals.sealed
    $$
    """,
    """
    CREATE OR REPLACE FUNCTION atlas_guard_load_write()
    RETURNS trigger LANGUAGE plpgsql SET search_path FROM CURRENT AS $$
    DECLARE
        affected TEXT[];
        affected_load TEXT;
        is_sealed BOOLEAN;
    BEGIN
        IF TG_OP = 'INSERT' THEN
            affected := ARRAY(SELECT DISTINCT load_id FROM new_rows ORDER BY load_id);
        ELSIF TG_OP = 'DELETE' THEN
            affected := ARRAY(SELECT DISTINCT load_id FROM old_rows ORDER BY load_id);
        ELSE
            affected := ARRAY(SELECT load_id FROM old_rows UNION SELECT load_id FROM new_rows ORDER BY load_id);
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
                    USING ERRCODE = '23514';
            END IF;
        END LOOP;
        RETURN NULL;
    END;
    $$
    """,
    """
    CREATE OR REPLACE FUNCTION atlas_guard_seal_update()
    RETURNS trigger LANGUAGE plpgsql AS $$
    BEGIN
        IF OLD.sealed OR NEW.kind <> OLD.kind OR NEW.load_id <> OLD.load_id THEN
            RAISE EXCEPTION 'Atlas load seals are permanent' USING ERRCODE = '23514';
        END IF;
        RETURN NEW;
    END;
    $$
    """,
    """
    CREATE OR REPLACE FUNCTION atlas_reject_evidence_mutation()
    RETURNS trigger LANGUAGE plpgsql AS $$
    BEGIN
        RAISE EXCEPTION 'Atlas evidence in % rejects %', TG_TABLE_NAME, TG_OP
            USING ERRCODE = '23514';
    END;
    $$
    """,
    """
    CREATE OR REPLACE FUNCTION atlas_seal_selected_load()
    RETURNS trigger LANGUAGE plpgsql SET search_path FROM CURRENT AS $$
    BEGIN
        PERFORM atlas_seal_load(TG_ARGV[0], NEW.load_id);
        RETURN NULL;
    END;
    $$
    """,
    """
    CREATE OR REPLACE FUNCTION atlas_seal_published_loads()
    RETURNS trigger LANGUAGE plpgsql SET search_path FROM CURRENT AS $$
    BEGIN
        PERFORM atlas_seal_load('catalog', NEW.catalog_load_id);
        PERFORM atlas_seal_load('curriculum', NEW.curriculum_load_id);
        RETURN NULL;
    END;
    $$
    """,
    """
    CREATE OR REPLACE TRIGGER atlas_guard_seal_update BEFORE UPDATE ON atlas_load_seals
    FOR EACH ROW EXECUTE FUNCTION atlas_guard_seal_update()
    """,
    """
    CREATE OR REPLACE TRIGGER atlas_seal_selected_load AFTER INSERT OR UPDATE ON atlas_current
    FOR EACH ROW EXECUTE FUNCTION atlas_seal_selected_load('catalog')
    """,
    """
    CREATE OR REPLACE TRIGGER atlas_seal_selected_load AFTER INSERT OR UPDATE ON curriculum_current
    FOR EACH ROW EXECUTE FUNCTION atlas_seal_selected_load('curriculum')
    """,
    """
    CREATE OR REPLACE TRIGGER atlas_seal_lifecycle_load AFTER INSERT ON atlas_lifecycle_loads
    FOR EACH ROW EXECUTE FUNCTION atlas_seal_selected_load('catalog')
    """,
    """
    CREATE OR REPLACE TRIGGER atlas_seal_published_loads AFTER INSERT ON atlas_published_releases
    FOR EACH ROW EXECUTE FUNCTION atlas_seal_published_loads()
    """,
    """
    INSERT INTO atlas_load_seals (kind, load_id, sealed)
    SELECT kind, load_id, TRUE FROM (
        SELECT 'catalog' AS kind, load_id FROM atlas_lifecycle_loads
        UNION SELECT 'catalog', load_id FROM atlas_current
        UNION SELECT 'catalog', catalog_load_id FROM atlas_published_releases
        UNION SELECT 'curriculum', load_id FROM curriculum_current
        UNION SELECT 'curriculum', previous_load_id FROM curriculum_current
        UNION SELECT 'curriculum', curriculum_load_id FROM atlas_published_releases
    ) AS retained WHERE load_id IS NOT NULL
    ON CONFLICT (kind, load_id) DO UPDATE SET sealed = TRUE WHERE NOT atlas_load_seals.sealed
    """,
)


def install_load_seals(connection: Connection) -> None:
    for statement in LOAD_SEAL_STATEMENTS:
        connection.execute(text(statement))
    for kind, tables in (("catalog", CATALOG_TABLES), ("curriculum", CURRICULUM_TABLES)):
        for table in tables:
            for event, transition in (
                ("INSERT", "NEW TABLE AS new_rows"),
                ("UPDATE", "OLD TABLE AS old_rows NEW TABLE AS new_rows"),
                ("DELETE", "OLD TABLE AS old_rows"),
            ):
                connection.execute(
                    text(
                        f"CREATE OR REPLACE TRIGGER atlas_guard_load_{event.lower()} AFTER {event} ON {table} "
                        f"REFERENCING {transition} FOR EACH STATEMENT EXECUTE FUNCTION atlas_guard_load_write('{kind}')"
                    )
                )
    for table, events in (
        ("atlas_load_seals", "DELETE OR TRUNCATE"),
        ("atlas_lifecycle_loads", "UPDATE OR DELETE OR TRUNCATE"),
        ("atlas_published_releases", "UPDATE OR DELETE OR TRUNCATE"),
        ("atlas_derived_contracts", "UPDATE OR DELETE OR TRUNCATE"),
        ("atlas_identity_measurements", "UPDATE OR DELETE OR TRUNCATE"),
        ("atlas_identity_measurement_reviews", "UPDATE OR DELETE OR TRUNCATE"),
        *((table, "TRUNCATE") for table in (*CATALOG_TABLES, *CURRICULUM_TABLES)),
    ):
        connection.execute(
            text(
                f"CREATE OR REPLACE TRIGGER atlas_reject_evidence_mutation BEFORE {events} ON {table} "
                "FOR EACH STATEMENT EXECUTE FUNCTION atlas_reject_evidence_mutation()"
            )
        )
