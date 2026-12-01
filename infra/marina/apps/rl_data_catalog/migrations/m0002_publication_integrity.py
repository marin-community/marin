# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Enforce publication and identity measurement integrity in Postgres."""

from sqlalchemy import Connection, text

from ..server.load_seals import SEALED_LOAD_SQLSTATE, LoadKind  # noqa: TID252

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
    (
        "atlas_identity_measurement_current",
        "atlas_current_identity_fk",
        "(load_id, measurement_id) REFERENCES atlas_identity_measurements(load_id, measurement_id)",
    ),
    (
        "atlas_identity_measurement_reviews",
        "atlas_identity_review_measurement_fk",
        "(load_id, measurement_id) REFERENCES atlas_identity_measurements(load_id, measurement_id)",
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
    CREATE FUNCTION atlas_seal_published_loads()
    RETURNS trigger LANGUAGE plpgsql SET search_path FROM CURRENT AS $$
    BEGIN
        PERFORM atlas_seal_load('{LoadKind.CATALOG}', NEW.catalog_load_id);
        PERFORM atlas_seal_load('{LoadKind.CURRICULUM}', NEW.curriculum_load_id);
        RETURN NULL;
    END;
    $$
    """,
    """
    CREATE TRIGGER atlas_guard_seal_update BEFORE UPDATE ON atlas_load_seals
    FOR EACH ROW EXECUTE FUNCTION atlas_guard_seal_update()
    """,
    """
    CREATE TRIGGER atlas_seal_published_loads AFTER INSERT ON atlas_published_releases
    FOR EACH ROW EXECUTE FUNCTION atlas_seal_published_loads()
    """,
    f"""
    SELECT atlas_seal_load(kind, load_id) FROM (
        SELECT '{LoadKind.CATALOG}' AS kind, catalog_load_id AS load_id FROM atlas_published_releases
        UNION SELECT '{LoadKind.CURRICULUM}', curriculum_load_id FROM atlas_published_releases
    ) AS published ORDER BY kind, load_id
    """,
    """
    ALTER TABLE atlas_identity_measurements ADD COLUMN sealed BOOLEAN NOT NULL DEFAULT FALSE
    """,
    f"""
    CREATE FUNCTION atlas_guard_identity_measurement()
    RETURNS trigger LANGUAGE plpgsql AS $$
    BEGIN
        IF OLD.sealed OR NOT NEW.sealed OR
            (NEW.load_id, NEW.measurement_id, NEW.metadata)
            IS DISTINCT FROM (OLD.load_id, OLD.measurement_id, OLD.metadata) THEN
            RAISE EXCEPTION 'Atlas identity measurements are immutable' USING ERRCODE = '{SEALED_LOAD_SQLSTATE}';
        END IF;
        RETURN NEW;
    END;
    $$
    """,
    """
    CREATE FUNCTION atlas_seal_identity_measurement()
    RETURNS trigger LANGUAGE plpgsql SET search_path FROM CURRENT AS $$
    BEGIN
        UPDATE atlas_identity_measurements SET sealed = TRUE
        WHERE load_id = NEW.load_id AND measurement_id = NEW.measurement_id AND NOT sealed;
        RETURN NULL;
    END;
    $$
    """,
    f"""
    CREATE FUNCTION atlas_guard_identity_review_insert()
    RETURNS trigger LANGUAGE plpgsql SET search_path FROM CURRENT AS $$
    DECLARE
        measurement RECORD;
        is_sealed BOOLEAN;
    BEGIN
        FOR measurement IN SELECT DISTINCT load_id, measurement_id FROM new_reviews ORDER BY load_id, measurement_id LOOP
            SELECT sealed INTO is_sealed FROM atlas_identity_measurements
            WHERE load_id = measurement.load_id AND measurement_id = measurement.measurement_id FOR SHARE;
            IF is_sealed THEN
                RAISE EXCEPTION 'Atlas identity measurement %/% is sealed',
                    measurement.load_id, measurement.measurement_id USING ERRCODE = '{SEALED_LOAD_SQLSTATE}';
            END IF;
        END LOOP;
        RETURN NULL;
    END;
    $$
    """,
    """
    CREATE TRIGGER atlas_guard_identity_measurement BEFORE UPDATE ON atlas_identity_measurements
    FOR EACH ROW EXECUTE FUNCTION atlas_guard_identity_measurement()
    """,
    """
    CREATE TRIGGER atlas_seal_identity_measurement
    AFTER INSERT OR UPDATE ON atlas_identity_measurement_current
    FOR EACH ROW EXECUTE FUNCTION atlas_seal_identity_measurement()
    """,
    """
    CREATE TRIGGER atlas_guard_identity_review_insert AFTER INSERT ON atlas_identity_measurement_reviews
    REFERENCING NEW TABLE AS new_reviews FOR EACH STATEMENT EXECUTE FUNCTION atlas_guard_identity_review_insert()
    """,
    """
    UPDATE atlas_identity_measurements m SET sealed = TRUE
    FROM atlas_identity_measurement_current c
    WHERE (m.load_id, m.measurement_id) = (c.load_id, c.measurement_id) AND NOT m.sealed
    """,
)


def upgrade(connection: Connection) -> None:
    """Install foreign keys and protect existing publications and selected measurements."""
    for table, name, reference in PUBLICATION_FOREIGN_KEYS:
        connection.execute(text(f"ALTER TABLE {table} ADD CONSTRAINT {name} FOREIGN KEY {reference}"))
    for statement in LOAD_SEAL_STATEMENTS:
        connection.execute(text(statement))
    for kind, tables in ((LoadKind.CATALOG, CATALOG_TABLES), (LoadKind.CURRICULUM, CURRICULUM_TABLES)):
        for table in tables:
            for event, transition in (
                ("INSERT", "NEW TABLE AS new_rows"),
                ("UPDATE", "OLD TABLE AS old_rows NEW TABLE AS new_rows"),
                ("DELETE", "OLD TABLE AS old_rows"),
            ):
                connection.execute(
                    text(
                        f"CREATE TRIGGER atlas_guard_load_{event.lower()} AFTER {event} ON {table} "
                        f"REFERENCING {transition} FOR EACH STATEMENT EXECUTE FUNCTION atlas_guard_load_write('{kind}')"
                    )
                )
    for events, tables in (
        ("DELETE OR TRUNCATE", ("atlas_load_seals", "atlas_identity_measurements")),
        (
            "UPDATE OR DELETE OR TRUNCATE",
            (
                "atlas_lifecycle_loads",
                "atlas_published_releases",
                "atlas_derived_contracts",
                "atlas_identity_measurement_reviews",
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
