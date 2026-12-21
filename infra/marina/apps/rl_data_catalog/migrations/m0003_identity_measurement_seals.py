# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Seal each identity measurement's review set at selection."""

from sqlalchemy import Connection, text

from ..server.load_seals import SEALED_LOAD_SQLSTATE  # noqa: TID252

NEW_ROWS = "new_reviews"

STATEMENTS = (
    """
    ALTER TABLE atlas_identity_measurement_current ADD CONSTRAINT atlas_current_identity_fk
    FOREIGN KEY (load_id, measurement_id) REFERENCES atlas_identity_measurements(load_id, measurement_id)
    """,
    """
    ALTER TABLE atlas_identity_measurement_reviews ADD CONSTRAINT atlas_identity_review_measurement_fk
    FOREIGN KEY (load_id, measurement_id) REFERENCES atlas_identity_measurements(load_id, measurement_id)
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
        FOR measurement IN SELECT DISTINCT load_id, measurement_id FROM {NEW_ROWS} ORDER BY load_id, measurement_id LOOP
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
    f"""
    CREATE TRIGGER atlas_guard_identity_review_insert AFTER INSERT ON atlas_identity_measurement_reviews
    REFERENCING NEW TABLE AS {NEW_ROWS} FOR EACH STATEMENT EXECUTE FUNCTION atlas_guard_identity_review_insert()
    """,
    """
    UPDATE atlas_identity_measurements m SET sealed = TRUE
    FROM atlas_identity_measurement_current c
    WHERE (m.load_id, m.measurement_id) = (c.load_id, c.measurement_id) AND NOT m.sealed
    """,
    """
    CREATE TRIGGER atlas_reject_identity_mutation BEFORE DELETE OR TRUNCATE ON atlas_identity_measurements
    FOR EACH STATEMENT EXECUTE FUNCTION atlas_reject_evidence_mutation()
    """,
    """
    CREATE TRIGGER atlas_reject_identity_mutation
    BEFORE UPDATE OR DELETE OR TRUNCATE ON atlas_identity_measurement_reviews
    FOR EACH STATEMENT EXECUTE FUNCTION atlas_reject_evidence_mutation()
    """,
)


def upgrade(connection: Connection) -> None:
    """Protect completed identity measurements and backfill selected ones."""
    for statement in STATEMENTS:
        connection.execute(text(statement))
