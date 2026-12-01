# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Retain release metadata while allowing archived bulk evidence to be pruned."""

from sqlalchemy import Connection

from .m0002_publication_integrity import CATALOG_TABLES, CURRICULUM_TABLES

ARCHIVED = "archived"
ELIGIBLE = "eligible"

CATALOG_PAYLOAD = (
    "atlas_items",
    "atlas_packets",
    "atlas_raw_reviews",
    "atlas_review_batch_tasks",
    "atlas_review_batch_chunks",
    "atlas_review_batches",
)
CURRICULUM_PAYLOAD = (
    "curriculum_matches",
    "curriculum_tasks",
    "curriculum_statistics",
    "curriculum_confidence",
    "curriculum_ancestors",
    "curriculum_nodes",
    "curriculum_sources",
)

STATEMENTS = (
    "ALTER TABLE atlas_load_seals ADD COLUMN pruned BOOLEAN NOT NULL DEFAULT FALSE",
    """
    CREATE TABLE atlas_pruned_loads (
        kind TEXT NOT NULL,
        load_id TEXT NOT NULL,
        archive JSONB NOT NULL,
        pruned_at TIMESTAMPTZ NOT NULL DEFAULT now(),
        transaction_id xid8 NOT NULL DEFAULT pg_current_xact_id(),
        PRIMARY KEY (kind, load_id),
        FOREIGN KEY (kind, load_id) REFERENCES atlas_load_seals(kind, load_id)
    )
    """,
    """
    CREATE FUNCTION atlas_require_retention_owner()
    RETURNS trigger LANGUAGE plpgsql AS $$
    BEGIN
        IF NOT pg_has_role(session_user, 'pg_database_owner', 'USAGE') THEN
            RAISE EXCEPTION 'Atlas retention requires the database owner' USING ERRCODE = '42501';
        END IF;
        RETURN NEW;
    END;
    $$
    """,
    """
    CREATE TRIGGER atlas_require_retention_owner BEFORE INSERT ON atlas_pruned_loads
    FOR EACH ROW EXECUTE FUNCTION atlas_require_retention_owner()
    """,
    """
    CREATE TRIGGER atlas_preserve_retention_record BEFORE UPDATE OR DELETE OR TRUNCATE ON atlas_pruned_loads
    FOR EACH STATEMENT EXECUTE FUNCTION atlas_reject_evidence_mutation()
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
            SELECT sealed INTO STRICT is_sealed FROM atlas_load_seals
            WHERE kind = TG_ARGV[0] AND load_id = affected_load FOR SHARE;
            IF is_sealed AND NOT (
                TG_OP = 'DELETE' AND pg_has_role(session_user, 'pg_database_owner', 'USAGE') AND EXISTS (
                    SELECT FROM atlas_pruned_loads WHERE kind = TG_ARGV[0] AND load_id = affected_load
                    AND transaction_id = pg_current_xact_id_if_assigned()
                )
            ) THEN
                RAISE EXCEPTION 'Atlas % load % is sealed', TG_ARGV[0], affected_load USING ERRCODE = '23514';
            END IF;
        END LOOP;
        RETURN NULL;
    END;
    $$
    """,
    """
    CREATE OR REPLACE FUNCTION atlas_guard_seal_update()
    RETURNS trigger LANGUAGE plpgsql SET search_path FROM CURRENT AS $$
    BEGIN
        IF (NEW.kind, NEW.load_id) <> (OLD.kind, OLD.load_id) OR (OLD.sealed AND NOT (
            NEW.sealed AND NEW.pruned AND NOT OLD.pruned
            AND pg_has_role(session_user, 'pg_database_owner', 'USAGE') AND EXISTS (
                SELECT FROM atlas_pruned_loads WHERE kind = OLD.kind AND load_id = OLD.load_id
                AND transaction_id = pg_current_xact_id_if_assigned()
            )
        )) OR (NOT OLD.sealed AND NEW.pruned) THEN
            RAISE EXCEPTION 'Atlas load seals are permanent' USING ERRCODE = '23514';
        END IF;
        RETURN NEW;
    END;
    $$
    """,
    """
    CREATE FUNCTION atlas_require_online_load(load_kind TEXT, target_id TEXT)
    RETURNS void LANGUAGE plpgsql SET search_path FROM CURRENT AS $$
    DECLARE archived BOOLEAN;
    BEGIN
        -- Row locking also fences transactions with a snapshot from before pruning.
        SELECT pruned INTO archived FROM atlas_load_seals WHERE kind = load_kind AND load_id = target_id FOR SHARE;
        IF archived THEN
            RAISE EXCEPTION 'Atlas % load % has been archived', load_kind, target_id USING ERRCODE = '23514';
        END IF;
    END;
    $$
    """,
    """
    CREATE FUNCTION atlas_guard_online_selection()
    RETURNS trigger LANGUAGE plpgsql SET search_path FROM CURRENT AS $$
    DECLARE published atlas_published_releases%ROWTYPE;
    BEGIN
        CASE TG_TABLE_NAME
        WHEN 'atlas_current', 'atlas_audit_samples' THEN
            PERFORM atlas_require_online_load('catalog', NEW.load_id);
        WHEN 'curriculum_current' THEN
            PERFORM atlas_require_online_load('curriculum', NEW.load_id);
            PERFORM atlas_require_online_load('curriculum', NEW.previous_load_id);
        WHEN 'atlas_published_releases' THEN
            PERFORM atlas_require_online_load('catalog', NEW.catalog_load_id);
            PERFORM atlas_require_online_load('curriculum', NEW.curriculum_load_id);
        WHEN 'atlas_publication_current' THEN
            SELECT * INTO published FROM atlas_published_releases WHERE manifest_sha256 = NEW.manifest_sha256;
            PERFORM atlas_require_online_load('catalog', published.catalog_load_id);
            PERFORM atlas_require_online_load('curriculum', published.curriculum_load_id);
        END CASE;
        RETURN NEW;
    END;
    $$
    """,
    f"""
    CREATE FUNCTION atlas_retention_status(load_kind TEXT, target_id TEXT)
    RETURNS TEXT LANGUAGE plpgsql STABLE SET search_path FROM CURRENT AS $$
    BEGIN
        IF load_kind NOT IN ('catalog', 'curriculum') THEN
            RAISE EXCEPTION 'Unknown Atlas load kind %', load_kind;
        END IF;
        IF EXISTS (SELECT FROM atlas_pruned_loads WHERE kind = load_kind AND load_id = target_id) THEN
            RETURN '{ARCHIVED}';
        END IF;
        IF load_kind = 'catalog' THEN
            IF NOT EXISTS (SELECT FROM atlas_loads WHERE load_id = target_id) THEN RETURN 'missing'; END IF;
            IF EXISTS (SELECT FROM atlas_current WHERE load_id = target_id) THEN RETURN 'selected'; END IF;
            IF EXISTS (SELECT FROM atlas_audit_samples WHERE load_id = target_id) THEN RETURN 'audit samples'; END IF;
        ELSE
            IF NOT EXISTS (SELECT FROM curriculum_loads WHERE load_id = target_id) THEN RETURN 'missing'; END IF;
            IF EXISTS (SELECT FROM curriculum_current WHERE target_id IN (load_id, previous_load_id)) THEN
                RETURN 'selected';
            END IF;
        END IF;
        IF EXISTS (
            SELECT FROM atlas_publication_current JOIN atlas_published_releases USING (manifest_sha256)
            WHERE target_id = CASE load_kind WHEN 'catalog' THEN catalog_load_id ELSE curriculum_load_id END
        ) THEN
            RETURN 'current publication';
        END IF;
        IF NOT EXISTS (SELECT FROM atlas_load_seals WHERE kind = load_kind AND load_id = target_id AND sealed) THEN
            RETURN 'unsealed';
        END IF;
        RETURN '{ELIGIBLE}';
    END;
    $$
    """,
    f"""
    CREATE FUNCTION atlas_prune_load(load_kind TEXT, target_id TEXT, archive_ref JSONB)
    RETURNS TEXT LANGUAGE plpgsql SET search_path FROM CURRENT AS $$
    DECLARE
        status TEXT;
        relation TEXT;
    BEGIN
        IF NOT pg_has_role(session_user, 'pg_database_owner', 'USAGE') THEN
            RAISE EXCEPTION 'Atlas retention requires the database owner' USING ERRCODE = '42501';
        END IF;
        IF current_setting('transaction_isolation') <> 'read committed' THEN
            RAISE EXCEPTION 'Atlas retention requires read committed isolation';
        END IF;
        LOCK TABLE atlas_current, curriculum_current, atlas_published_releases, atlas_publication_current,
            atlas_audit_samples IN SHARE ROW EXCLUSIVE MODE;
        status := atlas_retention_status(load_kind, target_id);
        IF status = '{ARCHIVED}' THEN RETURN status; END IF;
        IF status <> '{ELIGIBLE}' THEN
            RAISE EXCEPTION 'Cannot prune Atlas % load % (%)', load_kind, target_id, status USING ERRCODE = '23514';
        END IF;
        INSERT INTO atlas_pruned_loads(kind, load_id, archive) VALUES (load_kind, target_id, archive_ref);
        UPDATE atlas_load_seals SET pruned = TRUE WHERE kind = load_kind AND load_id = target_id;
        FOREACH relation IN ARRAY CASE load_kind
            WHEN 'catalog' THEN ARRAY{list(CATALOG_PAYLOAD)}
            ELSE ARRAY{list(CURRICULUM_PAYLOAD)}
        END LOOP
            EXECUTE format('DELETE FROM %I WHERE load_id = $1', relation) USING target_id;
        END LOOP;
        RETURN 'pruned';
    END;
    $$
    """,
    "REVOKE EXECUTE ON FUNCTION atlas_prune_load(TEXT, TEXT, JSONB) FROM PUBLIC",
    "GRANT EXECUTE ON FUNCTION atlas_prune_load(TEXT, TEXT, JSONB) TO pg_database_owner",
)


def upgrade(connection: Connection) -> None:
    """Install explicit retention and fence bulk evidence writes for sealed loads."""
    for statement in STATEMENTS:
        connection.exec_driver_sql(statement)
    for table in (
        "atlas_current",
        "curriculum_current",
        "atlas_published_releases",
        "atlas_publication_current",
        "atlas_audit_samples",
    ):
        connection.exec_driver_sql(
            f"CREATE TRIGGER atlas_guard_online_selection BEFORE INSERT OR UPDATE ON {table} "
            "FOR EACH ROW EXECUTE FUNCTION atlas_guard_online_selection()"
        )
    for kind, tables, guarded in (
        ("catalog", CATALOG_PAYLOAD, CATALOG_TABLES),
        ("curriculum", CURRICULUM_PAYLOAD, CURRICULUM_TABLES),
    ):
        for table in (table for table in tables if table not in guarded):
            for event, transition in (
                ("INSERT", "NEW TABLE AS new_rows"),
                ("UPDATE", "OLD TABLE AS old_rows NEW TABLE AS new_rows"),
                ("DELETE", "OLD TABLE AS old_rows"),
            ):
                connection.exec_driver_sql(
                    f"CREATE TRIGGER atlas_guard_load_{event.lower()} AFTER {event} ON {table} "
                    f"REFERENCING {transition} FOR EACH STATEMENT EXECUTE FUNCTION atlas_guard_load_write('{kind}')"
                )
            connection.exec_driver_sql(
                f"CREATE TRIGGER atlas_reject_evidence_mutation BEFORE TRUNCATE ON {table} "
                "FOR EACH STATEMENT EXECUTE FUNCTION atlas_reject_evidence_mutation()"
            )
