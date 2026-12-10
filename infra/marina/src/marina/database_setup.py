# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Privileged Postgres setup for Marina's dynamic applets."""

import re

from sqlalchemy import text
from sqlalchemy.engine import Engine

APPLET_READER_ROLE = "marina_reader"
PUBLIC_APPLET_READER_ROLE = "marina_public_ro"
PUBLIC_APPLET_READ_TABLES = ("applets", "applet_versions", "blobs", "applet_files", "applet_hosts")
APPLET_ROLE_PREFIX = "applet_"
MARINA_SCHEMA = "marina"
DEFAULT_SERVICE_ROLE = "marina"
LOOM_DATABASE_USER = "loom-vm@hai-gcp-models.iam"
PROVISION_APPLET_FUNCTION = f"{MARINA_SCHEMA}.provision_applet"
POSTGRES_ROLE_PATTERN = re.compile(r"^[A-Za-z0-9_@.\-]+$")


def _quoted_role(role: str) -> str:
    if not POSTGRES_ROLE_PATTERN.fullmatch(role):
        raise ValueError(f"invalid Postgres role {role!r}")
    return '"' + role.replace('"', '""') + '"'


def public_applet_reader_grant_sql(role: str = PUBLIC_APPLET_READER_ROLE) -> str:
    """Grant read-only registry access to ``role`` when that role exists in Postgres.

    The public applet reader deployment connects to a read-only replica as
    ``marina_public_ro`` and only reads the applet metadata, blobs, files, and host
    bindings tables; guarding on ``pg_roles`` keeps local disposable databases working
    without requiring pre-created cluster roles.
    """
    quoted_role = _quoted_role(role)
    tables = ", ".join(f'"{MARINA_SCHEMA}"."{table}"' for table in PUBLIC_APPLET_READ_TABLES)
    return f"""DO $$
    BEGIN
        IF EXISTS (SELECT 1 FROM pg_roles WHERE rolname = '{role}') THEN
            GRANT USAGE ON SCHEMA "{MARINA_SCHEMA}" TO {quoted_role};
            GRANT SELECT ON {tables} TO {quoted_role};
        END IF;
    END
    $$"""


def applet_provisioning_statements(service_role: str = DEFAULT_SERVICE_ROLE) -> tuple[str, ...]:
    """SQL an administrator runs once to let Marina provision constrained applet roles."""
    service = _quoted_role(service_role)
    return (
        "CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public",
        "CREATE EXTENSION IF NOT EXISTS pg_trgm WITH SCHEMA public",
        f"CREATE SCHEMA IF NOT EXISTS {MARINA_SCHEMA} AUTHORIZATION {service}",
        f"GRANT ALL ON SCHEMA {MARINA_SCHEMA} TO {service}",
        f"""DO $$
        BEGIN
            CREATE ROLE {APPLET_READER_ROLE} NOLOGIN;
        EXCEPTION WHEN duplicate_object THEN
            ALTER ROLE {APPLET_READER_ROLE} NOLOGIN;
        END
        $$""",
        "REVOKE CREATE ON SCHEMA public FROM PUBLIC",
        f"GRANT USAGE ON SCHEMA public TO {APPLET_READER_ROLE}",
        f"""CREATE OR REPLACE FUNCTION {PROVISION_APPLET_FUNCTION}(applet_id UUID)
        RETURNS TEXT
        LANGUAGE plpgsql
        SECURITY DEFINER
        SET search_path = pg_catalog
        AS $$
        DECLARE
            applet_role TEXT := '{APPLET_ROLE_PREFIX}' || replace(applet_id::TEXT, '-', '');
        BEGIN
            IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = applet_role) THEN
                EXECUTE format('CREATE ROLE %I NOLOGIN', applet_role);
            END IF;
            EXECUTE format('GRANT {APPLET_READER_ROLE} TO %I', applet_role);
            EXECUTE format('GRANT %I TO %I', applet_role, {service_role!r});
            EXECUTE format('CREATE SCHEMA IF NOT EXISTS %I AUTHORIZATION %I', applet_role, applet_role);
            EXECUTE format('ALTER SCHEMA %I OWNER TO %I', applet_role, applet_role);
            EXECUTE format('GRANT USAGE ON SCHEMA %I TO {APPLET_READER_ROLE}', applet_role);
            RETURN applet_role;
        END
        $$""",
        f"REVOKE ALL ON FUNCTION {PROVISION_APPLET_FUNCTION}(UUID) FROM PUBLIC",
        f"GRANT EXECUTE ON FUNCTION {PROVISION_APPLET_FUNCTION}(UUID) TO {service}",
    )


def ensure_applet_provisioning(engine: Engine) -> None:
    """Install provisioning as a local admin, or verify an operator already installed it."""
    with engine.begin() as connection:
        service_role, can_create_role = connection.execute(
            text("SELECT current_user, rolcreaterole OR rolsuper FROM pg_roles WHERE rolname = current_user")
        ).one()
        installed = connection.execute(
            text(f"SELECT to_regprocedure('{PROVISION_APPLET_FUNCTION}(uuid)') IS NOT NULL")
        ).scalar_one()
        if installed:
            return
        if not can_create_role:
            raise RuntimeError("an administrator must install marina.provision_applet before marina migrate")
        for statement in applet_provisioning_statements(service_role):
            connection.execute(text(statement))
