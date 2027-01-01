# Copyright The Marin Authors
# SPDX-License-Identifier: Apache-2.0

"""Privileged Postgres setup for Marina's dynamic applets."""

import re

from sqlalchemy import text
from sqlalchemy.engine import Engine

APPLET_READER_ROLE = "marina_reader"
APPLET_GROUP_ROLE = "marina_applets"
PUBLIC_APPLET_READER_GROUP = "marina_public_reader"
PUBLIC_APPLET_READ_TABLES = ("applets", "applet_versions", "blobs", "applet_files", "applet_hosts")
APPLET_ROLE_PREFIX = "applet_"
MARINA_SCHEMA = "marina"
DEFAULT_SERVICE_ROLE = "marina"
LOOM_DATABASE_USER = "loom-vm@hai-gcp-models.iam"
PROVISION_APPLET_FUNCTION = f"{MARINA_SCHEMA}.provision_applet"
SET_APPLET_READER_ACCESS_FUNCTION = f"{MARINA_SCHEMA}.set_applet_reader_access"
POSTGRES_ROLE_PATTERN = re.compile(r"^[A-Za-z0-9_@.\-]+$")


def _quoted_role(role: str) -> str:
    if not POSTGRES_ROLE_PATTERN.fullmatch(role):
        raise ValueError(f"invalid Postgres role {role!r}")
    return '"' + role.replace('"', '""') + '"'


def public_applet_reader_grant_statements() -> tuple[str, ...]:
    """SQL granting read-only registry access to the Marina-owned public applet reader group.

    The public applet reader deployment connects to a read-only replica as a login role
    (``marina_public_ro`` in CNPG) that inherits ``marina_public_reader``. Always granting
    to this Marina-owned NOLOGIN group avoids ordering races with cluster login creation.

    Trust boundary: ``marina-public-applets`` serves only operator-reviewed public applets
    and requires registry ``SELECT`` on these tables to resolve host bindings and serve
    bundles. Because ``marina_public_ro`` has unscoped ``SELECT`` on the registry tables,
    public applet Python backends are treated as trusted with respect to registry metadata
    (per-applet private schema data remains isolated because public applet roles do not
    inherit ``marina_reader``).
    """
    tables = ", ".join(f'"{MARINA_SCHEMA}"."{table}"' for table in PUBLIC_APPLET_READ_TABLES)
    return (
        f'GRANT USAGE ON SCHEMA "{MARINA_SCHEMA}" TO {PUBLIC_APPLET_READER_GROUP}',
        f"GRANT SELECT ON {tables} TO {PUBLIC_APPLET_READER_GROUP}",
    )


def _create_nologin_role_sql(role: str) -> str:
    return f"""DO $$
        BEGIN
            CREATE ROLE {role} NOLOGIN;
        EXCEPTION WHEN duplicate_object THEN
            ALTER ROLE {role} NOLOGIN;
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
        _create_nologin_role_sql(APPLET_READER_ROLE),
        _create_nologin_role_sql(PUBLIC_APPLET_READER_GROUP),
        _create_nologin_role_sql(APPLET_GROUP_ROLE),
        f"GRANT {APPLET_GROUP_ROLE} TO {service}",
        f"""DO $$
        DECLARE
            existing_role RECORD;
        BEGIN
            FOR existing_role IN
                SELECT rolname FROM pg_roles
                WHERE rolname ~ '^{APPLET_ROLE_PREFIX}[0-9a-f]{{32}}$' AND NOT rolcanlogin
            LOOP
                EXECUTE format('GRANT %I TO {APPLET_GROUP_ROLE}', existing_role.rolname);
            END LOOP;
        END
        $$""",
        "REVOKE CREATE ON SCHEMA public FROM PUBLIC",
        f"GRANT USAGE ON SCHEMA public TO {APPLET_READER_ROLE}",
        f"GRANT USAGE ON SCHEMA public TO {PUBLIC_APPLET_READER_GROUP}",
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
            EXECUTE format('GRANT %I TO {APPLET_GROUP_ROLE}', applet_role);
            EXECUTE format('CREATE SCHEMA IF NOT EXISTS %I AUTHORIZATION %I', applet_role, applet_role);
            EXECUTE format('ALTER SCHEMA %I OWNER TO %I', applet_role, applet_role);
            EXECUTE format('GRANT USAGE ON SCHEMA %I TO {APPLET_READER_ROLE}', applet_role);
            RETURN applet_role;
        END
        $$""",
        f"REVOKE ALL ON FUNCTION {PROVISION_APPLET_FUNCTION}(UUID) FROM PUBLIC",
        f"GRANT EXECUTE ON FUNCTION {PROVISION_APPLET_FUNCTION}(UUID) TO {service}",
        f"""CREATE OR REPLACE FUNCTION {SET_APPLET_READER_ACCESS_FUNCTION}(applet_id UUID, enabled BOOLEAN)
        RETURNS VOID
        LANGUAGE plpgsql
        SECURITY DEFINER
        SET search_path = pg_catalog
        AS $$
        DECLARE
            applet_role TEXT := '{APPLET_ROLE_PREFIX}' || replace(applet_id::TEXT, '-', '');
        BEGIN
            IF NOT EXISTS (SELECT FROM pg_roles WHERE rolname = applet_role) THEN
                RETURN;
            END IF;
            IF enabled THEN
                EXECUTE format('GRANT {APPLET_READER_ROLE} TO %I', applet_role);
            ELSE
                EXECUTE format('REVOKE {APPLET_READER_ROLE} FROM %I', applet_role);
            END IF;
        END
        $$""",
        f"REVOKE ALL ON FUNCTION {SET_APPLET_READER_ACCESS_FUNCTION}(UUID, BOOLEAN) FROM PUBLIC",
        f"GRANT EXECUTE ON FUNCTION {SET_APPLET_READER_ACCESS_FUNCTION}(UUID, BOOLEAN) TO {service}",
    )


def ensure_applet_provisioning(engine: Engine) -> None:
    """Install provisioning as a local admin, or verify an operator already installed it."""
    with engine.begin() as connection:
        service_role, can_create_role = connection.execute(
            text("SELECT current_user, rolcreaterole OR rolsuper FROM pg_roles WHERE rolname = current_user")
        ).one()
        installed = connection.execute(
            text(
                f"SELECT to_regprocedure('{PROVISION_APPLET_FUNCTION}(uuid)') IS NOT NULL "
                f"AND to_regprocedure('{SET_APPLET_READER_ACCESS_FUNCTION}(uuid,boolean)') IS NOT NULL "
                f"AND EXISTS (SELECT 1 FROM pg_roles WHERE rolname = '{PUBLIC_APPLET_READER_GROUP}') "
                f"AND EXISTS (SELECT 1 FROM pg_roles WHERE rolname = '{APPLET_GROUP_ROLE}')"
            )
        ).scalar_one()
        if installed:
            return
        if not can_create_role:
            raise RuntimeError(
                f"an administrator must install {PROVISION_APPLET_FUNCTION}, "
                f"{SET_APPLET_READER_ACCESS_FUNCTION}, {APPLET_GROUP_ROLE}, and "
                f"{PUBLIC_APPLET_READER_GROUP} before marina migrate"
            )
        for statement in applet_provisioning_statements(service_role):
            connection.execute(text(statement))
