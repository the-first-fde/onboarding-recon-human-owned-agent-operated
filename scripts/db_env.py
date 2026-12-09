"""Initialize or check the local PostgreSQL environment."""
from __future__ import annotations

import argparse
from collections.abc import Mapping
from dataclasses import dataclass
import os
import sys
from typing import Any

from recon.db import (APP_SCHEMA, EXPECTED_VECTOR_VERSION, DbAuthError, DbConfigError,
                      DbConnectionError, DbError, DbExtensionError, DbSettings,
                      check_database, classify_error, create_engine, load_settings)

BOOTSTRAP_LOCK_ID = 1160851501
ROLE_QUERY = """SELECT rolsuper, rolcreatedb, rolcreaterole, rolreplication, rolbypassrls,
                       rolcanlogin, rolconfig IS NULL, rolconnlimit, rolvaliduntil IS NULL
                FROM pg_roles WHERE rolname = %s"""
DB_ACL_QUERY = """SELECT coalesce(bool_or(a.grantee=0),false),
    coalesce(bool_or(a.grantee <> 0 AND a.grantee NOT IN (d.datdba, r.oid)),false)
    FROM pg_database d CROSS JOIN pg_roles r
    CROSS JOIN LATERAL aclexplode(coalesce(d.datacl, acldefault('d',d.datdba))) a
    WHERE d.datname=%s AND r.rolname=%s"""
DB_PRIV_QUERY = """SELECT has_database_privilege(%s,%s,'CONNECT'),
    has_database_privilege(%s,%s,'TEMPORARY'), has_database_privilege(%s,%s,'CREATE')"""
PUBLIC_SCHEMA_QUERY = """SELECT EXISTS (SELECT 1 FROM pg_namespace n
    CROSS JOIN LATERAL aclexplode(coalesce(n.nspacl, acldefault('n', n.nspowner))) a
    WHERE n.nspname='public' AND a.grantee=0 AND a.privilege_type='CREATE'),
    has_schema_privilege(%s,'public','CREATE')"""
SCHEMA_ACL_QUERY = """SELECT EXISTS (SELECT 1 FROM pg_namespace n
    CROSS JOIN LATERAL aclexplode(coalesce(n.nspacl, acldefault('n', n.nspowner))) a
    JOIN pg_roles r ON r.rolname=%s WHERE n.nspname=%s AND a.privilege_type='CREATE'
    AND a.grantee NOT IN (n.nspowner, r.oid))"""
EMPTY_STAGING_QUERY = """SELECT EXISTS (SELECT 1 FROM pg_namespace
    WHERE nspname NOT IN ('public', 'information_schema') AND left(nspname,3) <> 'pg_')
    OR EXISTS (SELECT 1 FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace
    WHERE n.nspname='public')"""


CREATE_ROLE_SQL = ("CREATE ROLE {} LOGIN PASSWORD {} NOSUPERUSER NOCREATEDB "
                   "NOCREATEROLE NOREPLICATION NOBYPASSRLS")
CREATE_DATABASE_SQL = "CREATE DATABASE {} TEMPLATE template0 ENCODING 'UTF8'"
REVOKE_DATABASE_SQL = "REVOKE CONNECT, TEMPORARY ON DATABASE {} FROM PUBLIC"
GRANT_DATABASE_SQL = "GRANT CONNECT, TEMPORARY ON DATABASE {} TO {}"
RENAME_DATABASE_SQL = "ALTER DATABASE {} RENAME TO {}"
CREATE_SCHEMA_SQL = "CREATE SCHEMA {} AUTHORIZATION {}"
ROLE_MEMBERSHIP_QUERY = """SELECT count(*) FROM pg_auth_members m
    JOIN pg_roles r ON r.oid=m.member WHERE r.rolname=%s"""
DATABASE_OWNERS_QUERY = """SELECT datname, pg_get_userbyid(datdba)
    FROM pg_database WHERE datname IN (%s, %s)"""
DATABASE_SETTINGS_QUERY = """SELECT EXISTS (SELECT 1 FROM pg_db_role_setting s
    JOIN pg_database d ON d.oid=s.setdatabase WHERE d.datname=%s
    AND (s.setrole=0 OR s.setrole=(SELECT oid FROM pg_roles WHERE rolname=%s)))"""
OTHER_SCHEMA_PRIVILEGES_QUERY = """SELECT count(*) FROM pg_namespace
    WHERE nspname <> %s AND left(nspname,3) <> 'pg_'
    AND has_schema_privilege(%s, oid, 'CREATE')"""
EXTENSION_QUERY = """SELECT e.extversion, n.nspname FROM pg_extension e
    JOIN pg_namespace n ON n.oid=e.extnamespace WHERE e.extname='vector'"""


@dataclass(frozen=True)
class BootstrapConfig:
    """Validated bootstrap configuration with secrets held in redacted settings."""
    admin: DbSettings
    app: DbSettings
    role: str
    database: str
    staging: str


def _config(environ: Mapping[str, str]) -> BootstrapConfig:
    admin_url = environ.get("RECON_DB_ADMIN_URL")
    password = environ.get("RECON_DB_APP_PASSWORD")
    if not admin_url or not password:
        raise DbConfigError("RECON_DB_ADMIN_URL and RECON_DB_APP_PASSWORD are required")
    app, admin = load_settings(environ), DbSettings(admin_url)
    a, b = admin.connection_parameters(), app.connection_parameters()
    if (a["host"], a["port"]) != (b["host"], b["port"]):
        raise DbConfigError("Admin and application URLs must target the same server")
    role, dbname = str(b["user"]), str(b["dbname"])
    if a["dbname"] != "postgres":
        raise DbConfigError("Admin URL must target the postgres database")
    if not role or not dbname or role == a["user"] or dbname in {"postgres", "template0", "template1"}:
        raise DbConfigError("Application role and database must be distinct from system objects")
    staging = dbname + "__bootstrap"
    if dbname.endswith("__bootstrap") or len(staging.encode("utf-8")) > 63 or len(role.encode("utf-8")) > 63:
        raise DbConfigError("Application database or role name is invalid or too long")
    if b["password"] != password:
        raise DbConfigError("Application URL password and bootstrap password differ")
    if any(len(p) < 12 or p.lower().startswith("change-me") for p in (password, str(a["password"]))):
        raise DbConfigError("Admin and application passwords must be non-placeholder and at least 12 characters")
    return BootstrapConfig(admin, app, role, dbname, staging)


def _ensure_role(conn: Any, cfg: BootstrapConfig, sql: Any) -> None:
    cur = conn.cursor()
    cur.execute(ROLE_QUERY, (cfg.role,))
    attrs = cur.fetchone()
    if attrs is None:
        encrypted = conn.pgconn.encrypt_password(cfg.app.connection_parameters()["password"].encode(), cfg.role.encode(), b"scram-sha-256").decode()
        cur.execute(sql.SQL(CREATE_ROLE_SQL).format(sql.Identifier(cfg.role), sql.Literal(encrypted)))
    elif attrs != (False, False, False, False, False, True, True, -1, True):
        raise DbConfigError("Existing application role has unexpected attributes")
    cur.execute(ROLE_MEMBERSHIP_QUERY, (cfg.role,))
    if cur.fetchone()[0]:
        raise DbConfigError("Application role has unexpected memberships")


def _check_db_acl(cur: Any, cfg: BootstrapConfig, name: str) -> None:
    cur.execute(DB_ACL_QUERY, (name, cfg.role))
    public, others = cur.fetchone()
    cur.execute(DB_PRIV_QUERY, (cfg.role, name, cfg.role, name, cfg.role, name))
    connect, temp, create = cur.fetchone()
    if public or others or not connect or not temp or create:
        raise DbConfigError("Existing database privileges differ")


def _ensure_database(conn: Any, cfg: BootstrapConfig, psycopg: Any, sql: Any) -> None:
    cur = conn.cursor()
    cur.execute(DATABASE_OWNERS_QUERY, (cfg.database, cfg.staging))
    owners = dict(cur.fetchall())
    if cfg.database in owners and cfg.staging in owners:
        raise DbConfigError("Both final and bootstrap databases exist")
    owner = str(cfg.admin.connection_parameters()["user"])
    if cfg.database in owners:
        if owners[cfg.database] != owner:
            raise DbConfigError("Existing database owner differs")
    else:
        if cfg.staging in owners:
            if owners[cfg.staging] != owner:
                raise DbConfigError("Bootstrap database owner differs")
            with psycopg.connect(cfg.admin.psycopg_conninfo(), dbname=cfg.staging) as stage:
                if stage.execute(EMPTY_STAGING_QUERY).fetchone()[0]:
                    raise DbConfigError("Bootstrap database is not empty")
        else:
            cur.execute(sql.SQL(CREATE_DATABASE_SQL).format(sql.Identifier(cfg.staging)))
        cur.execute(sql.SQL(REVOKE_DATABASE_SQL).format(sql.Identifier(cfg.staging)))
        cur.execute(sql.SQL(GRANT_DATABASE_SQL).format(sql.Identifier(cfg.staging), sql.Identifier(cfg.role)))
        _check_db_acl(cur, cfg, cfg.staging)
        cur.execute(sql.SQL(RENAME_DATABASE_SQL).format(sql.Identifier(cfg.staging), sql.Identifier(cfg.database)))
    _check_db_acl(cur, cfg, cfg.database)
    cur.execute(DATABASE_SETTINGS_QUERY, (cfg.database, cfg.role))
    if cur.fetchone()[0]:
        raise DbConfigError("Application role has database-specific settings")


def _ensure_schema(cfg: BootstrapConfig, psycopg: Any, sql: Any) -> None:
    with psycopg.connect(cfg.admin.psycopg_conninfo(), dbname=cfg.database) as conn:
        cur = conn.cursor()
        cur.execute("SELECT nspowner::regrole::text FROM pg_namespace WHERE nspname=%s", (APP_SCHEMA,))
        schema = cur.fetchone()
        if schema is None:
            cur.execute(sql.SQL(CREATE_SCHEMA_SQL).format(sql.Identifier(APP_SCHEMA), sql.Identifier(cfg.role)))
        elif schema[0] != cfg.role:
            raise DbConfigError("Existing schema owner differs")
        cur.execute(PUBLIC_SCHEMA_QUERY, (cfg.role,))
        if any(cur.fetchone()):
            raise DbConfigError("Public schema permits CREATE")
        cur.execute(OTHER_SCHEMA_PRIVILEGES_QUERY, (APP_SCHEMA, cfg.role))
        if cur.fetchone()[0]:
            raise DbConfigError("Application role can create in another schema")
        cur.execute(SCHEMA_ACL_QUERY, (cfg.role, APP_SCHEMA))
        if cur.fetchone()[0]:
            raise DbConfigError("Application schema has unexpected CREATE grants")
        cur.execute(EXTENSION_QUERY)
        extension = cur.fetchone()
        if extension is None:
            cur.execute("CREATE EXTENSION vector WITH SCHEMA public")
            cur.execute("SELECT extversion FROM pg_extension WHERE extname='vector'")
            extension = (cur.fetchone()[0], "public")
        if extension != (EXPECTED_VECTOR_VERSION, "public"):
            raise DbExtensionError("Existing vector extension version or schema differs")


def _check_app_login(cfg: BootstrapConfig, psycopg: Any) -> None:
    with psycopg.connect(cfg.app.psycopg_conninfo()) as conn:
        conn.execute("SELECT 1").fetchone()


def bootstrap(environ: Mapping[str, str] | None = None) -> None:
    """Initialize or validate a local database while holding the advisory lock."""
    cfg = _config(os.environ if environ is None else environ)
    try:
        import psycopg
        from psycopg import sql
    except ImportError:
        raise DbConfigError('Database dependencies are missing; run pip install -e ".[db]"') from None
    failure = None
    try:
        with psycopg.connect(cfg.admin.psycopg_conninfo(), autocommit=True) as conn:
            conn.execute("SELECT pg_advisory_lock(%s)", (BOOTSTRAP_LOCK_ID,))
            _ensure_role(conn, cfg, sql)
            _ensure_database(conn, cfg, psycopg, sql)
            _ensure_schema(cfg, psycopg, sql)
            _check_app_login(cfg, psycopg)
    except psycopg.Error as exc:
        failure = classify_error(exc)
    if failure:
        raise failure


def main(argv: list[str] | None = None) -> int:
    """Run the bootstrap or health-check command and return an exit status."""
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=("bootstrap", "check"))
    args = parser.parse_args(argv)
    try:
        if args.command == "bootstrap":
            bootstrap()
            print("Bootstrap complete")
        else:
            engine = create_engine(load_settings())
            try:
                health = check_database(engine)
            finally:
                engine.dispose()
            version = f"{health.server_version // 10000}.{health.server_version % 10000}"
            print(f"PostgreSQL {version}, vector {health.extension_version}, timezone {health.timezone}: OK")
        return 0
    except DbError as exc:
        print(f"{type(exc).__name__}: {exc}", file=sys.stderr)
        return {DbConfigError: 2, DbAuthError: 3, DbConnectionError: 4, DbExtensionError: 5}.get(type(exc), 1)


if __name__ == "__main__":
    sys.exit(main())
