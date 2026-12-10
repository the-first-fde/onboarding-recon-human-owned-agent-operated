"""Initialize or check the local PostgreSQL environment."""
from __future__ import annotations

import argparse
from collections.abc import Mapping
from dataclasses import dataclass
import os
import sys
from typing import Any, Literal

from recon.db import (APP_SCHEMA, EXPECTED_VECTOR_VERSION, DbAuthError, DbConfigError,
                      DbConnectionError, DbError, DbExtensionError, DbSettings,
                      check_database, classify_error, connect_psycopg, create_engine, load_settings)

BOOTSTRAP_LOCK_ID = 1160851501
FIRST_NORMAL_OBJECT_ID = 16384
ROLE_QUERY = """SELECT rolsuper, rolcreatedb, rolcreaterole, rolreplication, rolbypassrls,
                       rolcanlogin, rolconfig IS NULL, rolconnlimit, rolvaliduntil IS NULL
                FROM pg_roles WHERE rolname = %s"""
DB_ACL_QUERY = """SELECT d.datdba, r.oid, d.datacl IS NULL,
    a.grantor, a.grantee, a.privilege_type, a.is_grantable
    FROM pg_database d CROSS JOIN pg_roles r
    LEFT JOIN LATERAL aclexplode(d.datacl) a ON true
    WHERE d.datname=%s AND r.rolname=%s"""
PUBLIC_SCHEMA_QUERY = """SELECT EXISTS (SELECT 1 FROM pg_namespace n
    CROSS JOIN LATERAL aclexplode(coalesce(n.nspacl, acldefault('n', n.nspowner))) a
    WHERE n.nspname='public' AND a.grantee=0 AND a.privilege_type='CREATE'),
    has_schema_privilege(%s,'public','CREATE')"""
SCHEMA_ACL_QUERY = """SELECT EXISTS (SELECT 1 FROM pg_namespace n
    CROSS JOIN LATERAL aclexplode(coalesce(n.nspacl, acldefault('n', n.nspowner))) a
    JOIN pg_roles r ON r.rolname=%s WHERE n.nspname=%s AND a.privilege_type='CREATE'
    AND a.grantee NOT IN (n.nspowner, r.oid))"""
# Initdb reserves OIDs below FirstNormalObjectId (16384) for the objects inherited
# from template0. Check both schema-scoped and database-scoped catalogs.
STAGING_OBJECTS_QUERY = f"""SELECT
       EXISTS (SELECT 1 FROM pg_namespace WHERE oid >= {FIRST_NORMAL_OBJECT_ID})
    OR EXISTS (SELECT 1 FROM pg_class WHERE oid >= {FIRST_NORMAL_OBJECT_ID})
    OR EXISTS (SELECT 1 FROM pg_proc WHERE oid >= {FIRST_NORMAL_OBJECT_ID})
    OR EXISTS (SELECT 1 FROM pg_type WHERE oid >= {FIRST_NORMAL_OBJECT_ID})
    OR EXISTS (SELECT 1 FROM pg_operator WHERE oid >= {FIRST_NORMAL_OBJECT_ID})
    OR EXISTS (SELECT 1 FROM pg_opclass WHERE oid >= {FIRST_NORMAL_OBJECT_ID})
    OR EXISTS (SELECT 1 FROM pg_opfamily WHERE oid >= {FIRST_NORMAL_OBJECT_ID})
    OR EXISTS (SELECT 1 FROM pg_am WHERE oid >= {FIRST_NORMAL_OBJECT_ID})
    OR EXISTS (SELECT 1 FROM pg_amop WHERE oid >= {FIRST_NORMAL_OBJECT_ID})
    OR EXISTS (SELECT 1 FROM pg_amproc WHERE oid >= {FIRST_NORMAL_OBJECT_ID})
    OR EXISTS (SELECT 1 FROM pg_cast WHERE oid >= {FIRST_NORMAL_OBJECT_ID})
    OR EXISTS (SELECT 1 FROM pg_collation WHERE oid >= {FIRST_NORMAL_OBJECT_ID})
    OR EXISTS (SELECT 1 FROM pg_conversion WHERE oid >= {FIRST_NORMAL_OBJECT_ID})
    OR EXISTS (SELECT 1 FROM pg_language WHERE oid >= {FIRST_NORMAL_OBJECT_ID})
    OR EXISTS (SELECT 1 FROM pg_transform WHERE oid >= {FIRST_NORMAL_OBJECT_ID})
    OR EXISTS (SELECT 1 FROM pg_ts_config WHERE oid >= {FIRST_NORMAL_OBJECT_ID})
    OR EXISTS (SELECT 1 FROM pg_ts_dict WHERE oid >= {FIRST_NORMAL_OBJECT_ID})
    OR EXISTS (SELECT 1 FROM pg_ts_parser WHERE oid >= {FIRST_NORMAL_OBJECT_ID})
    OR EXISTS (SELECT 1 FROM pg_ts_template WHERE oid >= {FIRST_NORMAL_OBJECT_ID})
    OR EXISTS (SELECT 1 FROM pg_constraint WHERE oid >= {FIRST_NORMAL_OBJECT_ID})
    OR EXISTS (SELECT 1 FROM pg_rewrite WHERE oid >= {FIRST_NORMAL_OBJECT_ID})
    OR EXISTS (SELECT 1 FROM pg_trigger WHERE oid >= {FIRST_NORMAL_OBJECT_ID})
    OR EXISTS (SELECT 1 FROM pg_policy WHERE oid >= {FIRST_NORMAL_OBJECT_ID})
    OR EXISTS (SELECT 1 FROM pg_statistic_ext WHERE oid >= {FIRST_NORMAL_OBJECT_ID})
    OR EXISTS (SELECT 1 FROM pg_extension WHERE extname <> 'plpgsql' OR oid >= {FIRST_NORMAL_OBJECT_ID})
    OR EXISTS (SELECT 1 FROM pg_default_acl)
    OR EXISTS (SELECT 1 FROM pg_event_trigger)
    OR EXISTS (SELECT 1 FROM pg_publication)
    OR EXISTS (SELECT 1 FROM pg_subscription WHERE subdbid =
        (SELECT oid FROM pg_database WHERE datname = current_database()))
    OR EXISTS (SELECT 1 FROM pg_foreign_data_wrapper)
    OR EXISTS (SELECT 1 FROM pg_foreign_server)
    OR EXISTS (SELECT 1 FROM pg_largeobject_metadata)
"""
# PostgreSQL 18 pg_dump compares system ACLs with pg_init_privs. Initdb's
# information_schema ACLs lack initial-privilege rows, so their template0
# defaults must be checked separately using the bootstrap superuser (OID 10).
# FDWs, servers and large objects are already rejected by STAGING_OBJECTS_QUERY.
STAGING_SYSTEM_ACL_QUERY = f"""WITH object_acls AS (
    SELECT 'pg_class'::regclass AS classoid, c.oid AS objoid, 0 AS objsubid,
           c.relacl AS acl, n.nspname = 'information_schema' AS is_info, 'relation' AS kind
      FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
      WHERE c.oid < {FIRST_NORMAL_OBJECT_ID}
    UNION ALL
    SELECT 'pg_class'::regclass, a.attrelid, a.attnum::int, a.attacl,
           n.nspname = 'information_schema', 'column'
      FROM pg_attribute a JOIN pg_class c ON c.oid = a.attrelid
      JOIN pg_namespace n ON n.oid = c.relnamespace
      WHERE a.attrelid < {FIRST_NORMAL_OBJECT_ID}
    UNION ALL
    SELECT 'pg_proc'::regclass, p.oid, 0, p.proacl, n.nspname = 'information_schema', 'function'
      FROM pg_proc p JOIN pg_namespace n ON n.oid = p.pronamespace
      WHERE p.oid < {FIRST_NORMAL_OBJECT_ID}
    UNION ALL
    SELECT 'pg_type'::regclass, t.oid, 0, t.typacl, n.nspname = 'information_schema', 'type'
      FROM pg_type t JOIN pg_namespace n ON n.oid = t.typnamespace
      WHERE t.oid < {FIRST_NORMAL_OBJECT_ID}
    UNION ALL
    SELECT 'pg_language'::regclass, oid, 0, lanacl, false, 'language'
      FROM pg_language WHERE oid < {FIRST_NORMAL_OBJECT_ID}
    UNION ALL
    SELECT 'pg_namespace'::regclass, oid, 0, nspacl, nspname = 'information_schema', 'schema'
      FROM pg_namespace WHERE oid < {FIRST_NORMAL_OBJECT_ID} AND nspname <> 'public'
), defaults AS (
    SELECT ARRAY[format('%I=arwdDxtm/%I', rolname, rolname)::aclitem,
                 format('=r/%I', rolname)::aclitem] AS relation_acl,
           ARRAY[format('%I=UC/%I', rolname, rolname)::aclitem,
                 format('=U/%I', rolname)::aclitem] AS schema_acl
      FROM pg_roles WHERE oid = 10
)
SELECT EXISTS (
    SELECT 1 FROM object_acls o CROSS JOIN defaults d
    LEFT JOIN pg_init_privs p ON p.classoid = o.classoid AND p.objoid = o.objoid
      AND p.objsubid = o.objsubid AND p.privtype = 'i'
    WHERE o.acl IS DISTINCT FROM CASE
      WHEN p.objoid IS NOT NULL OR NOT o.is_info THEN p.initprivs
      WHEN o.kind = 'schema' THEN d.schema_acl
      WHEN o.kind = 'relation' AND o.acl IS NOT NULL THEN d.relation_acl
      ELSE NULL
    END
)"""
STAGING_PUBLIC_QUERY = """SELECT n.nspowner, a.grantor, a.grantee, a.privilege_type, a.is_grantable
    FROM pg_namespace n JOIN pg_roles r ON n.nspowner = r.oid
    CROSS JOIN LATERAL aclexplode(n.nspacl) a
    WHERE n.nspname = 'public' AND r.rolname = 'pg_database_owner'"""
STAGING_SETTINGS_QUERY = """SELECT datallowconn AND NOT datistemplate AND datconnlimit = -1
    AND pg_encoding_to_char(encoding) = 'UTF8' AND NOT EXISTS (
        SELECT 1 FROM pg_db_role_setting WHERE setdatabase = d.oid)
    FROM pg_database d WHERE datname = %s"""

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


def _database_acl_state(cur: Any, cfg: BootstrapConfig, name: str) -> Literal["new", "owner_only", "final"]:
    cur.execute(DB_ACL_QUERY, (name, cfg.role))
    rows = cur.fetchall()
    if rows:
        owner, app, is_null, *_ = rows[0]
        if is_null:
            return "new"
        grants = {tuple(row[3:]) for row in rows}
        owner_grants = {(owner, owner, privilege, False) for privilege in ("CREATE", "CONNECT", "TEMPORARY")}
        if grants == owner_grants:
            return "owner_only"
        app_grants = {(owner, app, privilege, False) for privilege in ("CONNECT", "TEMPORARY")}
        if grants == owner_grants | app_grants:
            return "final"
    raise DbConfigError("Existing database privileges differ")


def _check_db_acl(cur: Any, cfg: BootstrapConfig, name: str) -> None:
    if _database_acl_state(cur, cfg, name) != "final":
        raise DbConfigError("Existing database privileges differ")


def _validate_staging(cur: Any, cfg: BootstrapConfig) -> Literal["new", "owner_only", "final"]:
    state = _database_acl_state(cur, cfg, cfg.staging)
    cur.execute(STAGING_SETTINGS_QUERY, (cfg.staging,))
    if cur.fetchone() != (True,):
        raise DbConfigError("Bootstrap database settings differ")
    with connect_psycopg(cfg.admin, dbname=cfg.staging) as stage:
        if stage.execute(STAGING_OBJECTS_QUERY).fetchone()[0]:
            raise DbConfigError("Bootstrap database is not empty")
        if stage.execute(STAGING_SYSTEM_ACL_QUERY).fetchone()[0]:
            raise DbConfigError("Bootstrap database system object privileges differ")
        public = stage.execute(STAGING_PUBLIC_QUERY).fetchall()
        if not public:
            raise DbConfigError("Bootstrap public schema owner or privileges differ")
        owner = public[0][0]
        # PostgreSQL 15+ assigns the public schema to pg_database_owner.
        default_public = {(owner, owner, owner, "CREATE", False), (owner, owner, owner, "USAGE", False),
                          (owner, owner, 0, "USAGE", False)}
        if set(public) != default_public:
            raise DbConfigError("Bootstrap public schema privileges differ")
    return state


def _finish_staging(conn: Any, cur: Any, cfg: BootstrapConfig, sql: Any) -> None:
    stage = sql.Identifier(cfg.staging)
    with conn.transaction():
        state = _validate_staging(cur, cfg)
        if state == "new":
            cur.execute(sql.SQL(REVOKE_DATABASE_SQL).format(stage))
        if state != "final":
            cur.execute(sql.SQL(GRANT_DATABASE_SQL).format(stage, sql.Identifier(cfg.role)))
        _check_db_acl(cur, cfg, cfg.staging)
    cur.execute(sql.SQL(RENAME_DATABASE_SQL).format(stage, sql.Identifier(cfg.database)))


def _ensure_database(conn: Any, cfg: BootstrapConfig, sql: Any) -> None:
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
        if cfg.staging in owners and owners[cfg.staging] != owner:
            raise DbConfigError("Bootstrap database owner differs")
        if cfg.staging not in owners:
            cur.execute(sql.SQL(CREATE_DATABASE_SQL).format(sql.Identifier(cfg.staging)))
        _finish_staging(conn, cur, cfg, sql)
    _check_db_acl(cur, cfg, cfg.database)
    cur.execute(DATABASE_SETTINGS_QUERY, (cfg.database, cfg.role))
    if cur.fetchone()[0]:
        raise DbConfigError("Application role has database-specific settings")


def _ensure_schema(cfg: BootstrapConfig, sql: Any) -> None:
    with connect_psycopg(cfg.admin, dbname=cfg.database) as conn:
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


def _check_app_login(cfg: BootstrapConfig) -> None:
    with connect_psycopg(cfg.app) as conn:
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
        with connect_psycopg(cfg.admin, autocommit=True) as conn:
            conn.execute("SELECT pg_advisory_lock(%s)", (BOOTSTRAP_LOCK_ID,))
            _ensure_role(conn, cfg, sql)
            _ensure_database(conn, cfg, sql)
            _ensure_schema(cfg, sql)
            _check_app_login(cfg)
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
