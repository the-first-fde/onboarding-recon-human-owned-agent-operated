"""Local PostgreSQL configuration and health checks without import side effects."""
from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from ipaddress import ip_address
import math
import os
import re
import socket
from typing import TYPE_CHECKING, Any
from urllib.parse import unquote, urlsplit, urlunsplit

if TYPE_CHECKING:
    from psycopg import Connection
    from sqlalchemy.engine import Connection as SAConnection, Dialect, Engine
    from sqlalchemy.pool import ConnectionPoolEntry

EXPECTED_PG_MAJOR = 18
EXPECTED_VECTOR_VERSION = "0.8.7"
APP_SCHEMA = "recon"
EXPECTED_SCHEMA_REVISION = "0003_workflow_runs"
RUNTIME_PRIVILEGES = {
    "alembic_version": (("SELECT",), ()),
    "index_version": (("SELECT", "INSERT"), ("status", "activated_at", "retired_at")),
    "knowledge_doc": (("SELECT", "INSERT"), ("effective_from", "effective_to", "kms_path", "approval_status", "file_hash", "approval_source_kind", "approval_source_path", "approval_source_hash")),
    "knowledge_pending": (("SELECT", "INSERT", "DELETE"), ("content_hash", "file_hash", "kms_path", "last_seen_index_version_id")),
    "knowledge_doc_item": (("SELECT", "INSERT"), ()),
    "index_version_doc": (("SELECT", "INSERT"), ()),
    "access_current": (("SELECT", "INSERT", "DELETE"), ("access_scope", "source_file_hash", "updated_at")),
    "doc_relation": (("SELECT", "INSERT"), ("approval_status", "origin_hash", "approval_source_hash")),
    "knowledge_history": (("SELECT", "INSERT"), ()),
    "access_sync_state": (("SELECT", "INSERT"), ("status", "checked_at", "manifest_digest")),
    "checkpoint_migrations": ((), ()),
    "checkpoints": (("SELECT", "INSERT"), ("checkpoint", "metadata")),
    "checkpoint_blobs": (("SELECT", "INSERT"), ()),
    "checkpoint_writes": (("SELECT", "INSERT"), ("channel", "type", "blob")),
    "workflow_run": (("SELECT", "INSERT"), (
        "lifecycle", "analysis", "reason", "steps", "proposal_ids", "prompt_version",
        "execution_epoch", "finished_at", "updated_at",
    )),
    "workflow_step_digest": (("SELECT", "INSERT"), ()),
    "workflow_run_knowledge": (("SELECT", "INSERT"), ()),
    "workflow_audit": (("SELECT", "INSERT"), ()),
    "review_round": (("SELECT", "INSERT"), ()),
    "review_decision": (("SELECT", "INSERT"), ()),
}
RUNTIME_SEQUENCES = frozenset(("index_version_index_version_id_seq", "doc_relation_relation_id_seq", "knowledge_history_history_id_seq"))
CONNECTION_OPTIONS = f"-c timezone=UTC -c search_path={APP_SCHEMA},public"
_DB_INSTALL = 'Database dependencies are missing; run pip install -e ".[db]"'
SCHEMA_PRIVILEGES_SQL = """SELECT current_schema(),
    has_schema_privilege(schema_oid, 'USAGE'), has_schema_privilege(schema_oid, 'CREATE')
    FROM (SELECT to_regnamespace(%s)::oid AS schema_oid) AS app
    WHERE schema_oid IS NOT NULL"""
VECTOR_ROUND_TRIP_SQL = """SELECT v::text, v <-> '[0,1,0]'::vector, v <=> '[0,1,0]'::vector
    FROM recon_health_vector"""


class DbError(Exception):
    """A safe-to-display database failure."""


class DbConfigError(DbError):
    """Invalid database configuration."""


class DbAuthError(DbError):
    """Database authentication was rejected."""


class DbConnectionError(DbError):
    """Database connection or operation failed."""


class DbExtensionError(DbError):
    """Database version or vector extension is incorrect."""


def _reject_libpq_overrides(env: Mapping[str, str]) -> None:
    if any(env.get(key) for key in ("PGHOST", "PGHOSTADDR", "PGSERVICE", "PGSERVICEFILE", "PGOPTIONS")):
        raise DbConfigError("libpq host or service overrides are not allowed")


def _is_loopback(address: str) -> bool:
    try:
        return ip_address(address).is_loopback
    except ValueError:
        return False


def _resolve_loopback(host: str, port: int) -> str:
    if host != "localhost":
        return host
    try:
        answers = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except OSError:
        answers = []
    addresses = [answer[4][0] for answer in answers]
    if not addresses or not all(map(_is_loopback, addresses)):
        raise DbConfigError("localhost must resolve only to loopback addresses")
    # Prefer the IPv4 loopback used by the default local port binding.
    return next((address for address in addresses if address == "127.0.0.1"), addresses[0])


def _require_loopback_peer(connection: Connection) -> None:
    if not _is_loopback(connection.info.hostaddr):
        connection.close()
        raise DbConfigError("Database connection did not reach a loopback address")


class _SecretConninfo(str):
    """A usable libpq connection string with a redacted representation."""

    def __repr__(self) -> str:
        return "<redacted connection info>"


@dataclass(frozen=True, repr=False)
class DbSettings:
    """Validated local connection settings; display never exposes a password."""
    url: str = field(repr=False)

    def __post_init__(self) -> None:
        _reject_libpq_overrides(os.environ)
        try:
            parsed = urlsplit(self.url)
            valid = (parsed.scheme == "postgresql+psycopg" and
                     parsed.hostname in {"127.0.0.1", "::1", "localhost"} and
                     parsed.username and parsed.password and parsed.path and
                     parsed.path != "/" and not parsed.query and not parsed.fragment and
                     parsed.port is not None and "," not in parsed.netloc and
                     parsed.netloc.count("@") == 1 and "/" not in parsed.path[1:] and
                     "\x00" not in unquote(parsed.path + parsed.netloc))
        except (ValueError, TypeError):
            valid = False
        if not valid:
            raise DbConfigError("Invalid local PostgreSQL URL")

    def display(self) -> str:
        """Return a redacted connection URL."""
        parsed = urlsplit(self.url)
        user = parsed.netloc.rsplit("@", 1)[0].split(":", 1)[0]
        return urlunsplit((parsed.scheme, user + ":***@" + parsed.netloc.rsplit("@", 1)[1], parsed.path, "", ""))

    def __repr__(self) -> str:
        return f"DbSettings({self.display()!r})"

    def connection_parameters(self) -> dict[str, str | int]:
        """Return validated and decoded libpq connection components."""
        parsed = urlsplit(self.url)
        return {"host": parsed.hostname, "port": parsed.port, "user": unquote(parsed.username),
                "password": unquote(parsed.password), "dbname": unquote(parsed.path[1:])}

    def _local_connection_parameters(self) -> dict[str, str | int]:
        _reject_libpq_overrides(os.environ)
        params = self.connection_parameters()
        params["hostaddr"] = _resolve_loopback(str(params["host"]), int(params["port"]))
        params["options"] = CONNECTION_OPTIONS
        return params

    def psycopg_conninfo(self) -> str:
        """Return libpq conninfo including the required session options."""
        params = self._local_connection_parameters()
        try:
            from psycopg.conninfo import make_conninfo
        except ImportError:
            raise DbConfigError(_DB_INSTALL) from None
        return _SecretConninfo(make_conninfo(**params))


_ADMIN_ENV_KEYS = frozenset({"POSTGRES_PASSWORD", "RECON_DB_ADMIN_URL", "PGPASSWORD", "PGPASSFILE"})
_PRIVILEGED_ENV_KEYS = _ADMIN_ENV_KEYS | {"RECON_DB_MIGRATION_URL", "RECON_DB_MIGRATION_PASSWORD"}


def assert_runtime_environment(environ: Mapping[str, str]) -> None:
    if any(key.upper() in _PRIVILEGED_ENV_KEYS for key in environ):
        raise DbConfigError("Runtime environment contains privileged database credentials")


def assert_migration_environment(environ: Mapping[str, str]) -> None:
    if any(key.upper() in _ADMIN_ENV_KEYS for key in environ):
        raise DbConfigError("Migration environment contains administrative credentials")


def load_settings(environ: Mapping[str, str] | None = None) -> DbSettings:
    """Load and validate the application connection from the environment."""
    env = os.environ if environ is None else environ
    _reject_libpq_overrides(env)
    url = env.get("RECON_DATABASE_URL")
    if not url:
        raise DbConfigError("RECON_DATABASE_URL is required")
    return DbSettings(url)


def load_migration_settings(environ: Mapping[str, str] | None = None) -> DbSettings:
    """Load the separately configured migration connection."""
    env = os.environ if environ is None else environ
    _reject_libpq_overrides(env)
    url = env.get("RECON_DB_MIGRATION_URL")
    if not url:
        raise DbConfigError("RECON_DB_MIGRATION_URL is required")
    return DbSettings(url)


def connect_psycopg(settings: DbSettings, *, dbname: str | None = None,
                    autocommit: bool = False) -> Connection:
    """Open and verify a local psycopg connection."""
    params = settings._local_connection_parameters()
    if dbname is not None:
        params["dbname"] = dbname
    try:
        import psycopg
    except ImportError:
        raise DbConfigError(_DB_INSTALL) from None
    failure = None
    try:
        connection = psycopg.connect(**params, autocommit=autocommit)
    except psycopg.Error as exc:
        failure = classify_error(exc)
    if failure is not None:
        raise failure
    _require_loopback_peer(connection)
    return connection


def create_engine(settings: DbSettings) -> Engine:
    """Create a lazy SQLAlchemy engine with safe logging and local options."""
    _reject_libpq_overrides(os.environ)
    try:
        from sqlalchemy import create_engine as sqlalchemy_create_engine
        from sqlalchemy import event
        from sqlalchemy.engine import URL
    except ImportError:
        raise DbConfigError(_DB_INSTALL) from None
    p = settings.connection_parameters()
    url = URL.create("postgresql+psycopg", username=p["user"], password=p["password"],
                     host=p["host"], port=p["port"], database=p["dbname"])
    try:
        engine = sqlalchemy_create_engine(url, echo=False, hide_parameters=True)
    except ImportError:
        raise DbConfigError(_DB_INSTALL) from None

    password = p["password"]

    @event.listens_for(engine, "do_connect")
    def connect(dialect: Dialect, _record: ConnectionPoolEntry,
                args: list[Any], kwargs: dict[str, Any]) -> Connection:
        params = {**kwargs, **settings._local_connection_parameters()}
        dbapi = dialect.loaded_dbapi
        try:
            connection = dialect.connect(*args, **params)
        except dbapi.Error as exc:
            # Preserve native diagnostics unless the driver reflected credentials.
            details = f"{exc!s}\n{exc!r}"
            if password not in details:
                raise
            failure = classify_error(exc)
        else:
            _require_loopback_peer(connection)
            return connection
        raise dbapi.OperationalError(str(failure))

    return engine


@dataclass(frozen=True)
class DbHealth:
    """Non-sensitive results of the database health check."""
    server_version: int
    extension_version: str
    timezone: str
    l2_distance: float
    cosine_distance: float


def classify_error(error: Exception) -> DbError:
    """Map a driver error to a fixed, non-sensitive message."""
    original = getattr(error, "orig", error)
    state = getattr(original, "sqlstate", None)
    suffix = f" (SQLSTATE {state})" if isinstance(state, str) and re.fullmatch(r"[0-9A-Z]{5}", state) else ""
    if state in ("28P01", "28000") or (state is None and "authentication failed" in str(original).lower()):
        return DbAuthError("Database authentication failed" + suffix)
    return DbConnectionError("Database connection or operation failed" + suffix)


def _check_app_schema(conn: SAConnection) -> None:
    schema = conn.exec_driver_sql(SCHEMA_PRIVILEGES_SQL, (APP_SCHEMA,)).one_or_none()
    if schema is None:
        raise DbConfigError("Application schema recon does not exist")
    if schema != (APP_SCHEMA, True, False):
        raise DbConfigError("Application schema recon must be current and allow USAGE without CREATE")



def check_runtime_privileges(conn: SAConnection) -> None:
    """Reject missing or excess effective runtime privileges and unsafe ACLs."""
    def reject():
        raise DbConfigError("Runtime role privileges differ from the approved matrix")

    role = conn.exec_driver_sql("""SELECT NOT (rolsuper OR rolcreatedb OR rolcreaterole OR rolreplication OR rolbypassrls), rolcanlogin,
        NOT EXISTS (SELECT 1 FROM pg_auth_members WHERE member=r.oid),
        NOT EXISTS (SELECT 1 FROM pg_roles x WHERE x.oid<>r.oid AND
          (pg_has_role(r.oid,x.oid,'MEMBER') OR pg_has_role(r.oid,x.oid,'USAGE') OR pg_has_role(r.oid,x.oid,'SET'))),
        NOT EXISTS (SELECT 1 FROM pg_shdepend d WHERE d.refclassid='pg_authid'::regclass AND d.refobjid=r.oid AND d.deptype='o'
          AND d.dbid IN (0,(SELECT oid FROM pg_database WHERE datname=current_database())))
        FROM pg_roles r WHERE rolname=current_user""").one()
    if not all(role):
        reject()
    _check_app_schema(conn)
    unsafe_boundary = conn.exec_driver_sql("""WITH schema_owner AS (
        SELECT n.oid, r.oid AS owner, r.rolname, r.rolsuper, r.rolcreatedb,
               r.rolcreaterole, r.rolreplication, r.rolbypassrls, r.rolcanlogin
        FROM pg_namespace n JOIN pg_roles r ON r.oid=n.nspowner WHERE n.nspname='recon'
    ), objects AS (
        SELECT 'pg_class'::regclass AS catalog, c.oid, c.relowner AS owner
          FROM pg_class c JOIN schema_owner n ON c.relnamespace=n.oid
        UNION ALL SELECT 'pg_proc'::regclass, p.oid, p.proowner
          FROM pg_proc p JOIN schema_owner n ON p.pronamespace=n.oid
        UNION ALL SELECT 'pg_type'::regclass, t.oid, t.typowner
          FROM pg_type t JOIN schema_owner n ON t.typnamespace=n.oid
    )
    SELECT EXISTS (SELECT 1 FROM pg_database WHERE has_database_privilege(oid,'CREATE')
                   OR has_database_privilege(oid,'CONNECT WITH GRANT OPTION')
                   OR has_database_privilege(oid,'TEMPORARY WITH GRANT OPTION')
                   OR has_database_privilege(oid,'CREATE WITH GRANT OPTION'))
        OR EXISTS (SELECT 1 FROM pg_namespace
                   WHERE nspname !~ '^pg_(toast_)?temp_' AND has_schema_privilege(oid,'CREATE'))
        OR EXISTS (SELECT 1 FROM schema_owner WHERE rolname=current_user OR NOT rolcanlogin
                   OR rolsuper OR rolcreatedb OR rolcreaterole OR rolreplication OR rolbypassrls
                   OR EXISTS (SELECT 1 FROM pg_auth_members m WHERE m.member=owner OR m.roleid=owner))
        OR EXISTS (SELECT 1 FROM objects o CROSS JOIN schema_owner n
                   WHERE o.owner<>n.owner AND NOT EXISTS (
                       SELECT 1 FROM pg_depend d WHERE d.classid=o.catalog AND d.objid=o.oid
                         AND d.objsubid=0 AND d.refclassid='pg_extension'::regclass AND d.deptype='e'))""").scalar_one()
    if unsafe_boundary:
        reject()
    relations = conn.exec_driver_sql("""SELECT c.oid,c.relname,c.relkind FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace
        WHERE n.nspname='recon' AND c.relkind IN ('r','p','v','m','f','S')""").all()
    tables = {name: oid for oid, name, kind in relations if kind != 'S'}
    seqs = {name: oid for oid, name, kind in relations if kind == 'S'}
    if not set(RUNTIME_PRIVILEGES).issubset(tables) or not RUNTIME_SEQUENCES.issubset(seqs):
        reject()
    table_privs = ('SELECT', 'INSERT', 'UPDATE', 'DELETE', 'TRUNCATE', 'REFERENCES', 'TRIGGER', 'MAINTAIN')
    for name, oid in tables.items():
        allowed, updates = RUNTIME_PRIVILEGES.get(name, ((), ()))
        for privilege in table_privs:
            value = conn.exec_driver_sql("SELECT has_table_privilege(%s,%s)", (oid, privilege)).scalar_one()
            if value != (privilege in allowed):
                reject()
        columns = conn.exec_driver_sql("SELECT attname FROM pg_attribute WHERE attrelid=%s AND attnum>0 AND NOT attisdropped", (oid,)).scalars().all()
        if not set(updates).issubset(columns):
            reject()
        for column in columns:
            for privilege in ('SELECT', 'INSERT', 'UPDATE', 'REFERENCES'):
                value = conn.exec_driver_sql("SELECT has_column_privilege(%s,%s,%s)", (oid, column, privilege)).scalar_one()
                expected = privilege in allowed or (privilege == 'UPDATE' and column in updates)
                if value != expected:
                    reject()
    for name, oid in seqs.items():
        for privilege in ('SELECT', 'USAGE', 'UPDATE'):
            if conn.exec_driver_sql("SELECT has_sequence_privilege(%s,%s)", (oid, privilege)).scalar_one() != (name in RUNTIME_SEQUENCES and privilege == 'SELECT'):
                reject()
    if conn.exec_driver_sql("""SELECT EXISTS (SELECT 1 FROM pg_proc p JOIN pg_namespace n ON n.oid=p.pronamespace
        WHERE n.nspname='recon' AND has_function_privilege(p.oid,'EXECUTE'))""").scalar_one():
        reject()
    # Implicit table row and array types lack independent default grants.
    bad_acl = conn.exec_driver_sql("""WITH schema_owner AS (
        SELECT oid, nspowner, nspacl FROM pg_namespace WHERE nspname='recon'
    ), runtime AS (SELECT oid FROM pg_roles WHERE rolname=current_user), acls AS (
        SELECT nspowner AS owner, coalesce(nspacl, acldefault('n',nspowner)) AS acl FROM schema_owner
        UNION ALL SELECT c.relowner, coalesce(c.relacl, acldefault(CASE WHEN c.relkind='S' THEN 's'::"char" ELSE 'r'::"char" END,c.relowner))
          FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace WHERE n.nspname='recon' AND c.relkind IN ('r','p','v','m','f','S')
        UNION ALL SELECT c.relowner, a.attacl FROM pg_attribute a JOIN pg_class c ON c.oid=a.attrelid
          JOIN pg_namespace n ON n.oid=c.relnamespace WHERE n.nspname='recon' AND a.attnum>0 AND NOT a.attisdropped
        UNION ALL SELECT p.proowner, coalesce(p.proacl, acldefault('f',p.proowner))
          FROM pg_proc p JOIN schema_owner n ON n.oid=p.pronamespace
        UNION ALL SELECT t.typowner, coalesce(t.typacl, CASE
              WHEN NOT (t.typcategory='A' AND t.typelem<>0) AND (t.typrelid=0 OR c.relkind='c')
              THEN acldefault('T',t.typowner) END)
          FROM pg_type t JOIN schema_owner n ON n.oid=t.typnamespace LEFT JOIN pg_class c ON c.oid=t.typrelid
    )
    SELECT EXISTS (SELECT 1 FROM acls CROSS JOIN LATERAL aclexplode(acl) x CROSS JOIN runtime r
          WHERE x.grantee<>owner AND (x.grantee<>r.oid OR x.is_grantable))
        OR EXISTS (SELECT 1 FROM pg_default_acl d CROSS JOIN schema_owner n CROSS JOIN runtime r
          WHERE d.defaclnamespace=n.oid OR d.defaclrole IN (n.nspowner,r.oid)
             OR EXISTS (SELECT 1 FROM aclexplode(d.defaclacl) a WHERE a.grantee=r.oid))""").scalar_one()
    if bad_acl:
        reject()


def check_database(engine: Engine, expected: tuple[int, str] = (EXPECTED_PG_MAJOR, EXPECTED_VECTOR_VERSION)) -> DbHealth:
    """Verify server, extension, session configuration and transactional vectors."""
    try:
        from sqlalchemy.exc import DBAPIError
    except ImportError:
        raise DbConfigError(_DB_INSTALL) from None
    failure = None
    health = None
    try:
        with engine.connect() as conn:
            transaction = conn.begin()
            try:
                version = int(conn.exec_driver_sql("SHOW server_version_num").scalar_one())
                timezone = conn.exec_driver_sql("SHOW TimeZone").scalar_one()
                search_path = conn.exec_driver_sql("SHOW search_path").scalar_one()
                _check_app_schema(conn)
                ext = conn.exec_driver_sql("SELECT extversion FROM pg_extension WHERE extname = 'vector'").scalar_one_or_none()
                if version // 10000 != expected[0]:
                    raise DbExtensionError("PostgreSQL major version mismatch")
                if ext is None:
                    raise DbExtensionError("Vector extension is not installed")
                if ext != expected[1]:
                    raise DbExtensionError("Vector extension version mismatch")
                revision_table = conn.exec_driver_sql("SELECT to_regclass('recon.alembic_version') IS NOT NULL").scalar_one()
                if not revision_table:
                    raise DbConfigError("Application schema revision is not ready")
                revisions = conn.exec_driver_sql("SELECT version_num FROM recon.alembic_version").scalars().all()
                if revisions != [EXPECTED_SCHEMA_REVISION]:
                    raise DbConfigError("Application schema revision is not ready")
                check_runtime_privileges(conn)
                if timezone != "UTC":
                    raise DbConfigError("Database timezone is not UTC")
                if search_path.split(",")[0].strip().strip('"') != APP_SCHEMA:
                    raise DbConfigError("Database search_path does not start with recon")
                conn.exec_driver_sql("CREATE TEMP TABLE recon_health_vector (v vector(3)) ON COMMIT DROP")
                conn.exec_driver_sql("INSERT INTO recon_health_vector VALUES ('[1,0,0]')")
                row = conn.exec_driver_sql(VECTOR_ROUND_TRIP_SQL).one()
                if row[0] != "[1,0,0]" or not math.isclose(row[1], math.sqrt(2), rel_tol=1e-6) or not math.isclose(row[2], 1.0, abs_tol=1e-6):
                    raise DbExtensionError("Vector verification failed")
                health = DbHealth(version, ext, timezone, row[1], row[2])
            finally:
                transaction.rollback()
    except DBAPIError as exc:
        failure = classify_error(exc)
    if failure:
        raise failure
    return health
