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


def load_settings(environ: Mapping[str, str] | None = None) -> DbSettings:
    """Load and validate the application connection from the environment."""
    env = os.environ if environ is None else environ
    _reject_libpq_overrides(env)
    url = env.get("RECON_DATABASE_URL")
    if not url:
        raise DbConfigError("RECON_DATABASE_URL is required")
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
    if schema != (APP_SCHEMA, True, True):
        raise DbConfigError("Application schema recon must be current and allow USAGE and CREATE")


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
