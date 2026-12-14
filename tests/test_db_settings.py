import os
from pathlib import Path
import subprocess
import sys

import pytest

from recon.db import DbConfigError, DbSettings, load_settings

ROOT = Path(__file__).resolve().parents[1]

URL = 'postgresql+psycopg://recon_app:secret-mark@127.0.0.1:5432/recon'


def test_migration_settings_are_separate_and_redacted():
    from recon.db import load_migration_settings
    url = 'postgresql+psycopg://migrator:migration-secret@127.0.0.1:5432/recon'
    with pytest.raises(DbConfigError):
        load_settings({'RECON_DB_MIGRATION_URL': url})
    with pytest.raises(DbConfigError):
        load_migration_settings({'RECON_DATABASE_URL': URL})
    assert 'migration-secret' not in repr(load_migration_settings({'RECON_DB_MIGRATION_URL': url}))


def test_bootstrap_role_configuration():
    from scripts.db_env import _config
    env = {'RECON_DB_ADMIN_URL': 'postgresql+psycopg://admin:admin-password-long@127.0.0.1:5432/postgres',
           'RECON_DATABASE_URL': 'postgresql+psycopg://app:application-password@127.0.0.1:5432/recon',
           'RECON_DB_APP_PASSWORD': 'application-password', 'RECON_DB_APP_ROLE': 'app',
           'RECON_DB_MIGRATION_URL': 'postgresql+psycopg://migrator:migration-password@127.0.0.1:5432/recon',
           'RECON_DB_MIGRATION_PASSWORD': 'migration-password'}
    assert _config(env).role == 'app'
    for key, value in [('RECON_DB_APP_ROLE', 'other'),
                       ('RECON_DB_MIGRATION_URL', env['RECON_DATABASE_URL']),
                       ('RECON_DB_MIGRATION_PASSWORD', 'wrong')]:
        with pytest.raises(DbConfigError):
            _config({**env, key: value})
    quoted = {**env, 'RECON_DB_APP_ROLE': 'App % " Role',
              'RECON_DATABASE_URL': 'postgresql+psycopg://App%20%25%20%22%20Role:application-password@127.0.0.1:5432/recon'}
    assert _config(quoted).role == 'App % " Role'


def test_alembic_uses_only_migration_settings(monkeypatch):
    from conftest import clear_db_credentials
    clear_db_credentials(monkeypatch, migration=True)
    import runpy
    from types import SimpleNamespace
    import alembic
    import recon.db
    called = []
    class Engine:
        def connect(self):
            class Connection:
                def __enter__(self): return self
                def __exit__(self, *args): pass
            return Connection()
        def dispose(self): pass
    class Transaction:
        def __enter__(self): return self
        def __exit__(self, *args): pass
    monkeypatch.setattr(alembic, 'context', SimpleNamespace(
        is_offline_mode=lambda: False, configure=lambda **kw: None,
        begin_transaction=Transaction, run_migrations=lambda: None))
    monkeypatch.delenv('RECON_DATABASE_URL', raising=False)
    monkeypatch.delenv('POSTGRES_PASSWORD', raising=False)
    monkeypatch.delenv('RECON_DB_ADMIN_URL', raising=False)
    monkeypatch.setenv('RECON_DB_MIGRATION_URL', 'postgresql+psycopg://migrator:secret@127.0.0.1:5432/recon')
    monkeypatch.setattr(recon.db, 'create_engine', lambda settings: called.append(settings) or Engine())
    runpy.run_path(str(ROOT / 'migrations' / 'env.py'))
    assert called[0].connection_parameters()['user'] == 'migrator'


def test_runtime_revision_matches_approved_matrix():
    from importlib import import_module
    from recon.db import EXPECTED_SCHEMA_REVISION, RUNTIME_PRIVILEGES, RUNTIME_SEQUENCES

    predecessor = import_module("migrations.versions.0002_runtime_grants")
    revision = import_module("migrations.versions.0003_workflow_runs")
    assert revision.revision == EXPECTED_SCHEMA_REVISION == "0003_workflow_runs"
    assert revision.down_revision == predecessor.revision == "0002_runtime_grants"
    assert predecessor._TABLES | revision._TABLES == RUNTIME_PRIVILEGES
    assert set(predecessor._SEQUENCES) == RUNTIME_SEQUENCES


def test_migration_role_query_avoids_reserved_alias(monkeypatch):
    import importlib.util
    from sqlalchemy.dialects.postgresql.psycopg import dialect as pg_dialect
    path = ROOT / 'migrations' / 'versions' / '0002_runtime_grants.py'
    spec = importlib.util.spec_from_file_location('runtime_grants_alias_test', path)
    revision = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(revision)
    seen = []
    class Result:
        def scalar_one(self): return True
    class Connection:
        dialect = pg_dialect()
        def execute(self, statement, params):
            seen.append((str(statement), params))
            return Result()
    monkeypatch.setenv('RECON_DB_APP_ROLE', 'App % " Role')
    assert revision._role(Connection()) == '"App %% "" Role"'
    assert 'pg_roles current_role' not in seen[0][0].lower()
    assert seen[0][1]['role'] == 'App % " Role'


def test_runtime_sequence_acl_uses_sequence_default(monkeypatch):
    import recon.db as db
    monkeypatch.setattr(db, 'RUNTIME_PRIVILEGES', {})
    monkeypatch.setattr(db, 'RUNTIME_SEQUENCES', frozenset())
    monkeypatch.setattr(db, '_check_app_schema', lambda conn: None)
    seen = []
    class Result:
        def __init__(self, query): self.query = query
        def one(self): return (True, True, True, True, True)
        def all(self): return []
        def scalar_one(self): return False
    class Connection:
        def exec_driver_sql(self, query, *args):
            seen.append(query)
            return Result(query)
    db.check_runtime_privileges(Connection())
    acl = next(query for query in seen if 'acldefault(CASE' in query)
    assert "THEN 's'::\"char\"" in acl


@pytest.mark.parametrize(('privileges', 'accepted'), [((True, False), True), ((True, True), False), ((False, False), False)])
def test_check_schema_requires_usage_without_create(privileges, accepted):
    from recon.db import _check_app_schema
    class Connection:
        def exec_driver_sql(self, *args):
            return self
        def one_or_none(self):
            return ('recon', *privileges)
    if accepted:
        _check_app_schema(Connection())
    else:
        with pytest.raises(DbConfigError):
            _check_app_schema(Connection())


def test_missing_and_masked():
    with pytest.raises(DbConfigError):
        load_settings({})
    settings = DbSettings(URL)
    assert 'secret-mark' not in repr(settings)
    assert 'secret-mark' not in settings.display()


@pytest.mark.parametrize('url', [
    'postgresql+psycopg://u:p@remote/recon',
    'postgresql+psycopg://u:p@localhost,remote/recon',
    'postgresql+psycopg://u:p@localhost/recon?host=remote',
    'postgresql+psycopg://u:p@localhost/recon?hostaddr=8.8.8.8',
    'postgresql+psycopg:///recon',
])
def test_reject_unsafe_url(url):
    with pytest.raises(DbConfigError):
        DbSettings(url)


@pytest.mark.parametrize('key', ['PGHOST', 'PGHOSTADDR', 'PGSERVICE'])
def test_reject_libpq_overrides(key):
    with pytest.raises(DbConfigError):
        load_settings({'RECON_DATABASE_URL': URL, key: 'remote'})


def test_import_has_no_db_dependencies():
    result = subprocess.run([sys.executable, '-c', 'import recon.db, recon.pipeline; import sys; assert "sqlalchemy" not in sys.modules and "psycopg" not in sys.modules'], capture_output=True, text=True, encoding='utf-8', env=os.environ.copy(), cwd=ROOT)
    assert result.returncode == 0, result.stderr


def test_compose_configuration():
    import json
    import shutil
    if not shutil.which('docker'):
        pytest.skip('docker CLI unavailable')
    env = dict(os.environ, POSTGRES_PASSWORD='test-placeholder')
    plugin = subprocess.run(['docker', 'compose', 'version'], capture_output=True, text=True, encoding='utf-8', cwd=ROOT)
    if plugin.returncode != 0:
        pytest.skip('docker compose plugin unavailable')
    result = subprocess.run(['docker', 'compose', 'config', '--format', 'json'], capture_output=True, text=True, encoding='utf-8', env=env, cwd=ROOT)
    assert result.returncode == 0, result.stderr
    config = json.loads(result.stdout)
    assert config['services']['db']['image'] == 'pgvector/pgvector:0.8.7-pg18-trixie'
    assert config['services']['db']['ports'][0]['host_ip'] == '127.0.0.1'
    assert config['services']['db']['volumes'][0]['target'] == '/var/lib/postgresql'
    health = config['services']['db']['healthcheck']
    assert '-h 127.0.0.1' in ' '.join(health['test'])
    assert health.get('start_period')


def test_bad_url_error_hides_secret():
    with pytest.raises(DbConfigError) as caught:
        DbSettings('postgresql+psycopg://user:unique-secret@remote:5432/db')
    assert 'unique-secret' not in str(caught.value)
    assert caught.value.__context__ is None


def test_check_cli_hides_secret_on_connection_failure():
    pytest.importorskip('sqlalchemy')
    pytest.importorskip('psycopg')
    env = dict(os.environ, RECON_DATABASE_URL='postgresql+psycopg://user:unique-secret@127.0.0.1:1/recon')
    for key in list(env):
        if key.upper() in {'PGHOST', 'PGHOSTADDR', 'PGSERVICE', 'PGSERVICEFILE', 'PGOPTIONS',
                           'PGPASSWORD', 'PGPASSFILE', 'POSTGRES_PASSWORD', 'RECON_DB_ADMIN_URL',
                           'RECON_DB_MIGRATION_URL', 'RECON_DB_MIGRATION_PASSWORD'}:
            env.pop(key)
    result = subprocess.run([sys.executable, str(Path('scripts') / 'db_env.py'), 'check'], capture_output=True, text=True, encoding='utf-8', env=env, cwd=ROOT)
    assert result.returncode == 4
    assert 'unique-secret' not in result.stdout + result.stderr


@pytest.mark.parametrize(('message', 'expected'), [
    ('FATAL: password authentication failed for user "secret-user"', 'DbAuthError'),
    ('FATAL: authentication failed for user "secret-user"', 'DbAuthError'),
    ('connection refused', 'DbConnectionError'),
])
def test_classify_libpq_errors_without_sqlstate(message, expected):
    from recon.db import classify_error
    error = classify_error(Exception(message))
    assert type(error).__name__ == expected
    assert 'secret-user' not in str(error)


def test_bootstrap_rejects_names_too_long_before_connecting():
    from scripts.db_env import bootstrap
    env = {'RECON_DB_ADMIN_URL': 'postgresql+psycopg://admin:long-admin-password@localhost:5432/postgres',
           'RECON_DB_APP_PASSWORD': 'long-app-password', 'RECON_DB_APP_ROLE': 'app',
           'RECON_DB_MIGRATION_URL': 'postgresql+psycopg://migrator:long-migration-password@localhost:5432/' + 'x' * 54,
           'RECON_DB_MIGRATION_PASSWORD': 'long-migration-password',
           'RECON_DATABASE_URL': 'postgresql+psycopg://app:long-app-password@localhost:5432/' + 'x' * 54}
    with pytest.raises(DbConfigError, match='name'):
        bootstrap(env)


def test_reject_ambiguous_at_and_accept_encoded_password():
    with pytest.raises(DbConfigError):
        DbSettings('postgresql+psycopg://u:p@example.com@127.0.0.1:5432/db')
    settings = DbSettings('postgresql+psycopg://u:p%40ssword@127.0.0.1:5432/db')
    assert 'p%40ssword' not in repr(settings)
    pytest.importorskip('psycopg')
    from psycopg.conninfo import conninfo_to_dict
    info = settings.psycopg_conninfo()
    assert conninfo_to_dict(info)['password'] == 'p@ssword'
    assert 'p@ssword' not in repr(info)


def test_db_versions_match_plan():
    import importlib.metadata
    import tomllib
    root = Path(__file__).resolve().parents[1]
    versions = tomllib.loads((root / 'pyproject.toml').read_text(encoding='utf-8'))['project']['optional-dependencies']['db']
    docs = (root / 'docs' / '10_technology_stack.md').read_text(encoding='utf-8')
    row = next(line for line in docs.splitlines() if line.startswith('| DB 접근 |'))
    for spec in versions:
        name, version = spec.split('==')
        try:
            installed = importlib.metadata.version(name.split('[')[0])
        except importlib.metadata.PackageNotFoundError:
            pytest.skip('db extra is not installed')
        assert installed == version
        assert version in row


def test_compose_image_matches_documented_image():
    root = Path(__file__).resolve().parents[1]
    docs = (root / 'docs' / '10_technology_stack.md').read_text(encoding='utf-8')
    image = 'pgvector/pgvector:0.8.7-pg18-trixie'
    assert image in next(line for line in docs.splitlines() if line.startswith('| DB |'))
    assert image in (root / 'compose.yaml').read_text(encoding='utf-8')


@pytest.mark.parametrize(('path', 'blocked'), [('.env', True), ('.env.local', True), ('dir/.env.production', True), ('.env.example', False), ('dir/.env.example', False), ('x.dump', True), ('x.sql.gz', True), ('x.backup', True)])
def test_sensitive_paths_are_blocked(path, blocked):
    from scripts.pii_scan import BLOCKED_PATHS
    assert bool(BLOCKED_PATHS.search(path)) is blocked


@pytest.mark.parametrize('password', ['short', 'change-me-123456'])
def test_bootstrap_rejects_weak_and_placeholder_passwords(password):
    from scripts.db_env import bootstrap
    env = {'RECON_DB_ADMIN_URL': 'postgresql+psycopg://admin:long-admin-password@localhost:5432/postgres',
           'RECON_DB_APP_PASSWORD': password, 'RECON_DB_APP_ROLE': 'app',
           'RECON_DB_MIGRATION_URL': 'postgresql+psycopg://migrator:long-migration-password@localhost:5432/recon',
           'RECON_DB_MIGRATION_PASSWORD': 'long-migration-password',
           'RECON_DATABASE_URL': f'postgresql+psycopg://app:{password}@localhost:5432/recon'}
    with pytest.raises(DbConfigError, match='password'):
        bootstrap(env)


def test_check_does_not_mask_programming_errors():
    pytest.importorskip('sqlalchemy')
    from recon.db import check_database
    class BrokenEngine:
        def connect(self):
            raise ValueError('programming failure')
    with pytest.raises(ValueError, match='programming failure'):
        check_database(BrokenEngine())


def test_engine_uses_decoded_password():
    from recon.db import create_engine
    pytest.importorskip('sqlalchemy')
    pytest.importorskip('psycopg')
    engine = create_engine(DbSettings('postgresql+psycopg://user:p%40ssword@127.0.0.1:5432/recon'))
    assert engine.url.password == 'p@ssword'
    assert 'p@ssword' not in repr(engine)
    engine.dispose()


def test_bootstrap_requires_postgres_admin_database():
    from scripts.db_env import bootstrap
    env = {'RECON_DB_ADMIN_URL': 'postgresql+psycopg://admin:long-admin-password@localhost:5432/other',
           'RECON_DB_APP_PASSWORD': 'long-app-password', 'RECON_DB_APP_ROLE': 'app',
           'RECON_DB_MIGRATION_URL': 'postgresql+psycopg://migrator:long-migration-password@localhost:5432/recon',
           'RECON_DB_MIGRATION_PASSWORD': 'long-migration-password',
           'RECON_DATABASE_URL': 'postgresql+psycopg://app:long-app-password@localhost:5432/recon'}
    with pytest.raises(DbConfigError, match='postgres database'):
        bootstrap(env)


def test_missing_db_dependencies_report_install_hint(monkeypatch):
    from recon.db import check_database
    from scripts.db_env import bootstrap
    monkeypatch.setitem(sys.modules, 'sqlalchemy', None)
    monkeypatch.setitem(sys.modules, 'sqlalchemy.exc', None)
    monkeypatch.setitem(sys.modules, 'psycopg', None)
    monkeypatch.setitem(sys.modules, 'psycopg.conninfo', None)
    env = {'RECON_DB_ADMIN_URL': 'postgresql+psycopg://admin:long-admin-password@localhost:5432/postgres',
           'RECON_DB_APP_PASSWORD': 'long-app-password', 'RECON_DB_APP_ROLE': 'app',
           'RECON_DB_MIGRATION_URL': 'postgresql+psycopg://migrator:long-migration-password@localhost:5432/recon',
           'RECON_DB_MIGRATION_PASSWORD': 'long-migration-password',
           'RECON_DATABASE_URL': 'postgresql+psycopg://app:long-app-password@localhost:5432/recon'}
    actions = [lambda: check_database(object()), lambda: DbSettings(URL).psycopg_conninfo(), lambda: bootstrap(env)]
    for action in actions:
        with pytest.raises(DbConfigError, match=r'pip install -e ".\[db\]"'):
            action()


def test_database_wide_settings_are_checked(monkeypatch):
    from scripts import db_env
    queries = []
    class Cursor:
        def execute(self, query, params):
            queries.append((query, params))
        def fetchall(self):
            return [('recon', 'admin')]
        def fetchone(self):
            return (True,)
    class Connection:
        def cursor(self):
            return Cursor()
    env = {'RECON_DB_ADMIN_URL': 'postgresql+psycopg://admin:long-admin-password@localhost:5432/postgres',
           'RECON_DB_APP_PASSWORD': 'long-app-password', 'RECON_DB_APP_ROLE': 'app',
           'RECON_DB_MIGRATION_URL': 'postgresql+psycopg://migrator:long-migration-password@localhost:5432/recon',
           'RECON_DB_MIGRATION_PASSWORD': 'long-migration-password',
           'RECON_DATABASE_URL': 'postgresql+psycopg://app:long-app-password@localhost:5432/recon'}
    monkeypatch.setattr(db_env, '_check_db_acl', lambda *args: None)
    with pytest.raises(DbConfigError, match='database-specific'):
        db_env._ensure_database(Connection(), db_env._config(env), None)
    assert 'setrole=0' in queries[-1][0].replace(' ', '')


@pytest.mark.parametrize("key", ["PGHOST", "PGHOSTADDR", "PGSERVICE", "PGSERVICEFILE", "PGOPTIONS"])
def test_connection_rechecks_env_after_settings_and_engine_creation(monkeypatch, caplog, key):
    pytest.importorskip("sqlalchemy")
    psycopg = pytest.importorskip("psycopg")
    from recon.db import connect_psycopg, create_engine

    def unexpected_connect(*args, **kwargs):
        pytest.fail("Driver called with a libpq override")

    monkeypatch.setattr(psycopg, "connect", unexpected_connect)
    settings = DbSettings(URL)
    engine = create_engine(settings)
    monkeypatch.setenv(key, "override-secret-marker")
    try:
        for connect in (engine.connect, lambda: connect_psycopg(settings), settings.psycopg_conninfo):
            with pytest.raises(DbConfigError) as caught:
                connect()
            assert caught.value.__cause__ is None and caught.value.__context__ is None
            output = str(caught.value) + repr(caught.value) + caplog.text + repr(engine)
            assert "secret-mark" not in output
            assert "override-secret-marker" not in output
    finally:
        engine.dispose()


def test_localhost_is_resolved_when_connecting(monkeypatch):
    import socket
    pytest.importorskip("sqlalchemy")
    pytest.importorskip("psycopg")
    from recon.db import connect_psycopg, create_engine

    def resolve(*args, **kwargs):
        return [
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 5432)),
            (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("192.0.2.10", 5432)),
        ]

    settings = DbSettings(URL.replace("127.0.0.1", "localhost"))
    engine = create_engine(settings)
    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    try:
        for connect in (engine.connect, lambda: connect_psycopg(settings), settings.psycopg_conninfo):
            with pytest.raises(DbConfigError, match="loopback"):
                connect()
    finally:
        engine.dispose()


@pytest.mark.parametrize(("host", "expected"), [
    ("127.0.0.1", "127.0.0.1"), ("[::1]", "::1"), ("localhost", "127.0.0.1"),
])
def test_psycopg_pins_hostaddr(monkeypatch, host, expected):
    import socket
    from types import SimpleNamespace
    psycopg = pytest.importorskip("psycopg")
    from psycopg.conninfo import conninfo_to_dict
    from recon.db import connect_psycopg

    monkeypatch.setattr(socket, "getaddrinfo", lambda *args, **kwargs: [
        (socket.AF_INET6, socket.SOCK_STREAM, 6, "", ("::1", 5432, 0, 0)),
        (socket.AF_INET, socket.SOCK_STREAM, 6, "", ("127.0.0.1", 5432)),
    ])
    driver = SimpleNamespace(info=SimpleNamespace(hostaddr=expected))
    calls = []
    monkeypatch.setattr(psycopg, "connect", lambda **kwargs: calls.append(kwargs) or driver)
    settings = DbSettings(URL.replace("127.0.0.1", host))
    assert connect_psycopg(settings) is driver
    assert calls[0]["host"] == host.strip("[]")
    assert calls[0]["hostaddr"] == expected
    info = settings.psycopg_conninfo()
    assert conninfo_to_dict(info)["hostaddr"] == expected
    assert "secret-mark" not in repr(info)


@pytest.mark.parametrize("via_engine", [False, True])
@pytest.mark.parametrize("actual", ["192.0.2.10", "", "/run/postgresql"])
def test_non_loopback_peer_is_closed(monkeypatch, via_engine, actual):
    from types import SimpleNamespace
    pytest.importorskip("sqlalchemy")
    psycopg = pytest.importorskip("psycopg")
    from recon.db import connect_psycopg, create_engine

    closed = []
    driver = SimpleNamespace(info=SimpleNamespace(hostaddr=actual), close=lambda: closed.append(True))
    calls = []
    monkeypatch.setattr(psycopg, "connect", lambda **kwargs: calls.append(kwargs) or driver)
    settings = DbSettings(URL)
    engine = create_engine(settings)
    try:
        with pytest.raises(DbConfigError, match="loopback"):
            if via_engine:
                engine.connect()
            else:
                connect_psycopg(settings)
        assert closed == [True]
        assert calls[0]["host"] == calls[0]["hostaddr"] == "127.0.0.1"
    finally:
        engine.dispose()


@pytest.mark.parametrize(("path", "blocked"), [
    ("backups/plain.sql", True), ("backups/nested/notes.txt", True),
    ("nested/backups/notes.txt", False), ("backups-notes.sql", False),
    ("nested/test.dump", True), ("nested/test.backup", True),
    ("test.dump.sql", True), ("test.backup.sql", True), ("test.pgdump", True),
    ("test.sql.gz", True), ("test.sql.bz2", True), ("test.sql.xz", True),
    ("test.sql.zst", True), ("test.dump/notes.txt", True), ("migrations/0001_init.sql", False),
    ("tests/fixtures/x.sql", False),
    ("123.dat", True), ("nested/123.dat.gz", True), ("0.dat.lz4", True),
    ("00042.dat.zst", True), ("123x.dat", False), ("x123.dat.gz", False),
    ("blob_1.dat", True), ("nested/blob_000123.dat", True),
    ("blobs_0.toc", True), ("nested/blobs_123.toc", True),
    ("blob_.dat", False), ("blob_1x.dat", False), ("blob_x1.dat", False),
    ("blobs_.toc", False), ("blobs_1x.toc", False), ("blobs_x1.toc", False),
])
def test_backup_path_rules_match_gitignore(path, blocked, tmp_path):
    import shutil
    from scripts.pii_scan import BLOCKED_PATHS

    env = dict(os.environ, GIT_CONFIG_NOSYSTEM="1", GIT_CONFIG_GLOBAL=os.devnull)
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True, env=env)
    shutil.copyfile(ROOT / ".gitignore", tmp_path / ".gitignore")
    result = subprocess.run(
        ["git", "check-ignore", "--no-index", "--", path],
        cwd=tmp_path, capture_output=True, encoding="utf-8", env=env,
    )
    assert result.returncode == int(not blocked), result.stderr
    assert bool(BLOCKED_PATHS.search(path)) is blocked


@pytest.mark.parametrize("mode", ["all_files", "staged"])
def test_pii_scan_detects_dump_headers_and_keeps_existing_checks(monkeypatch, tmp_path, mode):
    from scripts import pii_scan

    files = {
        "text.dat": b"--\n-- PostgreSQL database dump\r\n\nSELECT 1;",
        "binary.dat": b"PGDMP\x00\xff",
        "migrations/0001_init.sql": b"CREATE TABLE demo (id int);\n",
        "tests/fixtures/x.sql": b"INSERT INTO demo VALUES (1);\n",
        "has-pii.txt": ("owner=test@" + "example.net\n").encode("utf-8"),
        ".env.local": b"",
        ".env.example": b"",
    }
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(pii_scan, "git_paths", lambda *args: list(files))
    monkeypatch.setattr(pii_scan, "_staged_prefix", lambda path: files[path])
    monkeypatch.setattr(pii_scan, "git", lambda *args: "+" + files[args[-1]].decode("utf-8"))
    for name, data in files.items():
        path = Path(name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    problems = getattr(pii_scan, mode)()
    assert {message.split(":")[0] for message in problems} == {
        "text.dat", "binary.dat", "has-pii.txt", ".env.local",
    }
    assert any("이메일 패턴" in message for message in problems)


def test_connect_errors_do_not_retain_reflected_passwords(monkeypatch, caplog):
    pytest.importorskip("sqlalchemy")
    psycopg = pytest.importorskip("psycopg")
    from sqlalchemy.exc import DBAPIError
    from recon.db import DbAuthError, connect_psycopg, create_engine

    def reject(**kwargs):
        raise psycopg.OperationalError("authentication failed: " + kwargs["password"])

    monkeypatch.setattr(psycopg, "connect", reject)
    value = DbSettings(URL)
    engine = create_engine(value)
    try:
        with pytest.raises(DbAuthError) as direct:
            connect_psycopg(value)
        with pytest.raises(DBAPIError) as sqlalchemy:
            engine.connect()
        for result in (direct, sqlalchemy):
            error = result.value
            while error is not None:
                assert "secret-mark" not in str(error) + repr(error)
                error = error.__cause__ or error.__context__
        assert "secret-mark" not in caplog.text
    finally:
        engine.dispose()


@pytest.mark.parametrize("message", ["connection refused", "authentication failed: 25"])
def test_driver_error_without_password_is_preserved(monkeypatch, message):
    psycopg = pytest.importorskip("psycopg")
    from sqlalchemy.exc import DBAPIError
    from recon.db import create_engine

    original = psycopg.OperationalError(message)
    monkeypatch.setattr(psycopg, "connect", lambda **kwargs: (_ for _ in ()).throw(original))
    engine = create_engine(DbSettings(URL.replace("secret-mark", "secret%25marker")))
    try:
        with pytest.raises(DBAPIError) as caught:
            engine.connect()
        assert caught.value.orig is original
        assert message in str(caught.value.orig)
    finally:
        engine.dispose()


def test_driver_error_hides_decoded_percent_password(monkeypatch, caplog):
    psycopg = pytest.importorskip("psycopg")
    from sqlalchemy.exc import DBAPIError
    from recon.db import create_engine

    def reject(**kwargs):
        raise psycopg.OperationalError("authentication failed: " + kwargs["password"])

    monkeypatch.setattr(psycopg, "connect", reject)
    engine = create_engine(DbSettings(URL.replace("secret-mark", "secret%25marker")))
    try:
        with pytest.raises(DBAPIError) as caught:
            engine.connect()
        error = caught.value
        while error:
            assert "secret%marker" not in str(error) + repr(error)
            error = error.__cause__ or error.__context__
        assert "secret%marker" not in caplog.text
    finally:
        engine.dispose()


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16", "utf-16-be"])
@pytest.mark.parametrize("kind", ["database", "database cluster"])
def test_pii_scan_detects_encoded_dump_headers(encoding, kind):
    from scripts.pii_scan import _is_dump

    content = f"--\r\n-- PostgreSQL {kind} dump\r\nSELECT 1;".encode(encoding)
    if encoding == "utf-16-be":
        content = b"\xfe\xff" + content
    assert _is_dump(content)
    assert not _is_dump(("SELECT 1;\n-- PostgreSQL " + kind + " dump\n").encode(encoding))


def test_pii_scan_detects_tar_and_custom_formats():
    import io
    import tarfile
    from scripts.pii_scan import _is_dump

    stream = io.BytesIO()
    with tarfile.open(fileobj=stream, mode="w") as archive:
        member = tarfile.TarInfo("toc.dat")
        member.size = 4
        archive.addfile(member, io.BytesIO(b"test"))
    assert _is_dump(stream.getvalue())
    assert _is_dump(b"PGDMP" + bytes(100))
    assert not _is_dump(b"toc.dat" + bytes(505))


def test_pii_scan_real_git_index_and_tracked_files(tmp_path, monkeypatch):
    import shutil
    from scripts import pii_scan

    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    shutil.copyfile(ROOT / ".gitignore", tmp_path / ".gitignore")
    files = {
        "short.sql": b"--\n-- PostgreSQL database dump\n",
        "long.sql": b"--\n-- PostgreSQL database cluster dump\n" + b"x" * 10000,
        "plain.sql": b"SELECT 1;\n-- PostgreSQL database dump\nSELECT 2;\n",
        "backups/ignored.sql": b"SELECT 1;",
        "archive.bin": b"PGDMP" + bytes(50),
        "111.dat.zst": b"ordinary-data",
        "blob_42.dat": b"ordinary-data",
        "blobs_42.toc": b"ordinary-data",
        "binary.dat": b"ordinary\x00binary\xff",
    }
    for name, data in files.items():
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
    subprocess.run(["git", "add", "-f", "--", *files], cwd=tmp_path, check=True)
    monkeypatch.chdir(tmp_path)
    # The index copy must be inspected even if the working file changes afterward.
    (tmp_path / "short.sql").write_text("SELECT 1;\n", encoding="utf-8")
    expected = {"short.sql", "long.sql", "backups/ignored.sql", "archive.bin", "111.dat.zst",
                "blob_42.dat", "blobs_42.toc"}
    staged = {item.split(":")[0] for item in pii_scan.staged()}
    tracked = {item.split(":")[0] for item in pii_scan.all_files()}
    assert staged == expected
    assert tracked == expected - {"short.sql"}


def test_pii_scan_reports_read_errors(monkeypatch, tmp_path):
    from scripts import pii_scan

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(pii_scan, "git_paths", lambda *args: ["missing", "directory"])
    (tmp_path / "directory").mkdir()
    assert pii_scan.all_files() == ["directory: 파일을 읽을 수 없습니다"]
    monkeypatch.setattr(pii_scan, "_staged_prefix", lambda path: (_ for _ in ()).throw(
        subprocess.CalledProcessError(128, "git")))
    assert len(pii_scan.staged()) == 2


def test_pii_scan_reports_real_gitlink(tmp_path, monkeypatch):
    from scripts import pii_scan

    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / "subproject").mkdir()
    subprocess.run(
        ["git", "update-index", "--add", "--cacheinfo",
         "160000," + "a" * 40 + ",subproject"],
        cwd=tmp_path, check=True,
    )
    monkeypatch.chdir(tmp_path)
    assert any(item.startswith("subproject:") for item in pii_scan.staged())
    assert any(item.startswith("subproject:") for item in pii_scan.all_files())


def test_pii_scan_staged_type_change_without_symlink(tmp_path, monkeypatch):
    from scripts import pii_scan

    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    monkeypatch.setenv("GIT_AUTHOR_NAME", "Test")
    monkeypatch.setenv("GIT_AUTHOR_EMAIL", "test@example.com")
    monkeypatch.setenv("GIT_COMMITTER_NAME", "Test")
    monkeypatch.setenv("GIT_COMMITTER_EMAIL", "test@example.com")
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    blob = subprocess.run(
        ["git", "hash-object", "-w", "--stdin"], input="target",
        cwd=tmp_path, capture_output=True, text=True, encoding="utf-8", check=True,
    ).stdout.strip()
    subprocess.run(
        ["git", "update-index", "--add", "--cacheinfo", f"120000,{blob},dump.sql"],
        cwd=tmp_path, check=True,
    )
    subprocess.run(["git", "commit", "-q", "-m", "Initial"], cwd=tmp_path, check=True)
    (tmp_path / "dump.sql").write_text(
        "--\n-- PostgreSQL database dump\n", encoding="utf-8", newline="\n",
    )
    subprocess.run(["git", "add", "--", "dump.sql"], cwd=tmp_path, check=True)
    monkeypatch.chdir(tmp_path)
    assert any(item.startswith("dump.sql:") for item in pii_scan.staged())


def test_pii_scan_all_files_ignores_tracked_missing_file(tmp_path, monkeypatch):
    from scripts import pii_scan

    monkeypatch.setenv("GIT_CONFIG_NOSYSTEM", "1")
    monkeypatch.setenv("GIT_CONFIG_GLOBAL", os.devnull)
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    path = tmp_path / "tracked.txt"
    path.write_text("ordinary text\n", encoding="utf-8", newline="\n")
    subprocess.run(["git", "add", "--", "tracked.txt"], cwd=tmp_path, check=True)
    path.unlink()
    monkeypatch.chdir(tmp_path)
    assert pii_scan.all_files() == []


def test_bootstrap_runtime_validation_revision_gate(monkeypatch):
    from types import SimpleNamespace
    import scripts.db_env as db_env

    class Result:
        def __init__(self, value):
            self.value = value
        def scalar_one(self):
            return self.value
        def scalars(self):
            return self
        def all(self):
            return self.value

    class Connection:
        def __init__(self, exists, revisions):
            self.exists, self.revisions = exists, revisions
        def __enter__(self):
            return self
        def __exit__(self, *args):
            pass
        def exec_driver_sql(self, query):
            return Result(self.exists if 'to_regclass' in query else self.revisions)

    calls = []
    monkeypatch.setattr(db_env, 'check_runtime_privileges', lambda conn: calls.append(conn))
    cfg = SimpleNamespace(app=object())
    for exists, revisions, valid in [(False, [], True), (True, ['0003_workflow_runs'], True),
                                     (True, ['0002_runtime_grants'], False),
                                     (True, ['0001_kms_schema'], False), (True, [], False)]:
        conn = Connection(exists, revisions)
        disposed = []
        monkeypatch.setattr(db_env, 'create_engine', lambda settings: SimpleNamespace(
            connect=lambda: conn, dispose=lambda: disposed.append(True)))
        if valid:
            db_env._check_existing_runtime(cfg)
        else:
            with pytest.raises(DbConfigError, match='revision'):
                db_env._check_existing_runtime(cfg)
        assert disposed == [True]
    assert len(calls) == 1
