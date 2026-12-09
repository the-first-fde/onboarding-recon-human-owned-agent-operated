import os
from pathlib import Path
import subprocess
import sys

import pytest

from recon.db import DbConfigError, DbSettings, load_settings

ROOT = Path(__file__).resolve().parents[1]

URL = 'postgresql+psycopg://recon_app:secret-mark@127.0.0.1:5432/recon'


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
    for key in ('PGHOST', 'PGHOSTADDR', 'PGSERVICE', 'PGSERVICEFILE', 'PGOPTIONS'):
        env.pop(key, None)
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
           'RECON_DB_APP_PASSWORD': 'long-app-password',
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
           'RECON_DB_APP_PASSWORD': password,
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
           'RECON_DB_APP_PASSWORD': 'long-app-password',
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
           'RECON_DB_APP_PASSWORD': 'long-app-password',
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
           'RECON_DB_APP_PASSWORD': 'long-app-password',
           'RECON_DATABASE_URL': 'postgresql+psycopg://app:long-app-password@localhost:5432/recon'}
    monkeypatch.setattr(db_env, '_check_db_acl', lambda *args: None)
    with pytest.raises(DbConfigError, match='database-specific'):
        db_env._ensure_database(Connection(), db_env._config(env), None, None)
    assert 'setrole=0' in queries[-1][0].replace(' ', '')
