"""Real DB tests deliberately require a separately provisioned test database."""
import os
import uuid
from pathlib import Path
from urllib.parse import urlsplit

import pytest

ROOT = Path(__file__).resolve().parents[1]

pytestmark = pytest.mark.skipif(os.environ.get('RECON_DB_TESTS') != '1', reason='RECON_DB_TESTS is not enabled')


def settings():
    from recon.db import load_settings
    value = load_settings()
    name = urlsplit(value.url).path[1:]
    if not (name == 'recon_test' or name.startswith('recon_test_')):
        pytest.fail('Integration tests require a recon_test database')
    return value


@pytest.fixture(scope='module', autouse=True)
def sentinel_fixture():
    from recon.db import create_engine
    from scripts.db_env import bootstrap
    engine = create_engine(settings())
    try:
        if os.environ.get('RECON_DB_EXPECT_SENTINEL') == '1':
            with engine.connect() as conn:
                assert conn.exec_driver_sql('SELECT count(*) FROM recon.e11_sentinel WHERE id=1').scalar_one() == 1
        else:
            bootstrap()
            with engine.begin() as conn:
                conn.exec_driver_sql('CREATE TABLE IF NOT EXISTS recon.e11_sentinel (id integer PRIMARY KEY)')
                conn.exec_driver_sql('INSERT INTO recon.e11_sentinel VALUES (1) ON CONFLICT DO NOTHING')
        yield
    finally:
        engine.dispose()


def test_bootstrap_health_and_sentinel():
    from recon.db import check_database, create_engine
    from scripts.db_env import bootstrap
    value = settings()
    engine = create_engine(value)
    bootstrap()
    with engine.begin() as conn:
        conn.exec_driver_sql('CREATE TABLE IF NOT EXISTS recon.e11_sentinel (id integer PRIMARY KEY)')
        conn.exec_driver_sql('INSERT INTO recon.e11_sentinel VALUES (1) ON CONFLICT DO NOTHING')
    bootstrap()
    bootstrap()
    health = check_database(engine)
    assert health.server_version // 10000 == 18
    assert health.extension_version == '0.8.7'
    with engine.connect() as conn:
        assert conn.exec_driver_sql('SELECT count(*) FROM recon.e11_sentinel WHERE id=1').scalar_one() == 1
    engine.dispose()


def test_role_restrictions():
    from recon.db import create_engine
    from sqlalchemy.exc import DBAPIError
    engine = create_engine(settings())
    with engine.connect() as conn:
        row = conn.exec_driver_sql("SELECT rolsuper, rolcreatedb, rolcreaterole, rolreplication, rolbypassrls FROM pg_roles WHERE rolname=current_user").one()
        assert not any(row)
        assert conn.exec_driver_sql('SELECT count(*) FROM pg_auth_members WHERE member=(SELECT oid FROM pg_roles WHERE rolname=current_user)').scalar_one() == 0
    role = 'recon_test_forbidden_' + uuid.uuid4().hex[:12]
    for statement in ('CREATE TABLE public.e11_forbidden (id int)', 'CREATE SCHEMA e11_forbidden', 'CREATE ROLE ' + role, 'CREATE EXTENSION hstore'):
        with engine.connect() as conn, pytest.raises(DBAPIError) as caught:
            conn.exec_driver_sql(statement)
        assert caught.value.orig.sqlstate == '42501'
    # CREATE DATABASE must run in autocommit; otherwise PostgreSQL rejects it
    # for the transaction context even when the role has CREATEDB.
    import psycopg
    from psycopg import sql
    from recon.db import DbSettings
    dbname = 'recon_test_forbidden_' + uuid.uuid4().hex[:12]
    created = False
    try:
        try:
            with engine.connect().execution_options(isolation_level='AUTOCOMMIT') as conn:
                conn.exec_driver_sql('CREATE DATABASE ' + dbname)
                created = True
        except DBAPIError as exc:
            assert exc.orig.sqlstate == '42501'
        assert not created
    finally:
        if created:
            admin = DbSettings(os.environ['RECON_DB_ADMIN_URL'])
            with psycopg.connect(admin.psycopg_conninfo(), autocommit=True) as conn:
                conn.execute(sql.SQL('DROP DATABASE {}').format(sql.Identifier(dbname)))
        engine.dispose()


def test_errors_are_sanitized():
    from recon.db import DbAuthError, DbExtensionError, DbSettings, check_database, create_engine
    from urllib.parse import urlsplit, urlunsplit
    value = settings()
    engine = create_engine(value)
    with pytest.raises(DbExtensionError):
        check_database(engine, expected=(18, 'unexpected'))
    engine.dispose()
    parsed = urlsplit(value.url)
    bad = urlunsplit((parsed.scheme, parsed.username + ':unique-wrong-secret@' + parsed.netloc.rsplit('@', 1)[1], parsed.path, '', ''))
    engine = create_engine(DbSettings(bad))
    with pytest.raises(DbAuthError) as caught:
        check_database(engine)
    assert 'unique-wrong-secret' not in str(caught.value)
    assert caught.value.__context__ is None and caught.value.__cause__ is None
    engine.dispose()


def test_system_database_privileges():
    from urllib.parse import urlsplit, urlunsplit
    from recon.db import DbSettings, create_engine
    from sqlalchemy.exc import DBAPIError
    parts = urlsplit(settings().url)
    engine = create_engine(DbSettings(urlunsplit((parts.scheme, parts.netloc, '/postgres', '', ''))))
    with engine.begin() as conn:
        conn.exec_driver_sql('CREATE TEMP TABLE e11_temporary_allowed (id integer)')
    for statement in ('CREATE TABLE public.e11_forbidden (id int)', 'CREATE SCHEMA e11_forbidden'):
        with engine.connect() as conn, pytest.raises(DBAPIError) as caught:
            conn.exec_driver_sql(statement)
        assert caught.value.orig.sqlstate == '42501'
    engine.dispose()


def test_other_test_database_is_isolated(isolated_objects):
    from urllib.parse import urlsplit, urlunsplit
    from recon.db import DbSettings, create_engine
    from scripts.db_env import bootstrap
    from sqlalchemy.exc import DBAPIError
    value = settings()
    parts = urlsplit(value.url)
    from recon.db import create_engine as new_engine
    positive = new_engine(value)
    with positive.connect() as conn:
        assert conn.exec_driver_sql('SELECT 1').scalar_one() == 1
    positive.dispose()
    ctx = isolated_objects
    ctx['created_dbs'].update((ctx['db'], ctx['staging']))
    bootstrap(ctx['env'])
    engine = create_engine(DbSettings(urlunsplit((parts.scheme, parts.netloc, '/' + ctx['db'], '', ''))))
    try:
        with pytest.raises(DBAPIError) as caught:
            with engine.connect():
                pass
        assert 'permission denied for database' in str(caught.value.orig).lower()
    finally:
        engine.dispose()


def test_existing_sentinel():
    from recon.db import create_engine
    engine = create_engine(settings())
    with engine.connect() as conn:
        assert conn.exec_driver_sql('SELECT count(*) FROM recon.e11_sentinel WHERE id=1').scalar_one() == 1
    engine.dispose()


def test_concurrent_bootstrap(isolated_objects):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from scripts.db_env import bootstrap
    ctx = isolated_objects
    ctx['created_dbs'].update((ctx['db'], ctx['staging']))
    barrier = Barrier(2)
    def run():
        barrier.wait(timeout=10)
        bootstrap(ctx['env'])
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(run) for _ in range(2)]
        for future in futures:
            future.result(timeout=60)
    assert ctx['conn'].execute('SELECT datname FROM pg_database WHERE datname IN (%s,%s)', (ctx['db'], ctx['staging'])).fetchall() == [(ctx['db'],)]
    assert ctx['conn'].execute("SELECT has_database_privilege(%s,%s,'CONNECT'), has_database_privilege(%s,%s,'TEMPORARY'), has_database_privilege(%s,%s,'CREATE')", (ctx['role'], ctx['db'], ctx['role'], ctx['db'], ctx['role'], ctx['db'])).fetchone() == (True, True, False)
    assert not ctx['conn'].execute("SELECT EXISTS (SELECT 1 FROM pg_database d CROSS JOIN LATERAL aclexplode(coalesce(d.datacl, acldefault('d',d.datdba))) a WHERE d.datname=%s AND a.grantee=0)", (ctx['db'],)).fetchone()[0]


@pytest.fixture
def isolated_objects():
    """Create uniquely named test-only objects and remove only those objects."""
    from urllib.parse import quote, urlsplit, urlunsplit
    import psycopg
    from psycopg import sql
    from recon.db import DbSettings

    settings()  # Refuse to administer anything unless the test target is safe.
    token = uuid.uuid4().hex[:16]
    dbname = 'recon_test_' + token
    role = 'recon_test_role_' + token
    group = 'recon_test_group_' + token
    staging = dbname + '__bootstrap'
    password = 'test-only-marker-' + token
    admin = DbSettings(os.environ['RECON_DB_ADMIN_URL'])
    parts = urlsplit(settings().url)
    admin_parts = urlsplit(admin.url)
    assert (admin_parts.hostname, admin_parts.port) == (parts.hostname, parts.port)
    env = dict(os.environ, RECON_DB_APP_PASSWORD=password,
               RECON_DATABASE_URL=urlunsplit((parts.scheme, role + ':' + quote(password, safe='') + '@' + parts.netloc.rsplit('@', 1)[1], '/' + dbname, '', '')))
    conn = psycopg.connect(admin.psycopg_conninfo(), autocommit=True)
    created_dbs = set()
    created_roles = set()

    def create_role(name, extra=sql.SQL('')):
        conn.execute(sql.SQL('CREATE ROLE {} LOGIN PASSWORD {} {}').format(sql.Identifier(name), sql.Literal(password), extra))
        created_roles.add(name)

    def create_db(name):
        conn.execute(sql.SQL('CREATE DATABASE {}').format(sql.Identifier(name)))
        created_dbs.add(name)

    try:
        create_role(role)
        yield {'conn': conn, 'env': env, 'db': dbname, 'staging': staging,
               'role': role, 'group': group, 'password': password,
               'create_db': create_db, 'create_role': create_role,
               'created_dbs': created_dbs}
    finally:
        errors = []
        for name in created_dbs:
            try:
                conn.execute(sql.SQL('DROP DATABASE IF EXISTS {}').format(sql.Identifier(name)))
            except psycopg.Error as exc:
                errors.append(exc)
        for name in (role, group):
            if name in created_roles:
                try:
                    conn.execute(sql.SQL('DROP ROLE IF EXISTS {}').format(sql.Identifier(name)))
                except psycopg.Error as exc:
                    errors.append(exc)
        conn.close()
        if errors:
            pytest.fail('Failed to remove one or more isolated test objects')


def test_missing_vector_extension(isolated_objects):
    from recon.db import DbExtensionError, DbSettings, check_database, create_engine
    ctx = isolated_objects
    ctx['create_db'](ctx['db'])
    engine = create_engine(DbSettings(ctx['env']['RECON_DATABASE_URL']))
    try:
        with pytest.raises(DbExtensionError):
            check_database(engine)
    finally:
        engine.dispose()


def test_existing_role_attributes_conflict(isolated_objects):
    from psycopg import sql
    from recon.db import DbConfigError
    from scripts.db_env import bootstrap
    ctx = isolated_objects
    ctx['conn'].execute(sql.SQL('ALTER ROLE {} CREATEDB').format(sql.Identifier(ctx['role'])))
    with pytest.raises(DbConfigError, match='attributes'):
        bootstrap(ctx['env'])
    assert ctx['conn'].execute('SELECT rolcreatedb FROM pg_roles WHERE rolname=%s', (ctx['role'],)).fetchone()[0]


def test_existing_role_membership_conflict(isolated_objects):
    from psycopg import sql
    from recon.db import DbConfigError
    from scripts.db_env import bootstrap
    ctx = isolated_objects
    ctx['create_role'](ctx['group'])
    ctx['conn'].execute(sql.SQL('GRANT {} TO {}').format(sql.Identifier(ctx['group']), sql.Identifier(ctx['role'])))
    with pytest.raises(DbConfigError, match='memberships'):
        bootstrap(ctx['env'])
    assert ctx['conn'].execute('SELECT count(*) FROM pg_auth_members WHERE member=(SELECT oid FROM pg_roles WHERE rolname=%s)', (ctx['role'],)).fetchone()[0] == 1


def test_existing_database_acl_conflict(isolated_objects):
    from recon.db import DbConfigError
    from scripts.db_env import bootstrap
    ctx = isolated_objects
    ctx['create_db'](ctx['db'])
    before = ctx['conn'].execute('SELECT datacl::text FROM pg_database WHERE datname=%s', (ctx['db'],)).fetchone()
    with pytest.raises(DbConfigError, match='privileges'):
        bootstrap(ctx['env'])
    assert ctx['conn'].execute('SELECT datacl::text FROM pg_database WHERE datname=%s', (ctx['db'],)).fetchone() == before


def test_resume_staging_database(isolated_objects):
    from scripts.db_env import bootstrap
    ctx = isolated_objects
    ctx['create_db'](ctx['staging'])
    ctx['created_dbs'].add(ctx['db'])  # Only bootstrap may create this unique destination.
    bootstrap(ctx['env'])
    assert ctx['conn'].execute('SELECT 1 FROM pg_database WHERE datname=%s', (ctx['staging'],)).fetchone() is None
    assert ctx['conn'].execute("SELECT has_database_privilege(%s,%s,'CONNECT'), has_database_privilege(%s,%s,'TEMPORARY'), has_database_privilege(%s,%s,'CREATE')", (ctx['role'], ctx['db'], ctx['role'], ctx['db'], ctx['role'], ctx['db'])).fetchone() == (True, True, False)
    assert not ctx['conn'].execute("SELECT EXISTS (SELECT 1 FROM pg_database d CROSS JOIN LATERAL aclexplode(coalesce(d.datacl, acldefault('d',d.datdba))) a WHERE d.datname=%s AND a.grantee=0 AND a.privilege_type IN ('CONNECT','TEMPORARY'))", (ctx['db'],)).fetchone()[0]


def test_final_and_staging_databases_conflict(isolated_objects):
    from recon.db import DbConfigError
    from scripts.db_env import bootstrap
    ctx = isolated_objects
    ctx['create_db'](ctx['db'])
    ctx['create_db'](ctx['staging'])
    with pytest.raises(DbConfigError, match='Both final'):
        bootstrap(ctx['env'])
    assert ctx['conn'].execute('SELECT count(*) FROM pg_database WHERE datname IN (%s,%s)', (ctx['db'], ctx['staging'])).fetchone()[0] == 2


@pytest.mark.parametrize('command', ['check', 'bootstrap'])
def test_authentication_failure_is_secret_free(command, caplog):
    import subprocess
    import sys
    from urllib.parse import urlsplit, urlunsplit
    from recon.db import DbAuthError, DbSettings, check_database, create_engine
    from scripts.db_env import bootstrap

    settings()
    marker = 'unique-auth-secret-marker-90210'
    env = dict(os.environ)
    key = 'RECON_DATABASE_URL' if command == 'check' else 'RECON_DB_ADMIN_URL'
    parts = urlsplit(env[key])
    env[key] = urlunsplit((parts.scheme, parts.username + ':' + marker + '@' + parts.netloc.rsplit('@', 1)[1], parts.path, '', ''))
    if command == 'check':
        engine = create_engine(DbSettings(env[key]))
        try:
            with pytest.raises(DbAuthError) as caught:
                check_database(engine)
        finally:
            engine.dispose()
    else:
        with pytest.raises(DbAuthError) as caught:
            bootstrap(env)
    assert marker not in str(caught.value) + repr(caught.value) + caplog.text
    assert caught.value.__cause__ is None and caught.value.__context__ is None
    result = subprocess.run([sys.executable, str(Path('scripts') / 'db_env.py'), command], env=env, capture_output=True, text=True, encoding='utf-8', cwd=ROOT)
    assert result.returncode == 3
    assert marker not in result.stdout + result.stderr + caplog.text


def test_default_schema_and_check_has_no_persistent_objects():
    from recon.db import check_database, create_engine
    engine = create_engine(settings())
    try:
        with engine.connect() as conn:
            before = conn.exec_driver_sql("SELECT oid FROM pg_class WHERE relname='recon_health_vector' AND relpersistence <> 't'").all()
            conn.rollback()
            tx = conn.begin()
            conn.exec_driver_sql('CREATE TABLE recon_test_search_path_probe (id integer)')
            assert conn.exec_driver_sql("SELECT n.nspname FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace WHERE c.oid='recon_test_search_path_probe'::regclass").scalar_one() == 'recon'
            tx.rollback()
        check_database(engine)
        with engine.connect() as conn:
            after = conn.exec_driver_sql("SELECT oid FROM pg_class WHERE relname='recon_health_vector' AND relpersistence <> 't'").all()
            assert after == before
            assert conn.exec_driver_sql("SELECT to_regclass('recon.recon_test_search_path_probe')").scalar_one() is None
    finally:
        engine.dispose()


def test_bootstrap_waits_for_external_advisory_lock(isolated_objects):
    from concurrent.futures import ThreadPoolExecutor, TimeoutError
    from threading import Event
    from scripts.db_env import BOOTSTRAP_LOCK_ID, bootstrap
    ctx = isolated_objects
    ctx['created_dbs'].update((ctx['db'], ctx['staging']))
    started = Event()
    def run():
        started.set()
        bootstrap(ctx['env'])
    ctx['conn'].execute('SELECT pg_advisory_lock(%s)', (BOOTSTRAP_LOCK_ID,))
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(run)
        try:
            assert started.wait(timeout=5)
            with pytest.raises(TimeoutError):
                future.result(timeout=1)
        finally:
            ctx['conn'].execute('SELECT pg_advisory_unlock(%s)', (BOOTSTRAP_LOCK_ID,))
        future.result(timeout=60)


@pytest.mark.parametrize('clause', ["SET search_path TO public", "CONNECTION LIMIT 1", "VALID UNTIL '2040-01-01'"])
def test_existing_role_additional_attributes_conflict(isolated_objects, clause):
    from psycopg import sql
    from recon.db import DbConfigError
    from scripts.db_env import bootstrap
    ctx = isolated_objects
    ctx['conn'].execute(sql.SQL('ALTER ROLE {} ').format(sql.Identifier(ctx['role'])) + sql.SQL(clause))
    with pytest.raises(DbConfigError, match='attributes'):
        bootstrap(ctx['env'])


def test_nonempty_staging_rejected(isolated_objects):
    import psycopg
    from recon.db import DbConfigError, DbSettings
    from scripts.db_env import bootstrap
    ctx = isolated_objects
    ctx['create_db'](ctx['staging'])
    admin = DbSettings(ctx['env']['RECON_DB_ADMIN_URL'])
    with psycopg.connect(admin.psycopg_conninfo(), dbname=ctx['staging'], autocommit=True) as conn:
        conn.execute('CREATE SCHEMA recon_test_nonempty')
    with pytest.raises(DbConfigError, match='not empty'):
        bootstrap(ctx['env'])
    assert ctx['conn'].execute('SELECT 1 FROM pg_database WHERE datname=%s', (ctx['staging'],)).fetchone()


def test_database_role_setting_rejected(isolated_objects):
    from psycopg import sql
    from recon.db import DbConfigError
    from scripts.db_env import bootstrap
    ctx = isolated_objects
    ctx['created_dbs'].update((ctx['db'], ctx['staging']))
    bootstrap(ctx['env'])
    ctx['conn'].execute(sql.SQL('ALTER ROLE {} IN DATABASE {} SET search_path TO public').format(sql.Identifier(ctx['role']), sql.Identifier(ctx['db'])))
    with pytest.raises(DbConfigError, match='database-specific'):
        bootstrap(ctx['env'])


def test_database_wide_setting_rejected(isolated_objects):
    from psycopg import sql
    from recon.db import DbConfigError
    from scripts.db_env import bootstrap
    ctx = isolated_objects
    ctx['created_dbs'].update((ctx['db'], ctx['staging']))
    bootstrap(ctx['env'])
    ctx['conn'].execute(sql.SQL('ALTER DATABASE {} SET search_path TO public').format(sql.Identifier(ctx['db'])))
    with pytest.raises(DbConfigError, match='database-specific'):
        bootstrap(ctx['env'])
