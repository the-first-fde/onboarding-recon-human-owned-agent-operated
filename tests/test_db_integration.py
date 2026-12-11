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


def run_migration(action, config, revision):
    from conftest import clear_db_credentials
    with pytest.MonkeyPatch.context() as patch:
        clear_db_credentials(patch, migration=True)
        action(config, revision)


@pytest.fixture(scope='module', autouse=True)
def sentinel_fixture():
    from recon.db import create_engine, load_migration_settings
    from scripts.db_env import bootstrap
    engine = create_engine(load_migration_settings())
    try:
        if os.environ.get('RECON_DB_EXPECT_SENTINEL') == '1':
            with engine.connect() as conn:
                assert conn.exec_driver_sql('SELECT count(*) FROM recon.e11_sentinel WHERE id=1').scalar_one() == 1
        else:
            bootstrap()
            from alembic import command
            from alembic.config import Config
            run_migration(command.upgrade, Config(str(ROOT / 'alembic.ini')), 'head')
            with engine.begin() as conn:
                conn.exec_driver_sql('CREATE TABLE IF NOT EXISTS recon.e11_sentinel (id integer PRIMARY KEY)')
                conn.exec_driver_sql('INSERT INTO recon.e11_sentinel VALUES (1) ON CONFLICT DO NOTHING')
        yield
    finally:
        engine.dispose()


def test_bootstrap_health_and_sentinel():
    from recon.db import check_database, create_engine, load_migration_settings
    from scripts.db_env import bootstrap
    value = settings()
    engine = create_engine(value)
    bootstrap()
    migration = create_engine(load_migration_settings())
    with migration.begin() as conn:
        conn.exec_driver_sql('CREATE TABLE IF NOT EXISTS recon.e11_sentinel (id integer PRIMARY KEY)')
        conn.exec_driver_sql('INSERT INTO recon.e11_sentinel VALUES (1) ON CONFLICT DO NOTHING')
    migration.dispose()
    bootstrap()
    bootstrap()
    health = check_database(engine)
    assert health.server_version // 10000 == 18
    assert health.extension_version == '0.8.7'
    migration = create_engine(load_migration_settings())
    with migration.connect() as conn:
        assert conn.exec_driver_sql('SELECT count(*) FROM recon.e11_sentinel WHERE id=1').scalar_one() == 1
    migration.dispose()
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
    from recon.db import create_engine, load_migration_settings
    engine = create_engine(load_migration_settings())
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
    migrator = 'recon_test_migrator_' + token
    group = 'recon_test_group_' + token
    staging = dbname + '__bootstrap'
    password = 'test-only-marker-' + token
    migration_password = 'migration-test-marker-' + token
    admin = DbSettings(os.environ['RECON_DB_ADMIN_URL'])
    parts = urlsplit(settings().url)
    admin_parts = urlsplit(admin.url)
    assert (admin_parts.hostname, admin_parts.port) == (parts.hostname, parts.port)
    env = dict(os.environ, RECON_DB_APP_PASSWORD=password,
               RECON_DB_APP_ROLE=role, RECON_DB_MIGRATION_PASSWORD=migration_password,
               RECON_DB_MIGRATION_URL=urlunsplit((parts.scheme, migrator + ':' + quote(migration_password, safe='') + '@' + parts.netloc.rsplit('@', 1)[1], '/' + dbname, '', '')),
               RECON_DATABASE_URL=urlunsplit((parts.scheme, role + ':' + quote(password, safe='') + '@' + parts.netloc.rsplit('@', 1)[1], '/' + dbname, '', '')))
    conn = psycopg.connect(admin.psycopg_conninfo(), autocommit=True)
    created_dbs = set()
    created_roles = set()

    def create_role(name, extra=sql.SQL('')):
        role_password = migration_password if name == migrator else password
        conn.execute(sql.SQL('CREATE ROLE {} LOGIN PASSWORD {} {}').format(sql.Identifier(name), sql.Literal(role_password), extra))
        created_roles.add(name)

    def create_db(name):
        conn.execute(sql.SQL("CREATE DATABASE {} TEMPLATE template0 ENCODING 'UTF8'").format(sql.Identifier(name)))
        created_dbs.add(name)

    try:
        create_role(role)
        create_role(migrator)
        yield {'conn': conn, 'env': env, 'db': dbname, 'staging': staging,
               'role': role, 'migrator': migrator, 'group': group, 'password': password,
               'create_db': create_db, 'create_role': create_role,
               'created_dbs': created_dbs}
    finally:
        errors = []
        for name in created_dbs:
            try:
                conn.execute(sql.SQL('DROP DATABASE IF EXISTS {}').format(sql.Identifier(name)))
            except psycopg.Error as exc:
                errors.append(exc)
        for name in created_roles:
            try:
                conn.execute(sql.SQL('DROP ROLE IF EXISTS {}').format(sql.Identifier(name)))
            except psycopg.Error as exc:
                errors.append(exc)
        conn.close()
        if errors:
            pytest.fail('Failed to remove one or more isolated test objects')


def test_single_role_schema_is_left_unchanged(isolated_objects):
    from psycopg import sql
    from recon.db import DbConfigError, DbSettings, connect_psycopg
    from scripts.db_env import bootstrap
    ctx = isolated_objects
    ctx['create_db'](ctx['db'])
    with connect_psycopg(DbSettings(ctx['env']['RECON_DB_ADMIN_URL']), dbname=ctx['db']) as conn:
        conn.execute(sql.SQL('CREATE SCHEMA recon AUTHORIZATION {}').format(sql.Identifier(ctx['role'])))
        before = conn.execute("SELECT nspowner, nspacl FROM pg_namespace WHERE nspname='recon'").fetchone()
    with pytest.raises(DbConfigError, match='Single-role schema'):
        bootstrap(ctx['env'])
    with connect_psycopg(DbSettings(ctx['env']['RECON_DB_ADMIN_URL']), dbname=ctx['db']) as conn:
        assert conn.execute("SELECT nspowner, nspacl FROM pg_namespace WHERE nspname='recon'").fetchone() == before


def test_bootstrap_accepts_quoted_role_name(isolated_objects):
    from urllib.parse import quote, urlsplit, urlunsplit
    from scripts.db_env import bootstrap
    ctx = isolated_objects
    role = 'Test % " role ' + uuid.uuid4().hex[:10]
    ctx['create_role'](role)
    parts = urlsplit(ctx['env']['RECON_DATABASE_URL'])
    env = dict(ctx['env'], RECON_DB_APP_ROLE=role,
               RECON_DATABASE_URL=urlunsplit((parts.scheme, quote(role, safe='') + ':' + quote(ctx['password'], safe='') + '@' + parts.netloc.rsplit('@', 1)[1], parts.path, '', '')))
    ctx['created_dbs'].update((ctx['db'], ctx['staging']))
    bootstrap(env)


def test_bootstrap_rejects_role_name_collision(isolated_objects):
    from recon.db import DbConfigError
    from scripts.db_env import bootstrap
    ctx = isolated_objects
    env = dict(ctx['env'], RECON_DB_MIGRATION_URL=ctx['env']['RECON_DATABASE_URL'])
    with pytest.raises(DbConfigError, match='roles must be distinct'):
        bootstrap(env)
    assert ctx['conn'].execute('SELECT 1 FROM pg_database WHERE datname=%s', (ctx['db'],)).fetchone() is None


def test_missing_vector_extension(isolated_objects):
    from psycopg import sql
    from recon.db import DbExtensionError, DbSettings, check_database, connect_psycopg, create_engine
    ctx = isolated_objects
    ctx['create_db'](ctx['db'])
    admin = DbSettings(ctx['env']['RECON_DB_ADMIN_URL'])
    with connect_psycopg(admin, dbname=ctx['db']) as conn:
        conn.execute(sql.SQL('CREATE SCHEMA recon AUTHORIZATION {}').format(sql.Identifier(ctx['migrator'])))
        conn.execute(sql.SQL('GRANT USAGE ON SCHEMA recon TO {}').format(sql.Identifier(ctx['role'])))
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


@pytest.mark.parametrize('state', ['new', 'owner_only', 'final'])
def test_resume_staging_database(isolated_objects, state):
    from psycopg import sql
    from scripts.db_env import bootstrap
    ctx = isolated_objects
    ctx['create_db'](ctx['staging'])
    conn = ctx['conn']
    stage = sql.Identifier(ctx['staging'])
    if state != 'new':
        conn.execute(sql.SQL('REVOKE CONNECT, TEMPORARY ON DATABASE {} FROM PUBLIC').format(stage))
    if state == 'final':
        conn.execute(sql.SQL('GRANT CONNECT, TEMPORARY ON DATABASE {} TO {}').format(
            stage, sql.Identifier(ctx['role'])))
        conn.execute(sql.SQL('GRANT CONNECT ON DATABASE {} TO {}').format(
            stage, sql.Identifier(ctx['migrator'])))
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
        for privileged in ('POSTGRES_PASSWORD', 'RECON_DB_ADMIN_URL', 'RECON_DB_MIGRATION_URL', 'RECON_DB_MIGRATION_PASSWORD'):
            env.pop(privileged, None)
    else:
        with pytest.raises(DbAuthError) as caught:
            bootstrap(env)
    assert marker not in str(caught.value) + repr(caught.value) + caplog.text
    assert caught.value.__cause__ is None and caught.value.__context__ is None
    result = subprocess.run([sys.executable, str(Path('scripts') / 'db_env.py'), command], env=env, capture_output=True, text=True, encoding='utf-8', cwd=ROOT)
    assert result.returncode == 3
    assert marker not in result.stdout + result.stderr + caplog.text


def test_default_schema_and_check_has_no_persistent_objects():
    from recon.db import check_database, create_engine, load_migration_settings
    engine = create_engine(settings())
    migration = create_engine(load_migration_settings())
    try:
        with migration.connect() as conn:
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
            conn.exec_driver_sql('CREATE TEMP TABLE recon_test_temp_probe (id integer) ON COMMIT DROP')
            conn.exec_driver_sql('INSERT INTO recon_test_temp_probe VALUES (1)')
            assert conn.exec_driver_sql('SELECT id FROM recon_test_temp_probe').scalar_one() == 1
    finally:
        engine.dispose()
        migration.dispose()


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


STAGING_DATABASE_SNAPSHOT_SQL = """SELECT oid, datname, datdba, datacl::text, datallowconn,
    datistemplate, datconnlimit FROM pg_database WHERE datname IN (%s, %s) ORDER BY oid"""
STAGING_SETTINGS_SNAPSHOT_SQL = """SELECT s.setdatabase, s.setrole, s.setconfig
    FROM pg_db_role_setting s JOIN pg_database d ON d.oid = s.setdatabase
    WHERE d.datname IN (%s, %s) ORDER BY s.setdatabase, s.setrole"""


def _staging_snapshot(ctx):
    conn = ctx['conn']
    names = (ctx['db'], ctx['staging'])
    return (conn.execute(STAGING_DATABASE_SNAPSHOT_SQL, names).fetchall(),
            conn.execute(STAGING_SETTINGS_SNAPSHOT_SQL, names).fetchall())


@pytest.mark.parametrize(('clause', 'expected'), [
    ('GRANT CONNECT ON DATABASE {stage} TO {group}', 'privileges'),
    ('GRANT CONNECT, TEMPORARY ON DATABASE {stage} TO {app} WITH GRANT OPTION', 'privileges'),
    ('ALTER ROLE {group} IN DATABASE {stage} SET search_path TO public', 'settings differ'),
    ('ALTER DATABASE {stage} SET search_path TO public', 'settings differ'),
    ('ALTER DATABASE {stage} ALLOW_CONNECTIONS false', 'settings differ'),
    ('ALTER DATABASE {stage} OWNER TO {group}', 'owner'),
])
def test_staging_database_conflict_preserves_state(isolated_objects, clause, expected):
    from psycopg import sql
    from recon.db import DbConfigError
    from scripts.db_env import bootstrap

    ctx = isolated_objects
    ctx['create_db'](ctx['staging'])
    ctx['create_role'](ctx['group'])
    ctx['conn'].execute(sql.SQL(clause).format(
        stage=sql.Identifier(ctx['staging']), app=sql.Identifier(ctx['role']),
        group=sql.Identifier(ctx['group']),
    ))
    ctx['created_dbs'].add(ctx['db'])
    before = _staging_snapshot(ctx)
    with pytest.raises(DbConfigError, match=expected):
        bootstrap(ctx['env'])
    assert _staging_snapshot(ctx) == before


@pytest.mark.parametrize(('statement', 'expected'), [
    ('CREATE FUNCTION public.staged_fn() RETURNS integer LANGUAGE sql AS $$SELECT 1$$', 'not empty'),
    ("CREATE TYPE public.staged_type AS ENUM ('sample')", 'not empty'),
    ('CREATE PUBLICATION staged_publication', 'not empty'),
    ('ALTER DEFAULT PRIVILEGES GRANT SELECT ON TABLES TO PUBLIC', 'not empty'),
    ('SELECT lo_create(1234)', 'not empty'),
    ('GRANT CREATE ON SCHEMA public TO PUBLIC', 'public schema'),
    ('ALTER SCHEMA public OWNER TO CURRENT_USER', 'public schema'),
])
def test_staging_catalog_conflict_preserves_state(isolated_objects, statement, expected):
    from recon.db import DbConfigError, DbSettings, connect_psycopg
    from scripts.db_env import bootstrap

    ctx = isolated_objects
    ctx['create_db'](ctx['staging'])
    ctx['created_dbs'].add(ctx['db'])
    admin = DbSettings(ctx['env']['RECON_DB_ADMIN_URL'])
    public_sql = "SELECT nspowner, nspacl::text FROM pg_namespace WHERE nspname='public'"
    with connect_psycopg(admin, dbname=ctx['staging']) as stage:
        stage.execute(statement)
        before_public = stage.execute(public_sql).fetchone()
    before = _staging_snapshot(ctx)
    with pytest.raises(DbConfigError, match=expected):
        bootstrap(ctx['env'])
    assert _staging_snapshot(ctx) == before
    with connect_psycopg(admin, dbname=ctx['staging']) as stage:
        assert stage.execute(public_sql).fetchone() == before_public


def test_staging_acl_rolls_back_when_post_grant_check_fails(isolated_objects, monkeypatch):
    from recon.db import DbConfigError
    from scripts import db_env

    ctx = isolated_objects
    ctx['create_db'](ctx['staging'])
    ctx['created_dbs'].add(ctx['db'])
    before = _staging_snapshot(ctx)
    check = db_env._check_db_acl

    def fail_after_check(cur, cfg, name):
        check(cur, cfg, name)
        assert name == cfg.staging
        raise DbConfigError('forced ACL check failure')

    monkeypatch.setattr(db_env, '_check_db_acl', fail_after_check)
    with pytest.raises(DbConfigError, match='forced ACL'):
        db_env.bootstrap(ctx['env'])
    assert _staging_snapshot(ctx) == before


@pytest.mark.parametrize('key', ['PGHOSTADDR', 'PGHOST', 'PGSERVICE'])
def test_new_connections_recheck_libpq_env_after_success(monkeypatch, key, caplog):
    from ipaddress import ip_address
    from recon.db import DbConfigError, connect_psycopg, create_engine

    value = settings()
    engine = create_engine(value)
    marker = 'late-env-secret-marker'
    try:
        with engine.connect() as conn:
            assert ip_address(conn.connection.driver_connection.info.hostaddr).is_loopback
        with connect_psycopg(value) as conn:
            assert ip_address(conn.info.hostaddr).is_loopback
        engine.dispose()
        monkeypatch.setenv(key, marker)
        for connect in (engine.connect, lambda: connect_psycopg(value), value.psycopg_conninfo):
            with pytest.raises(DbConfigError) as caught:
                connect()
            assert caught.value.__cause__ is None and caught.value.__context__ is None
            assert marker not in repr(caught.value) + str(caught.value) + caplog.text
    finally:
        engine.dispose()


@pytest.mark.parametrize('grants', [None, 'CREATE', 'USAGE, CREATE'])
def test_health_check_requires_recon_schema_and_privileges(isolated_objects, grants):
    from psycopg import sql
    from recon.db import DbConfigError, DbSettings, check_database, connect_psycopg, create_engine

    ctx = isolated_objects
    ctx['create_db'](ctx['db'])
    admin = DbSettings(ctx['env']['RECON_DB_ADMIN_URL'])
    permanent_sql = """SELECT c.oid FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace
        WHERE n.nspname IN ('public', 'recon') AND c.relpersistence <> 't' ORDER BY c.oid"""
    with connect_psycopg(admin, dbname=ctx['db']) as conn:
        conn.execute('CREATE EXTENSION vector WITH SCHEMA public')
        if grants is not None:
            conn.execute('CREATE SCHEMA recon')
            conn.execute(sql.SQL('GRANT {} ON SCHEMA recon TO {}').format(
                sql.SQL(grants), sql.Identifier(ctx['role'])))
        before = conn.execute(permanent_sql).fetchall()
    engine = create_engine(DbSettings(ctx['env']['RECON_DATABASE_URL']))
    try:
        with pytest.raises(DbConfigError, match='Application schema recon'):
            check_database(engine)
    finally:
        engine.dispose()
    with connect_psycopg(admin, dbname=ctx['db']) as conn:
        assert conn.execute(permanent_sql).fetchall() == before


@pytest.mark.parametrize(('statement', 'needs_role'), [
    ('REVOKE EXECUTE ON FUNCTION pg_catalog.now() FROM PUBLIC', False),
    ('GRANT SELECT ON pg_catalog.pg_roles TO {}', True),
    ('GRANT SELECT (rolname) ON pg_catalog.pg_roles TO {}', True),
])
def test_staging_system_acl_conflict_preserves_state(isolated_objects, statement, needs_role):
    from psycopg import sql
    from recon.db import DbConfigError, DbSettings, connect_psycopg
    from scripts.db_env import bootstrap

    ctx = isolated_objects
    ctx['create_db'](ctx['staging'])
    ctx['created_dbs'].add(ctx['db'])
    if needs_role:
        ctx['create_role'](ctx['group'])
    admin = DbSettings(ctx['env']['RECON_DB_ADMIN_URL'])
    system_acl_sql = """SELECT c.oid, c.relacl::text, a.attacl::text, p.proacl::text
        FROM pg_class c LEFT JOIN pg_attribute a ON a.attrelid=c.oid AND a.attname='rolname'
        CROSS JOIN pg_proc p WHERE c.oid='pg_catalog.pg_roles'::regclass
        AND p.oid='pg_catalog.now()'::regprocedure"""
    with connect_psycopg(admin, dbname=ctx['staging']) as stage:
        command = sql.SQL(statement)
        if needs_role:
            command = command.format(sql.Identifier(ctx['group']))
        stage.execute(command)
        before_acl = stage.execute(system_acl_sql).fetchone()
    before = _staging_snapshot(ctx)
    with pytest.raises(DbConfigError, match='system object privileges differ'):
        bootstrap(ctx['env'])
    assert _staging_snapshot(ctx) == before
    with connect_psycopg(admin, dbname=ctx['staging']) as stage:
        assert stage.execute(system_acl_sql).fetchone() == before_acl


def test_rename_retries_after_staging_session_closes(isolated_objects):
    from recon.db import DbConnectionError, DbSettings, connect_psycopg
    from scripts.db_env import bootstrap

    ctx = isolated_objects
    ctx['create_db'](ctx['staging'])
    ctx['created_dbs'].add(ctx['db'])
    admin = DbSettings(ctx['env']['RECON_DB_ADMIN_URL'])
    with connect_psycopg(admin, dbname=ctx['staging']) as held:
        held.execute('SELECT 1')
        with pytest.raises(DbConnectionError):
            bootstrap(ctx['env'])
        assert ctx['conn'].execute(
            "SELECT datname FROM pg_database WHERE datname IN (%s,%s)",
            (ctx['staging'], ctx['db']),
        ).fetchall() == [(ctx['staging'],)]
        assert ctx['conn'].execute(
            "SELECT has_database_privilege(%s,%s,'CONNECT'), "
            "has_database_privilege(%s,%s,'TEMPORARY')",
            (ctx['role'], ctx['staging'], ctx['role'], ctx['staging']),
        ).fetchone() == (True, True)
    bootstrap(ctx['env'])
    assert ctx['conn'].execute(
        "SELECT datname FROM pg_database WHERE datname IN (%s,%s)",
        (ctx['staging'], ctx['db']),
    ).fetchall() == [(ctx['db'],)]
    from scripts.db_env import _check_db_acl, _config
    _check_db_acl(ctx['conn'].cursor(), _config(ctx['env']), ctx['db'])


def test_staging_information_schema_acl_conflict_preserves_state(isolated_objects):
    from psycopg import sql
    from recon.db import DbConfigError, DbSettings, connect_psycopg
    from scripts.db_env import STAGING_SYSTEM_ACL_QUERY, bootstrap

    ctx = isolated_objects
    ctx['create_db'](ctx['staging'])
    ctx['create_role'](ctx['group'])
    ctx['created_dbs'].add(ctx['db'])
    admin = DbSettings(ctx['env']['RECON_DB_ADMIN_URL'])
    acl_sql = "SELECT relacl::text FROM pg_class WHERE oid='information_schema.tables'::regclass"
    with connect_psycopg(admin, dbname=ctx['staging']) as stage:
        assert stage.execute(STAGING_SYSTEM_ACL_QUERY).fetchone() == (False,)
        stage.execute(sql.SQL('GRANT SELECT ON information_schema.tables TO {}').format(
            sql.Identifier(ctx['group'])))
        before_acl = stage.execute(acl_sql).fetchone()
    before = _staging_snapshot(ctx)
    with pytest.raises(DbConfigError, match='system object privileges differ'):
        bootstrap(ctx['env'])
    assert _staging_snapshot(ctx) == before
    with connect_psycopg(admin, dbname=ctx['staging']) as stage:
        assert stage.execute(acl_sql).fetchone() == before_acl


@pytest.mark.parametrize('mutation', [
    'table', 'column', 'sequence', 'grant_option', 'public', 'default',
    'missing', 'owner', 'schema_create', 'membership', 'database_create',
    'public_schema_create', 'foreign_owner', 'named_role', 'migration_default',
    'database_connect_grant_option', 'database_temporary_grant_option',
    'owner_nologin', 'owner_createdb', 'owner_replication', 'owner_bypassrls',
    'owner_membership', 'owner_has_member',
])
def test_check_detects_runtime_privilege_drift(isolated_objects, monkeypatch, mutation):
    from alembic import command
    from alembic.config import Config
    from psycopg import sql
    from recon.db import DbConfigError, DbSettings, check_database, connect_psycopg, create_engine
    from scripts.db_env import bootstrap
    ctx = isolated_objects
    ctx['created_dbs'].update((ctx['db'], ctx['staging']))
    bootstrap(ctx['env'])
    for key in ('RECON_DB_MIGRATION_URL', 'RECON_DB_APP_ROLE'):
        monkeypatch.setenv(key, ctx['env'][key])
    run_migration(command.upgrade, Config(str(ROOT / 'alembic.ini')), 'head')
    engine = create_engine(DbSettings(ctx['env']['RECON_DATABASE_URL']))
    check_database(engine)
    role = sql.Identifier(ctx['role'])
    group = sql.Identifier(ctx['group'])
    migrator = sql.Identifier(ctx['migrator'])
    statements = {
        'table': sql.SQL('GRANT DELETE ON recon.knowledge_doc TO {}').format(role),
        'column': sql.SQL('GRANT UPDATE (title) ON recon.knowledge_doc TO {}').format(role),
        'sequence': sql.SQL('GRANT USAGE ON SEQUENCE recon.index_version_index_version_id_seq TO {}').format(role),
        'grant_option': sql.SQL('GRANT SELECT ON recon.knowledge_doc TO {} WITH GRANT OPTION').format(role),
        'public': sql.SQL('GRANT SELECT ON recon.knowledge_doc TO PUBLIC'),
        'default': sql.SQL('ALTER DEFAULT PRIVILEGES IN SCHEMA recon GRANT SELECT ON TABLES TO {}').format(role),
        'missing': sql.SQL('REVOKE SELECT ON recon.knowledge_doc FROM {}').format(role),
        'schema_create': sql.SQL('GRANT CREATE ON SCHEMA recon TO {}').format(role),
        'owner': sql.SQL('CREATE TABLE recon.extra_owned (id integer)'),
        'membership': sql.SQL('GRANT {} TO {}').format(group, role),
        'database_create': sql.SQL('GRANT CREATE ON DATABASE {} TO {}').format(sql.Identifier(ctx['db']), role),
        'database_connect_grant_option': sql.SQL('GRANT CONNECT ON DATABASE {} TO {} WITH GRANT OPTION').format(sql.Identifier(ctx['db']), role),
        'database_temporary_grant_option': sql.SQL('GRANT TEMPORARY ON DATABASE {} TO {} WITH GRANT OPTION').format(sql.Identifier(ctx['db']), role),
        'owner_nologin': sql.SQL('ALTER ROLE {} NOLOGIN').format(migrator),
        'owner_createdb': sql.SQL('ALTER ROLE {} CREATEDB').format(migrator),
        'owner_replication': sql.SQL('ALTER ROLE {} REPLICATION').format(migrator),
        'owner_bypassrls': sql.SQL('ALTER ROLE {} BYPASSRLS').format(migrator),
        'owner_membership': sql.SQL('GRANT {} TO {}').format(group, migrator),
        'owner_has_member': sql.SQL('GRANT {} TO {}').format(migrator, group),
        'public_schema_create': sql.SQL('GRANT CREATE ON SCHEMA public TO {}').format(role),
        'foreign_owner': sql.SQL('ALTER TABLE recon.knowledge_history OWNER TO CURRENT_USER'),
        'named_role': sql.SQL('GRANT SELECT ON recon.knowledge_doc TO {} WITH GRANT OPTION').format(group),
        'migration_default': sql.SQL('ALTER DEFAULT PRIVILEGES FOR ROLE {} GRANT SELECT ON TABLES TO {}').format(migrator, group),
    }
    if mutation in {'membership', 'named_role', 'migration_default', 'owner_membership', 'owner_has_member'}:
        ctx['create_role'](ctx['group'])
    if mutation in {'membership', 'owner_membership', 'owner_has_member', 'owner_nologin',
                    'owner_createdb', 'owner_replication', 'owner_bypassrls'}:
        ctx['conn'].execute(statements[mutation])
    else:
        admin_cases = {'owner', 'database_create', 'database_connect_grant_option',
                       'database_temporary_grant_option', 'public_schema_create', 'foreign_owner'}
        actor = ctx['env']['RECON_DB_ADMIN_URL' if mutation in admin_cases else 'RECON_DB_MIGRATION_URL']
        with connect_psycopg(DbSettings(actor), dbname=ctx['db']) as conn:
            if mutation == 'owner':
                conn.execute(statements[mutation])
                conn.execute(sql.SQL('ALTER TABLE recon.extra_owned OWNER TO {}').format(role))
            else:
                conn.execute(statements[mutation])
    try:
        with pytest.raises(DbConfigError):
            check_database(engine)
        if mutation in {'foreign_owner', 'database_connect_grant_option', 'database_temporary_grant_option'}:
            with pytest.raises(DbConfigError, match='privileges differ'):
                bootstrap(ctx['env'])
    finally:
        cleanup = {
            'owner_nologin': sql.SQL('ALTER ROLE {} LOGIN').format(migrator),
            'owner_createdb': sql.SQL('ALTER ROLE {} NOCREATEDB').format(migrator),
            'owner_replication': sql.SQL('ALTER ROLE {} NOREPLICATION').format(migrator),
            'owner_bypassrls': sql.SQL('ALTER ROLE {} NOBYPASSRLS').format(migrator),
            'owner_membership': sql.SQL('REVOKE {} FROM {}').format(group, migrator),
            'owner_has_member': sql.SQL('REVOKE {} FROM {}').format(migrator, group),
        }
        if mutation in cleanup:
            ctx['conn'].execute(cleanup[mutation])
        engine.dispose()
    if mutation in cleanup:
        restored = create_engine(DbSettings(ctx['env']['RECON_DATABASE_URL']))
        try:
            check_database(restored)
        finally:
            restored.dispose()


def test_runtime_role_cannot_assume_migration_identity(isolated_objects, monkeypatch):
    from alembic import command
    from alembic.config import Config
    from psycopg import sql
    import psycopg
    from recon.db import DbSettings, connect_psycopg
    from scripts.db_env import bootstrap
    ctx = isolated_objects
    ctx['created_dbs'].update((ctx['db'], ctx['staging']))
    bootstrap(ctx['env'])
    for key in ('RECON_DB_MIGRATION_URL', 'RECON_DB_APP_ROLE'):
        monkeypatch.setenv(key, ctx['env'][key])
    run_migration(command.upgrade, Config(str(ROOT / 'alembic.ini')), 'head')
    for statement in ('SET ROLE {}', 'SET SESSION AUTHORIZATION {}'):
        with connect_psycopg(DbSettings(ctx['env']['RECON_DATABASE_URL'])) as conn:
            with pytest.raises(psycopg.Error) as caught:
                conn.execute(sql.SQL(statement).format(sql.Identifier(ctx['migrator'])))
            assert caught.value.sqlstate == '42501'


def test_bootstrap_checks_runtime_privileges_after_migration(isolated_objects, monkeypatch):
    from alembic import command
    from alembic.config import Config
    from psycopg import sql
    from recon.db import DbConfigError, DbSettings, connect_psycopg
    from scripts.db_env import bootstrap

    ctx = isolated_objects
    ctx['created_dbs'].update((ctx['db'], ctx['staging']))
    bootstrap(ctx['env'])
    bootstrap(ctx['env'])  # The pre-migration state is resumable.
    for key in ('RECON_DB_MIGRATION_URL', 'RECON_DB_APP_ROLE'):
        monkeypatch.setenv(key, ctx['env'][key])
    run_migration(command.upgrade, Config(str(ROOT / 'alembic.ini')), 'head')
    bootstrap(ctx['env'])
    with connect_psycopg(DbSettings(ctx['env']['RECON_DB_MIGRATION_URL'])) as conn:
        conn.execute(sql.SQL('GRANT UPDATE ON recon.knowledge_history TO {}').format(sql.Identifier(ctx['role'])))
    with pytest.raises(DbConfigError, match='privileges differ'):
        bootstrap(ctx['env'])
