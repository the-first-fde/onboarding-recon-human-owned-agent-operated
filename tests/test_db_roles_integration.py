"""Role boundaries and documented procedures on disposable test databases."""
import os
import re
from pathlib import Path

import pytest

from test_db_integration import isolated_objects, run_migration  # noqa: F401

ROOT = Path(__file__).resolve().parents[1]
DB_TEST = pytest.mark.skipif(os.environ.get('RECON_DB_TESTS') != '1', reason='RECON_DB_TESTS is not enabled')


def _doc_sql(name):
    content = (ROOT / 'docs' / '12_local_db.md').read_text(encoding='utf-8')
    marker = '<!-- e1106:' + name + ' -->'
    if content.count(marker) != 1:
        raise ValueError('Expected exactly one documentation SQL marker')
    match = re.match(r'\s*```sql\s*\n(.*?)\n```', content.split(marker, 1)[1], re.DOTALL)
    if not match:
        raise ValueError('Expected SQL block immediately after marker')
    return match.group(1)


def _render_sql(statement, **variables):
    from psycopg import sql
    parts, position = [], 0
    for match in re.finditer(r':(["\'])([a-z_]+)\1', statement):
        parts.append(sql.SQL(statement[position:match.start()]))
        if match.group(2) not in variables:
            raise ValueError('Missing SQL variable')
        value = variables[match.group(2)]
        parts.append(sql.Identifier(value) if match.group(1) == '"' else sql.Literal(value))
        position = match.end()
    parts.append(sql.SQL(statement[position:]))
    return sql.Composed(parts)


@pytest.mark.parametrize('name', ['ownership-precheck', 'create-migrator', 'ownership-transfer',
                                  'grant-schema-usage', 'operational-hold', 'existing-migrator-check',
                                  'legacy-data-restore-prepare'])
def test_documented_sql_block_is_present(name):
    assert _doc_sql(name).strip()


def test_documented_hold_lock_matches_import():
    from recon.kms_db import _LOCK_ID
    values = re.findall(r'pg_advisory_(?:lock|unlock)\((\d+)\)', _doc_sql('operational-hold'))
    assert values == [str(_LOCK_ID), str(_LOCK_ID)]


def test_documented_psql_variables_use_safe_composition():
    pytest.importorskip('psycopg')
    from psycopg import sql
    statement = _render_sql('SELECT :"owner", :\'value\'', owner='Role % " name', value="v'alue")
    assert isinstance(statement, sql.Composed)
    assert isinstance(statement._obj[1], sql.Identifier)
    assert isinstance(statement._obj[3], sql.Literal)


def test_documented_psql_missing_variable_rejected():
    pytest.importorskip('psycopg')
    with pytest.raises(ValueError):
        _render_sql('SELECT :"owner"')


# Reuse the existing safety-checked isolated database and actual KMS import fixture.
from test_kms_import_integration import kms, _import_knowledge  # noqa: E402,F401


@DB_TEST
@pytest.mark.parametrize('statement', [
    'CREATE TABLE recon.forbidden (id integer)',
    'ALTER TABLE recon.knowledge_history ADD COLUMN forbidden integer',
    'DROP TABLE recon.knowledge_history',
    'ALTER TABLE recon.knowledge_history DISABLE TRIGGER ALL',
    'DROP TRIGGER knowledge_history_immutable ON recon.knowledge_history',
    'CREATE TRIGGER forbidden BEFORE INSERT ON recon.knowledge_history FOR EACH ROW EXECUTE FUNCTION recon.history_recorded_at()',
    'ALTER FUNCTION recon.history_recorded_at() RENAME TO forbidden',
    'ALTER SEQUENCE recon.knowledge_history_history_id_seq RESTART',
    "SELECT nextval('recon.knowledge_history_history_id_seq')",
    "SELECT setval('recon.knowledge_history_history_id_seq', 1)",
    'UPDATE recon.knowledge_history SET basis=basis',
    'DELETE FROM recon.knowledge_history',
    'UPDATE recon.knowledge_doc SET title=title',
    'DELETE FROM recon.knowledge_doc',
    'UPDATE recon.knowledge_doc_item SET item_id=item_id',
    'DELETE FROM recon.knowledge_doc_item',
] + ['TRUNCATE recon.' + name for name in (
    'alembic_version', 'index_version', 'knowledge_doc', 'knowledge_pending',
    'knowledge_doc_item', 'index_version_doc', 'access_current', 'doc_relation',
    'knowledge_history', 'access_sync_state')])
def test_runtime_forbidden_operations(kms, statement):
    from sqlalchemy.exc import DBAPIError
    engine, root, rules = kms
    assert _import_knowledge(engine, root, rules)
    with engine.connect() as conn:
        with pytest.raises(DBAPIError) as caught:
            conn.exec_driver_sql(statement)
        assert caught.value.orig.sqlstate == '42501'


@DB_TEST
@pytest.mark.parametrize('statement', ['UPDATE recon.knowledge_history SET basis=basis',
                                       'DELETE FROM recon.knowledge_history',
                                       'TRUNCATE recon.knowledge_history'])
def test_owner_history_trigger(kms, migration_engine, statement):
    from sqlalchemy.exc import DBAPIError
    engine, root, rules = kms
    assert _import_knowledge(engine, root, rules)
    with migration_engine.connect() as conn:
        with pytest.raises(DBAPIError) as caught:
            conn.exec_driver_sql(statement)
        assert caught.value.orig.sqlstate == 'P0001'


from test_kms_import_integration import migration_engine  # noqa: E402,F401


@DB_TEST
def test_runtime_allowed_column_update_rolls_back(kms):
    engine, root, rules = kms
    assert _import_knowledge(engine, root, rules)
    with engine.connect() as conn:
        tx = conn.begin()
        result = conn.exec_driver_sql("UPDATE recon.knowledge_doc SET kms_path=kms_path")
        assert result.rowcount > 0
        tx.rollback()


@DB_TEST
@pytest.mark.parametrize('kind', ['set_role', 'session_authorization', 'grant_role', 'superuser', 'create_role', 'default_acl'])
def test_runtime_cannot_escalate(kms, isolated_objects, kind):
    import psycopg
    from psycopg import sql
    from recon.db import DbSettings, check_database, connect_psycopg
    engine, root, rules = kms
    ctx = isolated_objects
    assert _import_knowledge(engine, root, rules)
    app, migrator = sql.Identifier(ctx['role']), sql.Identifier(ctx['migrator'])
    queries = {
        'set_role': sql.SQL('SET ROLE {}').format(migrator),
        'session_authorization': sql.SQL('SET SESSION AUTHORIZATION {}').format(migrator),
        'grant_role': sql.SQL('GRANT {} TO {}').format(migrator, app),
        'superuser': sql.SQL('ALTER ROLE {} SUPERUSER').format(app),
        'create_role': sql.SQL('CREATE ROLE {}').format(sql.Identifier(ctx['group'])),
        'default_acl': sql.SQL('ALTER DEFAULT PRIVILEGES IN SCHEMA recon GRANT SELECT ON TABLES TO PUBLIC'),
    }
    default_changed = False
    with connect_psycopg(DbSettings(ctx['env']['RECON_DATABASE_URL']), autocommit=True) as conn:
        if kind == 'default_acl':
            try:
                conn.execute(queries[kind])
                default_changed = True
            except psycopg.Error as error:
                assert error.sqlstate == '42501'
        else:
            with pytest.raises(psycopg.Error) as caught:
                conn.execute(queries[kind])
            assert caught.value.sqlstate == '42501'
    if default_changed:
        from recon.db import DbConfigError
        with pytest.raises(DbConfigError):
            check_database(engine)
    else:
        check_database(engine)


@DB_TEST
def test_alembic_rejects_runtime_credentials(kms, isolated_objects, monkeypatch, capsys, caplog):
    from alembic import command
    from alembic.config import Config
    from recon.db import EXPECTED_SCHEMA_REVISION, check_runtime_privileges
    ctx = isolated_objects
    engine, _, _ = kms
    with engine.connect() as conn:
        assert conn.exec_driver_sql('SELECT current_user').scalar_one() == ctx['role']
        before = conn.exec_driver_sql('SELECT version_num FROM recon.alembic_version').scalars().all()
        assert before == [EXPECTED_SCHEMA_REVISION]
        check_runtime_privileges(conn)
    monkeypatch.setenv('RECON_DB_MIGRATION_URL', ctx['env']['RECON_DATABASE_URL'])
    with pytest.raises(RuntimeError, match='^Invalid runtime role$') as caught:
        run_migration(command.downgrade, Config(str(ROOT / 'alembic.ini')), '0001_kms_schema')
    with engine.connect() as conn:
        assert conn.exec_driver_sql('SELECT version_num FROM recon.alembic_version').scalars().all() == before
        check_runtime_privileges(conn)
    output = capsys.readouterr()
    assert ctx['password'] not in str(caught.value) + repr(caught.value) + output.out + output.err + caplog.text


@pytest.fixture
def legacy_migrator_exists(request):
    return getattr(request, 'param', False)


@pytest.fixture
def legacy_database(isolated_objects, monkeypatch, tmp_path, legacy_migrator_exists):
    from alembic import command
    from alembic.config import Config
    from psycopg import sql
    from recon.db import DbSettings, connect_psycopg, create_engine
    from recon.knowledge import parse_knowledge_bytes
    from recon.kms_db import content_hash, edition_hash
    from scripts.db_env import bootstrap
    from test_kms_import_unit import knowledge_bytes
    import yaml

    ctx = isolated_objects
    ctx['created_dbs'].update((ctx['db'], ctx['staging']))
    bootstrap(ctx['env'])
    admin = DbSettings(ctx['env']['RECON_DB_ADMIN_URL'])
    with connect_psycopg(admin, dbname=ctx['db'], autocommit=True) as conn:
        conn.execute('DROP SCHEMA recon')
        if not legacy_migrator_exists:
            conn.execute(sql.SQL('REVOKE CONNECT ON DATABASE {} FROM {}').format(sql.Identifier(ctx['db']), sql.Identifier(ctx['migrator'])))
            conn.execute(sql.SQL('DROP ROLE {}').format(sql.Identifier(ctx['migrator'])))
        conn.execute(sql.SQL('CREATE SCHEMA recon AUTHORIZATION {}').format(sql.Identifier(ctx['role'])))
    monkeypatch.setenv('RECON_DB_MIGRATION_URL', ctx['env']['RECON_DATABASE_URL'])
    monkeypatch.setenv('RECON_DB_APP_ROLE', ctx['role'])
    config = Config(str(ROOT / 'alembic.ini'))
    run_migration(command.upgrade, config, '0001_kms_schema')
    engine = create_engine(DbSettings(ctx['env']['RECON_DATABASE_URL']))
    root = tmp_path / 'data' / 'knowledge'
    root.mkdir(parents=True)
    rules_dir = tmp_path / 'rules'
    rules_dir.mkdir()
    rules = rules_dir / 'derived.yaml'
    rules.write_text('docs: []\n', encoding='utf-8', newline='\n')
    path = root / 'first.md'
    path.write_bytes(knowledge_bytes())
    doc = parse_knowledge_bytes(path, knowledge_bytes())
    approvals = {'editions': [{'doc_id': doc.id, 'version': doc.version, 'content_hash': content_hash(doc),
                               'edition_hash': edition_hash(doc), 'access_scope': doc.access_scope}]}
    (rules_dir / 'kms_approved_editions.yaml').write_text(yaml.safe_dump(approvals), encoding='utf-8', newline='\n')
    yield ctx, admin, engine, root, rules, config
    engine.dispose()


def _legacy_import_and_consistency(engine, root, rules, monkeypatch):
    import recon.kms_db as kms_db
    with monkeypatch.context() as patch:
        patch.setattr(kms_db, 'EXPECTED_SCHEMA_REVISION', '0001_kms_schema')
        patch.setattr(kms_db, '_check_role_separation', lambda conn: None)
        assert _import_knowledge(engine, root, rules)
        return kms_db.consistency(engine)


def _old_consistency(engine, monkeypatch):
    import recon.kms_db as kms_db
    with monkeypatch.context() as patch:
        patch.setattr(kms_db, '_check_role_separation', lambda conn: None)
        return kms_db.consistency(engine)


def _precheck(conn, role):
    return conn.execute(_render_sql(_doc_sql('ownership-precheck'), owner_role=role)).fetchall()


def _existing_migrator_check(conn, role):
    return conn.execute(_render_sql(_doc_sql('existing-migrator-check'), migrator_role=role)).fetchall()


def _create_migrator(conn, ctx):
    from psycopg import sql
    block = _doc_sql('create-migrator')
    assert block.count('DATABASE recon') == 1
    block = block.replace('DATABASE recon', 'DATABASE :"target_db"')
    conn.execute(_render_sql(block, migrator_role=ctx['migrator'], target_db=ctx['db']))
    encrypted = conn.pgconn.encrypt_password(ctx['env']['RECON_DB_MIGRATION_PASSWORD'].encode(), ctx['migrator'].encode(), b'scram-sha-256').decode()
    conn.execute(sql.SQL('ALTER ROLE {} PASSWORD {}').format(sql.Identifier(ctx['migrator']), sql.Literal(encrypted)))


@DB_TEST
@pytest.mark.parametrize('legacy_migrator_exists', [False, True], ids=['create_migrator', 'existing_migrator'], indirect=True)
def test_documented_legacy_migration_and_rollback(legacy_database, monkeypatch, legacy_migrator_exists):
    from alembic import command
    from psycopg import sql
    from sqlalchemy.exc import DBAPIError
    from recon.db import check_database, connect_psycopg
    from recon.kms_db import consistency
    from scripts.db_env import bootstrap
    ctx, admin, engine, root, rules, config = legacy_database
    before = _legacy_import_and_consistency(engine, root, rules, monkeypatch)
    with connect_psycopg(admin, dbname=ctx['db'], autocommit=True) as conn:
        assert _precheck(conn, ctx['role']) == []
        if legacy_migrator_exists:
            assert _existing_migrator_check(conn, ctx['migrator']) == []
        else:
            _create_migrator(conn, ctx)
        conn.execute(_render_sql(_doc_sql('ownership-transfer'), new_owner=ctx['migrator']))
        conn.execute(_render_sql(_doc_sql('grant-schema-usage'), app_role=ctx['role']))
        assert _precheck(conn, ctx['migrator']) == []
    monkeypatch.setenv('RECON_DB_MIGRATION_URL', ctx['env']['RECON_DB_MIGRATION_URL'])
    # The documented ownership precheck enumerates the 0001/0002 objects.
    run_migration(command.upgrade, config, '0002_runtime_grants')
    with connect_psycopg(admin, dbname=ctx['db'], autocommit=True) as conn:
        assert _precheck(conn, ctx['migrator']) == []
    run_migration(command.upgrade, config, 'head')
    bootstrap(ctx['env'])
    check_database(engine)
    with connect_psycopg(admin, dbname=ctx['db'], autocommit=True) as conn:
        assert conn.execute("""SELECT relname FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace
                               WHERE n.nspname='recon' AND pg_get_userbyid(c.relowner)<>%s""",
                            (ctx['migrator'],)).fetchall() == []
    assert consistency(engine) == before
    assert not _import_knowledge(engine, root, rules)
    with engine.connect() as conn:
        with pytest.raises(DBAPIError) as caught:
            conn.exec_driver_sql('UPDATE recon.knowledge_history SET basis=basis')
        assert caught.value.orig.sqlstate == '42501'
    rollback_before = consistency(engine)
    run_migration(command.downgrade, config, '0001_kms_schema')
    with connect_psycopg(admin, dbname=ctx['db'], autocommit=True) as conn:
        assert _precheck(conn, ctx['migrator']) == []
        conn.execute(_render_sql(_doc_sql('ownership-transfer'), new_owner=ctx['role']))
        conn.execute(sql.SQL('REVOKE CONNECT ON DATABASE {} FROM {}').format(sql.Identifier(ctx['db']), sql.Identifier(ctx['migrator'])))
        conn.execute(sql.SQL('DROP ROLE {}').format(sql.Identifier(ctx['migrator'])))
        assert _precheck(conn, ctx['role']) == []
    assert _old_consistency(engine, monkeypatch) == rollback_before


@DB_TEST
@pytest.mark.parametrize('legacy_migrator_exists', [True], indirect=True)
@pytest.mark.parametrize(('mutation', 'problem'), [
    ('ALTER ROLE {migrator} CREATEDB', 'role attribute'),
    ('GRANT CREATE ON DATABASE {database} TO {migrator}', 'database privilege'),
])
def test_documented_existing_migrator_check_rejects_drift(legacy_database, mutation, problem):
    from psycopg import sql
    from recon.db import connect_psycopg

    ctx, admin, *_ = legacy_database
    with connect_psycopg(admin, dbname=ctx['db'], autocommit=True) as conn:
        assert _existing_migrator_check(conn, ctx['migrator']) == []
        conn.execute(sql.SQL(mutation).format(migrator=sql.Identifier(ctx['migrator']),
                                              database=sql.Identifier(ctx['db'])))
        assert any(row[0] == problem for row in _existing_migrator_check(conn, ctx['migrator']))


@DB_TEST
def test_documented_legacy_data_only_restore(legacy_database, monkeypatch):
    from alembic import command
    from psycopg import sql
    from recon.db import DbSettings, check_database, connect_psycopg, create_engine
    from recon.kms_db import consistency
    from scripts.db_env import bootstrap

    ctx, admin, legacy_engine, root, rules, config = legacy_database
    before = _legacy_import_and_consistency(legacy_engine, root, rules, monkeypatch)
    assert before['tables']['knowledge_history']['count'] > 0
    target_db = ctx['db'] + '_restore'
    target_env = dict(ctx['env'])
    for key in ('RECON_DATABASE_URL', 'RECON_DB_MIGRATION_URL'):
        target_env[key] = target_env[key].rsplit('/', 1)[0] + '/' + target_db
    ctx['created_dbs'].update((target_db, target_db + '__bootstrap'))
    bootstrap(target_env)
    monkeypatch.setenv('RECON_DB_MIGRATION_URL', target_env['RECON_DB_MIGRATION_URL'])
    run_migration(command.upgrade, config, '0001_kms_schema')

    with connect_psycopg(admin, dbname=ctx['db']) as source, connect_psycopg(admin, dbname=target_db) as target:
        target.execute(_doc_sql('legacy-data-restore-prepare'))
        for table in ('alembic_version', *before['tables']):
            column_names = source.execute("""SELECT a.attname FROM pg_attribute a
                WHERE a.attrelid=%s::regclass AND a.attnum>0 AND NOT a.attisdropped AND a.attgenerated=''
                ORDER BY a.attnum""", (f'recon.{table}',)).fetchall()
            columns = sql.SQL(', ').join(sql.Identifier(name) for name, in column_names)
            header = sql.SQL('COPY {} ({})').format(sql.Identifier('recon', table), columns)
            with source.cursor().copy(header + sql.SQL(' TO STDOUT')) as dump:
                with target.cursor().copy(header + sql.SQL(' FROM STDIN')) as restore:
                    for block in dump:
                        restore.write(block)
        for name, state in before['sequences'].items():
            target.execute('SELECT setval(%s::regclass, %s, %s)', (
                f'recon.{name}', state['last_value'], state['is_called']))
        assert target.execute('SELECT version_num FROM recon.alembic_version').fetchall() == [('0001_kms_schema',)]

    run_migration(command.upgrade, config, 'head')
    bootstrap(target_env)
    engine = create_engine(DbSettings(target_env['RECON_DATABASE_URL']))
    try:
        check_database(engine)
        assert consistency(engine) == before
    finally:
        engine.dispose()


@DB_TEST
@pytest.mark.parametrize('kind', ['other_schema', 'extra_table', 'default_acl'])
def test_documented_precheck_rejects_unexpected_owned_objects(legacy_database, kind):
    from psycopg import sql
    from recon.db import connect_psycopg
    ctx, admin, engine, root, rules, config = legacy_database
    with connect_psycopg(admin, dbname=ctx['db'], autocommit=True) as conn:
        assert _precheck(conn, ctx['role']) == []
        role = sql.Identifier(ctx['role'])
        if kind == 'other_schema':
            conn.execute(sql.SQL('CREATE SCHEMA unexpected AUTHORIZATION {}').format(role))
        elif kind == 'extra_table':
            conn.execute(sql.SQL('CREATE TABLE recon.unexpected (id integer)'))
            conn.execute(sql.SQL('ALTER TABLE recon.unexpected OWNER TO {}').format(role))
        else:
            conn.execute(sql.SQL('ALTER DEFAULT PRIVILEGES FOR ROLE {} IN SCHEMA recon GRANT SELECT ON TABLES TO PUBLIC').format(role))
        assert _precheck(conn, ctx['role'])


@DB_TEST
@pytest.mark.parametrize('stage', ['before_transfer', 'before_rollback'])
def test_documented_precheck_rejects_extra_index(legacy_database, stage):
    from recon.db import connect_psycopg
    ctx, admin, engine, root, rules, config = legacy_database
    with connect_psycopg(admin, dbname=ctx['db'], autocommit=True) as conn:
        owner = ctx['role']
        if stage == 'before_rollback':
            _create_migrator(conn, ctx)
            conn.execute(_render_sql(_doc_sql('ownership-transfer'), new_owner=ctx['migrator']))
            owner = ctx['migrator']
        assert _precheck(conn, owner) == []
        conn.execute('CREATE INDEX unexpected_history_basis ON recon.knowledge_history (basis)')
        assert ('unexpected relation', 'recon.unexpected_history_basis') in _precheck(conn, owner)


@DB_TEST
def test_documented_precheck_rejects_external_table_grant(legacy_database):
    from psycopg import sql
    from recon.db import connect_psycopg
    ctx, admin, engine, root, rules, config = legacy_database
    with connect_psycopg(admin, dbname=ctx['db'], autocommit=True) as conn:
        assert _precheck(conn, ctx['role']) == []
        conn.execute('CREATE SCHEMA external_test')
        conn.execute('CREATE TABLE external_test.example (id integer)')
        conn.execute(sql.SQL('GRANT SELECT ON external_test.example TO {}').format(sql.Identifier(ctx['role'])))
        assert any(row[0] == 'unexpected privilege' for row in _precheck(conn, ctx['role']))


@DB_TEST
@pytest.mark.parametrize('kind', ['database_create', 'other_database_connect', 'external_schema_create'])
def test_documented_precheck_rejects_extra_database_and_schema_grants(legacy_database, kind):
    from psycopg import sql
    from recon.db import connect_psycopg

    ctx, admin, engine, root, rules, config = legacy_database
    with connect_psycopg(admin, dbname=ctx['db'], autocommit=True) as conn:
        assert _precheck(conn, ctx['role']) == []
        role = sql.Identifier(ctx['role'])
        if kind == 'database_create':
            conn.execute(sql.SQL('GRANT CREATE ON DATABASE {} TO {}').format(sql.Identifier(ctx['db']), role))
            expected = 'unexpected database privilege'
        elif kind == 'other_database_connect':
            ctx['create_db'](ctx['staging'])
            conn.execute(sql.SQL('GRANT CONNECT ON DATABASE {} TO {}').format(sql.Identifier(ctx['staging']), role))
            expected = 'unexpected database privilege'
        else:
            conn.execute('CREATE SCHEMA external_test')
            conn.execute(sql.SQL('GRANT CREATE ON SCHEMA external_test TO {}').format(role))
            expected = 'unexpected schema privilege'
        assert any(row[0] == expected for row in _precheck(conn, ctx['role']))


@DB_TEST
def test_documented_operational_hold_waits_and_import_restores(kms, isolated_objects):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Event
    import time
    from recon.db import DbSettings, connect_psycopg
    from recon.kms_db import _LOCK_ID
    engine, root, rules = kms
    ctx = isolated_objects
    assert _import_knowledge(engine, root, rules)
    started = Event()
    def hold():
        with connect_psycopg(DbSettings(ctx['env']['RECON_DB_MIGRATION_URL']), autocommit=True) as conn:
            started.set()
            cursor = conn.execute(_doc_sql('operational-hold'))
            last = None
            while True:
                if cursor.description:
                    last = cursor.fetchone()
                if not cursor.nextset():
                    break
            return last
    with connect_psycopg(DbSettings(ctx['env']['RECON_DATABASE_URL']), autocommit=True) as locker:
        locker.execute('SELECT pg_advisory_lock(%s)', (_LOCK_ID,))
        with ThreadPoolExecutor(max_workers=1) as pool:
            try:
                future = pool.submit(hold)
                assert started.wait(5)
                deadline = time.monotonic() + 10
                while time.monotonic() < deadline:
                    waiting = locker.execute("SELECT EXISTS (SELECT 1 FROM pg_locks WHERE locktype='advisory' AND NOT granted)").fetchone()[0]
                    if waiting:
                        break
                    time.sleep(0.05)
                assert waiting and not future.done()
            finally:
                unlocked = locker.execute('SELECT pg_advisory_unlock(%s)', (_LOCK_ID,)).fetchone()
            assert unlocked == (True,)
            assert future.result(timeout=10) == (True,)
    with engine.connect() as conn:
        assert conn.exec_driver_sql('SELECT status FROM recon.access_sync_state WHERE id=1').scalar_one() == 'failed'
        privileges = conn.exec_driver_sql("""SELECT has_table_privilege('recon.access_sync_state','INSERT'),
            has_table_privilege('recon.access_sync_state','DELETE'), has_table_privilege('recon.access_sync_state','TRUNCATE'),
            has_column_privilege('recon.access_sync_state','status','UPDATE'),
            has_column_privilege('recon.access_sync_state','checked_at','UPDATE'),
            has_column_privilege('recon.access_sync_state','manifest_digest','UPDATE'),
            has_column_privilege('recon.access_sync_state','id','UPDATE')""").one()
        assert privileges == (True, False, False, True, True, True, False)
    _import_knowledge(engine, root, rules)
    with engine.connect() as conn:
        assert conn.exec_driver_sql('SELECT status FROM recon.access_sync_state WHERE id=1').scalar_one() == 'verified'
