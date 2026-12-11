"""Real PostgreSQL checks in a uniquely created disposable test database."""
import os
from pathlib import Path

import pytest

from test_db_integration import isolated_objects, run_migration  # noqa: F401 -- shared safe fixture

pytestmark = pytest.mark.skipif(os.environ.get('RECON_DB_TESTS') != '1', reason='RECON_DB_TESTS is not enabled')
ROOT = Path(__file__).resolve().parents[1]


def _catalog(conn):
    queries = [
        """SELECT table_name, column_name, ordinal_position, data_type, is_nullable,
                  column_default, is_identity, identity_generation, is_generated, generation_expression
           FROM information_schema.columns WHERE table_schema='recon'
           ORDER BY table_name, ordinal_position""",
        """SELECT c.relname, con.conname, pg_get_constraintdef(con.oid)
           FROM pg_constraint con JOIN pg_class c ON c.oid=con.conrelid
           JOIN pg_namespace n ON n.oid=c.relnamespace
           WHERE n.nspname='recon' ORDER BY 1,2""",
        """SELECT indexname, indexdef FROM pg_indexes WHERE schemaname='recon' ORDER BY indexname""",
        """SELECT c.relname,t.tgname,pg_get_triggerdef(t.oid)
           FROM pg_trigger t JOIN pg_class c ON c.oid=t.tgrelid
           JOIN pg_namespace n ON n.oid=c.relnamespace
           WHERE n.nspname='recon' AND NOT t.tgisinternal ORDER BY 1,2""",
        """SELECT p.proname,pg_get_functiondef(p.oid) FROM pg_proc p
           JOIN pg_namespace n ON n.oid=p.pronamespace WHERE n.nspname='recon' ORDER BY 1""",
    ]
    return [conn.exec_driver_sql(query).all() for query in queries]


def test_migration_lifecycle_and_constraints(isolated_objects, monkeypatch):
    from alembic import command
    from alembic.config import Config
    from sqlalchemy.exc import DBAPIError
    from recon.db import create_engine, load_migration_settings
    from recon.item_ids import ITEM_ID_PATTERN
    from scripts.db_env import bootstrap

    ctx = isolated_objects
    ctx['created_dbs'].update((ctx['db'], ctx['staging']))
    bootstrap(ctx['env'])
    for key in ('RECON_DB_MIGRATION_URL', 'RECON_DB_APP_ROLE'):
        monkeypatch.setenv(key, ctx['env'][key])
    config = Config(str(ROOT / 'alembic.ini'))
    engine = create_engine(load_migration_settings())
    try:
        run_migration(command.upgrade, config, '0001_kms_schema')
        with engine.connect() as conn:
            first = _catalog(conn)
            assert conn.exec_driver_sql("SELECT version_num FROM recon.alembic_version").scalar_one() == '0001_kms_schema'
            checks = conn.exec_driver_sql("""SELECT pg_get_constraintdef(c.oid) FROM pg_constraint c
                JOIN pg_class t ON t.oid=c.conrelid JOIN pg_namespace n ON n.oid=t.relnamespace
                WHERE n.nspname='recon' AND t.relname='knowledge_doc_item' AND c.contype='c'""").scalars().all()
            assert any(ITEM_ID_PATTERN in check for check in checks)
            assert conn.exec_driver_sql("SELECT to_regclass('recon.knowledge_chunk')").scalar_one() is None
            columns = conn.exec_driver_sql('''SELECT table_name,column_name,data_type FROM information_schema.columns
                WHERE table_schema='recon' AND column_name IN
                ('created_at','activated_at','retired_at','observed_at','updated_at','recorded_at','checked_at','effective_from','effective_to')''').all()
            assert columns
            for _, name, data_type in columns:
                assert data_type == ('date' if name in {'effective_from', 'effective_to'} else 'timestamp with time zone')
        run_migration(command.upgrade, config, '0001_kms_schema')
        with engine.connect() as conn:
            assert _catalog(conn) == first
        with engine.begin() as conn:
            def rejected(sql, params=()):
                with pytest.raises(DBAPIError):
                    with conn.begin_nested():
                        conn.exec_driver_sql(sql, params)
            digest = 'a' * 64
            index_id = conn.exec_driver_sql("INSERT INTO recon.index_version(status,manifest_digest) VALUES ('active',%s) RETURNING index_version_id", (digest,)).scalar_one()
            rejected("INSERT INTO recon.index_version(status,manifest_digest) VALUES ('active',%s)", (digest,))
            rejected("INSERT INTO recon.index_version(status,manifest_digest) VALUES ('building','bad')")
            conn.exec_driver_sql("""INSERT INTO recon.knowledge_doc
                (doc_id,version,kind,title,source,kms_path,body,content_hash,file_hash,
                 observed_at,observed_basis,observed_precision,observed_kind,first_index_version_id,
                 effective_from,effective_to,approval_status,approval_source_kind,approval_source_path,approval_source_hash)
                VALUES ('synthetic','v1','template','title','source','path','body',%s,%s,
                 now(),'manifest','second','observed',%s,'2026-01-01',NULL,'approved','kms_file_policy','path',%s)""",
                (digest, digest, index_id, digest))
            rejected("UPDATE recon.knowledge_doc SET effective_to='2026-01-01' WHERE doc_id='synthetic'")
            conn.exec_driver_sql("UPDATE recon.knowledge_doc SET effective_to='2026-02-01' WHERE doc_id='synthetic'")
            for col, value in [('doc_id', 'other'), ('version', 'other'), ('kind', 'policy'),
                               ('title', 'other'), ('source', 'other'),
                               ('body', 'other'), ('content_hash', 'b' * 64),
                               ('observed_at', '2000-01-01 00:00:00+00'),
                               ('observed_basis', 'other'), ('observed_precision', 'day'),
                               ('observed_kind', 'replay_assumption')]:
                rejected(f"UPDATE recon.knowledge_doc SET {col}=%s WHERE doc_id='synthetic'", (value,))
            conn.exec_driver_sql("UPDATE recon.knowledge_doc SET kms_path='new/path' WHERE doc_id='synthetic'")
            conn.exec_driver_sql("""INSERT INTO recon.knowledge_history(subject,doc_id,version,field,changed_by,basis)
                VALUES ('edition','synthetic','v1','kms_path','test','test')""")
            rejected("DELETE FROM recon.knowledge_doc WHERE doc_id='synthetic'")
            next_index = conn.exec_driver_sql("INSERT INTO recon.index_version(status,manifest_digest) VALUES ('building',%s) RETURNING index_version_id", (digest,)).scalar_one()
            rejected("UPDATE recon.knowledge_doc SET first_index_version_id=%s WHERE doc_id='synthetic'", (next_index,))
            for item in ('ON-01', 'ON-57', 'ON-100', 'ON-9999'):
                no = conn.exec_driver_sql("INSERT INTO recon.knowledge_doc_item(doc_id,version,item_id) VALUES ('synthetic','v1',%s) RETURNING item_no", (item,)).scalar_one()
                assert no == int(item[3:])
            for item in ('ON-00', 'ON-001', 'ON-057', 'ON-10000', 'ON-1', 'on-01', 'ON-01 ', 'ON-01\n', 'ON-５７', 'ON-٥٧'):
                rejected("INSERT INTO recon.knowledge_doc_item(doc_id,version,item_id) VALUES ('synthetic','v1',%s)", (item,))
            rejected("UPDATE recon.knowledge_doc_item SET item_id='ON-02' WHERE item_id='ON-01'")
            rejected("DELETE FROM recon.knowledge_doc_item WHERE item_id='ON-01'")
            rejected("INSERT INTO recon.access_sync_state(id,status,checked_at) VALUES (2,'verified',now())")
            rejected("INSERT INTO recon.doc_relation(from_doc_id,to_doc_id,to_item_id,relation_kind,approval_status,approval_source_kind,approval_source_path,approval_source_hash,origin_path,origin_hash) VALUES ('x','y','ON-01','derived_from','approved','repo_rules_file','x',%s,'x',%s)", (digest,digest))
            row = conn.exec_driver_sql("""INSERT INTO recon.knowledge_history(subject,doc_id,version,field,recorded_at,changed_by,basis)
                VALUES ('edition','synthetic','v1','approval_status','2000-01-01 00:00:00+00','test','test')
                RETURNING history_id, recorded_at=now()""").one()
            assert row[1]
            second = conn.exec_driver_sql("""INSERT INTO recon.knowledge_history(subject,doc_id,version,field,changed_by,basis)
                VALUES ('edition','synthetic','v1','approval_status','test','test') RETURNING history_id""").scalar_one()
            assert [x[0] for x in conn.exec_driver_sql("SELECT history_id FROM recon.knowledge_history WHERE field='approval_status' ORDER BY recorded_at, history_id")] == [row[0], second]
            rejected("INSERT INTO recon.knowledge_history(history_id,subject,field,changed_by,basis) VALUES (900,'edition','present','test','test')")
            relation_id = conn.exec_driver_sql("""INSERT INTO recon.doc_relation
                (from_doc_id,to_doc_id,relation_kind,approval_status,approval_source_kind,
                 approval_source_path,approval_source_hash,origin_path,origin_hash)
                VALUES ('x','y','derived_from','approved','repo_rules_file','x',%s,'x',%s)
                RETURNING relation_id""", (digest, digest)).scalar_one()
            history_sql = """INSERT INTO recon.knowledge_history
                (subject,doc_id,version,relation_id,field,changed_by,basis)
                VALUES (%s,%s,%s,%s,%s,'test','test')"""
            for subject in ('edition', 'access'):
                field = 'approval_status' if subject == 'edition' else 'present'
                conn.exec_driver_sql(history_sql, (subject, 'synthetic', 'v1', None, field))
                for doc, version, relation in ((None, None, None), ('synthetic', None, None),
                                               (None, 'v1', None), ('synthetic', 'v1', relation_id)):
                    rejected(history_sql, (subject, doc, version, relation, field))
            conn.exec_driver_sql(history_sql, ('relation', None, None, relation_id, 'approval_status'))
            rejected(history_sql, ('relation', None, None, None, 'approval_status'))
            rejected(history_sql, ('relation', 'synthetic', 'v1', relation_id, 'approval_status'))
            rejected(history_sql, ('relation', None, None, relation_id, 'present'))
            rejected(history_sql, ('edition', 'synthetic', 'v1', None, 'present'))
            rejected(history_sql, ('access', 'synthetic', 'v1', None, 'kms_path'))
            rejected("UPDATE recon.knowledge_history SET basis='other'")
            rejected('DELETE FROM recon.knowledge_history')
            rejected('TRUNCATE recon.knowledge_history')
        run_migration(command.downgrade, config, 'base')
        with engine.connect() as conn:
            assert conn.exec_driver_sql("SELECT to_regclass('recon.knowledge_doc')").scalar_one() is None
        run_migration(command.upgrade, config, '0001_kms_schema')
        with engine.connect() as conn:
            assert _catalog(conn) == first
    finally:
        engine.dispose()


def test_review_v4_v7_integrity_in_real_postgres(isolated_objects, monkeypatch):
    from alembic import command
    from alembic.config import Config
    from sqlalchemy.exc import DBAPIError
    from recon.db import create_engine, load_migration_settings
    from scripts.db_env import bootstrap
    ctx = isolated_objects
    ctx['created_dbs'].update((ctx['db'], ctx['staging']))
    bootstrap(ctx['env'])
    for key in ('RECON_DB_MIGRATION_URL', 'RECON_DB_APP_ROLE'):
        monkeypatch.setenv(key, ctx['env'][key])
    run_migration(command.upgrade, Config(str(ROOT / 'alembic.ini')), '0001_kms_schema')
    engine = create_engine(load_migration_settings())
    try:
        with engine.begin() as conn:
            def rejected(sql):
                with pytest.raises(DBAPIError):
                    with conn.begin_nested():
                        conn.exec_driver_sql(sql)
            rejected('TRUNCATE recon.knowledge_doc_item')
            rejected('TRUNCATE recon.knowledge_doc CASCADE')
            rejected("INSERT INTO recon.knowledge_history(subject,doc_id,version,field,changed_by,basis) VALUES ('edition','x','v1','present','test','test')")
            rejected("INSERT INTO recon.knowledge_history(subject,doc_id,version,field,changed_by,basis) VALUES ('access','x','v1','kms_path','test','test')")
            rejected("INSERT INTO recon.knowledge_history(subject,field,changed_by,basis) VALUES ('relation','present','test','test')")
    finally:
        engine.dispose()


@pytest.mark.parametrize('role_case', ['missing', 'migrator', 'admin', 'quoted', 'unrelated', 'two_usage_grantees'])
def test_runtime_revision_validates_role(isolated_objects, monkeypatch, role_case):
    from urllib.parse import urlsplit, unquote
    from alembic import command
    from alembic.config import Config
    from psycopg import sql
    from recon.db import DbSettings, connect_psycopg
    from scripts.db_env import bootstrap
    ctx = isolated_objects
    ctx['created_dbs'].update((ctx['db'], ctx['staging']))
    bootstrap(ctx['env'])
    monkeypatch.setenv('RECON_DB_MIGRATION_URL', ctx['env']['RECON_DB_MIGRATION_URL'])
    config = Config(str(ROOT / 'alembic.ini'))
    run_migration(command.upgrade, config, '0001_kms_schema')
    role = {'missing': 'missing_role_' + ctx['role'], 'migrator': ctx['migrator'],
            'admin': unquote(urlsplit(ctx['env']['RECON_DB_ADMIN_URL']).username),
            'quoted': 'Quoted % " Role ' + ctx['role'][-10:],
            'unrelated': ctx['group'], 'two_usage_grantees': ctx['role']}[role_case]
    if role_case in {'quoted', 'unrelated', 'two_usage_grantees'}:
        extra = role if role_case == 'quoted' else ctx['group']
        ctx['create_role'](extra)
        ctx['conn'].execute(sql.SQL('GRANT CONNECT ON DATABASE {} TO {}').format(
            sql.Identifier(ctx['db']), sql.Identifier(extra)))
        admin = DbSettings(ctx['env']['RECON_DB_ADMIN_URL'])
        with connect_psycopg(admin, dbname=ctx['db']) as conn:
            if role_case == 'quoted':
                conn.execute(sql.SQL('REVOKE USAGE ON SCHEMA recon FROM {}').format(sql.Identifier(ctx['role'])))
            if role_case != 'unrelated':
                conn.execute(sql.SQL('GRANT USAGE ON SCHEMA recon TO {}').format(sql.Identifier(extra)))
    monkeypatch.setenv('RECON_DB_APP_ROLE', role)
    migrator = DbSettings(ctx['env']['RECON_DB_MIGRATION_URL'])
    if role_case == 'quoted':
        run_migration(command.upgrade, config, 'head')
        with connect_psycopg(migrator) as conn:
            assert conn.execute("SELECT has_table_privilege(%s, 'recon.knowledge_doc', 'SELECT')", (role,)).fetchone() == (True,)
            assert conn.execute("SELECT has_table_privilege(%s, 'recon.knowledge_doc', 'DELETE')", (role,)).fetchone() == (False,)
    else:
        def snapshot():
            with connect_psycopg(migrator) as conn:
                return conn.execute("""SELECT 'class', c.oid, 0, c.relacl::text
                    FROM pg_class c WHERE c.relnamespace='recon'::regnamespace
                    UNION ALL SELECT 'column', c.oid, a.attnum, a.attacl::text
                    FROM pg_class c JOIN pg_attribute a ON a.attrelid=c.oid
                    WHERE c.relnamespace='recon'::regnamespace AND a.attnum>0
                    UNION ALL SELECT 'function', p.oid, 0, p.proacl::text
                    FROM pg_proc p WHERE p.pronamespace='recon'::regnamespace ORDER BY 1,2,3""").fetchall()

        before = snapshot()
        with pytest.raises(RuntimeError, match='Invalid runtime role'):
            run_migration(command.upgrade, config, 'head')
        assert snapshot() == before
        with connect_psycopg(migrator) as conn:
            assert conn.execute('SELECT version_num FROM recon.alembic_version').fetchone() == ('0001_kms_schema',)
