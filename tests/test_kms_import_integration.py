"""KMS import behaviour in a unique disposable recon_test database."""
import os
from pathlib import Path
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
from threading import Event
import time

import pytest
from test_db_integration import isolated_objects, run_migration  # noqa: F401
from test_kms_import_unit import knowledge_bytes

pytestmark = pytest.mark.skipif(os.environ.get('RECON_DB_TESTS') != '1', reason='RECON_DB_TESTS is not enabled')
ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def kms(isolated_objects, monkeypatch, tmp_path):
    from alembic import command
    from alembic.config import Config
    from scripts.db_env import bootstrap
    from recon.db import create_engine, load_settings
    ctx = isolated_objects
    ctx['created_dbs'].update((ctx['db'],ctx['staging']))
    bootstrap(ctx['env'])
    for key in ('RECON_DATABASE_URL', 'RECON_DB_MIGRATION_URL', 'RECON_DB_APP_ROLE'):
        monkeypatch.setenv(key, ctx['env'][key])
    run_migration(command.upgrade, Config(str(ROOT / 'alembic.ini')), 'head')
    engine = create_engine(load_settings())
    root = tmp_path / 'data' / 'knowledge'
    root.mkdir(parents=True)
    (tmp_path / 'rules').mkdir()
    rules = tmp_path / 'rules' / 'derived.yaml'
    rules.write_text('docs: []\n', encoding='utf-8', newline='\n')
    (root / 'first.md').write_bytes(knowledge_bytes())
    from recon.kms_db import content_hash, edition_hash
    from recon.knowledge import parse_knowledge_bytes
    import yaml
    doc = parse_knowledge_bytes(root / 'first.md', knowledge_bytes())
    approvals = {'editions': [{'doc_id': doc.id, 'version': doc.version, 'content_hash': content_hash(doc), 'edition_hash': edition_hash(doc), 'access_scope': doc.access_scope}]}
    (tmp_path / 'rules' / 'kms_approved_editions.yaml').write_text(yaml.safe_dump(approvals), encoding='utf-8', newline='\n')
    yield engine, root, rules
    engine.dispose()


@pytest.fixture
def migration_engine(isolated_objects):
    from recon.db import DbSettings, create_engine
    engine = create_engine(DbSettings(isolated_objects['env']['RECON_DB_MIGRATION_URL']))
    try:
        yield engine
    finally:
        engine.dispose()


def _import_knowledge(engine, root, rules, **kwargs):
    from recon.kms_db import import_knowledge
    return import_knowledge(engine, root, rules, trusted_root=root.parent.parent, **kwargs)


def _rows(engine, query):
    with engine.connect() as conn:
        return conn.exec_driver_sql(query).all()


def _wait_for_advisory_waiter(engine, timeout=10):
    from recon.kms_db import _LOCK_ID
    deadline = time.monotonic() + timeout
    with engine.connect() as conn:
        while time.monotonic() < deadline:
            waiting = conn.exec_driver_sql("""SELECT EXISTS (SELECT 1 FROM pg_locks
                WHERE locktype='advisory' AND NOT granted AND objsubid=1
                  AND database = (SELECT oid FROM pg_database WHERE datname=current_database())
                  AND classid::bigint=%s AND objid::bigint=%s)""",
                (_LOCK_ID >> 32, _LOCK_ID & 0xffffffff)).scalar_one()
            if waiting:
                return
            Event().wait(0.05)
    pytest.fail('timed out waiting for the KMS advisory lock waiter')


def test_import_idempotent_move_and_reconstruction(kms):
    from recon.kms_db import import_knowledge, reconstruct_at
    engine, root, rules = kms
    assert _import_knowledge(engine, root, rules)
    assert not _import_knowledge(engine, root, rules)
    assert [row[0] for row in _rows(engine, 'SELECT item_id FROM recon.knowledge_doc_item ORDER BY item_no')] == ['ON-57','ON-100']
    (root / 'first.md').rename(root / 'moved.md')
    assert _import_knowledge(engine, root, rules)
    assert _rows(engine, 'SELECT kms_path FROM recon.knowledge_doc') == [('moved.md',)]
    assert _rows(engine, "SELECT old_value,new_value FROM recon.knowledge_history WHERE field='kms_path' ORDER BY history_id") == [(None, 'first.md'), ('first.md', 'moved.md')]
    assert _rows(engine, 'SELECT access_scope FROM recon.access_current') == [('llm_allowed',)]
    state = reconstruct_at(engine, datetime.now(timezone.utc))
    assert state['editions'][('synthetic','v1')]['kms_path'] == 'moved.md'
    assert state['editions'][('synthetic','v1')]['access_scope'] == 'llm_allowed'
    assert not reconstruct_at(engine, datetime(2000,1,1,tzinfo=timezone.utc))['editions']


def test_move_with_restriction_duplicate_and_bad_file(kms):
    from recon.kms_db import import_knowledge, KmsImportError
    engine, root, rules = kms
    assert _import_knowledge(engine, root, rules)
    path = root / 'first.md'
    data = path.read_bytes().replace(b'llm_allowed', b'code_only')
    path.unlink()
    (root / 'moved.md').write_bytes(data)
    assert _import_knowledge(engine, root, rules)
    assert _rows(engine, 'SELECT kms_path FROM recon.knowledge_doc') == [('moved.md',)]
    assert _rows(engine, 'SELECT access_scope FROM recon.access_current') == [('code_only',)]
    (root / 'other.md').write_bytes(data)
    with pytest.raises(KmsImportError, match='kms_invalid_knowledge'):
        _import_knowledge(engine, root, rules)
    assert _rows(engine, 'SELECT * FROM recon.access_current') == []
    (root / 'other.md').unlink()
    assert _import_knowledge(engine, root, rules)
    (root / 'moved.md').write_bytes(b'invalid content')
    with pytest.raises(KmsImportError, match='kms_invalid_knowledge'):
        _import_knowledge(engine, root, rules)
    assert _rows(engine, 'SELECT * FROM recon.access_current') == []


def test_phase_b_failure_cannot_restore_revoked_access(kms):
    from recon.kms_db import import_knowledge
    engine, root, rules = kms
    assert _import_knowledge(engine, root, rules)
    (root / 'first.md').unlink()
    def fail():
        raise RuntimeError('injected')
    with pytest.raises(RuntimeError, match='kms_import_failed'):
        _import_knowledge(engine, root, rules, before_commit=fail)
    assert _rows(engine, 'SELECT * FROM recon.access_current') == []
    assert _rows(engine, "SELECT count(*) FROM recon.index_version WHERE status='active'") == [(1,)]


def test_commit_recheck_rolls_back_changed_input(kms):
    from recon.kms_db import import_knowledge, KmsImportError
    engine, root, rules = kms
    assert _import_knowledge(engine, root, rules)
    path = root / 'first.md'
    path.rename(root / 'moved.md')
    def mutate():
        (root / 'moved.md').write_bytes(knowledge_bytes('changed\n'))
    with pytest.raises(KmsImportError, match='kms_input_changed'):
        _import_knowledge(engine, root, rules, before_commit=mutate)
    assert _rows(engine, 'SELECT kms_path FROM recon.knowledge_doc') == [('first.md',)]
    assert _rows(engine, "SELECT count(*) FROM recon.index_version WHERE status='active'") == [(1,)]


def test_concurrent_wait_reads_after_lock(kms):
    from recon.kms_db import import_knowledge, KmsImportError
    engine, root, rules = kms
    entered, release = Event(), Event()
    def block():
        entered.set()
        assert release.wait(20)
    with ThreadPoolExecutor(max_workers=2) as pool:
        one = pool.submit(_import_knowledge, engine, root, rules, before_commit=block)
        try:
            assert entered.wait(10)
            two = pool.submit(_import_knowledge, engine, root, rules)
            _wait_for_advisory_waiter(engine)
            rules.write_text('docs: []\n# changed\n', encoding='utf-8', newline='\n')
        finally:
            release.set()
        with pytest.raises(KmsImportError, match='^kms_input_changed$') as caught:
            one.result(timeout=30)
        assert caught.value.code == 'kms_input_changed'
        assert two.result(timeout=30)
    assert _rows(engine, "SELECT count(*) FROM recon.index_version WHERE status='active'") == [(1,)]


def test_same_input_concurrency_is_idempotent(kms):
    from recon.kms_db import import_knowledge
    engine, root, rules = kms
    entered, release = Event(), Event()
    def block():
        entered.set()
        assert release.wait(20)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(_import_knowledge, engine, root, rules, before_commit=block)
        try:
            assert entered.wait(10)
            other = pool.submit(_import_knowledge, engine, root, rules)
            _wait_for_advisory_waiter(engine)
        finally:
            release.set()
        assert first.result(timeout=30) is True
        assert other.result(timeout=30) is False
    assert _rows(engine, 'SELECT count(*) FROM recon.index_version') == [(1,)]


def test_phase_b_rollback_preserves_rows_after_phase_a(kms):
    from recon.kms_db import import_knowledge, consistency
    engine, root, rules = kms
    assert _import_knowledge(engine, root, rules)
    rules.write_text('docs: []\n# new edition\n', encoding='utf-8', newline='\n')
    phase_a_state = []
    def fail():
        # A separate connection sees the committed Phase A and not uncommitted Phase B.
        phase_a_state.append(consistency(engine))
        raise RuntimeError('injected')
    with pytest.raises(RuntimeError, match='kms_import_failed'):
        _import_knowledge(engine, root, rules, before_commit=fail)
    after = consistency(engine)
    assert {k: v for k, v in after['tables'].items() if k != 'access_sync_state'} == {k: v for k, v in phase_a_state[0]['tables'].items() if k != 'access_sync_state'}
    assert after['active_index_version_id'] == phase_a_state[0]['active_index_version_id']
    assert after['access_sync_state']['status'] == 'failed'


def test_unreadable_old_path_revokes_even_when_moved_file_is_valid(kms):
    from recon.kms_db import import_knowledge, KmsImportError
    engine, root, rules = kms
    assert _import_knowledge(engine, root, rules)
    (root / 'first.md').rename(root / 'moved.md')
    (root / 'first.md').write_bytes(b'invalid')
    with pytest.raises(KmsImportError, match='kms_invalid_knowledge'):
        _import_knowledge(engine, root, rules)
    assert _rows(engine, 'SELECT * FROM recon.access_current') == []
    assert _rows(engine, 'SELECT kms_path FROM recon.knowledge_doc') == [('first.md',)]


def test_modified_input_while_waiting_for_session_lock(kms):
    from recon.kms_db import import_knowledge, _LOCK_ID
    engine, root, rules = kms
    with engine.connect() as blocker:
        blocker.exec_driver_sql('SELECT pg_advisory_lock(%s)', (_LOCK_ID,))
        blocker.commit()
        try:
            with ThreadPoolExecutor(max_workers=1) as pool:
                future = pool.submit(_import_knowledge, engine, root, rules)
                try:
                    _wait_for_advisory_waiter(engine)
                    (root / 'first.md').rename(root / 'moved.md')
                finally:
                    blocker.exec_driver_sql('SELECT pg_advisory_unlock(%s)', (_LOCK_ID,))
                    blocker.commit()
                assert future.result(timeout=30)
        finally:
            blocker.exec_driver_sql('SELECT pg_advisory_unlock(%s)', (_LOCK_ID,))
            blocker.commit()
    assert _rows(engine, 'SELECT kms_path FROM recon.knowledge_doc') == [('moved.md',)]


def test_two_concurrent_jobs_with_different_inputs(kms):
    from recon.kms_db import import_knowledge, KmsImportError
    engine, root, rules = kms
    entered, release = Event(), Event()
    def block():
        entered.set()
        assert release.wait(20)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(_import_knowledge, engine, root, rules, before_commit=block)
        try:
            assert entered.wait(10)
            second = pool.submit(_import_knowledge, engine, root, rules)
            _wait_for_advisory_waiter(engine)
            rules.write_text('docs: []\n# second input\n', encoding='utf-8', newline='\n')
        finally:
            release.set()
        with pytest.raises(KmsImportError, match='^kms_input_changed$') as caught:
            first.result(timeout=30)
        assert caught.value.code == 'kms_input_changed'
        assert second.result(timeout=30)
    assert _rows(engine, "SELECT count(*) FROM recon.index_version WHERE status='active'") == [(1,)]
    assert _rows(engine, "SELECT count(*) FROM recon.index_version") == [(1,)]


def test_content_and_observation_conflicts_preserve_active_index(kms):
    from recon.kms_db import import_knowledge, KmsImportError
    engine, root, rules = kms
    path = root / 'first.md'
    assert _import_knowledge(engine, root, rules)
    original = path.read_bytes()
    path.write_bytes(knowledge_bytes('different content\n'))
    with pytest.raises(KmsImportError, match='kms_approval_mismatch'):
        _import_knowledge(engine, root, rules)
    _set_approved(root, [_approved_entry(path)])
    with pytest.raises(KmsImportError, match='kms_edition_conflict'):
        _import_knowledge(engine, root, rules)
    path.write_bytes(original.replace(b'2026-01-01T00:00:00+09:00', b'2026-01-02T00:00:00+09:00'))
    _set_approved(root, [_approved_entry(path)])
    with pytest.raises(KmsImportError, match='kms_observation_immutable'):
        _import_knowledge(engine, root, rules)
    assert _rows(engine, "SELECT count(*) FROM recon.index_version WHERE status='active'") == [(1,)]
    assert _rows(engine, 'SELECT body FROM recon.knowledge_doc') == [('first\nsecond\n',)]


def test_derived_relations_revoke_and_history(kms):
    from recon.kms_db import import_knowledge, reconstruct_at
    engine, root, rules = kms
    rules.write_text('''docs:
  - doc_id: synthetic-page
    title: Synthetic
    owner: HR
    items: [ON-57, ON-100]
    source: synthetic
''', encoding='utf-8', newline='\n')
    assert _import_knowledge(engine, root, rules)
    assert _rows(engine, 'SELECT to_item_id, approval_status FROM recon.doc_relation ORDER BY to_item_id') == [('ON-100','approved'),('ON-57','approved')]
    rules.write_text('docs: []\n', encoding='utf-8', newline='\n')
    assert _import_knowledge(engine, root, rules)
    assert _rows(engine, 'SELECT approval_status FROM recon.doc_relation ORDER BY relation_id') == [('withdrawn',),('withdrawn',)]
    assert all(fields['approval_status'] == 'withdrawn' for fields in reconstruct_at(engine, datetime.now(timezone.utc))['relations'].values())


@pytest.mark.parametrize('status', ['revoked', 'rejected', 'pending'])
def test_review_v1_unapproved_edition_never_regains_access(kms, status):
    from recon.kms_db import import_knowledge
    engine, root, rules = kms
    assert _import_knowledge(engine, root, rules)
    with engine.begin() as conn:
        conn.exec_driver_sql('UPDATE recon.knowledge_doc SET approval_status=%s', (status,))
    rules.write_text('docs: []\n# changed\n', encoding='utf-8', newline='\n')
    _import_knowledge(engine, root, rules)
    assert _rows(engine, 'SELECT approval_status FROM recon.knowledge_doc') == [(status,)]
    assert _rows(engine, 'SELECT * FROM recon.access_current') == []
    assert not _import_knowledge(engine, root, rules)
    assert _rows(engine, 'SELECT * FROM recon.access_current') == []


def test_review_v2_invalid_previous_path_revokes_even_if_moved_file_valid(kms):
    from recon.kms_db import import_knowledge, KmsImportError
    engine, root, rules = kms
    assert _import_knowledge(engine, root, rules)
    (root / 'first.md').rename(root / 'moved.md')
    (root / 'first.md').write_bytes(knowledge_bytes().replace(b'llm_allowed', b'code_only') + b'\xff')
    with pytest.raises(KmsImportError, match='kms_invalid_knowledge'):
        _import_knowledge(engine, root, rules)
    assert _rows(engine, 'SELECT * FROM recon.access_current') == []


def test_review_v3_move_whole_effective_interval(kms):
    from recon.kms_db import import_knowledge
    from datetime import date
    engine, root, rules = kms
    path = root / 'first.md'
    path.write_bytes(knowledge_bytes().replace(b'effective_from: 2026-01-01', b'effective_from: 2026-01-01\neffective_to: 2026-02-01'))
    _set_approved(root, [_approved_entry(path)])
    assert _import_knowledge(engine, root, rules)
    path.write_bytes(path.read_bytes().replace(b'2026-01-01\neffective_to: 2026-02-01', b'2026-03-01\neffective_to: 2026-04-01'))
    _set_approved(root, [_approved_entry(path)])
    assert _import_knowledge(engine, root, rules)
    assert _rows(engine, 'SELECT effective_from,effective_to FROM recon.knowledge_doc') == [(date(2026,3,1), date(2026,4,1))]
    assert _rows(engine, "SELECT count(*) FROM recon.knowledge_history WHERE field IN ('effective_from','effective_to')") == [(4,)]


def test_review_v5_lock_wait_times_out_with_fixed_code(kms):
    from recon.kms_db import _LOCK_ID, KmsImportError, import_knowledge
    engine, root, rules = kms
    with engine.connect() as blocker:
        blocker.exec_driver_sql('SELECT pg_advisory_lock(%s)', (_LOCK_ID,))
        blocker.commit()
        try:
            with pytest.raises(KmsImportError, match='^kms_lock_timeout$') as caught:
                _import_knowledge(engine, root, rules, lock_timeout=0.1)
            assert caught.value.code == 'kms_lock_timeout'
        finally:
            blocker.exec_driver_sql('SELECT pg_advisory_unlock(%s)', (_LOCK_ID,))
            blocker.commit()
    assert _rows(engine, 'SELECT count(*) FROM recon.index_version') == [(0,)]


def test_review_v6_reconstruction_snapshot_is_stable(kms, monkeypatch):
    import recon.kms_db as module
    engine, root, rules = kms
    assert _import_knowledge(engine, root, rules)
    original = module._query
    changed = []
    def query(conn, sql, **params):
        result = original(conn, sql, **params)
        if 'FROM recon.knowledge_history WHERE recorded_at' in sql:
            with engine.begin() as writer:
                writer.exec_driver_sql("UPDATE recon.access_current SET access_scope='code_only'")
            changed.append(True)
        return result
    monkeypatch.setattr(module, '_query', query)
    state = module.reconstruct_at(engine, datetime.now(timezone.utc))
    assert changed and state['editions'][('synthetic', 'v1')]['access_scope'] == 'llm_allowed'
    assert _rows(engine, 'SELECT access_scope FROM recon.access_current') == [('code_only',)]


def test_review_w1_revoked_approval_source_survives_import(kms):
    from recon.kms_db import file_hash, import_knowledge
    engine, root, rules = kms
    assert _import_knowledge(engine, root, rules)
    with engine.begin() as conn:
        conn.exec_driver_sql("""UPDATE recon.knowledge_doc SET approval_status='revoked',
            approval_source_kind='repo_rules_file',approval_source_path='synthetic/approval',
            approval_source_hash=%s""", ('d' * 64,))
    path = root / 'first.md'
    new_bytes = path.read_bytes().replace(b'kind: template\n', b'kind: template # cosmetic\n')
    path.write_bytes(new_bytes)
    assert _import_knowledge(engine, root, rules)
    assert _rows(engine, '''SELECT approval_status,approval_source_kind,approval_source_path,
        approval_source_hash,file_hash FROM recon.knowledge_doc''') == [
            ('revoked', 'repo_rules_file', 'synthetic/approval', 'd' * 64, file_hash(new_bytes))]
    assert _rows(engine, 'SELECT * FROM recon.access_current') == []


def _approval_file(root):
    return root.parent.parent / 'rules' / 'kms_approved_editions.yaml'


def _set_approved(root, entries):
    import yaml
    _approval_file(root).write_text(yaml.safe_dump({'editions': entries}), encoding='utf-8', newline='\n')


def _approved_entry(path):
    from recon.kms_db import content_hash, edition_hash
    from recon.knowledge import parse_knowledge_bytes
    doc = parse_knowledge_bytes(path, path.read_bytes())
    return dict(doc_id=doc.id, version=doc.version, content_hash=content_hash(doc), edition_hash=edition_hash(doc), access_scope=doc.access_scope)


def test_s1_input_change_disables_reconstruction_until_success(kms):
    from recon.kms_db import KmsImportError, reconstruct_at
    engine, root, rules = kms
    assert _import_knowledge(engine, root, rules)
    rules.write_text('docs: []\n# force new index\n', encoding='utf-8', newline='\n')
    path = root / 'first.md'
    def restrict():
        path.write_bytes(path.read_bytes().replace(b'llm_allowed', b'code_only'))
    with pytest.raises(KmsImportError, match='kms_input_changed'):
        _import_knowledge(engine, root, rules, before_commit=restrict)
    assert _rows(engine, 'SELECT status FROM recon.access_sync_state') == [('failed',)]
    state = reconstruct_at(engine, datetime.now(timezone.utc))
    assert state['access_verified'] is False
    assert state['editions'][('synthetic','v1')]['access_scope'] is None
    assert _import_knowledge(engine, root, rules)
    assert _rows(engine, 'SELECT status FROM recon.access_sync_state') == [('verified',)]
    assert _rows(engine, 'SELECT access_scope FROM recon.access_current') == [('code_only',)]


def test_s3_unlisted_pending_approval_withdrawal_and_restore(kms):
    engine, root, rules = kms
    original = _approved_entry(root / 'first.md')
    _set_approved(root, [])
    assert _import_knowledge(engine, root, rules)
    assert _rows(engine, 'SELECT * FROM recon.knowledge_doc') == []
    assert _rows(engine, 'SELECT doc_id,version FROM recon.knowledge_pending') == [('synthetic','v1')]
    assert _rows(engine, 'SELECT * FROM recon.access_current') == []
    _set_approved(root, [original])
    assert _import_knowledge(engine, root, rules)
    assert _rows(engine, 'SELECT * FROM recon.knowledge_pending') == []
    assert _rows(engine, 'SELECT approval_status,approval_source_kind FROM recon.knowledge_doc') == [('approved','repo_approval_list')]
    from recon.kms_db import file_hash
    assert _rows(engine, "SELECT basis FROM recon.knowledge_history WHERE subject='edition' AND field='approval_status'") == [(file_hash(_approval_file(root).read_bytes()),)]
    _set_approved(root, [])
    assert _import_knowledge(engine, root, rules)
    assert _rows(engine, 'SELECT approval_status FROM recon.knowledge_doc') == [('withdrawn',)]
    assert _rows(engine, 'SELECT * FROM recon.access_current') == []
    _set_approved(root, [original])
    assert _import_knowledge(engine, root, rules)
    assert _rows(engine, 'SELECT approval_status FROM recon.knowledge_doc') == [('approved',)]
    assert _rows(engine, 'SELECT access_scope FROM recon.access_current') == [('llm_allowed',)]
    assert not _import_knowledge(engine, root, rules)


def test_s3_invalid_or_mismatched_list_fails_closed(kms):
    from recon.kms_db import KmsImportError
    engine, root, rules = kms
    assert _import_knowledge(engine, root, rules)
    approved = _approved_entry(root / 'first.md')
    approved['content_hash'] = 'f' * 64
    _set_approved(root, [approved])
    with pytest.raises(KmsImportError, match='kms_approval_mismatch'):
        _import_knowledge(engine, root, rules)
    assert _rows(engine, 'SELECT * FROM recon.access_current') == []
    assert _rows(engine, 'SELECT status FROM recon.access_sync_state') == [('failed',)]
    _approval_file(root).write_text('editions: [broken', encoding='utf-8', newline='\n')
    with pytest.raises(KmsImportError, match='kms_approval_list_invalid'):
        _import_knowledge(engine, root, rules)
    assert _rows(engine, 'SELECT status FROM recon.access_sync_state') == [('failed',)]


def test_s4_relation_transitions_and_manual_status(kms):
    engine, root, rules = kms
    rules.write_text('''docs:
  - doc_id: synthetic-page
    title: Synthetic
    owner: HR
    items: [ON-57, ON-100]
    source: synthetic
''', encoding='utf-8', newline='\n')
    assert _import_knowledge(engine, root, rules)
    with engine.begin() as conn:
        conn.exec_driver_sql("UPDATE recon.doc_relation SET approval_status='revoked' WHERE to_item_id='ON-100'")
    rules.write_text('docs: []\n', encoding='utf-8', newline='\n')
    assert _import_knowledge(engine, root, rules)
    assert _rows(engine, 'SELECT to_item_id,approval_status FROM recon.doc_relation ORDER BY to_item_id') == [('ON-100','revoked'),('ON-57','withdrawn')]
    rules.write_text('''docs:
  - doc_id: synthetic-page
    title: Synthetic
    owner: HR
    items: [ON-57, ON-100]
    source: synthetic
''', encoding='utf-8', newline='\n')
    assert _import_knowledge(engine, root, rules)
    assert _rows(engine, 'SELECT to_item_id,approval_status FROM recon.doc_relation ORDER BY to_item_id') == [('ON-100','revoked'),('ON-57','approved')]
    before = _rows(engine, 'SELECT count(*) FROM recon.knowledge_history')
    assert not _import_knowledge(engine, root, rules)
    assert _rows(engine, 'SELECT count(*) FROM recon.knowledge_history') == before


def test_s3_pending_disappeared_file_is_removed(kms):
    engine, root, rules = kms
    _set_approved(root, [])
    assert _import_knowledge(engine, root, rules)
    assert _rows(engine, 'SELECT count(*) FROM recon.knowledge_pending') == [(1,)]
    (root / 'first.md').unlink()
    assert _import_knowledge(engine, root, rules)
    assert _rows(engine, 'SELECT count(*) FROM recon.knowledge_pending') == [(0,)]


@pytest.mark.parametrize('status', ['pending', 'rejected', 'revoked'])
def test_s4_manual_relation_state_and_source_never_change(kms, migration_engine, status):
    engine, root, rules = kms
    registry = '''docs:
  - doc_id: synthetic-page
    title: Synthetic
    owner: HR
    items: [ON-57]
    source: synthetic
'''
    rules.write_text(registry, encoding='utf-8', newline='\n')
    assert _import_knowledge(engine, root, rules)
    with migration_engine.begin() as conn:
        conn.exec_driver_sql('''UPDATE recon.doc_relation SET approval_status=%s,
            approval_source_path='synthetic/manual',approval_source_hash=%s,origin_hash=%s''',
            (status, 'e'*64, 'd'*64))
    original = _rows(engine, '''SELECT approval_status,approval_source_path,approval_source_hash,origin_hash
                                FROM recon.doc_relation''')
    rules.write_text('docs: []\n', encoding='utf-8', newline='\n')
    assert _import_knowledge(engine, root, rules)
    assert _rows(engine, '''SELECT approval_status,approval_source_path,approval_source_hash,origin_hash
                            FROM recon.doc_relation''') == original
    rules.write_text(registry, encoding='utf-8', newline='\n')
    assert _import_knowledge(engine, root, rules)
    assert _rows(engine, '''SELECT approval_status,approval_source_path,approval_source_hash,origin_hash
                            FROM recon.doc_relation''') == original
    count = _rows(engine, 'SELECT count(*) FROM recon.knowledge_history')
    assert not _import_knowledge(engine, root, rules)
    assert _rows(engine, 'SELECT count(*) FROM recon.knowledge_history') == count


@pytest.mark.parametrize('status', ['pending', 'rejected', 'revoked'])
def test_s3_manual_document_status_survives_list_removal_and_restore(kms, status):
    engine, root, rules = kms
    entry = _approved_entry(root / 'first.md')
    assert _import_knowledge(engine, root, rules)
    with engine.begin() as conn:
        conn.exec_driver_sql('''UPDATE recon.knowledge_doc SET approval_status=%s,
            approval_source_kind='repo_rules_file',approval_source_path='manual',approval_source_hash=%s''',
            (status, 'e'*64))
    _set_approved(root, [])
    assert _import_knowledge(engine, root, rules)
    _set_approved(root, [entry])
    assert _import_knowledge(engine, root, rules)
    assert _rows(engine, '''SELECT approval_status,approval_source_kind,approval_source_path,approval_source_hash
                            FROM recon.knowledge_doc''') == [(status, 'repo_rules_file', 'manual', 'e'*64)]
    assert _rows(engine, 'SELECT * FROM recon.access_current') == []


def test_s3_missing_approval_list_sets_failed_state(kms):
    from recon.kms_db import KmsImportError
    engine, root, rules = kms
    assert _import_knowledge(engine, root, rules)
    _approval_file(root).unlink()
    with pytest.raises(KmsImportError, match='kms_approval_list_invalid'):
        _import_knowledge(engine, root, rules)
    assert _rows(engine, 'SELECT status,manifest_digest FROM recon.access_sync_state') == [('failed', None)]


@pytest.mark.parametrize('old,new', [
    (b'2026-01-01T00:00:00+09:00', b'2026-01-02T00:00:00+09:00'),
    (b'effective_from: 2026-01-01', b'effective_from: 2026-02-01'),
])
def test_t_first_import_rejects_metadata_tampering(kms, old, new):
    from recon.kms_db import KmsImportError
    engine, root, rules = kms
    path = root / 'first.md'
    path.write_bytes(path.read_bytes().replace(old, new))
    with pytest.raises(KmsImportError, match='^kms_approval_mismatch$'):
        _import_knowledge(engine, root, rules)
    assert _rows(engine, 'SELECT count(*) FROM recon.knowledge_doc') == [(0,)]
    assert _rows(engine, 'SELECT status FROM recon.access_sync_state') == [('failed',)]


def test_u2_first_import_rejects_scope_above_approval_ceiling(kms):
    from recon.kms_db import KmsImportError
    engine, root, rules = kms
    entry = _approved_entry(root / 'first.md')
    entry['access_scope'] = 'code_only'
    _set_approved(root, [entry])
    with pytest.raises(KmsImportError, match='^kms_approval_mismatch$'):
        _import_knowledge(engine, root, rules)
    assert _rows(engine, 'SELECT count(*) FROM recon.knowledge_doc') == [(0,)]
    assert _rows(engine, 'SELECT count(*) FROM recon.access_current') == [(0,)]
    assert _rows(engine, 'SELECT count(*) FROM recon.index_version') == [(0,)]
    assert _rows(engine, 'SELECT status,manifest_digest FROM recon.access_sync_state') == [('failed', None)]


def test_t_scope_ceiling_and_restriction_survives_failure(kms):
    from recon.kms_db import KmsImportError
    engine, root, rules = kms
    path = root / 'first.md'
    assert _import_knowledge(engine, root, rules)
    path.write_bytes(path.read_bytes().replace(b'llm_allowed', b'code_only'))
    def fail():
        raise RuntimeError('injected')
    with pytest.raises(KmsImportError, match='^kms_import_failed$'):
        _import_knowledge(engine, root, rules, before_commit=fail)
    assert _rows(engine, 'SELECT access_scope FROM recon.access_current') == [('code_only',)]
    assert _rows(engine, 'SELECT status FROM recon.access_sync_state') == [('failed',)]
    _set_approved(root, [_approved_entry(path)])
    assert _import_knowledge(engine, root, rules)
    path.write_bytes(path.read_bytes().replace(b'code_only', b'llm_allowed'))
    with pytest.raises(KmsImportError, match='^kms_approval_mismatch$'):
        _import_knowledge(engine, root, rules)
    assert _rows(engine, 'SELECT * FROM recon.access_current') == []
    assert _rows(engine, 'SELECT status FROM recon.access_sync_state') == [('failed',)]


def test_t_observation_remains_immutable_with_or_without_list_update(kms):
    from recon.kms_db import KmsImportError
    engine, root, rules = kms
    path = root / 'first.md'
    assert _import_knowledge(engine, root, rules)
    path.write_bytes(path.read_bytes().replace(b'2026-01-01T00:00:00+09:00', b'2026-01-02T00:00:00+09:00'))
    with pytest.raises(KmsImportError, match='^kms_observation_immutable$'):
        _import_knowledge(engine, root, rules)
    _set_approved(root, [_approved_entry(path)])
    with pytest.raises(KmsImportError, match='^kms_observation_immutable$'):
        _import_knowledge(engine, root, rules)
    assert _rows(engine, 'SELECT * FROM recon.access_current') == []


def test_t_successor_requires_reapproved_previous_period(kms):
    from recon.kms_db import KmsImportError
    engine, root, rules = kms
    first = root / 'first.md'
    assert _import_knowledge(engine, root, rules)
    first.write_bytes(first.read_bytes().replace(b'effective_from: 2026-01-01', b'effective_from: 2026-01-01\neffective_to: 2026-02-01'))
    second = root / 'second.md'
    second.write_bytes(knowledge_bytes().replace(b'version: v1', b'version: v2').replace(b'effective_from: 2026-01-01', b'effective_from: 2026-02-01'))
    with pytest.raises(KmsImportError, match='^kms_approval_mismatch$'):
        _import_knowledge(engine, root, rules)
    _set_approved(root, [_approved_entry(first), _approved_entry(second)])
    assert _import_knowledge(engine, root, rules)
    assert _rows(engine, 'SELECT version FROM recon.knowledge_doc ORDER BY version') == [('v1',), ('v2',)]
    assert not _import_knowledge(engine, root, rules)


def test_t_removed_approval_remains_withdrawn_after_phase_b_failure(kms):
    from recon.kms_db import KmsImportError
    engine, root, rules = kms
    assert _import_knowledge(engine, root, rules)
    _set_approved(root, [])
    def fail():
        raise RuntimeError('injected')
    with pytest.raises(KmsImportError, match='^kms_import_failed$'):
        _import_knowledge(engine, root, rules, before_commit=fail)
    assert _rows(engine, 'SELECT approval_status FROM recon.knowledge_doc') == [('withdrawn',)]
    assert _rows(engine, 'SELECT * FROM recon.access_current') == []
    assert _rows(engine, 'SELECT status FROM recon.access_sync_state') == [('failed',)]


def test_t_parent_data_link_fails_and_marks_state(kms, monkeypatch):
    from recon.kms_db import KmsImportError
    engine, root, rules = kms
    assert _import_knowledge(engine, root, rules)
    original = Path.is_symlink
    monkeypatch.setattr(Path, 'is_symlink', lambda path: path == root.parent or original(path))
    with pytest.raises(KmsImportError, match='^kms_invalid_knowledge$'):
        _import_knowledge(engine, root, rules)
    assert _rows(engine, 'SELECT status FROM recon.access_sync_state') == [('failed',)]


def test_t_approval_file_hash_changes_manifest(kms):
    engine, root, rules = kms
    assert _import_knowledge(engine, root, rules)
    before = _rows(engine, "SELECT manifest_digest FROM recon.index_version WHERE status='active'")[0][0]
    approval = _approval_file(root)
    approval.write_bytes(approval.read_bytes() + b'\n# synthetic approval change\n')
    assert _import_knowledge(engine, root, rules)
    after = _rows(engine, "SELECT manifest_digest FROM recon.index_version WHERE status='active'")[0][0]
    assert before != after
    assert not _import_knowledge(engine, root, rules)


def test_y1_reconstruction_denies_access_until_commit(kms):
    from recon.kms_db import reconstruct_at
    engine, root, rules = kms
    assert _import_knowledge(engine, root, rules)
    rules.write_text('docs: []\n# changed\n', encoding='utf-8', newline='\n')
    observed = []
    def inspect():
        observed.append((_rows(engine, 'SELECT status,manifest_digest FROM recon.access_sync_state'),
                         reconstruct_at(engine, datetime.now(timezone.utc))))
    assert _import_knowledge(engine, root, rules, before_commit=inspect)
    assert observed[0][0] == [('syncing', None)]
    assert observed[0][1]['access_verified'] is False
    assert observed[0][1]['editions'][('synthetic', 'v1')]['access_scope'] is None
    assert _rows(engine, 'SELECT status FROM recon.access_sync_state') == [('verified',)]


def test_y1_unchanged_is_syncing_during_revalidation(kms, monkeypatch):
    import recon.kms_db as module
    engine, root, rules = kms
    assert _import_knowledge(engine, root, rules)
    original = module._verify_snapshot
    seen = []
    def verify(*args):
        seen.append((_rows(engine, 'SELECT status,manifest_digest FROM recon.access_sync_state'),
                     module.reconstruct_at(engine, datetime.now(timezone.utc))))
        return original(*args)
    monkeypatch.setattr(module, '_verify_snapshot', verify)
    assert not _import_knowledge(engine, root, rules)
    assert seen[0][0] == [('syncing', None)]
    assert seen[0][1]['access_verified'] is False
    assert seen[0][1]['editions'][('synthetic', 'v1')]['access_scope'] is None
    assert _rows(engine, 'SELECT status FROM recon.access_sync_state') == [('verified',)]


def test_y1_repeated_failures_require_success_to_verify(kms):
    from recon.kms_db import KmsImportError
    engine, root, rules = kms
    assert _import_knowledge(engine, root, rules)
    rules.write_text('docs: []\n# force phase B\n', encoding='utf-8', newline='\n')
    def fail():
        raise RuntimeError('synthetic')
    for _ in range(2):
        with pytest.raises(KmsImportError, match='^kms_import_failed$'):
            _import_knowledge(engine, root, rules, before_commit=fail)
        assert _rows(engine, 'SELECT status,manifest_digest FROM recon.access_sync_state') == [('failed', None)]
    assert _import_knowledge(engine, root, rules)
    assert _rows(engine, 'SELECT status FROM recon.access_sync_state') == [('verified',)]


def test_y1_interruption_after_phase_a_leaves_syncing(kms, monkeypatch):
    import recon.kms_db as module
    engine, root, rules = kms
    assert _import_knowledge(engine, root, rules)
    def stop(*args):
        raise KeyboardInterrupt
    monkeypatch.setattr(module, '_phase_b', stop)
    with pytest.raises(KeyboardInterrupt):
        _import_knowledge(engine, root, rules)
    assert _rows(engine, 'SELECT status,manifest_digest FROM recon.access_sync_state') == [('syncing', None)]
    assert module.reconstruct_at(engine, datetime.now(timezone.utc))['access_verified'] is False


def test_y2_changed_parent_link_is_rejected_before_external_read(kms, monkeypatch):
    import builtins
    from recon.kms_db import KmsImportError
    engine, root, rules = kms
    assert _import_knowledge(engine, root, rules)
    rules.write_text('docs: []\n# force phase B\n', encoding='utf-8', newline='\n')
    outside = root.parent.parent / 'outside'
    (outside / 'knowledge').mkdir(parents=True)
    (outside / 'knowledge' / 'external.md').write_bytes(knowledge_bytes())
    reads = []
    real_read, real_open = Path.read_bytes, builtins.open
    def is_external(path):
        try:
            return Path(path).resolve().is_relative_to(outside.resolve())
        except (OSError, TypeError, ValueError):
            return False
    def read(path):
        if is_external(path): reads.append(path)
        return real_read(path)
    def opened(path, *args, **kwargs):
        if is_external(path): reads.append(path)
        return real_open(path, *args, **kwargs)
    def replace():
        data = root.parent
        link = data.with_name('data-link-probe')
        try:
            link.symlink_to(outside, target_is_directory=True)
        except (OSError, NotImplementedError):
            pytest.skip('symbolic link creation unavailable')
        data.rename(data.with_name('original-data'))
        link.rename(data)
        monkeypatch.setattr(Path, 'read_bytes', read)
        monkeypatch.setattr(builtins, 'open', opened)
    with pytest.raises(KmsImportError, match='^kms_access_unverifiable$'):
        _import_knowledge(engine, root, rules, before_commit=replace)
    assert reads == []
    assert _rows(engine, 'SELECT status,manifest_digest FROM recon.access_sync_state') == [('failed', None)]


def test_single_role_stops_import_and_consistency_before_writes(kms, isolated_objects):
    from psycopg import sql
    from recon.db import DbSettings, connect_psycopg
    from recon.kms_db import KmsImportError, consistency
    engine, root, rules = kms
    ctx = isolated_objects
    with connect_psycopg(DbSettings(ctx['env']['RECON_DB_ADMIN_URL']), dbname=ctx['db']) as conn:
        before = conn.execute('SELECT * FROM recon.access_sync_state ORDER BY id').fetchall()
        conn.execute(sql.SQL('ALTER SCHEMA recon OWNER TO {}').format(sql.Identifier(ctx['role'])))
    with pytest.raises(KmsImportError, match='^kms_role_not_separated$'):
        _import_knowledge(engine, root, rules)
    with pytest.raises(KmsImportError, match='^kms_role_not_separated$'):
        consistency(engine)
    with connect_psycopg(DbSettings(ctx['env']['RECON_DB_ADMIN_URL']), dbname=ctx['db']) as conn:
        assert conn.execute('SELECT * FROM recon.access_sync_state ORDER BY id').fetchall() == before
