"""KMS import behaviour in a unique disposable recon_test database."""
import os
from pathlib import Path
from datetime import datetime, timezone
from concurrent.futures import ThreadPoolExecutor
from threading import Event
import time

import pytest
from test_db_integration import isolated_objects  # noqa: F401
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
    monkeypatch.setenv('RECON_DATABASE_URL', ctx['env']['RECON_DATABASE_URL'])
    command.upgrade(Config(str(ROOT / 'alembic.ini')), 'head')
    engine = create_engine(load_settings())
    root = tmp_path / 'knowledge'
    root.mkdir()
    rules = tmp_path / 'derived.yaml'
    rules.write_text('docs: []\n', encoding='utf-8', newline='\n')
    (root / 'first.md').write_bytes(knowledge_bytes())
    yield engine, root, rules
    engine.dispose()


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
    assert import_knowledge(engine, root, rules)
    assert not import_knowledge(engine, root, rules)
    assert [row[0] for row in _rows(engine, 'SELECT item_id FROM recon.knowledge_doc_item ORDER BY item_no')] == ['ON-57','ON-100']
    (root / 'first.md').rename(root / 'moved.md')
    assert import_knowledge(engine, root, rules)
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
    assert import_knowledge(engine, root, rules)
    path = root / 'first.md'
    data = path.read_bytes().replace(b'llm_allowed', b'code_only')
    path.unlink()
    (root / 'moved.md').write_bytes(data)
    assert import_knowledge(engine, root, rules)
    assert _rows(engine, 'SELECT kms_path FROM recon.knowledge_doc') == [('moved.md',)]
    assert _rows(engine, 'SELECT access_scope FROM recon.access_current') == [('code_only',)]
    (root / 'other.md').write_bytes(data)
    with pytest.raises(KmsImportError, match='kms_invalid_knowledge'):
        import_knowledge(engine, root, rules)
    assert _rows(engine, 'SELECT * FROM recon.access_current') == []
    (root / 'other.md').unlink()
    assert import_knowledge(engine, root, rules)
    (root / 'moved.md').write_bytes(b'invalid content')
    with pytest.raises(KmsImportError, match='kms_invalid_knowledge'):
        import_knowledge(engine, root, rules)
    assert _rows(engine, 'SELECT * FROM recon.access_current') == []


def test_phase_b_failure_cannot_restore_revoked_access(kms):
    from recon.kms_db import import_knowledge
    engine, root, rules = kms
    assert import_knowledge(engine, root, rules)
    (root / 'first.md').unlink()
    def fail():
        raise RuntimeError('injected')
    with pytest.raises(RuntimeError, match='kms_import_failed'):
        import_knowledge(engine, root, rules, before_commit=fail)
    assert _rows(engine, 'SELECT * FROM recon.access_current') == []
    assert _rows(engine, "SELECT count(*) FROM recon.index_version WHERE status='active'") == [(1,)]


def test_commit_recheck_rolls_back_changed_input(kms):
    from recon.kms_db import import_knowledge, KmsImportError
    engine, root, rules = kms
    assert import_knowledge(engine, root, rules)
    path = root / 'first.md'
    path.rename(root / 'moved.md')
    def mutate():
        (root / 'moved.md').write_bytes(knowledge_bytes('changed\n'))
    with pytest.raises(KmsImportError, match='kms_input_changed'):
        import_knowledge(engine, root, rules, before_commit=mutate)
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
        one = pool.submit(import_knowledge, engine, root, rules, before_commit=block)
        try:
            assert entered.wait(10)
            two = pool.submit(import_knowledge, engine, root, rules)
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
        first = pool.submit(import_knowledge, engine, root, rules, before_commit=block)
        try:
            assert entered.wait(10)
            other = pool.submit(import_knowledge, engine, root, rules)
            _wait_for_advisory_waiter(engine)
        finally:
            release.set()
        assert first.result(timeout=30) is True
        assert other.result(timeout=30) is False
    assert _rows(engine, 'SELECT count(*) FROM recon.index_version') == [(1,)]


def test_phase_b_rollback_preserves_rows_after_phase_a(kms):
    from recon.kms_db import import_knowledge, consistency
    engine, root, rules = kms
    assert import_knowledge(engine, root, rules)
    rules.write_text('docs: []\n# new edition\n', encoding='utf-8', newline='\n')
    phase_a_state = []
    def fail():
        # A separate connection sees the committed Phase A and not uncommitted Phase B.
        phase_a_state.append(consistency(engine))
        raise RuntimeError('injected')
    with pytest.raises(RuntimeError, match='kms_import_failed'):
        import_knowledge(engine, root, rules, before_commit=fail)
    after = consistency(engine)
    assert after['tables'] == phase_a_state[0]['tables']
    assert after['active_index_version_id'] == phase_a_state[0]['active_index_version_id']
    assert after['access_sync_state'] == phase_a_state[0]['access_sync_state']


def test_unreadable_old_path_revokes_even_when_moved_file_is_valid(kms):
    from recon.kms_db import import_knowledge, KmsImportError
    engine, root, rules = kms
    assert import_knowledge(engine, root, rules)
    (root / 'first.md').rename(root / 'moved.md')
    (root / 'first.md').write_bytes(b'invalid')
    with pytest.raises(KmsImportError, match='kms_invalid_knowledge'):
        import_knowledge(engine, root, rules)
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
                future = pool.submit(import_knowledge, engine, root, rules)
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
        first = pool.submit(import_knowledge, engine, root, rules, before_commit=block)
        try:
            assert entered.wait(10)
            second = pool.submit(import_knowledge, engine, root, rules)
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
    assert import_knowledge(engine, root, rules)
    original = path.read_bytes()
    path.write_bytes(knowledge_bytes('different content\n'))
    with pytest.raises(KmsImportError, match='kms_edition_conflict'):
        import_knowledge(engine, root, rules)
    path.write_bytes(original.replace(b'2026-01-01T00:00:00+09:00', b'2026-01-02T00:00:00+09:00'))
    with pytest.raises(KmsImportError, match='kms_observation_immutable'):
        import_knowledge(engine, root, rules)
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
    assert import_knowledge(engine, root, rules)
    assert _rows(engine, 'SELECT to_item_id, approval_status FROM recon.doc_relation ORDER BY to_item_id') == [('ON-100','approved'),('ON-57','approved')]
    rules.write_text('docs: []\n', encoding='utf-8', newline='\n')
    assert import_knowledge(engine, root, rules)
    assert _rows(engine, 'SELECT approval_status FROM recon.doc_relation ORDER BY relation_id') == [('revoked',),('revoked',)]
    assert all(fields['approval_status'] == 'revoked' for fields in reconstruct_at(engine, datetime.now(timezone.utc))['relations'].values())


@pytest.mark.parametrize('status', ['revoked', 'rejected', 'pending'])
def test_review_v1_unapproved_edition_never_regains_access(kms, status):
    from recon.kms_db import import_knowledge
    engine, root, rules = kms
    assert import_knowledge(engine, root, rules)
    with engine.begin() as conn:
        conn.exec_driver_sql('UPDATE recon.knowledge_doc SET approval_status=%s', (status,))
    rules.write_text('docs: []\n# changed\n', encoding='utf-8', newline='\n')
    import_knowledge(engine, root, rules)
    assert _rows(engine, 'SELECT approval_status FROM recon.knowledge_doc') == [(status,)]
    assert _rows(engine, 'SELECT * FROM recon.access_current') == []
    assert not import_knowledge(engine, root, rules)
    assert _rows(engine, 'SELECT * FROM recon.access_current') == []


def test_review_v2_invalid_previous_path_revokes_even_if_moved_file_valid(kms):
    from recon.kms_db import import_knowledge, KmsImportError
    engine, root, rules = kms
    assert import_knowledge(engine, root, rules)
    (root / 'first.md').rename(root / 'moved.md')
    (root / 'first.md').write_bytes(knowledge_bytes().replace(b'llm_allowed', b'code_only') + b'\xff')
    with pytest.raises(KmsImportError, match='kms_invalid_knowledge'):
        import_knowledge(engine, root, rules)
    assert _rows(engine, 'SELECT * FROM recon.access_current') == []


def test_review_v3_move_whole_effective_interval(kms):
    from recon.kms_db import import_knowledge
    from datetime import date
    engine, root, rules = kms
    path = root / 'first.md'
    path.write_bytes(knowledge_bytes().replace(b'effective_from: 2026-01-01', b'effective_from: 2026-01-01\neffective_to: 2026-02-01'))
    assert import_knowledge(engine, root, rules)
    path.write_bytes(path.read_bytes().replace(b'2026-01-01\neffective_to: 2026-02-01', b'2026-03-01\neffective_to: 2026-04-01'))
    assert import_knowledge(engine, root, rules)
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
                import_knowledge(engine, root, rules, lock_timeout=0.1)
            assert caught.value.code == 'kms_lock_timeout'
        finally:
            blocker.exec_driver_sql('SELECT pg_advisory_unlock(%s)', (_LOCK_ID,))
            blocker.commit()
    assert _rows(engine, 'SELECT count(*) FROM recon.index_version') == [(0,)]


def test_review_v6_reconstruction_snapshot_is_stable(kms, monkeypatch):
    import recon.kms_db as module
    engine, root, rules = kms
    assert module.import_knowledge(engine, root, rules)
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
    assert import_knowledge(engine, root, rules)
    with engine.begin() as conn:
        conn.exec_driver_sql("""UPDATE recon.knowledge_doc SET approval_status='revoked',
            approval_source_kind='repo_rules_file',approval_source_path='synthetic/approval',
            approval_source_hash=%s""", ('d' * 64,))
    path = root / 'first.md'
    new_bytes = path.read_bytes().replace(b'kind: template\n', b'kind: template # cosmetic\n')
    path.write_bytes(new_bytes)
    assert import_knowledge(engine, root, rules)
    assert _rows(engine, '''SELECT approval_status,approval_source_kind,approval_source_path,
        approval_source_hash,file_hash FROM recon.knowledge_doc''') == [
            ('revoked', 'repo_rules_file', 'synthetic/approval', 'd' * 64, file_hash(new_bytes))]
    assert _rows(engine, 'SELECT * FROM recon.access_current') == []
