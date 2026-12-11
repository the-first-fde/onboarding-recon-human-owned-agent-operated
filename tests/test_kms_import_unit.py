"""Synthetic KMS import input and content-hash contracts."""
from pathlib import Path
import pytest
from recon.knowledge import KnowledgeError, parse_knowledge_bytes
from recon.kms_db import content_hash, file_hash, KmsImportError


def knowledge_bytes(body='first\nsecond\n'):
    return ('''---
id: synthetic
kind: template
title: Synthetic
source: synthetic
version: v1
effective_from: 2026-01-01
item_ids: [ON-57, ON-100]
access_scope: llm_allowed
observed_at: '2026-01-01T00:00:00+09:00'
observed_basis: manifest
observed_precision: second
observed_kind: observed
---
''' + body).encode('utf-8')


def test_same_bytes_parsed_and_hash_normalizes_body():
    path = Path('synthetic.md')
    first = parse_knowledge_bytes(path, knowledge_bytes())
    second = parse_knowledge_bytes(path, knowledge_bytes('first\r\nsecond\r\n'))
    assert first.item_ids == ('ON-57', 'ON-100')
    assert content_hash(first) == content_hash(second)
    assert file_hash(knowledge_bytes()) != file_hash(knowledge_bytes('first\r\nsecond\r\n'))
    assert content_hash(first) != content_hash(first.model_copy(update={'item_ids': ('ON-100', 'ON-57')}))


def test_parse_errors_and_fixed_codes_are_safe():
    with pytest.raises(KnowledgeError):
        parse_knowledge_bytes(Path('synthetic.md'), b'\xff')
    error = KmsImportError('private-body-and-secret')
    assert str(error) == 'kms_import_failed'


def test_snapshot_duplicate_and_invalid_file(tmp_path):
    from recon.kms_db import _snapshot
    root = tmp_path / 'knowledge'
    root.mkdir()
    rules = tmp_path / 'rules.yaml'
    rules.write_text('docs: []\n', encoding='utf-8', newline='\n')
    (root / 'one.md').write_bytes(knowledge_bytes())
    (root / 'two.md').write_bytes(knowledge_bytes())
    docs, _, duplicates, _, _, _, error, _ = _snapshot(root, rules, False)
    assert ('synthetic', 'v1') in duplicates and not docs and error.code == 'kms_invalid_knowledge'
    (root / 'two.md').write_bytes(b'bad')
    docs, failures, duplicates, _, _, _, error, _ = _snapshot(root, rules, False)
    assert ('synthetic', 'v1') in docs and 'two.md' in failures and not duplicates
    assert error.code == 'kms_invalid_knowledge'


def test_as_of_requires_timezone():
    from datetime import datetime
    from recon.kms_db import reconstruct_at
    with pytest.raises(ValueError, match='as_of_requires_timezone'):
        reconstruct_at(None, datetime(2026, 1, 1))


def test_import_recon_does_not_import_sqlalchemy():
    import os
    import subprocess
    import sys
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(('src', '.')))
    result = subprocess.run([sys.executable, '-c', "import sys,recon; assert 'sqlalchemy' not in sys.modules"],
                            capture_output=True, text=True, encoding='utf-8', env=env, check=False)
    assert result.returncode == 0, result.stderr


def test_no_trigger_bypass_in_application_code():
    root = Path(__file__).resolve().parents[1]
    for path in list((root / 'src').rglob('*.py')) + list((root / 'scripts').glob('kms_*.py')):
        source = path.read_text(encoding='utf-8').lower()
        assert 'disable trigger' not in source and 'session_replication_role' not in source


@pytest.fixture
def runtime_cli_environment(monkeypatch):
    for key in ('POSTGRES_PASSWORD', 'RECON_DB_ADMIN_URL', 'RECON_DB_MIGRATION_URL', 'RECON_DB_MIGRATION_PASSWORD'):
        monkeypatch.delenv(key, raising=False)


def test_cli_error_does_not_echo_secrets(capsys, runtime_cli_environment):
    from scripts.kms_import import main
    assert main(['--private-secret-token']) == 2
    err = capsys.readouterr().err
    assert err == 'kms_import_failed\n'
    assert 'secret' not in err and 'Traceback' not in err


def test_ground_truth_path_rejected_without_reading():
    from recon.kms_db import _safe_path
    with pytest.raises(KmsImportError) as caught:
        _safe_path(Path('data') / 'ground_truth' / 'synthetic.md')
    assert caught.value.code == 'kms_unapproved_source'


def test_replay_assumption_requires_explicit_opt_in():
    from recon.access import KnowledgePolicyError
    data = knowledge_bytes().replace(b'observed_kind: observed', b'observed_kind: replay_assumption')
    with pytest.raises(KnowledgePolicyError) as caught:
        parse_knowledge_bytes(Path('synthetic.md'), data)
    assert caught.value.code == 'replay_assumption_not_allowed'
    assert parse_knowledge_bytes(Path('synthetic.md'), data, allow_replay=True).observed_kind == 'replay_assumption'


def test_cli_masks_unexpected_error_text(monkeypatch, capsys, runtime_cli_environment):
    from scripts import kms_import
    class Engine:
        def dispose(self):
            pass
    monkeypatch.setattr(kms_import, 'load_settings', lambda: object())
    monkeypatch.setattr(kms_import, 'create_engine', lambda _: Engine())
    def fail(*args, **kwargs):
        raise RuntimeError('PRIVATE_BODY SECRET_PASSWORD postgresql://secret')
    monkeypatch.setattr(kms_import, 'import_knowledge', fail)
    assert kms_import.main([]) == 2
    captured = capsys.readouterr()
    assert captured.out == '' and captured.err == 'kms_import_failed\n'


class _FakeTransaction:
    def __enter__(self):
        return self
    def __exit__(self, *args):
        return False


class _FakeConnection:
    def __init__(self, *, rollback_failure=False):
        self.rollback_failure = rollback_failure
        self.invalidated = False
    def __enter__(self):
        return self
    def __exit__(self, *args):
        return False
    def commit(self):
        pass
    def begin(self):
        return _FakeTransaction()
    def in_transaction(self):
        return self.rollback_failure
    def rollback(self):
        raise RuntimeError('private rollback failure')
    def invalidate(self):
        self.invalidated = True


class _FakeEngine:
    def __init__(self, connection):
        self.connection = connection
    def connect(self):
        return self.connection


def _patch_import(monkeypatch, *, phase_error=None, sync_error=None, unlock_error=None):
    import recon.kms_db as kms
    class Version:
        def scalar_one_or_none(self):
            return kms.EXPECTED_SCHEMA_REVISION
        def scalar_one(self):
            return True
    def query(conn, statement, **kwargs):
        if 'pg_advisory_unlock' in statement and unlock_error:
            raise unlock_error
        return Version()
    def phase_a(conn, snapshot, *, root_failed=False):
        if root_failed and sync_error:
            raise sync_error
        if not root_failed and phase_error:
            raise phase_error
    monkeypatch.setattr(kms, '_query', query)
    monkeypatch.setattr(kms, '_check_role_separation', lambda conn: None)
    monkeypatch.setattr(kms, '_check_trusted_path', lambda *args: None)
    monkeypatch.setattr(kms, '_read_approval_list', lambda *args: ({}, 'a'*64))
    monkeypatch.setattr(kms, '_snapshot', lambda *args: ({}, {}, set(), (), 'a'*64, 'b'*64, None, {}))
    monkeypatch.setattr(kms, '_phase_a', phase_a)
    monkeypatch.setattr(kms, '_phase_b', lambda *args: True)
    return kms


def test_y1_syncing_committed_before_read(monkeypatch):
    kms = _patch_import(monkeypatch)
    events = []
    class Conn(_FakeConnection):
        def begin(self):
            class Tx:
                def __enter__(self): events.append('begin')
                def __exit__(self, *args): events.append('commit')
            return Tx()
    original_query = kms._query
    def query(conn, sql, **kwargs):
        if 'access_sync_state' in sql and kwargs.get('status') == 'syncing':
            events.append('syncing')
        return original_query(conn, sql, **kwargs)
    monkeypatch.setattr(kms, '_query', query)
    monkeypatch.setattr(kms, '_read_approval_list', lambda *args: (events.append('read') or {}, 'a'*64))
    assert kms.import_knowledge(_FakeEngine(Conn()), Path('synthetic'), Path('rules.yaml'), trusted_root=Path('.'))
    assert events[:4] == ['begin', 'syncing', 'commit', 'read']


def test_y2_verify_rejects_boundary_before_walk(monkeypatch, tmp_path):
    import recon.kms_db as kms
    root, rules, approval = tmp_path / 'data' / 'knowledge', tmp_path / 'rules' / 'derived.yaml', tmp_path / 'rules' / 'approval.yaml'
    calls = []
    def reject(path, trusted):
        calls.append('boundary')
        raise KmsImportError('kms_invalid_knowledge')
    monkeypatch.setattr(kms, '_check_trusted_path', reject)
    monkeypatch.setattr(kms, '_walk', lambda path: pytest.fail('walk before boundary check'))
    snapshot = ({}, {}, set(), (), 'a'*64, 'b'*64, None, {}, {}, 'c'*64, approval, tmp_path)
    with pytest.raises(KmsImportError, match='kms_access_unverifiable'):
        kms._verify_snapshot(root, rules, snapshot)
    assert calls == ['boundary']


def test_y1_phase_a_never_verifies(monkeypatch):
    import recon.kms_db as kms
    calls = []
    class Result:
        def mappings(self): return self
        def all(self): return []
    monkeypatch.setattr(kms, '_query', lambda conn, sql, **params: calls.append(sql) or Result())
    snapshot = ({}, {}, set(), (), 'a'*64, 'b'*64, None, {}, {}, 'c'*64)
    kms._phase_a(object(), snapshot)
    assert not any('access_sync_state' in sql for sql in calls)


@pytest.mark.parametrize('changed', [False, True])
def test_y1_phase_b_verifies_only_after_recheck(monkeypatch, changed):
    import recon.kms_db as kms
    events = []
    class Result:
        def mappings(self): return self
        def first(self): return None if changed else {'index_version_id': 1, 'manifest_digest': 'b'*64}
        def scalar_one(self): return 2
        def __iter__(self): return iter(())
    def query(conn, sql, **params):
        if 'access_sync_state' in sql:
            events.append((params['status'], params['manifest']))
        return Result()
    monkeypatch.setattr(kms, '_query', query)
    monkeypatch.setattr(kms, '_sync_relations', lambda *args: None)
    monkeypatch.setattr(kms, '_verify_snapshot', lambda *args: events.append('rechecked'))
    snapshot = ({}, {}, set(), (), 'a'*64, 'b'*64, None, {}, {}, 'c'*64)
    assert kms._phase_b(object(), Path('knowledge'), Path('rules'), snapshot) is changed
    assert events == ['rechecked', ('verified', 'b'*64)]


@pytest.mark.parametrize('cleanup', ['unlock', 'rollback'])
def test_cleanup_failure_preserves_original_and_closes_connection(monkeypatch, cleanup):
    failure = KmsImportError('kms_input_changed')
    conn = _FakeConnection(rollback_failure=cleanup == 'rollback')
    kms = _patch_import(monkeypatch, phase_error=failure,
                        unlock_error=RuntimeError('private unlock failure') if cleanup == 'unlock' else None)
    with pytest.raises(KmsImportError) as caught:
        kms.import_knowledge(_FakeEngine(conn), Path('synthetic'), Path('rules.yaml'), trusted_root=Path('.'))
    assert caught.value is failure and caught.value.code == 'kms_input_changed'
    assert conn.invalidated


def test_cleanup_failure_without_original_is_fixed_code(monkeypatch):
    conn = _FakeConnection()
    kms = _patch_import(monkeypatch, unlock_error=RuntimeError('private unlock failure'))
    with pytest.raises(KmsImportError) as caught:
        kms.import_knowledge(_FakeEngine(conn), Path('synthetic'), Path('rules.yaml'), trusted_root=Path('.'))
    assert caught.value.code == 'kms_import_failed' and conn.invalidated


def test_phase_a_failed_state_failure_is_chained(monkeypatch):
    original = KmsImportError('kms_input_changed')
    failed_state = RuntimeError('failed state write')
    kms = _patch_import(monkeypatch, phase_error=original, sync_error=failed_state)
    with pytest.raises(KmsImportError) as caught:
        kms.import_knowledge(_FakeEngine(_FakeConnection()), Path('synthetic'), Path('rules.yaml'), trusted_root=Path('.'))
    assert caught.value is original and caught.value.code == 'kms_input_changed'
    assert caught.value.__context__ is failed_state


def test_failed_state_failure_preserves_fixed_code_for_unexpected_phase_error(monkeypatch):
    original = RuntimeError('private phase error')
    failed_state = RuntimeError('failed state write')
    kms = _patch_import(monkeypatch, phase_error=original, sync_error=failed_state)
    with pytest.raises(KmsImportError) as caught:
        kms.import_knowledge(_FakeEngine(_FakeConnection()), Path('synthetic'), Path('rules.yaml'), trusted_root=Path('.'))
    assert caught.value.code == 'kms_import_failed'
    assert caught.value.__context__ is failed_state
    assert failed_state.__context__ is original


def test_unlock_returning_false_is_cleanup_failure(monkeypatch):
    conn = _FakeConnection()
    kms = _patch_import(monkeypatch)
    query = kms._query
    class UnlockResult:
        def scalar_one(self):
            return False
    def failed_unlock(connection, statement, **kwargs):
        if 'pg_advisory_unlock' in statement:
            return UnlockResult()
        return query(connection, statement, **kwargs)
    monkeypatch.setattr(kms, '_query', failed_unlock)
    with pytest.raises(KmsImportError, match='^kms_import_failed$'):
        kms.import_knowledge(_FakeEngine(conn), Path('synthetic'), Path('rules.yaml'), trusted_root=Path('.'))
    assert conn.invalidated


def test_unapproved_root_preserves_code_and_marks_sync_failed(monkeypatch):
    kms = _patch_import(monkeypatch)
    failed_states = []
    def snapshot(*args):
        raise KmsImportError('kms_unapproved_source')
    def phase_a(conn, snapshot, *, root_failed=False):
        failed_states.append(root_failed)
    monkeypatch.setattr(kms, '_snapshot', snapshot)
    monkeypatch.setattr(kms, '_phase_a', phase_a)
    with pytest.raises(KmsImportError) as caught:
        kms.import_knowledge(_FakeEngine(_FakeConnection()), Path('data/ground_truth'), Path('rules.yaml'), trusted_root=Path('.'))
    assert caught.value.code == 'kms_unapproved_source'
    assert failed_states == [True]


def test_unapproved_rules_source_preserves_code(tmp_path):
    from recon.kms_db import _snapshot
    root = tmp_path / 'knowledge'
    root.mkdir()
    result = _snapshot(root, Path('data') / 'ground_truth' / 'synthetic.yaml', False)
    assert result[6].code == 'kms_unapproved_source'


def test_review_v5_lock_timeout_is_fixed(monkeypatch):
    import recon.kms_db as kms
    assert kms.KmsImportError('kms_lock_timeout').code == 'kms_lock_timeout'
    calls = []
    class DbTimeout(Exception):
        sqlstate = '55P03'
    def query(conn, sql, **params):
        calls.append((sql, params))
        if 'pg_advisory_lock' in sql:
            raise DbTimeout('private')
    monkeypatch.setattr(kms, '_query', query)
    with pytest.raises(kms.KmsImportError, match='^kms_lock_timeout$'):
        kms._acquire_lock(object(), timeout=0.01)
    assert any('lock_timeout' in sql for sql, _ in calls)


def test_review_v10_does_not_use_sys_exc_info():
    import inspect
    from recon.kms_db import import_knowledge
    assert 'sys.exc_info' not in inspect.getsource(import_knowledge)


@pytest.mark.parametrize('error,code,name', [
    ('auth', 3, 'DbAuthError'), ('connection', 4, 'DbConnectionError'),
    ('extension', 5, 'DbExtensionError'), ('unexpected', 2, 'kms_consistency_failed')])
def test_review_v11_consistency_cli_errors(monkeypatch, capsys, error, code, name, runtime_cli_environment):
    from scripts import kms_consistency as cli
    from recon.db import DbAuthError, DbConnectionError, DbExtensionError
    types = {'auth': DbAuthError, 'connection': DbConnectionError, 'extension': DbExtensionError, 'unexpected': RuntimeError}
    def fail():
        raise types[error]('PRIVATE SECRET')
    monkeypatch.setattr(cli, 'load_settings', fail)
    assert cli.main() == code
    captured = capsys.readouterr()
    assert captured.out == '' and captured.err == name + '\n'


def test_review_v9_junction_rejected(monkeypatch, tmp_path):
    from recon.kms_db import _safe_path
    target = tmp_path / 'junction'
    target.mkdir()
    monkeypatch.setattr(Path, 'is_junction', lambda self: self == target)
    with pytest.raises(KmsImportError, match='kms_invalid_knowledge'):
        _safe_path(target)


@pytest.mark.parametrize('kind', ['root', 'nested', 'file'])
def test_review_v9_rejects_links(tmp_path, kind):
    from recon.kms_db import _walk
    root = tmp_path / 'root'
    outside = tmp_path / 'outside'
    outside.mkdir()
    (outside / 'outside.md').write_text('secret', encoding='utf-8', newline='\n')
    if kind == 'root':
        link, destination = root, outside
    else:
        root.mkdir()
        link = root / ('nested' if kind == 'nested' else 'outside.md')
        destination = outside if kind == 'nested' else outside / 'outside.md'
    try:
        link.symlink_to(destination, target_is_directory=kind != 'file')
    except (OSError, NotImplementedError):
        pytest.skip('symbolic link creation unavailable')
    with pytest.raises(KmsImportError):
        _walk(root)


def test_review_v1_v2_phase_a_denies_unapproved_and_bad_path(monkeypatch):
    import recon.kms_db as kms
    from types import SimpleNamespace
    rows = [dict(doc_id='x', version='v1', kms_path='old.md', approval_status='revoked',
                 access_scope='llm_allowed', source_file_hash='a'*64),
            dict(doc_id='y', version='v1', kms_path='bad.md', approval_status='approved',
                 access_scope='llm_allowed', source_file_hash='a'*64)]
    class Result:
        def mappings(self): return self
        def all(self): return rows
    calls = []
    def query(conn, sql, **params):
        calls.append((sql, params))
        return Result()
    monkeypatch.setattr(kms, '_query', query)
    monkeypatch.setattr(kms, '_history', lambda *args, **kwargs: None)
    entry = (SimpleNamespace(access_scope='llm_allowed'), 'moved.md', 'b'*64)
    snapshot = ({('x','v1'):entry, ('y','v1'):entry}, {'bad.md':True}, set(), (), '', 'a'*64, None, {}, {('x','v1'):'a'*64, ('y','v1'):'a'*64}, 'b'*64, Path('approved.yaml'))
    kms._phase_a(object(), snapshot)
    deleted = {params['id'] for sql, params in calls if sql.startswith('DELETE FROM recon.access_current')}
    assert deleted == {'x', 'y'}


def test_review_v6_reconstruction_reads_one_read_only_snapshot(monkeypatch):
    from datetime import datetime, timezone
    import recon.kms_db as kms
    calls = []
    class Result:
        def mappings(self): return []
        def scalar_one_or_none(self): return 'verified'
    class Connection:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def execution_options(self, **options):
            calls.append(('options', options))
            return self
        def begin(self): return _FakeTransaction()
    monkeypatch.setattr(kms, '_query', lambda conn, sql, **kwargs: calls.append(('sql', sql)) or Result())
    kms.reconstruct_at(_FakeEngine(Connection()), datetime.now(timezone.utc))
    assert ('options', {'isolation_level': 'REPEATABLE READ'}) in calls
    assert any('READ ONLY' in value for kind, value in calls if kind == 'sql')


def test_review_v3_period_update_is_atomic_and_history_is_per_field(monkeypatch):
    from datetime import date
    import recon.kms_db as kms
    doc = parse_knowledge_bytes(Path('synthetic.md'), knowledge_bytes()).model_copy(update={
        'effective_from': date(2026, 3, 1), 'effective_to': date(2026, 4, 1)})
    old = dict(content_hash=kms.content_hash(doc), observed_at=doc.observed_at,
               observed_basis=doc.observed_basis, observed_precision=doc.observed_precision,
               observed_kind=doc.observed_kind, effective_from=date(2026,1,1),
               effective_to=date(2026,2,1), kms_path='synthetic.md', approval_status='approved')
    statements, histories = [], []
    class Result:
        def __init__(self, value=None): self.value = value
        def mappings(self): return self
        def __iter__(self): return iter(())
        def first(self): return self.value
        def scalar_one(self): return 1
        def scalar_one_or_none(self): return 'llm_allowed'
    def query(conn, sql, **params):
        statements.append((sql, params))
        if sql.startswith('SELECT * FROM recon.knowledge_doc'):
            return Result(old)
        return Result()
    monkeypatch.setattr(kms, '_query', query)
    monkeypatch.setattr(kms, '_history', lambda conn, subject, field, *args, **kwargs: histories.append(field))
    monkeypatch.setattr(kms, '_sync_relations', lambda *args: None)
    monkeypatch.setattr(kms, '_verify_snapshot', lambda *args: None)
    snapshot = ({('synthetic','v1'):(doc, 'synthetic.md', 'a'*64)}, {}, set(), (), 'b'*64, 'c'*64, None, {}, {('synthetic','v1'):kms.content_hash(doc)}, 'd'*64, Path('approved.yaml'))
    assert kms._phase_b(object(), Path('synthetic'), Path('rules.yaml'), snapshot)
    period_updates = [sql for sql, _ in statements if sql.startswith('UPDATE recon.knowledge_doc SET effective_')]
    assert len(period_updates) == 1
    assert 'effective_from=:start' in period_updates[0] and 'effective_to=:end' in period_updates[0]
    assert histories == ['effective_from', 'effective_to']
    assert any('approval_source_kind' in sql for sql, _ in statements)


def test_review_v1_phase_b_never_reapproves_or_restores_access(monkeypatch):
    import recon.kms_db as kms
    doc = parse_knowledge_bytes(Path('synthetic.md'), knowledge_bytes())
    old = dict(content_hash=kms.content_hash(doc), observed_at=doc.observed_at,
               observed_basis=doc.observed_basis, observed_precision=doc.observed_precision,
               observed_kind=doc.observed_kind, effective_from=doc.effective_from,
               effective_to=doc.effective_to, kms_path='synthetic.md', approval_status='revoked')
    statements = []
    class Result:
        def __init__(self, value=None): self.value = value
        def mappings(self): return self
        def __iter__(self): return iter(())
        def first(self): return self.value
        def scalar_one(self): return 1
    def query(conn, sql, **params):
        statements.append(sql)
        return Result(old if sql.startswith('SELECT * FROM recon.knowledge_doc') else None)
    monkeypatch.setattr(kms, '_query', query)
    monkeypatch.setattr(kms, '_history', lambda *args, **kwargs: None)
    monkeypatch.setattr(kms, '_sync_relations', lambda *args: None)
    monkeypatch.setattr(kms, '_verify_snapshot', lambda *args: None)
    snapshot = ({('synthetic','v1'):(doc, 'synthetic.md', 'a'*64)}, {}, set(), (), 'b'*64, 'c'*64, None, {}, {('synthetic','v1'):kms.content_hash(doc)}, 'd'*64, Path('approved.yaml'))
    assert kms._phase_b(object(), Path('synthetic'), Path('rules.yaml'), snapshot)
    assert not any("SET approval_status='approved'" in sql for sql in statements)
    assert not any('recon.access_current' in sql for sql in statements)
    updates = [sql for sql in statements if sql.startswith('UPDATE recon.knowledge_doc SET file_hash')]
    assert len(updates) == 1 and 'approval_source_' not in updates[0]


def test_role_not_separated_is_fixed_code():
    from recon.kms_db import KmsImportError
    assert KmsImportError('kms_role_not_separated').code == 'kms_role_not_separated'


def test_role_check_stops_before_lock_or_writes(monkeypatch):
    import recon.kms_db as kms
    events = []
    class Result:
        def scalar_one(self): return True
    monkeypatch.setattr(kms, '_query', lambda *args, **kwargs: events.append('role check') or Result())
    monkeypatch.setattr(kms, '_acquire_lock', lambda *args, **kwargs: events.append('lock'))
    with pytest.raises(KmsImportError, match='^kms_role_not_separated$'):
        kms.import_knowledge(_FakeEngine(_FakeConnection()), Path('synthetic'), Path('rules'), trusted_root=Path('.'))
    assert events == ['role check']


def test_consistency_cli_role_error(monkeypatch, capsys, runtime_cli_environment):
    from scripts import kms_consistency as cli
    from recon.kms_db import KmsImportError
    monkeypatch.setattr(cli, 'load_settings', lambda: (_ for _ in ()).throw(KmsImportError('kms_role_not_separated')))
    assert cli.main() == 2
    assert capsys.readouterr().err == 'kms_role_not_separated\n'


def test_review_v11_consistency_cli_classifies_dbapi(monkeypatch, capsys, runtime_cli_environment):
    from scripts import kms_consistency as cli
    from recon.db import DbAuthError
    def fail():
        raise RuntimeError('PRIVATE SECRET')
    monkeypatch.setattr(cli, 'load_settings', fail)
    monkeypatch.setattr(cli, 'is_dbapi_error', lambda _: True)
    monkeypatch.setattr(cli, 'classify_error', lambda _: DbAuthError('PRIVATE SECRET'))
    assert cli.main() == 3
    captured = capsys.readouterr()
    assert captured.out == '' and captured.err == 'DbAuthError\n'


def test_s1_phase_b_failure_marks_sync_failed_and_keeps_code(monkeypatch):
    original = KmsImportError('kms_input_changed')
    kms = _patch_import(monkeypatch)
    states = []
    def phase_a(conn, snapshot, *, root_failed=False): states.append(root_failed)
    def phase_b(*args): raise original
    monkeypatch.setattr(kms, '_phase_a', phase_a)
    monkeypatch.setattr(kms, '_phase_b', phase_b)
    with pytest.raises(KmsImportError) as caught:
        kms.import_knowledge(_FakeEngine(_FakeConnection()), Path('synthetic'), Path('rules.yaml'), trusted_root=Path('.'))
    assert caught.value is original and states == [False, True]


def test_s1_phase_b_failed_marker_failure_keeps_code_and_context(monkeypatch):
    original = KmsImportError('kms_input_changed')
    marker_error = RuntimeError('marker failure')
    kms = _patch_import(monkeypatch, sync_error=marker_error)
    monkeypatch.setattr(kms, '_phase_b', lambda *args: (_ for _ in ()).throw(original))
    with pytest.raises(KmsImportError) as caught:
        kms.import_knowledge(_FakeEngine(_FakeConnection()), Path('synthetic'), Path('rules.yaml'), trusted_root=Path('.'))
    assert caught.value is original and caught.value.__context__ is marker_error


def test_s3_invalid_approval_list_marker_failure_keeps_error(monkeypatch):
    original = KmsImportError('kms_approval_list_invalid')
    marker_error = RuntimeError('marker failure')
    kms = _patch_import(monkeypatch, sync_error=marker_error)
    monkeypatch.setattr(kms, '_read_approval_list', lambda *args: (_ for _ in ()).throw(original))
    with pytest.raises(KmsImportError) as caught:
        kms.import_knowledge(_FakeEngine(_FakeConnection()), Path('synthetic'), Path('rules.yaml'), trusted_root=Path('.'))
    assert caught.value is original and caught.value.__context__ is marker_error


def test_s3_approval_mismatch_marks_edition_for_phase_a_restriction(monkeypatch):
    kms = _patch_import(monkeypatch)
    doc = parse_knowledge_bytes(Path('synthetic.md'), knowledge_bytes())
    snapshot = ({('synthetic', 'v1'): (doc, 'synthetic.md', 'a'*64)}, {}, set(), (), 'b'*64, 'c'*64, None, {})
    monkeypatch.setattr(kms, '_snapshot', lambda *args: snapshot)
    monkeypatch.setattr(kms, '_read_approval_list', lambda *args: ({('synthetic', 'v1'): {'content_hash': 'f'*64, 'edition_hash': kms.edition_hash(doc), 'access_scope': 'llm_allowed'}}, 'd'*64))
    phase_a = []
    def restrict(conn, value, *, root_failed=False):
        phase_a.append((value, root_failed))
    def phase_b(conn, root, rules, value, hook):
        raise value[6]
    monkeypatch.setattr(kms, '_phase_a', restrict)
    monkeypatch.setattr(kms, '_phase_b', phase_b)
    with pytest.raises(KmsImportError, match='^kms_approval_mismatch$'):
        kms.import_knowledge(_FakeEngine(_FakeConnection()), Path('synthetic'), Path('rules.yaml'), trusted_root=Path('.'))
    assert ('synthetic', 'v1') in phase_a[0][0][2]
    assert phase_a[1][1] is True
