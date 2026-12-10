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


def test_cli_error_does_not_echo_secrets(capsys):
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


def test_cli_masks_unexpected_error_text(monkeypatch, capsys):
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
            return '0001_kms_schema'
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
    monkeypatch.setattr(kms, '_snapshot', lambda *args: object())
    monkeypatch.setattr(kms, '_phase_a', phase_a)
    monkeypatch.setattr(kms, '_phase_b', lambda *args: True)
    return kms


@pytest.mark.parametrize('cleanup', ['unlock', 'rollback'])
def test_cleanup_failure_preserves_original_and_closes_connection(monkeypatch, cleanup):
    failure = KmsImportError('kms_input_changed')
    conn = _FakeConnection(rollback_failure=cleanup == 'rollback')
    kms = _patch_import(monkeypatch, phase_error=failure,
                        unlock_error=RuntimeError('private unlock failure') if cleanup == 'unlock' else None)
    with pytest.raises(KmsImportError) as caught:
        kms.import_knowledge(_FakeEngine(conn), Path('synthetic'), Path('rules.yaml'))
    assert caught.value is failure and caught.value.code == 'kms_input_changed'
    assert conn.invalidated


def test_cleanup_failure_without_original_is_fixed_code(monkeypatch):
    conn = _FakeConnection()
    kms = _patch_import(monkeypatch, unlock_error=RuntimeError('private unlock failure'))
    with pytest.raises(KmsImportError) as caught:
        kms.import_knowledge(_FakeEngine(conn), Path('synthetic'), Path('rules.yaml'))
    assert caught.value.code == 'kms_import_failed' and conn.invalidated


def test_phase_a_failed_state_failure_is_chained(monkeypatch):
    original = KmsImportError('kms_input_changed')
    failed_state = RuntimeError('failed state write')
    kms = _patch_import(monkeypatch, phase_error=original, sync_error=failed_state)
    with pytest.raises(KmsImportError) as caught:
        kms.import_knowledge(_FakeEngine(_FakeConnection()), Path('synthetic'), Path('rules.yaml'))
    assert caught.value is original and caught.value.code == 'kms_input_changed'
    assert caught.value.__context__ is failed_state


def test_failed_state_failure_preserves_fixed_code_for_unexpected_phase_error(monkeypatch):
    original = RuntimeError('private phase error')
    failed_state = RuntimeError('failed state write')
    kms = _patch_import(monkeypatch, phase_error=original, sync_error=failed_state)
    with pytest.raises(KmsImportError) as caught:
        kms.import_knowledge(_FakeEngine(_FakeConnection()), Path('synthetic'), Path('rules.yaml'))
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
        kms.import_knowledge(_FakeEngine(conn), Path('synthetic'), Path('rules.yaml'))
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
        kms.import_knowledge(_FakeEngine(_FakeConnection()), Path('data/ground_truth'), Path('rules.yaml'))
    assert caught.value.code == 'kms_unapproved_source'
    assert failed_states == [True]


def test_unapproved_rules_source_preserves_code(tmp_path):
    from recon.kms_db import _snapshot
    root = tmp_path / 'knowledge'
    root.mkdir()
    result = _snapshot(root, Path('data') / 'ground_truth' / 'synthetic.yaml', False)
    assert result[6].code == 'kms_unapproved_source'
