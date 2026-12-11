"""Synthetic acceptance tests for PR review S-1 through S-5."""
from datetime import datetime, timezone
from pathlib import Path
import pytest
from recon.kms_db import KmsImportError
from test_kms_import_unit import runtime_cli_environment  # noqa: F401


def test_s2_all_components_must_remain_inside_trusted_root(monkeypatch, tmp_path):
    from recon.kms_db import _check_trusted_path
    data = tmp_path / 'data'
    data.mkdir()
    path = data / 'knowledge'
    path.mkdir()
    _check_trusted_path(path, tmp_path)
    monkeypatch.setattr(Path, 'is_junction', lambda self: self == data)
    with pytest.raises(KmsImportError, match='kms_invalid_knowledge'):
        _check_trusted_path(path, tmp_path)


@pytest.mark.parametrize('text', [
    'editions: [{doc_id: a, version: v1, content_hash: invalid}]',
    'editions: [{doc_id: a, version: v1, content_hash: "' + 'a'*64 + '", extra: 1}]',
    'editions: [{doc_id: a, version: v1, content_hash: "' + 'a'*64 + '"}, {doc_id: a, version: v1, content_hash: "' + 'b'*64 + '"}]',
    'unknown: []',
])
def test_s3_invalid_approval_list_fails_closed(text):
    from recon.kms_db import _parse_approval_list
    with pytest.raises(KmsImportError, match='kms_approval_list_invalid'):
        _parse_approval_list(text.encode('utf-8'))


def test_s3_approval_empty_is_valid():
    from recon.kms_db import _parse_approval_list
    assert _parse_approval_list(b'editions: []\n') == {}


def test_s1_reconstruction_with_failed_state_hides_access(monkeypatch):
    import recon.kms_db as kms
    class Tx:
        def __enter__(self): return self
        def __exit__(self, *args): pass
    class Conn:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def execution_options(self, **kwargs): return self
        def begin(self): return Tx()
    class Engine:
        def connect(self): return Conn()
    class Result:
        def __init__(self, rows=(), value=None): self.rows, self.value = rows, value
        def mappings(self): return self.rows
        def scalar_one_or_none(self): return self.value
    def query(conn, sql, **params):
        if 'FROM recon.knowledge_history' in sql:
            return Result([dict(subject='edition',doc_id='x',version='v1',field='approval_status',new_value='approved')])
        if 'FROM recon.access_current' in sql:
            return Result([dict(doc_id='x',version='v1',access_scope='llm_allowed')])
        if 'FROM recon.access_sync_state' in sql:
            return Result(value='failed')
        return Result()
    monkeypatch.setattr(kms, '_query', query)
    state = kms.reconstruct_at(Engine(), datetime.now(timezone.utc))
    assert state['access_verified'] is False
    assert state['editions'][('x','v1')]['access_scope'] is None


def test_s3_pending_schema_never_stores_content(monkeypatch):
    pytest.importorskip('alembic')
    import importlib.util
    path = Path(__file__).resolve().parents[1] / 'migrations' / 'versions' / '0001_kms_schema.py'
    spec = importlib.util.spec_from_file_location('s3_revision', path)
    revision = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(revision)
    statements = []
    monkeypatch.setattr(revision.op, 'execute', lambda sql: statements.append(str(sql)))
    revision.upgrade()
    pending = next(sql for sql in statements if 'CREATE TABLE recon.knowledge_pending' in sql)
    assert 'content_hash' in pending and 'first_seen_at' in pending
    assert ' title ' not in pending.lower() and ' body ' not in pending.lower()
    assert "'withdrawn'" in revision._STATUS and "'repo_approval_list'" in revision._SOURCE


def test_s3_approval_malformed_duplicate_keys_and_valid_hash():
    from recon.kms_db import _parse_approval_list
    with pytest.raises(KmsImportError, match='kms_approval_list_invalid'):
        _parse_approval_list(b'editions: []\neditions: []\n')
    data = ('editions:\n  - doc_id: synthetic\n    version: v1\n    content_hash: ' + 'a'*64 + '\n    edition_hash: ' + 'b'*64 + '\n    access_scope: code_only\n').encode('utf-8')
    expected = {('synthetic', 'v1'): {'content_hash': 'a'*64, 'edition_hash': 'b'*64, 'access_scope': 'code_only'}}
    assert _parse_approval_list(data) == expected
    assert _parse_approval_list(data.replace(b'a' * 64, b'A' * 64)) == expected


@pytest.mark.parametrize('status,wanted,expected', [
    ('approved', False, 'withdrawn'), ('withdrawn', True, 'approved'),
    ('approved', True, None), ('withdrawn', False, None),
    ('revoked', True, None), ('rejected', False, None), ('pending', True, None),
])
def test_s4_relation_policy_preserves_manual_status(monkeypatch, status, wanted, expected):
    import recon.kms_db as kms
    from types import SimpleNamespace
    row = dict(from_doc_id='page', to_item_id='ON-57', relation_id=1,
               approval_status=status, approval_source_kind='repo_rules_file', origin_hash='a'*64, approval_source_hash='a'*64)
    class Result:
        def mappings(self): return self
        def all(self): return [row]
    commands, histories = [], []
    monkeypatch.setattr(kms, '_query', lambda conn, sql, **kwargs: commands.append((sql, kwargs)) or Result())
    monkeypatch.setattr(kms, '_history', lambda *args, **kwargs: histories.append(args))
    docs = (SimpleNamespace(doc_id='page', items=['ON-57']),) if wanted else ()
    kms._sync_relations(object(), docs, Path('derived.yaml'), 'a'*64, 1)
    updates = [params for sql, params in commands if sql.startswith('UPDATE recon.doc_relation')]
    if expected:
        assert len(updates) == len(histories) == 1 and updates[0]['status'] == expected
    else:
        assert not updates and not histories


@pytest.mark.parametrize('component', ['data', 'rules', 'approval'])
def test_s2_symlink_component_is_rejected(tmp_path, component):
    from recon.kms_db import _check_trusted_path
    outside = tmp_path / 'outside'
    outside.mkdir()
    base = tmp_path / 'trusted'
    base.mkdir()
    if component == 'data':
        link, target = base / 'data', outside
        path = link / 'knowledge'
    elif component == 'rules':
        link, target = base / 'rules', outside
        path = link / 'derived.yaml'
    else:
        (base / 'rules').mkdir()
        target = outside / 'list.yaml'
        target.write_text('editions: []\n', encoding='utf-8', newline='\n')
        link = base / 'rules' / 'kms_approved_editions.yaml'
        path = link
    try:
        link.symlink_to(target, target_is_directory=component != 'approval')
    except (OSError, NotImplementedError):
        pytest.skip('symbolic link creation unavailable')
    with pytest.raises(KmsImportError, match='kms_invalid_knowledge'):
        _check_trusted_path(path, base)


def test_s3_unapproved_edition_stores_only_pending_metadata(monkeypatch):
    import recon.kms_db as kms
    from test_kms_import_unit import knowledge_bytes
    from recon.knowledge import parse_knowledge_bytes
    doc = parse_knowledge_bytes(Path('synthetic.md'), knowledge_bytes())
    statements = []
    class Result:
        def mappings(self): return self
        def __iter__(self): return iter(())
        def first(self): return None
        def scalar_one(self): return 1
    def query(conn, sql, **params):
        statements.append((sql, params))
        return Result()
    monkeypatch.setattr(kms, '_query', query)
    monkeypatch.setattr(kms, '_sync_relations', lambda *args: None)
    monkeypatch.setattr(kms, '_verify_snapshot', lambda *args: None)
    snapshot = ({('synthetic','v1'):(doc, 'synthetic.md', 'a'*64)}, {}, set(), (),
                'b'*64, 'c'*64, None, {}, {}, 'd'*64, Path('approval.yaml'), Path('.'))
    assert kms._phase_b(object(), Path('knowledge'), Path('rules.yaml'), snapshot)
    pending = [(sql, params) for sql, params in statements if 'INSERT INTO recon.knowledge_pending' in sql]
    assert len(pending) == 1
    assert 'body' not in pending[0][1] and 'title' not in pending[0][1]
    assert not any('INSERT INTO recon.knowledge_doc\n' in sql for sql, _ in statements)
    assert not any('INSERT INTO recon.access_current' in sql for sql, _ in statements)


def test_s4_manual_relation_source_is_not_recreated_or_overwritten(monkeypatch):
    import recon.kms_db as kms
    from types import SimpleNamespace
    row = dict(from_doc_id='page', to_item_id='ON-57', relation_id=1,
               approval_status='revoked', approval_source_kind='repo_approval_list',
               origin_hash='a'*64, approval_source_hash='a'*64)
    class Result:
        def mappings(self): return self
        def all(self): return [row]
    commands = []
    monkeypatch.setattr(kms, '_query', lambda conn, sql, **kwargs: commands.append(sql) or Result())
    monkeypatch.setattr(kms, '_history', lambda *args, **kwargs: pytest.fail('manual relation history changed'))
    kms._sync_relations(object(), (SimpleNamespace(doc_id='page', items=['ON-57']),), Path('derived.yaml'), 'b'*64, 1)
    assert not any(sql.startswith(('INSERT', 'UPDATE')) for sql in commands)


def test_s2_outside_trusted_root_is_rejected(tmp_path):
    from recon.kms_db import _check_trusted_path
    trusted = tmp_path / 'trusted'
    trusted.mkdir()
    with pytest.raises(KmsImportError, match='kms_invalid_knowledge'):
        _check_trusted_path(tmp_path / 'outside' / 'knowledge', trusted)


def test_s3_cli_uses_repository_trusted_root(monkeypatch, capsys, runtime_cli_environment):
    from scripts import kms_import
    seen = []
    class Engine:
        def dispose(self): pass
    monkeypatch.setattr(kms_import, 'load_settings', lambda: object())
    monkeypatch.setattr(kms_import, 'create_engine', lambda _: Engine())
    def run(engine, root, rules, **kwargs):
        seen.append((root, rules, kwargs))
        return True
    monkeypatch.setattr(kms_import, 'import_knowledge', run)
    assert kms_import.main([]) == 0
    root, rules, options = seen[0]
    assert options['trusted_root'] == kms_import.ROOT
    assert root == kms_import.ROOT / 'data' / 'knowledge'
    assert rules == kms_import.ROOT / 'rules' / 'derived_docs.yaml'
    assert capsys.readouterr().out == 'imported\n'
