"""Synthetic approval edition and access-ceiling contracts."""
import hashlib
import json
from datetime import date, datetime, timezone, timedelta
from pathlib import Path

import pytest
from recon.kms_db import KmsImportError, content_hash
from recon.knowledge import parse_knowledge_bytes
from test_kms_import_unit import knowledge_bytes


def test_t2_edition_hash_canonical_fields_and_scope_independence():
    from recon.kms_db import edition_hash
    doc = parse_knowledge_bytes(Path('synthetic.md'), knowledge_bytes())
    expected = {'doc_id': doc.id, 'version': doc.version, 'content_hash': content_hash(doc),
                'effective_from': '2026-01-01', 'effective_to': None,
                'observed_at': '2025-12-31T15:00:00+00:00', 'observed_basis': 'manifest',
                'observed_precision': 'second', 'observed_kind': 'observed'}
    payload = json.dumps(expected, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8')
    assert edition_hash(doc) == hashlib.sha256(payload).hexdigest()
    assert edition_hash(doc.model_copy(update={'access_scope':'code_only'})) == edition_hash(doc)
    assert edition_hash(doc.model_copy(update={'observed_at':doc.observed_at.astimezone(timezone.utc)})) == edition_hash(doc)
    for field, value in [('effective_from', date(2026,2,1)), ('effective_to', date(2026,3,1)),
                         ('observed_basis', 'other'), ('observed_at', doc.observed_at + timedelta(seconds=1))]:
        assert edition_hash(doc.model_copy(update={field:value})) != edition_hash(doc)


def test_t1_t3_approval_format_and_scope_order():
    from recon.kms_db import _parse_approval_list, _approval_matches, edition_hash
    import yaml
    doc = parse_knowledge_bytes(Path('synthetic.md'), knowledge_bytes())
    item = {'doc_id':doc.id, 'version':doc.version, 'content_hash':content_hash(doc),
            'access_scope':'code_only', 'edition_hash':edition_hash(doc)}
    approved = _parse_approval_list(yaml.safe_dump({'editions':[item]}).encode('utf-8'))
    assert _approval_matches(doc.model_copy(update={'access_scope':'code_only'}), approved[(doc.id,doc.version)])
    assert not _approval_matches(doc, approved[(doc.id,doc.version)])
    item['access_scope'] = 'llm_allowed'
    approved = _parse_approval_list(yaml.safe_dump({'editions':[item]}).encode('utf-8'))
    assert _approval_matches(doc, approved[(doc.id,doc.version)])
    assert _approval_matches(doc.model_copy(update={'access_scope':'code_only'}), approved[(doc.id,doc.version)])
    for field in ('content_hash', 'edition_hash', 'access_scope'):
        invalid = dict(item); invalid.pop(field)
        with pytest.raises(KmsImportError, match='kms_approval_list_invalid'):
            _parse_approval_list(yaml.safe_dump({'editions':[invalid]}).encode('utf-8'))
    for field, value in [('edition_hash', 'bad'), ('content_hash', 'z'*64), ('access_scope','unknown')]:
        invalid = dict(item); invalid[field] = value
        with pytest.raises(KmsImportError, match='kms_approval_list_invalid'):
            _parse_approval_list(yaml.safe_dump({'editions':[invalid]}).encode('utf-8'))
    with pytest.raises(KmsImportError, match='kms_approval_list_invalid'):
        _parse_approval_list(yaml.safe_dump({'editions':[item, item]}).encode('utf-8'))


def test_u1_scope_comparison_uses_explicit_rank(monkeypatch):
    import recon.kms_db as kms
    doc = parse_knowledge_bytes(Path('synthetic.md'), knowledge_bytes())
    approval = {'content_hash': content_hash(doc), 'edition_hash': kms.edition_hash(doc),
                'access_scope': 'code_only'}
    restricted = doc.model_copy(update={'access_scope': 'code_only'})
    assert not kms._approval_matches(doc, approval)
    approval['access_scope'] = 'llm_allowed'
    assert kms._approval_matches(restricted, approval)
    monkeypatch.setattr(kms, '_SCOPE_RANK', {'code_only': 1, 'llm_allowed': 0})
    assert not kms._approval_matches(restricted, approval)
    approval['access_scope'] = 'code_only'
    assert kms._approval_matches(doc, approval)


def test_t5_unexpected_snapshot_error_marks_sync_failed(monkeypatch):
    import recon.kms_db as kms
    from test_kms_import_unit import _patch_import, _FakeEngine, _FakeConnection
    _patch_import(monkeypatch)
    states = []
    monkeypatch.setattr(kms, '_snapshot', lambda *args: (_ for _ in ()).throw(TypeError('PRIVATE')))
    monkeypatch.setattr(kms, '_phase_a', lambda conn, snapshot, root_failed=False: states.append(root_failed))
    with pytest.raises(KmsImportError, match='^kms_import_failed$'):
        kms.import_knowledge(_FakeEngine(_FakeConnection()), Path('synthetic'), Path('rules.yaml'), trusted_root=Path('.'))
    assert states == [True]


def test_t5_other_relation_approval_source_is_untouched(monkeypatch):
    import recon.kms_db as kms
    from types import SimpleNamespace
    row = dict(from_doc_id='page', to_item_id='ON-57', relation_id=1, approval_status='approved',
               approval_source_kind='repo_approval_list', origin_hash='a'*64, approval_source_hash='a'*64)
    class Result:
        def mappings(self): return self
        def all(self): return [row]
    calls = []
    monkeypatch.setattr(kms, '_query', lambda conn, sql, **params: calls.append(sql) or Result())
    monkeypatch.setattr(kms, '_history', lambda *args, **kwargs: pytest.fail('external approval changed'))
    kms._sync_relations(object(), (), Path('synthetic.yaml'), 'b'*64, 1)
    assert not any(sql.startswith(('UPDATE', 'INSERT')) for sql in calls)


def test_t4_existing_observation_takes_precedence_over_approval_mismatch(monkeypatch):
    import recon.kms_db as kms
    doc = parse_knowledge_bytes(Path('synthetic.md'), knowledge_bytes())
    changed = doc.model_copy(update={'observed_at': doc.observed_at + timedelta(seconds=1)})
    approved = {'content_hash': content_hash(doc), 'edition_hash': kms.edition_hash(doc), 'access_scope': doc.access_scope}
    snapshot = ({(doc.id, doc.version): (changed, 'synthetic.md', 'a'*64)}, {}, set(), (), 'b'*64,
                'c'*64, KmsImportError('kms_approval_mismatch'), {}, {(doc.id, doc.version): approved}, 'd'*64)
    class Result:
        def mappings(self): return self
        def first(self):
            return {field: getattr(doc, field) for field in ('observed_at', 'observed_basis', 'observed_precision', 'observed_kind')}
    monkeypatch.setattr(kms, '_query', lambda *args, **kwargs: Result())
    with pytest.raises(KmsImportError, match='^kms_observation_immutable$'):
        kms._phase_b(object(), Path('knowledge'), Path('rules.yaml'), snapshot)
