"""Deterministic helpers and database boundary for file KMS import."""
from __future__ import annotations

import hashlib
import json
import os
import re
import math
from datetime import date, datetime, timezone
from pathlib import Path

import yaml

from recon.access import FailClosedError, KnowledgePolicyError
from recon.db import DbError, EXPECTED_SCHEMA_REVISION, classify_error
from recon.knowledge import KnowledgeDoc, KnowledgeError, _check_path, _check_versions, parse_knowledge_bytes
from recon.snapshot import ObservationAmbiguous
from recon.proposals import _DerivedDocs

_CODES = frozenset({'kms_import_failed', 'kms_edition_conflict', 'kms_observation_immutable',
                    'kms_invalid_knowledge', 'kms_unapproved_source', 'kms_schema_not_ready',
                    'kms_input_changed', 'kms_access_unverifiable', 'kms_lock_timeout',
                    'kms_approval_list_invalid', 'kms_approval_mismatch', 'kms_role_not_separated'})


class KmsImportError(FailClosedError):
    def __init__(self, code: str):
        self.code = code if code in _CODES else 'kms_import_failed'
        super().__init__(self.code)


def file_hash(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def content_hash(doc: KnowledgeDoc) -> str:
    body = doc.body.removeprefix('\ufeff').replace('\r\n', '\n').replace('\r', '\n')
    values = {key: getattr(doc, key) for key in ('id', 'kind', 'title', 'source', 'version', 'item_ids')}
    values['body'] = body
    return file_hash(json.dumps(values, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8'))


_SCOPE_RANK = {'code_only': 0, 'llm_allowed': 1}


def edition_hash(doc: KnowledgeDoc) -> str:
    values = {name: getattr(doc, name) for name in ('version', 'observed_basis', 'observed_precision', 'observed_kind')}
    values.update(doc_id=doc.id, content_hash=content_hash(doc),
                  effective_from=doc.effective_from.isoformat(),
                  effective_to=doc.effective_to.isoformat() if doc.effective_to else None,
                  observed_at=doc.observed_at.astimezone(timezone.utc).isoformat())
    return file_hash(json.dumps(values, ensure_ascii=False, sort_keys=True, separators=(',', ':')).encode('utf-8'))


def _approval_matches(doc, approval):
    return (approval['content_hash'] == content_hash(doc)
            and approval['edition_hash'] == edition_hash(doc)
            and _SCOPE_RANK[doc.access_scope] <= _SCOPE_RANK[approval['access_scope']])


_LOCK_ID = 0x45313130324B4D53
_TABLE_KEYS = {
    'index_version': ('index_version_id',),
    'knowledge_doc': ('doc_id', 'version'),
    'knowledge_pending': ('doc_id', 'version'),
    'knowledge_doc_item': ('doc_id', 'version', 'item_id'),
    'index_version_doc': ('index_version_id', 'doc_id', 'version'),
    'access_current': ('doc_id', 'version'),
    'doc_relation': ('relation_id',),
    'knowledge_history': ('history_id',),
    'access_sync_state': ('id',),
}


def _query(conn, sql, **params):
    from sqlalchemy import text
    return conn.execute(text(sql), params)


def _check_role_separation(conn):
    unsafe = _query(conn, """SELECT coalesce(has_schema_privilege(to_regnamespace('recon'), 'CREATE'), false)
        OR EXISTS (SELECT 1 FROM pg_namespace n WHERE n.nspname='recon' AND n.nspowner=(SELECT oid FROM pg_roles WHERE rolname=current_user))
        OR EXISTS (SELECT 1 FROM pg_class c JOIN pg_namespace n ON n.oid=c.relnamespace WHERE n.nspname='recon' AND c.relowner=(SELECT oid FROM pg_roles WHERE rolname=current_user))
        OR EXISTS (SELECT 1 FROM pg_proc p JOIN pg_namespace n ON n.oid=p.pronamespace WHERE n.nspname='recon' AND p.proowner=(SELECT oid FROM pg_roles WHERE rolname=current_user))
        OR EXISTS (SELECT 1 FROM pg_type t JOIN pg_namespace n ON n.oid=t.typnamespace WHERE n.nspname='recon' AND t.typowner=(SELECT oid FROM pg_roles WHERE rolname=current_user))
        OR EXISTS (SELECT 1 FROM pg_shdepend d CROSS JOIN LATERAL pg_identify_object(d.classid,d.objid,d.objsubid) i
            WHERE d.dbid=(SELECT oid FROM pg_database WHERE datname=current_database()) AND d.deptype='o'
              AND d.refclassid='pg_authid'::regclass AND d.refobjid=(SELECT oid FROM pg_roles WHERE rolname=current_user) AND i.schema='recon')""").scalar_one()
    if unsafe:
        raise KmsImportError('kms_role_not_separated')


def is_dbapi_error(error):
    try:
        from sqlalchemy.exc import DBAPIError
    except ImportError:
        return False
    return isinstance(error, DBAPIError)


def _safe_path(path: Path, root: Path | None = None) -> None:
    if path.is_symlink() or path.is_junction():
        raise KmsImportError('kms_invalid_knowledge')
    try:
        _check_path(path)
    except KnowledgeError:
        raise KmsImportError('kms_unapproved_source') from None
    if root is not None:
        if not path.absolute().is_relative_to(root.absolute()):
            raise KmsImportError('kms_invalid_knowledge')
        for part in (root, *[root.joinpath(*path.relative_to(root).parts[:i])
                              for i in range(1, len(path.relative_to(root).parts) + 1)]):
            if part.is_symlink() or part.is_junction():
                raise KmsImportError('kms_invalid_knowledge')
        if not path.resolve().is_relative_to(root.resolve()):
            raise KmsImportError('kms_invalid_knowledge')



def _check_trusted_path(path: Path, trusted_root: Path) -> None:
    base, target = trusted_root.absolute(), path.absolute()
    try:
        relative = target.relative_to(base)
        if '..' in relative.parts:
            raise ValueError
        _safe_path(base)
        for index in range(1, len(relative.parts) + 1):
            part = base.joinpath(*relative.parts[:index])
            if part.is_symlink() or part.is_junction():
                raise ValueError
        resolved_base = base.resolve()
        resolved_target = target.resolve()
        if resolved_target != resolved_base.joinpath(relative) or not resolved_target.is_relative_to(resolved_base):
            raise ValueError
    except (OSError, RuntimeError, ValueError, KnowledgeError, KmsImportError):
        raise KmsImportError('kms_invalid_knowledge') from None


def _check_input_paths(root, rules_path, approval_path, trusted_root):
    for path in (root, rules_path, approval_path):
        _check_trusted_path(path, trusted_root)
        _safe_path(path)
    _safe_path(rules_path.parent)


class _ApprovalLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        keys = [self.construct_object(key, deep=deep) for key, _ in node.value]
        if len(keys) != len(set(keys)):
            raise ValueError('duplicate key')
        return super().construct_mapping(node, deep=deep)


def _parse_approval_list(data: bytes) -> dict[tuple[str, str], dict[str, str]]:
    try:
        value = yaml.load(data.decode('utf-8'), Loader=_ApprovalLoader)
        if not isinstance(value, dict) or set(value) != {'editions'} or not isinstance(value['editions'], list):
            raise ValueError
        approved = {}
        for row in value['editions']:
            if not isinstance(row, dict) or set(row) != {'doc_id', 'version', 'content_hash', 'edition_hash', 'access_scope'}:
                raise ValueError
            doc_id, version, digest = row['doc_id'], row['version'], row['content_hash']
            if not all(isinstance(v, str) and v.strip() for v in (doc_id, version, digest)):
                raise ValueError
            edition = row['edition_hash']
            if (not isinstance(edition, str) or re.fullmatch(r'[0-9a-fA-F]{64}', edition) is None
                    or re.fullmatch(r'[0-9a-fA-F]{64}', digest) is None
                    or row['access_scope'] not in _SCOPE_RANK or (doc_id, version) in approved):
                raise ValueError
            approved[(doc_id, version)] = {'content_hash': digest.lower(), 'edition_hash': edition.lower(),
                                           'access_scope': row['access_scope']}
        return approved
    except (ValueError, TypeError, UnicodeError, yaml.YAMLError):
        raise KmsImportError('kms_approval_list_invalid') from None


def _read_approval_list(path: Path):
    try:
        data = path.read_bytes()
    except (OSError, UnicodeError):
        raise KmsImportError('kms_approval_list_invalid') from None
    return _parse_approval_list(data), file_hash(data)

def _walk(root: Path) -> list[Path]:
    _safe_path(root)
    if not root.is_dir():
        raise KmsImportError('kms_access_unverifiable')
    paths = []
    def fail(_error):
        raise KmsImportError('kms_access_unverifiable')
    for directory, subdirs, files in os.walk(root, followlinks=False, onerror=fail):
        base = Path(directory)
        for name in subdirs:
            _safe_path(base / name, root)
        for name in files:
            path = base / name
            _safe_path(path, root)
            if path.suffix == '.md':
                paths.append(path)
    return sorted(paths)


def _snapshot(root: Path, rules_path: Path, allow_replay: bool):
    """Return all independently parsed editions and preserve individual errors for Phase A."""
    paths = _walk(root)
    docs, failures, hashes = {}, {}, {}
    first_error = None
    duplicates = set()
    for path in paths:
        rel = path.relative_to(root).as_posix()
        try:
            data = path.read_bytes()
            hashes[rel] = file_hash(data)
            doc = parse_knowledge_bytes(path, data, allow_replay=allow_replay)
            if len(doc.item_ids) != len(set(doc.item_ids)):
                raise KnowledgeError('duplicate item IDs')
            key = (doc.id, doc.version)
            if key in docs:
                duplicates.add(key)
                first_error = first_error or KmsImportError('kms_invalid_knowledge')
            else:
                docs[key] = (doc, rel, hashes[rel])
        except (OSError, UnicodeError, KnowledgeError, KnowledgePolicyError, ObservationAmbiguous) as error:
            failures[rel] = True
            if first_error is None:
                first_error = error if isinstance(error, (KnowledgePolicyError, ObservationAmbiguous)) else KmsImportError('kms_invalid_knowledge')
    for key in duplicates:
        docs.pop(key, None)
    try:
        _check_versions(tuple(sorted((entry[0] for entry in docs.values()),
                                     key=lambda d: (d.id, d.effective_from, str(d.path)))))
    except KnowledgeError:
        duplicates.update(docs)
        docs.clear()
        first_error = first_error or KmsImportError('kms_invalid_knowledge')
    derived = ()
    try:
        _safe_path(rules_path)
        # Reject a symlink or junction in the immediate rules directory as well.
        _safe_path(rules_path.parent)
        rules_bytes = rules_path.read_bytes()
        rules_hash = file_hash(rules_bytes)
        derived = tuple(_DerivedDocs.model_validate(yaml.safe_load(rules_bytes.decode('utf-8'))).docs)
    except (OSError, UnicodeError, ValueError, TypeError, KmsImportError) as error:
        if isinstance(error, KmsImportError) and error.code == 'kms_unapproved_source':
            first_error = first_error or error
        else:
            first_error = first_error or KmsImportError('kms_invalid_knowledge')
        rules_hash = None
    except Exception:
        first_error = first_error or KmsImportError('kms_invalid_knowledge')
        rules_hash = None
    manifest = file_hash(json.dumps({'files': sorted(hashes.items()), 'rules_hash': rules_hash},
                                    sort_keys=True, ensure_ascii=False, separators=(',', ':')).encode('utf-8'))
    return docs, failures, duplicates, derived, rules_hash, manifest, first_error, hashes


def _history(conn, subject, field, old, new, *, doc_id=None, version=None,
             relation_id=None, basis, index_version_id=None):
    def encode(value):
        return None if value is None else json.dumps(value, ensure_ascii=False, default=str)
    _query(conn, '''INSERT INTO recon.knowledge_history
        (subject,doc_id,version,relation_id,field,old_value,new_value,changed_by,basis,index_version_id)
        VALUES (:subject,:doc_id,:version,:relation_id,:field,CAST(:old AS jsonb),CAST(:new AS jsonb),
                'kms_import',:basis,:index_id)''', subject=subject, doc_id=doc_id, version=version,
           relation_id=relation_id, field=field, old=encode(old), new=encode(new), basis=basis, index_id=index_version_id)


def _phase_a(conn, snapshot, *, root_failed=False):
    if root_failed:
        _query(conn, '''INSERT INTO recon.access_sync_state(id,status,checked_at,manifest_digest)
            VALUES (1,'failed',now(),NULL) ON CONFLICT (id) DO UPDATE SET
            status='failed',checked_at=now(),manifest_digest=NULL''')
        return
    docs, failures, duplicates, _, _, _, _, _ = snapshot[:8]
    approved, approval_hash = snapshot[8:10]
    rows = _query(conn, '''SELECT d.doc_id,d.version,d.kms_path,d.approval_status,a.access_scope,a.source_file_hash
        FROM recon.knowledge_doc d LEFT JOIN recon.access_current a USING(doc_id,version)''').mappings().all()
    for row in rows:
        key = (row['doc_id'], row['version'])
        entry = docs.get(key)
        if key not in approved and row['approval_status'] == 'approved':
            _query(conn, "UPDATE recon.knowledge_doc SET approval_status='withdrawn' WHERE doc_id=:id AND version=:version", id=key[0], version=key[1])
            _history(conn, 'edition', 'approval_status', 'approved', 'withdrawn', doc_id=key[0], version=key[1], basis=approval_hash)
        invalid = (key not in approved or key in duplicates or entry is None or row['kms_path'] in failures
                   or row['approval_status'] != 'approved')
        new_scope = None if invalid else entry[0].access_scope
        if invalid and row['access_scope'] is not None:
            _query(conn, 'DELETE FROM recon.access_current WHERE doc_id=:id AND version=:version', id=key[0], version=key[1])
            _history(conn, 'access', 'present', True, False, doc_id=key[0], version=key[1], basis=row['source_file_hash'])
        elif not invalid and row['access_scope'] == 'llm_allowed' and new_scope == 'code_only':
            _query(conn, "UPDATE recon.access_current SET access_scope='code_only', source_file_hash=:hash,updated_at=now() WHERE doc_id=:id AND version=:version", id=key[0], version=key[1], hash=entry[2])
            _history(conn, 'access', 'access_scope', 'llm_allowed', 'code_only', doc_id=key[0], version=key[1], basis=entry[2])


def _set_sync_state(conn, status, manifest=None):
    _query(conn, '''INSERT INTO recon.access_sync_state(id,status,checked_at,manifest_digest)
        VALUES (1,:status,now(),:manifest) ON CONFLICT (id) DO UPDATE SET
        status=excluded.status,checked_at=now(),manifest_digest=excluded.manifest_digest''',
        status=status, manifest=manifest)


def _verify_snapshot(root, rules_path, snapshot):
    hashes = snapshot[7]
    approval_path, trusted_root = snapshot[10:12]
    try:
        _check_input_paths(root, rules_path, approval_path, trusted_root)
    except (OSError, RuntimeError, ValueError, KnowledgeError, KmsImportError):
        raise KmsImportError('kms_access_unverifiable') from None
    paths = _walk(root)
    current = {p.relative_to(root).as_posix(): file_hash(p.read_bytes()) for p in paths}
    if (current != hashes or file_hash(rules_path.read_bytes()) != snapshot[4]
            or file_hash(approval_path.read_bytes()) != snapshot[9]):
        raise KmsImportError('kms_input_changed')


def _phase_b(conn, root, rules_path, snapshot, before_commit=None):
    docs, _, _, derived, rules_hash, manifest, error, _ = snapshot[:8]
    approved, approval_hash = snapshot[8:10]
    if error:
        if isinstance(error, KmsImportError) and error.code == 'kms_approval_mismatch':
            for key, (doc, _, _) in sorted(docs.items()):
                if key in approved and not _approval_matches(doc, approved[key]):
                    old = _query(conn, 'SELECT observed_at,observed_basis,observed_precision,observed_kind FROM recon.knowledge_doc WHERE doc_id=:id AND version=:version', id=key[0], version=key[1]).mappings().first()
                    if old and any(old[name] != getattr(doc, name) for name in ('observed_at', 'observed_basis', 'observed_precision', 'observed_kind')):
                        raise KmsImportError('kms_observation_immutable')
        raise error
    active = _query(conn, "SELECT index_version_id,manifest_digest FROM recon.index_version WHERE status='active'").mappings().first()
    if active and active['manifest_digest'] == manifest:
        approvals = {(r['doc_id'], r['version']): r['approval_status'] for r in
                     _query(conn, 'SELECT doc_id,version,approval_status FROM recon.knowledge_doc').mappings()}
        existing_access = {(r['doc_id'], r['version']): r['access_scope'] for r in
                           _query(conn, 'SELECT doc_id,version,access_scope FROM recon.access_current').mappings()}
        if all(key not in approved or (approvals.get(key) not in ('approved', 'withdrawn') and key in approvals)
               or (approvals.get(key) == 'approved' and existing_access.get(key) == entry[0].access_scope)
               for key, entry in docs.items()):
            try:
                _verify_snapshot(root, rules_path, snapshot)
            except KmsImportError as error:
                if error.code == 'kms_access_unverifiable':
                    raise
                raise KmsImportError('kms_input_changed') from None
            except (OSError, RuntimeError, ValueError):
                raise KmsImportError('kms_input_changed') from None
            _set_sync_state(conn, 'verified', manifest)
            return False
    index_id = _query(conn, "INSERT INTO recon.index_version(status,manifest_digest) VALUES ('building',:manifest) RETURNING index_version_id", manifest=manifest).scalar_one()
    pending_keys = set(docs) - set(approved)
    for row in _query(conn, 'SELECT doc_id,version FROM recon.knowledge_pending').mappings():
        key = (row['doc_id'], row['version'])
        if key not in pending_keys:
            _query(conn, 'DELETE FROM recon.knowledge_pending WHERE doc_id=:id AND version=:version', id=key[0], version=key[1])
    for key in sorted(pending_keys):
        doc, rel, digest = docs[key]
        _query(conn, '''INSERT INTO recon.knowledge_pending(doc_id,version,content_hash,file_hash,kms_path,last_seen_index_version_id)
            VALUES (:id,:version,:content_hash,:hash,:path,:index_id) ON CONFLICT (doc_id,version)
            DO UPDATE SET content_hash=excluded.content_hash,file_hash=excluded.file_hash,kms_path=excluded.kms_path,
                last_seen_index_version_id=excluded.last_seen_index_version_id''', id=key[0], version=key[1],
            content_hash=content_hash(doc), hash=digest, path=rel, index_id=index_id)
    for key, (doc, rel, digest) in sorted(docs.items()):
        if key not in approved:
            continue
        approval_path = 'rules/kms_approved_editions.yaml'
        old = _query(conn, 'SELECT * FROM recon.knowledge_doc WHERE doc_id=:id AND version=:version', id=key[0], version=key[1]).mappings().first()
        new_hash = content_hash(doc)
        if old:
            if old['content_hash'] != new_hash:
                raise KmsImportError('kms_edition_conflict')
            if any(old[name] != getattr(doc, name) for name in ('observed_at','observed_basis','observed_precision','observed_kind')):
                raise KmsImportError('kms_observation_immutable')
            old_period = (old['effective_from'], old['effective_to'])
            new_period = (doc.effective_from, doc.effective_to)
            if old_period != new_period:
                _query(conn, 'UPDATE recon.knowledge_doc SET effective_from=:start,effective_to=:end WHERE doc_id=:id AND version=:version',
                       start=doc.effective_from, end=doc.effective_to, id=key[0], version=key[1])
                for field, previous, new in zip(('effective_from', 'effective_to'), old_period, new_period):
                    if previous != new:
                        _history(conn, 'edition', field, previous, new, doc_id=key[0], version=key[1], basis=digest, index_version_id=index_id)
            if old['kms_path'] != rel:
                _query(conn, 'UPDATE recon.knowledge_doc SET kms_path=:path WHERE doc_id=:id AND version=:version', path=rel, id=key[0], version=key[1])
                _history(conn, 'edition', 'kms_path', old['kms_path'], rel, doc_id=key[0], version=key[1], basis=digest, index_version_id=index_id)
            if old['approval_status'] == 'withdrawn':
                _query(conn, "UPDATE recon.knowledge_doc SET approval_status='approved' WHERE doc_id=:id AND version=:version", id=key[0], version=key[1])
                _history(conn, 'edition', 'approval_status', 'withdrawn', 'approved', doc_id=key[0], version=key[1], basis=approval_hash, index_version_id=index_id)
            if old['approval_status'] in ('approved', 'withdrawn'):
                _query(conn, '''UPDATE recon.knowledge_doc SET file_hash=:hash,approval_source_kind='repo_approval_list',approval_source_path=:path,
                    approval_source_hash=:approval_hash WHERE doc_id=:id AND version=:version''', approval_hash=approval_hash, hash=digest, path=approval_path, id=key[0], version=key[1])
            else:
                _query(conn, 'UPDATE recon.knowledge_doc SET file_hash=:hash WHERE doc_id=:id AND version=:version',
                       hash=digest, id=key[0], version=key[1])
        else:
            _query(conn, '''INSERT INTO recon.knowledge_doc
                (doc_id,version,kind,title,source,kms_path,body,content_hash,file_hash,observed_at,
                observed_basis,observed_precision,observed_kind,first_index_version_id,effective_from,effective_to,
                approval_status,approval_source_kind,approval_source_path,approval_source_hash)
                VALUES (:id,:version,:kind,:title,:source,:path,:body,:content_hash,:hash,:observed_at,
                :observed_basis,:observed_precision,:observed_kind,:index_id,:effective_from,:effective_to,
                'approved','repo_approval_list',:approval_path,:approval_hash)''', approval_hash=approval_hash, approval_path=approval_path, id=doc.id, version=doc.version, kind=doc.kind,
                title=doc.title, source=doc.source, path=rel, body=doc.body, content_hash=new_hash, hash=digest,
                observed_at=doc.observed_at, observed_basis=doc.observed_basis, observed_precision=doc.observed_precision,
                observed_kind=doc.observed_kind, index_id=index_id, effective_from=doc.effective_from, effective_to=doc.effective_to)
            for item in doc.item_ids:
                _query(conn, 'INSERT INTO recon.knowledge_doc_item(doc_id,version,item_id) VALUES (:id,:version,:item)', id=doc.id, version=doc.version, item=item)
            for field, value in (('effective_from', doc.effective_from), ('effective_to', doc.effective_to), ('approval_status','approved'), ('kms_path',rel)):
                basis = approval_hash if field == 'approval_status' else digest
                _history(conn, 'edition', field, None, value, doc_id=doc.id, version=doc.version, basis=basis, index_version_id=index_id)
        _query(conn, 'INSERT INTO recon.index_version_doc(index_version_id,doc_id,version,file_hash) VALUES (:index_id,:id,:version,:hash)', index_id=index_id, id=doc.id, version=doc.version, hash=digest)
        if old and old['approval_status'] not in ('approved', 'withdrawn'):
            continue
        access = _query(conn, 'SELECT access_scope FROM recon.access_current WHERE doc_id=:id AND version=:version', id=doc.id, version=doc.version).scalar_one_or_none()
        if access is None:
            _query(conn, 'INSERT INTO recon.access_current(doc_id,version,access_scope,source_file_hash) VALUES (:id,:version,:scope,:hash)', id=doc.id, version=doc.version, scope=doc.access_scope, hash=digest)
            _history(conn, 'access', 'present', None, True, doc_id=doc.id, version=doc.version, basis=digest, index_version_id=index_id)
            _history(conn, 'access', 'access_scope', None, doc.access_scope, doc_id=doc.id, version=doc.version, basis=digest, index_version_id=index_id)
        elif access != doc.access_scope:
            _query(conn, 'UPDATE recon.access_current SET access_scope=:scope,source_file_hash=:hash,updated_at=now() WHERE doc_id=:id AND version=:version', id=doc.id, version=doc.version, scope=doc.access_scope, hash=digest)
            _history(conn, 'access', 'access_scope', access, doc.access_scope, doc_id=doc.id, version=doc.version, basis=digest, index_version_id=index_id)
        else:
            _query(conn, 'UPDATE recon.access_current SET source_file_hash=:hash WHERE doc_id=:id AND version=:version AND source_file_hash<>:hash', id=doc.id, version=doc.version, hash=digest)
    _sync_relations(conn, derived, rules_path, rules_hash, index_id)
    if active:
        _query(conn, "UPDATE recon.index_version SET status='retired',retired_at=now() WHERE index_version_id=:id", id=active['index_version_id'])
    _query(conn, "UPDATE recon.index_version SET status='active',activated_at=now() WHERE index_version_id=:id", id=index_id)
    if before_commit:
        before_commit()
    try:
        _verify_snapshot(root, rules_path, snapshot)
    except KmsImportError as error:
        if error.code == 'kms_access_unverifiable':
            raise
        raise KmsImportError('kms_input_changed') from None
    except (OSError, RuntimeError, ValueError):
        raise KmsImportError('kms_input_changed') from None
    _set_sync_state(conn, 'verified', manifest)
    return True


def _sync_relations(conn, derived, rules_path, digest, index_id):
    wanted = {(doc.doc_id, item) for doc in derived for item in doc.items}
    existing = _query(conn, "SELECT * FROM recon.doc_relation WHERE relation_kind='derived_from' AND to_item_id IS NOT NULL").mappings().all()
    existing_map = {(row['from_doc_id'], row['to_item_id']): row for row in existing}
    for key in sorted(wanted | set(existing_map)):
        row = existing_map.get(key)
        status = 'approved' if key in wanted else 'withdrawn'
        if row is None:
            relation_id = _query(conn, '''INSERT INTO recon.doc_relation
                (from_doc_id,to_item_id,relation_kind,approval_status,approval_source_kind,approval_source_path,approval_source_hash,origin_path,origin_hash)
                VALUES (:doc,:item,'derived_from','approved','repo_rules_file',:path,:hash,:path,:hash) RETURNING relation_id''',
                doc=key[0], item=key[1], path=(Path('rules') / rules_path.name).as_posix(), hash=digest).scalar_one()
            _history(conn, 'relation', 'approval_status', None, status, relation_id=relation_id, basis=digest, index_version_id=index_id)
        else:
            if row['approval_source_kind'] != 'repo_rules_file' or row['approval_status'] not in ('approved', 'withdrawn'):
                continue
            if row['approval_status'] == status and row['origin_hash'] == digest and row['approval_source_hash'] == digest:
                continue
            _query(conn, '''UPDATE recon.doc_relation SET approval_status=:status,origin_hash=:hash,
                approval_source_hash=:hash WHERE relation_id=:id''', status=status, hash=digest, id=row['relation_id'])
            if row['approval_status'] != status:
                _history(conn, 'relation', 'approval_status', row['approval_status'], status, relation_id=row['relation_id'], basis=digest, index_version_id=index_id)


def _acquire_lock(conn, timeout=60):
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError('lock_timeout must be positive')
    milliseconds = max(1, math.ceil(timeout * 1000))
    try:
        _query(conn, "SELECT set_config('lock_timeout', :timeout, true)", timeout=f'{milliseconds}ms')
        _query(conn, 'SELECT pg_advisory_lock(:lock)', lock=_LOCK_ID)
    except Exception as error:
        original = getattr(error, 'orig', error)
        if getattr(original, 'sqlstate', None) == '55P03':
            raise KmsImportError('kms_lock_timeout') from None
        raise



def _mark_failed(conn, error):
    try:
        with conn.begin():
            _phase_a(conn, None, root_failed=True)
    except Exception as sync_error:
        if isinstance(error, (KmsImportError, KnowledgePolicyError, ObservationAmbiguous, DbError)):
            failure = error
        elif is_dbapi_error(error):
            failure = classify_error(error)
        else:
            failure = KmsImportError('kms_import_failed')
        raise failure from sync_error

def import_knowledge(engine, root: Path, rules_path: Path, *, trusted_root: Path, allow_replay: bool = False, before_commit=None, lock_timeout=60):
    """Serialize one import; Phase A commits restrictions before Phase B can expand access."""
    root, rules_path, trusted_root = Path(root).absolute(), Path(rules_path).absolute(), Path(trusted_root).absolute()
    approval_path = trusted_root / 'rules' / 'kms_approved_editions.yaml'
    with engine.connect() as conn:
        _check_role_separation(conn)
        conn.commit()
        _acquire_lock(conn, timeout=lock_timeout)
        failed = True
        try:
            conn.commit()
            try:
                version = _query(conn, 'SELECT version_num FROM recon.alembic_version').scalar_one_or_none()
            except Exception:
                conn.rollback()
                raise KmsImportError('kms_schema_not_ready') from None
            conn.commit()
            if version != EXPECTED_SCHEMA_REVISION:
                raise KmsImportError('kms_schema_not_ready')
            with conn.begin():
                _set_sync_state(conn, 'syncing')
            try:
                _check_input_paths(root, rules_path, approval_path, trusted_root)
                approved, approval_hash = _read_approval_list(approval_path)
                snapshot = _snapshot(root, rules_path, allow_replay)
                docs, failures, duplicates, derived, rules_hash, _, error, hashes = snapshot
                mismatches = {key for key, entry in docs.items()
                              if key in approved and not _approval_matches(entry[0], approved[key])}
                if mismatches:
                    duplicates.update(mismatches)
                    error = KmsImportError('kms_approval_mismatch')
                manifest = file_hash(json.dumps({'files': sorted(hashes.items()), 'rules_hash': rules_hash,
                                                 'approval_hash': approval_hash}, sort_keys=True,
                                                ensure_ascii=False, separators=(',', ':')).encode('utf-8'))
                snapshot = (docs, failures, duplicates, derived, rules_hash, manifest, error, hashes,
                            approved, approval_hash, approval_path, trusted_root)
            except Exception as error:
                if isinstance(error, (KnowledgePolicyError, ObservationAmbiguous)):
                    pass
                elif isinstance(error, KmsImportError) and error.code in (
                        'kms_unapproved_source', 'kms_invalid_knowledge', 'kms_approval_list_invalid'):
                    pass
                elif isinstance(error, (OSError, RuntimeError, ValueError, KnowledgeError)):
                    error = KmsImportError('kms_access_unverifiable')
                else:
                    error = KmsImportError('kms_import_failed')
                _mark_failed(conn, error)
                raise error from None
            try:
                with conn.begin():
                    _phase_a(conn, snapshot)
            except Exception as phase_error:
                _mark_failed(conn, phase_error)
                raise
            try:
                with conn.begin():
                    result = _phase_b(conn, root, rules_path, snapshot, before_commit)
            except Exception as phase_error:
                _mark_failed(conn, phase_error)
                raise
            failed = False
            return result
        except (KmsImportError, KnowledgePolicyError, ObservationAmbiguous, DbError):
            raise
        except Exception as error:
            if is_dbapi_error(error):
                raise classify_error(error) from None
            raise KmsImportError('kms_import_failed') from None
        finally:
            try:
                if conn.in_transaction():
                    conn.rollback()
                unlocked = _query(conn, 'SELECT pg_advisory_unlock(:lock)', lock=_LOCK_ID).scalar_one()
                if not unlocked:
                    raise KmsImportError('kms_import_failed')
                conn.commit()
            except Exception:
                # Never return a potentially locked session to the pool.
                try:
                    conn.invalidate()
                except Exception:
                    pass
                if not failed:
                    raise KmsImportError('kms_import_failed') from None


def reconstruct_at(engine, as_of: datetime):
    """Reconstruct recorded edition and relation fields, joined with current access."""
    if not isinstance(as_of, datetime) or as_of.tzinfo is None or as_of.utcoffset() is None:
        raise ValueError('as_of_requires_timezone')
    with engine.connect().execution_options(isolation_level='REPEATABLE READ') as conn:
        with conn.begin():
            _query(conn, 'SET TRANSACTION READ ONLY')
            rows = _query(conn, '''SELECT history_id,subject,doc_id,version,relation_id,field,new_value
                FROM recon.knowledge_history WHERE recorded_at<=:as_of ORDER BY recorded_at,history_id''', as_of=as_of).mappings()
            editions, relations = {}, {}
            for row in rows:
                if row['subject'] == 'edition':
                    key = (row['doc_id'], row['version'])
                    value = row['new_value']
                    if row['field'] in ('effective_from', 'effective_to') and value is not None:
                        value = date.fromisoformat(value)
                    editions.setdefault(key, {})[row['field']] = value
                elif row['subject'] == 'relation':
                    relations.setdefault(row['relation_id'], {})[row['field']] = row['new_value']
            verified = _query(conn, 'SELECT status FROM recon.access_sync_state WHERE id=1').scalar_one_or_none() == 'verified'
            access = {(r['doc_id'],r['version']):r['access_scope'] for r in
                      _query(conn, 'SELECT doc_id,version,access_scope FROM recon.access_current').mappings()} if verified else {}
            for key, fields in editions.items():
                fields['access_scope'] = access.get(key)
            return {'editions': editions, 'relations': relations, 'access_verified': verified}


def consistency(engine):
    """Return canonical row digests and sequence state without revealing source values."""
    result = {'tables': {}, 'active_index_version_id': None, 'access_sync_state': None, 'sequences': {}}
    with engine.connect().execution_options(isolation_level='REPEATABLE READ') as conn:
        with conn.begin():
            _check_role_separation(conn)
            for table, keys in _TABLE_KEYS.items():
                order = ','.join(keys)
                rows = _query(conn, f'SELECT * FROM recon.{table} ORDER BY {order}').mappings()
                hasher = hashlib.sha256()
                count = 0
                for row in rows:
                    encoded = json.dumps(dict(row), sort_keys=True, ensure_ascii=False, separators=(',', ':'), default=str)
                    hasher.update(encoded.encode('utf-8') + b'\n')
                    count += 1
                result['tables'][table] = {'count': count, 'sha256': hasher.hexdigest()}
            result['active_index_version_id'] = _query(conn, "SELECT index_version_id FROM recon.index_version WHERE status='active'").scalar_one_or_none()
            sync = _query(conn, 'SELECT status,checked_at,manifest_digest FROM recon.access_sync_state WHERE id=1').mappings().first()
            result['access_sync_state'] = dict(sync) if sync else None
            if sync:
                result['access_sync_state']['checked_at'] = sync['checked_at'].isoformat()
            for table, column in (('index_version','index_version_id'), ('doc_relation','relation_id'), ('knowledge_history','history_id')):
                name = f'{table}_{column}_seq'
                row = _query(conn, f'SELECT last_value,is_called FROM recon.{name}').one()
                result['sequences'][name] = {'last_value': row[0], 'is_called': row[1]}
    return result
