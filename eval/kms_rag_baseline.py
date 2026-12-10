"""E8-26: offline KMS equivalence and deterministic retrieval baseline."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date, datetime
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

from eval import equivalence
from eval.equivalence import _atomic_text, _observed_versions, build_synthetic_snapshots, mcp_fixture, output_path
from eval.retrieval_eval import KS, RetrievedRun, audit_candidates, score_recall
from recon.item_ids import ITEM_ID_PATTERN, is_item_id
from recon.judge import KST
from recon.clock import daily_cutoff
from recon.access import FailClosedError
from recon.knowledge import KnowledgeBase, KnowledgeDoc, KnowledgeError, load_knowledge
from recon.notion import AllowEntry, Allowlist, load_allowlist
from recon.notion_live import LiveRunError, Observation, fold, load_observations
from recon.notion_normalize import NotionFetch, NotionReadError, to_knowledge_text, write_snapshot
from recon.retriever import RetrievalQuery, retrieve, retrieve_paragraphs, split_paragraphs

ROOT = Path(__file__).resolve().parents[1]
DATA_ROOT = ROOT / 'data'
MAIN_SHA = '0a8e124a5f76ef0580a45f60a025184c00ff9723'
LIVE_DOC_IDS = frozenset(('onboarding-checklist', 'ai-security-guide'))
ALLOWED_DIFFS = {
    'excluded': ('path', 'source', 'title'),
    'knowledge_version_prefix': 'notion · ',
    'data_first_line': '<!-- build_knowledge.py … -->',
    'effective_to': 'observed_derived',
}


@dataclass(frozen=True)
class Scenario:
    id: str
    as_of: date
    query: RetrievalQuery
    expected_docs: tuple[str, ...] = ()
    expected_rows: tuple[str, ...] = ()


SCENARIOS = (
    Scenario('R1', date(2026, 11, 23), RetrievalQuery(kinds=('template',), keywords=('보안', 'AI', '가이드')),
             ('onboarding-checklist@v3.2',), ('ON-30', 'ON-32')),
    Scenario('R2', date(2026, 9, 10), RetrievalQuery(doc_ids=('onboarding-checklist',)),
             ('onboarding-checklist@v3.1',)),
    Scenario('R4', date(2026, 11, 23), RetrievalQuery(keywords=('법인카드', '출장비 정산'))),
)
SCHEDULE = tuple(datetime(2026, m, d, 9, tzinfo=KST) for m, d in ((8, 10), (9, 3), (11, 19)))


# Sonar의 모듈 경계 정화 추적 한계 때문에 #123의 목록 선택을 이 모듈에 유지한다.
def _select_input(path: Path, *, missing_ok: bool = False) -> Path | None:
    """Select input paths from checkout directory listings, never from the argument."""
    try:
        path = Path(path)
        if ".." in path.parts:
            raise ValueError("invalid_path")
        parts = Path(os.path.abspath(path)).parts
        names = tuple(os.path.normcase(part) for part in parts)
        for checkout in equivalence._checkout_roots():
            root = Path(os.path.abspath(checkout))
            prefix = tuple(os.path.normcase(part) for part in root.parts)
            if names[:len(prefix)] != prefix:
                continue
            current = root
            for index in range(len(prefix), len(parts)):
                with os.scandir(current) as entries:
                    entry = next((entry for entry in entries
                                  if os.path.normcase(entry.name) == names[index]), None)
                if entry is None:
                    if missing_ok and index == len(parts) - 1:
                        return None
                    raise ValueError("invalid_path")
                current = Path(entry.path)
                if entry.is_symlink() or (hasattr(current, "is_junction")
                                          and current.is_junction()):
                    raise ValueError("invalid_path")
            # Retain rejection of links inside input directories as well.
            equivalence._no_links(current)
            return current
    except (ValueError, OSError):
        pass
    raise ValueError("invalid_path") from None


def _hash(value: str) -> str:
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def strip_build_comment(body: str) -> str:
    first, separator, rest = body.partition('\n')
    return rest if separator and re.fullmatch(r'<!-- build_knowledge\.py(?:[\s:].*)?-->', first) else body


def _cells(line: str) -> list[str]:
    return [v.strip() for v in line.strip().strip('|').split('|')]


def doc_view(doc: KnowledgeDoc) -> dict:
    """Hash free text; retain row IDs and column names to locate every difference."""
    meta = doc.model_dump(mode='json', exclude={'path', 'source', 'title', 'body', 'effective_to', 'observed_at', 'observed_precision', 'observed_basis', 'observed_kind'})
    lines = doc.body.splitlines()
    rows, column_order, sections = {}, [], []
    prose = []
    heading = ''
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith('#'):
            sections.append({'heading': _hash(heading), 'body': _hash('\n'.join(prose).strip())})
            heading, prose = line, []
        elif (line.strip().startswith('|') and i + 1 < len(lines)
              and all(re.fullmatch(r':?-{3,}:?', v) for v in _cells(lines[i + 1]))):
            columns = _cells(line)
            column_order.append(columns)
            names, occurrences = [], {}
            for column in columns:
                occurrences[column] = occurrences.get(column, 0) + 1
                name = column if occurrences[column] == 1 else f'{column}#{occurrences[column]}'
                # A literal suffix in a header must not overwrite a generated name.
                while name in names:
                    name += '#'
                names.append(name)
            i += 2
            table_rows = []
            while i < len(lines) and lines[i].strip().startswith('|'):
                values = _cells(lines[i])
                # Preserve malformed/extra cells and duplicate rows rather than losing them.
                row_id = next((v for v in values if is_item_id(v)), f'table{len(column_order)}-row{len(table_rows)}')
                cells = {column: _hash(values[j]) if j < len(values) else None for j, column in enumerate(names)}
                if len(values) > len(columns):
                    cells['$extra'] = [_hash(v) for v in values[len(columns):]]
                key = row_id if row_id not in rows else f'{row_id}#{len(table_rows)}'
                rows[key] = cells
                table_rows.append(key)
                i += 1
            # Table placement/order is substantive; column order is kept separately.
            prose.append('TABLE:' + ','.join(table_rows))
            continue
        else:
            prose.append(line)
        i += 1
    sections.append({'heading': _hash(heading), 'body': _hash('\n'.join(prose).strip())})
    return meta | {'rows': rows, 'column_order': column_order, 'sections': sections}


def _differences(a, b, path='$') -> list[str]:
    if type(a) is not type(b):
        return [path]
    if isinstance(a, dict):
        return [p for key in sorted(a.keys() | b.keys()) for p in
                ([f'{path}.{key}'] if key not in a or key not in b else _differences(a[key], b[key], f'{path}.{key}'))]
    if isinstance(a, list):
        return [p for i in range(max(len(a), len(b))) for p in
                ([f'{path}[{i}]'] if i >= len(a) or i >= len(b) else _differences(a[i], b[i], f'{path}[{i}]'))]
    return [] if a == b else [path]


def _traceable(doc: KnowledgeDoc, allowed, *, data_root: Path | None = None) -> bool:
    data_root = DATA_ROOT if data_root is None else data_root
    if doc.source.startswith('notion:'):
        return doc.source == f'notion:{doc.id}' and doc.id in allowed
    # The source is resolved through a validated datapack file, never exported.
    if not doc.source.startswith('data/'):
        return False
    path = _select_input(doc.path, missing_ok=True)
    if path is None or not path.is_file():
        return False
    source = _select_input(data_root / doc.source.removeprefix('data/'), missing_ok=True)
    return source is not None and source.is_relative_to(data_root) and source.is_file()


def compare_kms(d_kb: KnowledgeBase, n_kb: KnowledgeBase, *, doc_ids, data_root: Path | None = None) -> dict:
    data = {(d.id, d.version): d for d in d_kb.docs if d.id in doc_ids}
    notion = {(d.id, d.version): d for d in n_kb.docs if d.id in doc_ids}
    documents = []
    for key in sorted(data.keys() | notion.keys()):
        a, n = data.get(key), notion.get(key)
        paths = []
        if a is None or n is None:
            paths = ['$.missing_data' if a is None else '$.missing_notion']
        else:
            # The approved exception applies only to the D body.
            a_view = doc_view(a.model_copy(update={'body': strip_build_comment(a.body)}))
            paths = _differences(a_view, doc_view(n))
        trace = [_traceable(d, doc_ids, data_root=data_root) if d else False for d in (a, n)]
        if not all(trace):
            paths.append('$.source_traceable')
        ends = [d.effective_to.isoformat() if d and d.effective_to else None for d in (a, n)]
        documents.append({'doc_id': key[0], 'version': key[1], 'status': 'different' if paths else 'equal',
                          'differences': paths, 'source_traceable': trace,
                          'observed_derived': ({'effective_to': ends} if ends[0] != ends[1] else {}) |
                              {'capture': [({k: d.model_dump(mode='json')[k] for k in
                                  ('observed_at', 'observed_basis', 'observed_precision', 'observed_kind')}
                                  if d else None) for d in (a, n)]}})
    return {'status': 'different' if any(d['differences'] for d in documents) else 'equal',
            'documents': documents, 'equal': sum(d['status'] == 'equal' for d in documents),
            'different': sum(d['status'] == 'different' for d in documents)}


@dataclass(frozen=True)
class SearchResult:
    scenario: Scenario
    documents: tuple
    paragraphs: tuple | None
    filtered_documents: tuple = ()


def run_scenario(kb: KnowledgeBase, scenario: Scenario) -> SearchResult:
    kwargs = dict(as_of=scenario.as_of, purpose='llm', top_k=max(KS),
                  observed_as_of=daily_cutoff(scenario.as_of))
    docs = retrieve(kb, scenario.query, **kwargs)
    paragraphs = (retrieve_paragraphs(kb, scenario.query, **kwargs)
                  if scenario.query.item_ids or scenario.query.keywords else None)
    filtered = retrieve(kb, scenario.query, as_of=scenario.as_of, purpose='llm', top_k=max(1, len(kb.docs)),
                        observed_as_of=daily_cutoff(scenario.as_of))
    return SearchResult(scenario, docs, paragraphs, filtered)


def _candidate_view(c) -> dict:
    row = {'doc_id': c.doc_id, 'version': c.version, 'score': c.score}
    if hasattr(c, 'paragraph'):
        row['paragraph'] = c.paragraph
    return row


def search_view(result: SearchResult) -> dict:
    return {'documents': [_candidate_view(c) for c in result.documents],
            'filtered_documents': [_candidate_view(c) for c in result.filtered_documents],
            'paragraph_status': 'N/A' if result.paragraphs is None else 'RUN',
            'paragraphs': None if result.paragraphs is None else [_candidate_view(c) for c in result.paragraphs]}


def _recall(refs, expected) -> dict:
    expected = set(expected)
    return {'denominator': len(expected),
            'ranks': {ref: refs.index(ref) + 1 if ref in refs else None for ref in sorted(expected)},
            'missed': {k: sorted(expected - set(refs[:k])) for k in KS},
            'recall': {k: len(expected & set(refs[:k])) / len(expected) if expected else None for k in KS}}


def score(results, labels) -> dict:
    table = {'queries': {}, 'document_denominator': 0, 'row_denominator': 0, 'scenario_denominator': 0}
    doc_hits, row_hits = dict.fromkeys(KS, 0), dict.fromkeys(KS, 0)
    for result in results:
        sid = result.scenario.id
        expected = labels[sid]
        if expected is None:
            table['queries'][sid] = {'recall': None, 'returned': len(result.documents),
                                     'candidates': [_candidate_view(c) for c in result.documents],
                                     'inappropriate_candidates': [_candidate_view(c) for c in result.documents],
                                     'paragraph_count': len(result.paragraphs or ())}
            continue
        refs = [f'{c.doc_id}@{c.version}' for c in result.documents]
        documents = _recall(refs, expected['docs'])
        # Reuse the shared Recall@K scorer, with version-qualified document keys.
        qualified = tuple(c.model_copy(update={'doc_id': f'{c.doc_id}@{c.version}'}) for c in result.documents)
        shared = score_recall([RetrievedRun(sid, result.scenario.as_of, qualified, 'llm', max(KS))],
                              {sid: frozenset(expected['docs'])})[0]
        documents['recall'] = shared.recall_at_k
        row_refs = [c.paragraph if f'{c.doc_id}@{c.version}' in expected['docs'] else f'other:{i}'
                    for i, c in enumerate(result.paragraphs or ())]
        rows = _recall(row_refs, expected.get('rows', [])) if result.paragraphs is not None else None
        forbidden = sorted(set(refs) & set(expected.get('forbidden_docs', [])))
        table['queries'][sid] = {'documents': documents, 'rows': rows, 'forbidden_docs': forbidden}
        table['scenario_denominator'] += 1
        table['document_denominator'] += len(expected['docs'])
        table['row_denominator'] += len(expected.get('rows', [])) if rows else 0
        for k in KS:
            doc_hits[k] += len(expected['docs']) - len(documents['missed'][k])
            if rows:
                row_hits[k] += len(expected.get('rows', [])) - len(rows['missed'][k])
    table['document_recall'] = {k: doc_hits[k] / table['document_denominator'] if table['document_denominator'] else None for k in KS}
    table['row_recall'] = {k: row_hits[k] / table['row_denominator'] if table['row_denominator'] else None for k in KS}
    return table


def boundary_audit(results, reference_kb: KnowledgeBase, allow) -> dict:
    """Audit document/paragraph candidates and filtered-only candidates separately.

    Each block has its own candidate denominator and total; do not add the blocks.
    A boundary passes only when both totals are zero.
    """
    counts = dict(code_only=0, invalid_version=0, future=0, answer_marker=0, not_allowlisted=0)
    filtered_counts = dict.fromkeys(counts, 0)
    details = []
    reference = {(d.id, d.version): d for d in reference_kb.docs}
    filtered_denominator = 0
    for result in results:
        candidates = (*result.documents, *(result.paragraphs or ()))
        visible = reference_kb.observable(daily_cutoff(result.scenario.as_of))

        def audit(candidates):
            observed = audit_candidates(candidates, visible, result.scenario.as_of)
            security = audit_candidates(candidates, reference_kb, result.scenario.as_of)
            return {
                'code_only': security.code_only,
                'invalid_version': observed.invalid_version,
                'future': sum((d := reference.get((c.doc_id, c.version))) is not None
                              and d.effective_from > result.scenario.as_of for c in candidates),
                'answer_marker': security.answer_marker,
                'not_allowlisted': sum(c.doc_id not in allow for c in candidates),
            }

        row = audit(candidates)
        for key, value in row.items():
            counts[key] += value
        details.append({'scenario': result.scenario.id, **row})
        document_keys = {(c.doc_id, c.version, c.ref, c.source) for c in result.documents}
        filtered = tuple(c for c in result.filtered_documents
                         if (c.doc_id, c.version, c.ref, c.source) not in document_keys)
        filtered_denominator += len(filtered)
        for key, value in audit(filtered).items():
            filtered_counts[key] += value
    filtered_summary = filtered_counts | {'total': sum(filtered_counts.values()),
                                          'candidate_denominator': filtered_denominator}
    return counts | {'total': sum(counts.values()), 'scenarios': details,
                     'candidate_denominator': sum(len(r.documents) + len(r.paragraphs or ()) for r in results),
                     'filtered_documents_only': filtered_summary}


def boundary_passed(audit: dict) -> bool:
    return audit['total'] == 0 and audit['filtered_documents_only']['total'] == 0


def source_divergence(data: KnowledgeBase, notion: KnowledgeBase, *, notion_results, allow) -> dict:
    """Compare source facts separately from each side's own access boundary."""
    sources = [{(d.id, d.version): d for d in kb.docs} for kb in (data, notion)]
    d_docs, n_docs = sources
    counts = dict(version_mismatch=0, missing_in_data=0, missing_in_notion=0,
                  effective_from_mismatch=0, effective_to_mismatch=0, body_mismatch=0)
    ids = {d.id for kb in (data, notion) for d in kb.docs}
    counts['version_mismatch'] = sum({d.version for d in data.docs if d.id == key}
                                     != {d.version for d in notion.docs if d.id == key} for key in ids)
    def view(doc):
        if doc is None:
            return None
        return {'version': doc.version, 'effective_from': doc.effective_from.isoformat(),
                'effective_to': doc.effective_to.isoformat() if doc.effective_to else None,
                'body_sha256': _hash(doc.body)}
    documents = []
    for key in sorted(d_docs.keys() | n_docs.keys()):
        a, n = d_docs.get(key), n_docs.get(key)
        av, nv = view(a), view(n)
        differences = []
        if a is None or n is None:
            field = 'missing_in_data' if a is None else 'missing_in_notion'
            counts[field] += 1
            differences.append(field)
        else:
            for field, name in (('effective_from', 'effective_from_mismatch'),
                                ('effective_to', 'effective_to_mismatch'), ('body_sha256', 'body_mismatch')):
                if av[field] != nv[field]:
                    counts[name] += 1
                    differences.append(field)
        if differences:
            documents.append({'doc_id': key[0], 'version': key[1], 'differences': differences,
                              'D': av, 'N': nv})
    reclassified = []
    for run in notion_results:
        data_visible = data.observable(daily_cutoff(run.scenario.as_of))
        notion_visible = notion.observable(daily_cutoff(run.scenario.as_of))
        visible_docs = {(d.id, d.version): d for d in data_visible.docs}
        for candidate in (*run.documents, *(run.paragraphs or ())):
            old = audit_candidates((candidate,), data_visible, run.scenario.as_of)
            own = audit_candidates((candidate,), notion_visible, run.scenario.as_of)
            if not old.invalid_version or own.total or candidate.doc_id not in allow:
                continue
            d = visible_docs.get((candidate.doc_id, candidate.version))
            reason = ('missing_in_data' if d is None else 'expired_in_data'
                      if d.effective_to is not None and d.effective_to <= run.scenario.as_of else 'not_effective_in_data')
            reclassified.append({'scenario': run.scenario.id, **_candidate_view(candidate),
                                 'classification': 'source_divergence', 'reason': reason})
    return {'counts': counts,
            'count_semantics': {'version_mismatch': {'unit': 'document_id'},
                                'other_counts': {'unit': 'logical_document_version'},
                                'aggregation': 'non_additive'},
            'documents': documents, 'reclassified_candidates': reclassified,
            'reclassified_count': len(reclassified),
            'reclassified_document_candidates': sum('paragraph' not in row for row in reclassified),
            'reclassified_paragraph_candidates': sum('paragraph' in row for row in reclassified)}


def verification_statuses(*, links=(), result: SearchResult | None = None, labels=None,
                          invalid: bool | None = None, missing: bool | None = None,
                          security_finding: bool | None = None,
                          before_observation: Observation | None = None,
                          after_observation: Observation | None = None) -> dict:
    """Require successful observed evidence; edit detection is separate from rank hits."""
    entry = (labels or {}).get('R1') or {}
    expected_rows = set(entry.get('live_after_edit_rows', [])) - set(entry.get('rows', []))
    expected_docs = set(entry.get('docs', []))
    expected_ids = {ref.split('@', 1)[0] for ref in expected_docs}
    observed = (after_observation is not None and after_observation.observed_at.utcoffset() is not None)
    clean = observed and invalid is False and missing is False and security_finding is False
    def rows(observation, *, current):
        if observation is None:
            return set()
        return {(d.id, p.anchor) for d in observation.docs if d.id in expected_ids
                and d.access_scope == 'llm_allowed'
                and (not current or f'{d.id}@{d.version}' in expected_docs)
                for p in split_paragraphs(d)}
    after_rows = rows(after_observation, current=True)
    before_rows = rows(before_observation, current=False)
    hits = {c.paragraph for c in result.paragraphs or ()
            if f'{c.doc_id}@{c.version}' in expected_docs and (c.doc_id, c.paragraph) in after_rows} if result is not None else set()
    new_search = clean and bool(expected_rows) and expected_rows <= hits
    chronological = (before_observation is not None and observed
                     and before_observation.observed_at.utcoffset() is not None
                     and before_observation.observed_at < after_observation.observed_at)
    before_ids = {d.id for d in before_observation.docs if d.access_scope == 'llm_allowed'} if before_observation else set()
    edit_observed = (clean and chronological and bool(expected_rows) and expected_ids <= before_ids
                     and expected_rows <= {row for _, row in after_rows}
                     and not expected_rows & {row for _, row in before_rows})
    return {'notion_edit_requery': 'verified' if edit_observed else 'unverified',
            'allowlisted_link_classification': 'verified' if clean and any(r['classification'] == 'allowlisted' for r in links) else 'unverified',
            'not_allowlisted_link_classification': 'verified' if clean and any(r['classification'] == 'not_allowlisted' for r in links) else 'unverified',
            'new_row_search': 'verified' if new_search else 'unverified'}


def classify_first_difference(a: dict, b: dict, kms: dict, *, scenario: Scenario | None = None,
                              link_losses: dict | None = None) -> str | None:
    if a == b:
        return None
    docs_a, docs_b = a.get('documents', []), b.get('documents', [])
    relevant = {(d['doc_id'], d['version']) for d in (*docs_a, *docs_b) if isinstance(d, dict)}
    relevant.update((d['doc_id'], d['version']) for side in (a, b) for d in side.get('filtered_documents', []))
    if scenario:
        relevant.update(tuple(ref.split('@', 1)) for ref in scenario.expected_docs)
    changed = any(d['status'] != 'equal' and (d['doc_id'], d['version']) in relevant for d in kms.get('documents', []))
    if changed or (scenario is None and 'documents' not in kms and kms['status'] != 'equal'):
        return 'normalize'
    if any((link_losses or {}).get(f'{doc_id}@{version}', 0) for doc_id, version in relevant) or a.get('link_loss') != b.get('link_loss'):
        return 'link_extract'
    identities = lambda docs: sorted((d.get('doc_id'), d.get('version')) if isinstance(d, dict) else (d, '') for d in docs)
    if 'filtered_documents' in a and 'filtered_documents' in b:
        if identities(a['filtered_documents']) != identities(b['filtered_documents']):
            return 'filter'
        if docs_a != docs_b or a['filtered_documents'] != b['filtered_documents']:
            return 'rank'
        return 'paragraph_split'
    keys = lambda docs: sorted(json.dumps(d, sort_keys=True) for d in docs)
    if keys(docs_a) != keys(docs_b):
        # Same identities with score changes are rank changes too.
        return 'rank' if identities(docs_a) == identities(docs_b) else 'filter'
    if docs_a != docs_b:
        return 'rank'
    return 'paragraph_split'


def validate_labels(labels) -> None:
    if not isinstance(labels, dict) or any(s.id not in labels for s in SCENARIOS) or labels['R4'] is not None:
        raise ValueError('invalid_labels')
    for sid in ('R1', 'R2'):
        entry = labels[sid]
        if not isinstance(entry, dict) or not isinstance(entry.get('docs'), list) or not entry['docs']:
            raise ValueError('invalid_labels')
        for field in ('docs', 'rows', 'forbidden_docs'):
            values = entry.get(field, [])
            if (not isinstance(values, list) or any(not isinstance(v, str) or not v.strip() for v in values)
                    or len(values) != len(set(values))):
                raise ValueError('invalid_labels')
            pattern = r'[a-z0-9]+(?:-[a-z0-9]+)*@[^\s@]+' if field != 'rows' else ITEM_ID_PATTERN
            if any(not re.fullmatch(pattern, v) for v in values):
                raise ValueError('invalid_labels')


def link_loss_count(raw: str, normalized_text: str) -> int:
    from eval.kms_link_probe import extract_link_targets, survives

    return sum(not survives(link, normalized_text) for link in extract_link_targets(raw))


def lock_labels(path: Path) -> str:
    path = _select_input(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_labels(path: Path, digest: str) -> None:
    if lock_labels(path) != digest:
        raise ValueError('labels_changed')


def read_link_inputs(labels: Path, allowlist: Path) -> tuple[dict, str, Allowlist]:
    """Read validated link inputs here so the link module handles memory values."""
    labels_path = _select_input(labels)
    allowlist_path = _select_input(allowlist)
    digest = lock_labels(labels_path)
    values = json.loads(labels_path.read_text(encoding='utf-8'))['scenarios']
    validate_labels(values)
    allow = load_allowlist(allowlist_path)
    return values, digest, allow


def _sha(root: Path | None) -> str | None:
    if root is None:
        return None
    try:
        result = subprocess.run(['git', '-C', str(root), 'rev-parse', 'HEAD'], capture_output=True,
                                encoding='utf-8', check=True)
    except (OSError, subprocess.CalledProcessError):
        return 'unknown'
    return result.stdout.strip()


def report_header(*, knowledge: KnowledgeBase, labels_hash: str, observations,
                  live_checkout: Path | None = None) -> dict:
    fixture = {}
    for doc in knowledge.docs:
        path = _select_input(doc.path, missing_ok=True)
        if path is not None and path.is_file():
            fixture[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    return {'main_sha': MAIN_SHA, 'branch_sha': _sha(ROOT), 'live_sha': _sha(live_checkout),
            'fixture': fixture,
            'observations': [o.observed_at.isoformat() for o in observations],
            'model': 'none', 'labels_sha256': labels_hash}


def write_report(out_dir: Path, payload: dict) -> None:
    out_dir = output_path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    content = json.dumps(payload, ensure_ascii=False, indent=2) + '\n'
    _atomic_text(out_dir / 'report.json', content)
    _atomic_text(out_dir / 'report.md', '# E8-26 KMS · RAG baseline\n\n```json\n' + content + '```\n')


def _synthetic(kb: KnowledgeBase, work: Path):
    raw, invalid = [], []
    link_losses = {}
    root = work / 'synthetic'
    for at in SCHEDULE:
        texts = {}
        for d in _observed_versions(kb, at, active_only=True).docs:
            entry = AllowEntry(doc_id=d.id, kind=d.kind, page_id='00000000-0000-0000-0000-000000000001')
            for route, doc in (('raw', d), ('adjusted', d.model_copy(update={'body': strip_build_comment(d.body)}))):
                try:
                    response = mcp_fixture(doc, entry)
                    text = to_knowledge_text(NotionFetch.from_response(response, doc.id), entry)
                except NotionReadError as error:
                    row = {'doc_id': d.id, 'version': d.version, 'observed_at': at.isoformat(),
                           'status': 'invalid_knowledge', 'code': error.code}
                    (raw if route == 'raw' else invalid).append(row)
                else:
                    if route == 'raw':
                        raw.append({'doc_id': d.id, 'version': d.version, 'observed_at': at.isoformat(), 'status': 'valid'})
                    else:
                        texts[d.id] = text
                        count = link_loss_count(response, text)
                        if count:
                            key = f'{d.id}@{d.version}'
                            link_losses[key] = link_losses.get(key, 0) + count
        if texts:
            write_snapshot(texts, root / at.strftime('%Y%m%dT%H%M%S'), at)
    observations = load_observations(root) if root.exists() else ()
    return (fold(observations) if observations else KnowledgeBase(())), observations, raw, invalid, link_losses


def _live(snapshot: Path, work: Path):
    """Stage exactly one observation under the loader's output root, read-only."""
    snapshot = _select_input(snapshot)
    if not snapshot.is_dir():
        raise ValueError('single_observation_required')
    manifest = _select_input(snapshot / 'manifest.json', missing_ok=True)
    if manifest is None or not manifest.is_file():
        raise ValueError('single_observation_required')
    staged = work / 'live' / 'observation'
    staged.mkdir(parents=True)
    for source in sorted(snapshot.iterdir()):
        source = _select_input(source)
        if source.is_file() and (source.suffix == '.md' or source.name == 'manifest.json'):
            (staged / source.name).write_text(source.read_text(encoding='utf-8'), encoding='utf-8', newline='\n')
    observations = load_observations(staged.parent)
    return fold(observations), observations


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, epilog=(
        'Exit codes: 0 comparison equal; 1 comparison different or boundary violation; '
        '2 input error. Diagnostic results never constitute equivalence evidence.'))
    parser.add_argument('--allow-replay-assumptions', action='store_true')
    parser.add_argument('--side', choices=('syn', 'live'), required=True)
    parser.add_argument('--snapshots', type=Path)
    parser.add_argument('--via', choices=('mcp', 'snapshot'), default='mcp')
    parser.add_argument('--knowledge', type=Path, required=True)
    parser.add_argument('--data-root', type=Path, help='Datapack root (default: checkout data directory)')
    parser.add_argument('--live-checkout', type=Path, help='Live reader checkout for SHA provenance (default: not recorded)')
    parser.add_argument('--labels', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    if args.side != 'syn' and args.via != 'mcp':
        parser.error('--via snapshot requires --side syn')
    try:
        data_root = _select_input(args.data_root) if args.data_root is not None else DATA_ROOT
        live_checkout = _select_input(args.live_checkout) if args.live_checkout is not None else None
        destination = output_path(args.out)
        previous_report = (_select_input(destination / 'report.json', missing_ok=True)
                           if args.side == 'syn' and destination.is_dir() else None)
        if previous_report is not None:
            previous = json.loads(previous_report.read_text(encoding='utf-8'))
            if previous.get('side') != 'syn' or previous.get('via', 'mcp') != args.via:
                raise ValueError('separate_variant_output_required')
        knowledge = _select_input(args.knowledge)
        labels_path = _select_input(args.labels)
        knowledge_files = [selected for file in knowledge.rglob('*.md')
                           if (selected := _select_input(file)).is_file()]
        digest = lock_labels(labels_path)  # Fixed before any retrieval.
        labels = json.loads(labels_path.read_text(encoding='utf-8'))['scenarios']
        validate_labels(labels)
        data = load_knowledge(knowledge, allow_replay=args.allow_replay_assumptions)
        if not knowledge_files or not data.docs:
            raise ValueError('missing_knowledge')
        destination.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix='execution-', dir=destination) as temporary:
            work = Path(temporary)
            raw, invalid = [], []
            link_losses = {}
            if args.side == 'syn':
                if args.via == 'snapshot':
                    snapshot_root = work / 'synthetic'
                    build_synthetic_snapshots(knowledge, snapshot_root, SCHEDULE, via='snapshot', allow_replay=data.allow_replay)
                    observations = load_observations(snapshot_root)
                    notion = fold(observations)
                else:
                    notion, observations, raw, invalid, link_losses = _synthetic(data, work)
            else:
                if args.snapshots is None:
                    raise ValueError('missing_snapshots')
                notion, observations = _live(args.snapshots, work)
            allowed = LIVE_DOC_IDS if args.side == 'live' else frozenset(d.id for d in data.docs)
            reference = KnowledgeBase(tuple(d for d in data.docs if d.id in allowed), allow_replay=data.allow_replay)
            kms = compare_kms(reference, notion, doc_ids=allowed, data_root=data_root)
            scenarios = [s for s in SCENARIOS if args.side == 'syn' or s.id != 'R2']
            runs = {side: [run_scenario(k, s) for s in scenarios] for side, k in (('D', reference), ('N', notion))}
            side_kbs = {'D': reference, 'N': notion}
            boundary = {side: boundary_audit(rows, side_kbs[side], allowed) for side, rows in runs.items()}
            divergence = source_divergence(reference, notion, notion_results=runs['N'], allow=allowed)
            search = {side: {r.scenario.id: search_view(r) for r in rows} for side, rows in runs.items()}
            differences = {s.id: classify_first_difference(search['D'][s.id], search['N'][s.id], kms,
                           scenario=s, link_losses=link_losses) for s in scenarios}
            verify_labels(labels_path, digest)
            failed = bool(invalid or any(r['status'] == 'invalid_knowledge' for r in raw)
                          or kms['status'] != 'equal' or any(differences.values())
                          or any(not boundary_passed(v) for v in boundary.values()))
            payload = {'header': report_header(knowledge=data, labels_hash=digest, observations=observations,
                                               live_checkout=live_checkout),
                       'side': args.side, 'via': args.via if args.side == 'syn' else None,
                       'normalization': ('NOT RUN (snapshot variant)' if args.side == 'syn' and args.via == 'snapshot'
                                         else 'mcp' if args.side == 'syn' else 'existing snapshot'),
                       'status': 'diagnostic' if args.side == 'live' else 'different' if failed else 'equal',
                       'comparison_result': 'different' if failed else 'equal',
                       'comparison_mode': 'diagnostic' if args.side == 'live' else 'equivalence',
                       'equivalence_evidence': args.side == 'syn' and args.via == 'mcp' and not failed,
                       'exit_code': 1 if failed else 0,
                       'exit_code_meaning': 'comparison different or boundary violation' if failed else 'comparison equal; diagnostic is not equivalence evidence',
                       'allowed_diffs': ALLOWED_DIFFS, 'scope_doc_ids': sorted(allowed),
                       'raw_normalization': raw, 'invalid_knowledge': invalid,
                       'kms': kms, 'search': search, 'recall': {side: score(rows, labels) for side, rows in runs.items()},
                       'boundary': boundary, 'source_divergence': divergence, 'first_difference': differences,
                       'verification': verification_statuses(),
                       'link_loss_evidence': link_losses,
                       'link_probe': 'unverified',
                       'AC13': 'unverified', 'network_calls': 0,
                       'R2_live': 'N/A (current snapshot only)' if args.side == 'live' else None}
            write_report(destination, payload)
    except FailClosedError as error:
        print(error.code, file=sys.stderr)
        return 2
    except (KnowledgeError, LiveRunError, NotionReadError):
        # No raw exception string: loader diagnostics may contain internal paths.
        write_report(destination, {'status': 'input_error', 'side': args.side,
                     'invalid_knowledge': [{'status': 'invalid_knowledge'}],
                     'search': {'D': {}, 'N': {}}, 'network_calls': 0})
        print('invalid_knowledge', file=sys.stderr)
        return 2
    except (ValueError, OSError, TypeError, KeyError, subprocess.SubprocessError):
        print('comparison_input_error', file=sys.stderr)
        return 2
    message = 'kms_rag_baseline: ' + payload['status']
    if payload['comparison_mode'] == 'diagnostic':
        message += f" comparison_result={payload['comparison_result']} exit_code={payload['exit_code']}"
    print(message)
    return 1 if failed else 0


if __name__ == '__main__':
    raise SystemExit(main())
