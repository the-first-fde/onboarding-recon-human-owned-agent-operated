"""E15-02 v1 문단 검색 Recall@1/3/5. 확정 판정 채점과 독립 실행한다."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import date
import json
import sys
from pathlib import Path

from recon.knowledge import KnowledgeContent
from recon.retriever import (RetrievalQuery, extract_keywords, split_paragraphs,
                             is_effective, rank_paragraphs)
from scripts.build_corpus_manifest import safe_path, walk_files, write_json, validate_output, input_errors

ROOT = Path(__file__).resolve().parents[1]


def _inside(path: Path, *roots: Path) -> Path:
    resolved = path.resolve()
    if not any(resolved.is_relative_to(root.resolve()) for root in roots):
        raise ValueError('path_outside_checkout')
    root = next(root for root in roots if resolved.is_relative_to(root.resolve()))
    safe_path(path, root)
    return resolved


def _knowledge_files():
    """manifest의 루트를 쓰지 않고 checkout 목록에서 선택한다 (S2083)."""
    root = _inside(ROOT/'data'/'knowledge', ROOT/'data')
    return {path.as_posix(): path for path in walk_files(root)
            if path.is_file() and path.suffix == '.md'} if root.exists() else {}


@dataclass(frozen=True)
class DiagnosticCorpus:
    # Content-only inventory: this cannot be supplied as runtime KnowledgeBase.
    docs: tuple[KnowledgeContent, ...]


def retrieve_paragraphs(corpus: DiagnosticCorpus, query, *, as_of, purpose, top_k,
                        exclude_doc_ids=()):
    """Rank diagnostic inventory, then audit observation evidence separately below."""
    if purpose != 'code':
        raise ValueError('diagnostic_code_only')
    return rank_paragraphs(corpus.docs, query, as_of=as_of, purpose=purpose,
                           top_k=top_k, exclude_doc_ids=exclude_doc_ids)


def _documents(corpus):
    docs, entries = [], {}
    files = None
    for row in corpus['documents']:
        if row.get('duplicate_of') and row.get('duplicate_kind', 'exact') == 'exact':
            continue
        path = Path(row['source_path'])
        body = row.get('body')
        if body is None:
            if row.get('retrieval_scope') == 'body':
                if row['source'] != 'kms':
                    raise ValueError('body_source_not_allowed')
                if files is None:
                    files = _knowledge_files()
                selected = files.get(row['source_path'])
                if selected is None:
                    raise ValueError('body_path_not_listed')
                text = selected.read_text(encoding='utf-8')
                body = text.split('---', 2)[2]
            else:
                # 원본 사람별 기록·CSV 속성은 조회하지 않고 파일 메타데이터만 검색한다.
                body = row.get('relative_path', path.name)
        version = row.get('version', 'unknown')
        doc = KnowledgeContent(id=row['doc_id'], kind=row['kind'] if row['kind'] in
            {'policy', 'procedure', 'rule', 'template', 'history', 'glossary'} else 'history',
            title=row.get('relative_path', row['doc_id']), source=row['source_path'], version=version,
            effective_from=date.fromisoformat(row['effective_from']) if row.get('effective_from') else date.min,
            effective_to=date.fromisoformat(row['effective_to']) if row.get('effective_to') else None,
            item_ids=tuple(row.get('item_ids', [])), access_scope='code_only', body=body, path=path)
        docs.append(doc)
        entries[(doc.id, doc.version)] = row
    return DiagnosticCorpus(tuple(docs)), entries


def _retrievable_locations(kb, expected, as_of=None):
    """검색 가능 분모는 말뭉치 내 문서·앵커의 존재로 정의한다."""
    available = set()
    for doc in kb.docs:
        if as_of is not None and not is_effective(doc, as_of):
            continue
        paragraphs = split_paragraphs(doc)
        if paragraphs:
            available.add((doc.id, 'document'))
            available.update((doc.id, p.anchor) for p in paragraphs)
    return expected & available


@input_errors
def evaluate_location_retrieval(corpus, truth, as_of):
    kb, entries = _documents(corpus)
    reports = []
    for query in truth['queries']:
        if query['signal_on'] > as_of.isoformat():
            continue
        text = query.get('text')
        source = query.get('source_doc_id')
        if text is None:
            source_docs = [d for d in kb.docs if d.id == source and d.effective_from <= as_of
                           and (d.effective_to is None or as_of < d.effective_to)]
            text = '\n'.join(d.body for d in source_docs)
        keywords = extract_keywords(text)
        candidates = retrieve_paragraphs(kb, RetrievalQuery(keywords=keywords), as_of=as_of,
            purpose='code', top_k=5, exclude_doc_ids=(source,) if source else ()) if keywords else ()
        expected = {(r['doc_id'], r['anchor']) for r in query['locations']}
        retrievable = _retrievable_locations(kb, expected)
        as_of_retrievable = _retrievable_locations(kb, expected, as_of)
        recall, outside, retrievable_recall, as_of_recall = {}, {}, {}, {}
        for k in (1, 3, 5):
            found = {(c.doc_id, c.paragraph) for c in candidates[:k]}
            matched = {e for e in expected if e in found or
                       (e[1] == 'document' and any(d == e[0] for d, _ in found))}
            recall[str(k)] = dict(numerator=len(matched), denominator=len(expected))
            retrievable_recall[str(k)] = dict(numerator=len(matched & retrievable), denominator=len(retrievable))
            as_of_recall[str(k)] = dict(numerator=len(matched & as_of_retrievable), denominator=len(as_of_retrievable))
            outside[str(k)] = sum((d, a) not in expected and (d, 'document') not in expected
                                  for d, a in found)
        leaks, unknown = 0, 0
        for candidate in candidates:
            row = entries[(candidate.doc_id, candidate.version)]
            observed = row.get('observed_at')
            unknown += observed is None
            leaks += bool((observed and observed[:10] > as_of.isoformat()) or
                          candidate.effective_from > as_of or
                          (candidate.effective_to is not None and as_of >= candidate.effective_to))
        reports.append(dict(source='original', split='original', signal=query['signal'],
            retrievable_truth_count=len(retrievable), unavailable_truth_count=len(expected-retrievable),
            retrievable_recall=retrievable_recall,
            as_of_retrievable_truth_count=len(as_of_retrievable),
            as_of_unavailable_truth_count=len(expected-as_of_retrievable),
            as_of_retrievable_recall=as_of_recall,
            recall=recall, outside_candidates=outside, temporal_leaks=None if unknown else leaks,
            leak_status='NOT_VERIFIED' if unknown else 'VERIFIED',
            verified_temporal_leaks=leaks, unverified_candidates=unknown,
            temporal_denominator=len(candidates), observation_unknown=unknown,
            candidates=[dict(doc_id=c.doc_id, version=c.version, anchor=c.paragraph) for c in candidates]))
    return dict(as_of=as_of.isoformat(), queries=reports,
        limitations=['raw records are metadata-only; KMS body retrieval uses v1 retriever',
                     '전체 검색 가능 분모는 모든 판의 문서·앵커 존재 기준; as_of 분모는 검색기와 같은 유효기간 필터 적용; 키워드·순위 성공을 뜻하지 않음',
                     '원본 43개는 파일명 메타데이터만 사용하여 distractor(사람별 기록·CSV) 효과와 정답 밖 후보 수·순위가 과소 추정됨; 본문 검색으로 확대하지 않음',
                     'unknown observation dates prevent a verified zero-leak claim',
                     'KMS earlier checklist versions are reconstructed historical summaries'])


@input_errors
def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--corpus', type=Path, required=True)
    parser.add_argument('--truth', type=Path, required=True)
    parser.add_argument('--as-of', type=date.fromisoformat, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(argv)
    validate_output(args.out)
    corpus_path = _inside(args.corpus, ROOT/'data', ROOT/'out')
    truth_path = _inside(args.truth, ROOT/'data', ROOT/'out')
    result = evaluate_location_retrieval(json.loads(corpus_path.read_text(encoding='utf-8')),
        json.loads(truth_path.read_text(encoding='utf-8')), args.as_of)
    write_json(args.out, result)
    print('queries='+str(len(result['queries'])))
    return 0


if __name__ == '__main__':
    try:
        raise SystemExit(main())
    except (OSError, ValueError, KeyError, TypeError):
        print('e1502: input or path error; no source content logged', file=sys.stderr)
        raise SystemExit(1) from None
