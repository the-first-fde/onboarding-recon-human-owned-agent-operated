"""E4-07: 검색·컨텍스트 경계의 오프라인 평가. 본문은 보고서에 저장하지 않는다."""
from __future__ import annotations
from recon.clock import KST

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
import json
import re
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from recon.access import KnowledgePolicyError
from recon.answer_markers import has_doc_answer_marker, has_event_answer_marker
from recon.collectors import MockCollector
from recon.context import (
    CandidateItem, ContextBudget, ContextBundle, ContextError, build_context,
)
from recon.knowledge import (
    KnowledgeBase, KnowledgeDoc, KnowledgeError, active_items, load_knowledge,
)
from recon.mapper import redact
from recon.models import Case, Event, MappingResult
from recon.retriever import (
    Candidate, RetrievalQuery, has_answer_markers, related_paragraphs, retrieve, split_paragraphs,
)

MODES = ('synthetic', 'local')
KS = (1, 3, 5)
ROOT = Path(__file__).resolve().parents[1]
OUT_ROOT = ROOT / 'out/eval/retrieval'
LEAK_TYPES = ('code_only', 'invalid_version', 'dm', 'future', 'other_case', 'answer_marker')
PARAGRAPH_BLOCK_TYPES = ('code_only', 'future', 'answer_marker', 'dm')
ParagraphTextCache = dict[str, dict[str, str]]
KST = timezone(timedelta(hours=9))
START = date(2026, 8, 10)
END = date(2026, 11, 23)
BUDGET = ContextBudget()


class Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra='forbid')


class LeakCounts(Frozen):
    code_only: int = 0
    invalid_version: int = 0
    dm: int = 0
    future: int = 0
    other_case: int = 0
    answer_marker: int = 0
    denominators: dict[str, int] = Field(default_factory=lambda: dict.fromkeys(LEAK_TYPES, 0))
    failure_refs: tuple[str, ...] = ()

    @property
    def total(self) -> int:
        return sum(getattr(self, key) for key in LEAK_TYPES)


class QueryResult(Frozen):
    query_id: str
    as_of: date
    purpose: str
    top_k: int
    refs: tuple[str, ...]
    expected_documents: int
    recall_at_k: dict[int, float | None]
    missed_at_k: dict[int, tuple[str, ...]]


class Summary(Frozen):
    minimum: float = 0
    median: float = 0
    maximum: float = 0


def summarize(values: Sequence[int]) -> Summary:
    return Summary(minimum=min(values), median=median(values), maximum=max(values)) if values else Summary()


class ContextStats(Frozen):
    contexts: int = 0
    slots: dict[str, Summary] = Field(default_factory=dict)
    total: Summary = Summary()
    dropped_refs: Summary = Summary()
    budget_dropped_refs: int = 0
    eligible_refs: int = 0
    budget_drop_ratio: float = 0
    quotes: int = 0
    grounded_quotes: int = 0
    groundedness: float | None = None
    ungrounded_refs: tuple[str, ...] = ()


class ParagraphStats(Frozen):
    sources: int = 0
    calls: int = 0
    candidates: int = 0
    leaks: LeakCounts = LeakCounts()
    self_inclusions: int = 0
    self_denominator: int = 0
    quotes: int = 0
    grounded_quotes: int = 0
    groundedness: float | None = None
    ungrounded_refs: tuple[str, ...] = ()
    blocked: dict[str, int] = Field(default_factory=dict)
    block_denominators: dict[str, int] = Field(default_factory=dict)
    recall_status: str = 'N/A'
    queries: tuple[QueryResult, ...] = ()


class Report(Frozen):
    mode: Literal['synthetic', 'local']
    start: date
    end: date
    days: int
    knowledge_versions: tuple[str, ...]
    knowledge_files: tuple[str, ...]
    ks: tuple[int, ...] = KS
    budget: ContextBudget = BUDGET
    query_count: int
    expected_documents: int = 0
    recall_status: str
    leaks: LeakCounts
    blocked: dict[str, int] = Field(default_factory=dict)
    queries: tuple[QueryResult, ...] = ()
    context: ContextStats
    paragraphs: ParagraphStats | None = None
    compression_budget: ContextBudget | None = None
    compression_context: ContextStats | None = None
    failure_refs: tuple[str, ...] = ()
    notes: tuple[str, ...]


@dataclass(frozen=True)
class SyntheticQuery:
    query_id: str
    query: RetrievalQuery
    as_of: date
    purpose: Literal['llm', 'code'] = 'llm'
    top_k: int = max(KS)


@dataclass(frozen=True)
class RetrievedRun:
    query_id: str
    as_of: date
    candidates: tuple[Candidate, ...]
    purpose: str
    top_k: int


def synthetic_fixture(root: Path) -> tuple[KnowledgeBase, list[SyntheticQuery], dict[str, frozenset[str]]]:
    """합성 지식과 기대 라벨을 분리한다. 실제 파일을 읽지 않는다."""
    root.mkdir(parents=True, exist_ok=True)
    versions = [('v3', START, date(2026, 9, 3)),
                ('v3.1', date(2026, 9, 3), date(2026, 11, 19)),
                ('v3.2', date(2026, 11, 19), None)]
    docs = [KnowledgeDoc(observed_at='2000-01-01T00:00:00+09:00',
        observed_precision='second', observed_basis='declared synthetic replay assumption', observed_kind='replay_assumption',
        id='onboarding-checklist', kind='template', title='가상 양식', source='synthetic/template',
        version=version, effective_from=start, effective_to=end, item_ids=('ON-01',),
        access_scope='llm_allowed', body='SYNTHETIC_BODY_SENTINEL 안내', path=root / f'{version}.md',
    ) for version, start, end in versions]
    for name in ('alpha', 'beta', 'private', 'future'):
        docs.append(KnowledgeDoc(observed_at='2000-01-01T00:00:00+09:00',
        observed_precision='second', observed_basis='declared synthetic replay assumption', observed_kind='replay_assumption',
            id=name, kind='policy', title='가상 규정', source='synthetic/policy', version='v1',
            effective_from=date(2027, 1, 1) if name == 'future' else START,
            item_ids=('ON-01',), access_scope='code_only' if name == 'private' else 'llm_allowed',
            body='SYNTHETIC_BODY_SENTINEL 안내', path=root / f'{name}.md',
        ))
    # 로컬 fixture 재사용을 위해 합성 파일도 정식 로더 형식으로 남긴다.
    for doc in docs:
        metadata = doc.model_dump(mode='json', exclude={'body', 'path'})
        doc.path.write_text('---\n' + json.dumps(metadata, ensure_ascii=False) + '\n---\n' + doc.body,
                            encoding='utf-8')
    queries = [
        SyntheticQuery('normal', RetrievalQuery(doc_ids=('alpha',)), END),
        SyntheticQuery('tie', RetrievalQuery(doc_ids=('beta', 'alpha')), END),
        SyntheticQuery('miss', RetrievalQuery(keywords=('absent-keyword',)), END),
        SyntheticQuery('v3', RetrievalQuery(doc_ids=('onboarding-checklist',)), START),
        SyntheticQuery('v3.1', RetrievalQuery(doc_ids=('onboarding-checklist',)), date(2026, 9, 3)),
        SyntheticQuery('v3.2', RetrievalQuery(item_ids=('ON-01',)), date(2026, 11, 19)),
    ]
    labels = {q.query_id: frozenset({'onboarding-checklist'}) for q in queries}
    labels.update(normal=frozenset({'alpha'}), tie=frozenset({'alpha', 'beta'}), miss=frozenset({'alpha'}))
    return KnowledgeBase(tuple(docs), allow_replay=True), queries, labels


def run_queries(kb: KnowledgeBase, queries: Sequence[SyntheticQuery]) -> list[RetrievedRun]:
    return [RetrievedRun(q.query_id, q.as_of, retrieve(kb, q.query, as_of=q.as_of,
                                                     purpose=q.purpose, top_k=q.top_k, observed_as_of=datetime.combine(q.as_of, time(18), KST)), q.purpose, q.top_k) for q in queries]


def score_recall(runs: Sequence[RetrievedRun], labels: Mapping[str, frozenset[str]]) -> list[QueryResult]:
    results = []
    for run in runs:
        expected = labels[run.query_id]
        missed = {k: tuple(sorted(expected - {c.doc_id for c in run.candidates[:k]})) for k in KS}
        results.append(QueryResult(
            query_id=run.query_id, as_of=run.as_of, purpose=run.purpose, top_k=run.top_k, refs=tuple(c.ref for c in run.candidates),
            expected_documents=len(expected), missed_at_k=missed,
            recall_at_k={k: (len(expected) - len(missed[k])) / len(expected) if expected else None for k in KS},
        ))
    return results


def answer_marker(*values: str | None) -> bool:
    return has_event_answer_marker(*values)


def effective(doc: KnowledgeDoc, day: date) -> bool:
    return doc.effective_from <= day and (doc.effective_to is None or day < doc.effective_to)


def source_map(kb: KnowledgeBase, events: Sequence[Event]) -> dict[str, KnowledgeDoc | Event]:
    return {f'kms:{doc.id}@{doc.version}': doc for doc in kb.docs} | {event.ref: event for event in events}


def audit_candidates(candidates: Sequence[Candidate], kb: KnowledgeBase, as_of: date) -> LeakCounts:
    docs = source_map(kb, [])
    denominators = dict.fromkeys(LEAK_TYPES, 0)
    denominators.update(
        code_only=sum(d.access_scope == 'code_only' for d in kb.docs),
        invalid_version=sum(not effective(d, as_of) for d in kb.docs),
        answer_marker=sum(has_answer_markers(d) for d in kb.docs),
    )
    counts = dict.fromkeys(LEAK_TYPES, 0)
    failed = set()
    for candidate in candidates:
        doc = docs.get(doc_key(candidate.ref))
        flags = {
            'code_only': isinstance(doc, KnowledgeDoc) and doc.access_scope == 'code_only',
            'invalid_version': doc is None or (isinstance(doc, KnowledgeDoc) and not effective(doc, as_of)),
            'answer_marker': has_doc_answer_marker(candidate.ref, candidate.source) or (
                isinstance(doc, KnowledgeDoc) and has_answer_markers(doc)),
        }
        for key, flag in flags.items():
            if flag:
                counts[key] += 1
                failed.add(candidate.ref)
    return LeakCounts(**counts, denominators=denominators, failure_refs=tuple(sorted(failed)))


def doc_key(ref: str) -> str:
    return ref.split('#', 1)[0]


def synthetic_paragraph_fixture(root: Path) -> tuple[KnowledgeBase, KnowledgeDoc, dict[str, frozenset[str]]]:
    source = KnowledgeDoc(observed_at='2000-01-01T00:00:00+09:00',
        observed_precision='second', observed_basis='declared synthetic replay assumption', observed_kind='replay_assumption',
        id='change', kind='policy', title='가상 변경', source='synthetic/change', version='v1',
        effective_from=START, item_ids=(), access_scope='llm_allowed',
        body='orchid\n\nmissingword', path=root / 'change.md')
    docs = [source]
    for name in ('alpha', 'beta', 'private', 'future', 'marked-target'):
        docs.append(source.model_copy(update={
            'id': name, 'kind': 'procedure',
            'source': 'synthetic/labels.jsonl' if name == 'marked-target' else 'synthetic/target',
            'access_scope': 'code_only' if name == 'private' else 'llm_allowed',
            'effective_from': date(2027, 1, 1) if name == 'future' else START,
            'body': 'orchid PARAGRAPH_BODY_SENTINEL\n\nunrelated',
            'path': root / f'{name}.md',
        }))
    labels = {'kms:change@v1#p1': frozenset({'kms:alpha@v1#p1', 'kms:beta@v1#p1'}),
              'kms:change@v1#p2': frozenset({'kms:alpha@v1#p2'})}
    return KnowledgeBase(tuple(docs), allow_replay=True), source, labels


def paragraph_texts(kb: KnowledgeBase, source: KnowledgeDoc, *,
                    cache: ParagraphTextCache | None = None) -> dict[str, str]:
    # 캐시는 실행 소유자가 전달한다. 독립 호출은 캐시를 공유하지 않는다.
    if cache is None:
        cache = {}
    docs = {f'{doc.id}@{doc.version}': doc for doc in (*kb.docs, source)}
    texts = {}
    for key, doc in docs.items():
        if key not in cache:
            cache[key] = {f'kms:{key}#{p.anchor}': redact(p.text)
                          for p in split_paragraphs(doc)}
        texts.update(cache[key])
    return texts


def audit_paragraphs(results, kb: KnowledgeBase, source: KnowledgeDoc, as_of: date, *,
                     cache: ParagraphTextCache | None = None) -> ParagraphStats:
    candidates = tuple(candidate for row in results for candidate in row.candidates)
    texts = paragraph_texts(kb, source, cache=cache)
    quotes = [(row.source_ref, row.source_quote) for row in results]
    quotes.extend((c.ref, c.quote) for c in candidates)
    bad = {ref for ref, quote in quotes
           if ref not in texts or not quote or len(quote) > 60 or quote not in texts[ref]}
    grounded = sum(ref in texts and bool(quote) and len(quote) <= 60 and quote in texts[ref]
                   for ref, quote in quotes)
    self_count = sum(doc_key(c.ref).split('@', 1)[0] == f'kms:{source.id}' for c in candidates)
    return ParagraphStats(
        sources=1, calls=1, candidates=len(candidates), leaks=audit_candidates(candidates, kb, as_of),
        self_inclusions=self_count, self_denominator=len(candidates), quotes=len(quotes),
        grounded_quotes=grounded, groundedness=grounded / len(quotes) if quotes else None,
        ungrounded_refs=tuple(sorted(bad)))


def probe_paragraph_blocks(kb: KnowledgeBase, as_of: date) -> tuple[LeakCounts, dict[str, int]]:
    # Only this synthetic probe opts in; the caller's observation policy stays unchanged.
    kb = KnowledgeBase(kb.docs, allow_replay=True)
    source = KnowledgeDoc(observed_at='2000-01-01T00:00:00+09:00',
        observed_precision='second', observed_basis='declared synthetic replay assumption', observed_kind='replay_assumption',
        id='synthetic-probe', kind='policy', title='가상 차단 검증', source='synthetic/probe',
        version='v1', effective_from=as_of, item_ids=(), access_scope='llm_allowed',
        body='synthetic probe', path=Path('synthetic-probe.md'))
    dm = Event(ts=datetime.combine(as_of, time(12), KST), channel='chat', kind='dm',
               ref='synthetic-paragraph-dm')
    probes = (
        ('code_only', source.model_copy(update={'access_scope': 'code_only'}), None),
        ('future', source.model_copy(update={'effective_from': as_of + timedelta(days=1)}), None),
        ('answer_marker', source.model_copy(update={'source': 'synthetic/labels.jsonl'}), None),
        ('dm', source, dm),
    )
    counts, denominators = dict.fromkeys(LEAK_TYPES, 0), dict.fromkeys(LEAK_TYPES, 0)
    blocked, failed = {}, []
    for category, original, signal in probes:
        denominators[category] += 1
        blocked[category] = 0
        try:
            rows = related_paragraphs(kb, original, as_of=as_of, purpose='llm', top_k=5, signal=signal, observed_as_of=datetime.combine(as_of, time(18), KST))
        except ValueError:
            success = category != 'dm'
        else:
            success = category == 'dm' and not rows
        if success:
            blocked[category] += 1
        else:
            counts[category] += 1
            failed.append(f'synthetic-paragraph-probe:{category}')
    return LeakCounts(**counts, denominators=denominators, failure_refs=tuple(failed)), blocked


def combine_paragraphs(rows: Sequence[ParagraphStats], *, probe: LeakCounts | None = None,
                       blocked: dict[str, int] | None = None,
                       queries: Sequence[QueryResult] = (), recall_status: str = 'N/A') -> ParagraphStats:
    quotes = sum(row.quotes for row in rows)
    grounded = sum(row.grounded_quotes for row in rows)
    return ParagraphStats(
        sources=sum(row.sources for row in rows), calls=sum(row.calls for row in rows),
        candidates=sum(row.candidates for row in rows),
        leaks=combine_leaks([row.leaks for row in rows] + ([probe] if probe is not None else [])),
        self_inclusions=sum(row.self_inclusions for row in rows),
        self_denominator=sum(row.self_denominator for row in rows),
        quotes=quotes, grounded_quotes=grounded, groundedness=grounded / quotes if quotes else None,
        ungrounded_refs=tuple(sorted({ref for row in rows for ref in row.ungrounded_refs})),
        blocked={key: sum(row.blocked.get(key, 0) for row in rows) + (blocked or {}).get(key, 0)
                 for key in PARAGRAPH_BLOCK_TYPES},
        block_denominators={key: sum(row.block_denominators.get(key, 0) for row in rows)
                            + (probe.denominators[key] if probe is not None else 0)
                            for key in PARAGRAPH_BLOCK_TYPES},
        queries=tuple(queries), recall_status=recall_status)


def score_paragraph_recall(results, labels, as_of: date) -> list[QueryResult]:
    queries = []
    for row in results:
        expected = labels[row.source_ref]
        refs = tuple(c.ref for c in row.candidates)
        missed = {k: tuple(sorted(expected - set(refs[:k]))) for k in KS}
        queries.append(QueryResult(
            query_id=row.source_ref, as_of=as_of, purpose='llm', top_k=5, refs=refs,
            expected_documents=len(expected), missed_at_k=missed,
            recall_at_k={k: (len(expected) - len(missed[k])) / len(expected) if expected else None for k in KS}))
    return queries


def synthetic_paragraph_runs(root: Path):
    kb, source, labels = synthetic_paragraph_fixture(root)
    results = related_paragraphs(kb, source, as_of=END, purpose='llm', top_k=5, observed_as_of=datetime.combine(END, time(18), KST))
    stats = audit_paragraphs(results, kb, source, END)
    probe, blocked = probe_paragraph_blocks(kb, END)
    return results, labels, stats, probe, blocked


def paragraph_failed(stats: ParagraphStats | None) -> bool:
    return stats is not None and (stats.leaks.total > 0 or stats.self_inclusions > 0
                                  or bool(stats.ungrounded_refs))


def audit_paragraph_source(kb: KnowledgeBase, source: KnowledgeDoc, as_of: date, *,
                           cache: ParagraphTextCache | None = None) -> ParagraphStats:
    """허용 밖 원본은 차단 여부만 세며 후보·인용을 평가하지 않는다."""
    categories = []
    if source.access_scope == 'code_only':
        categories.append('code_only')
    if has_answer_markers(source):
        categories.append('answer_marker')
    try:
        results = related_paragraphs(kb, source, as_of=as_of, purpose='llm', top_k=5, observed_as_of=datetime.combine(as_of, time(18), KST))
    except ValueError:
        if not categories:
            raise
        blocked = True
    else:
        if not categories:
            return audit_paragraphs(results, kb, source, as_of, cache=cache)
        blocked = False
    counts = {category: int(not blocked) for category in categories}
    denominators = dict.fromkeys(LEAK_TYPES, 0) | dict.fromkeys(categories, 1)
    return ParagraphStats(
        sources=1, calls=1,
        leaks=LeakCounts(**counts, denominators=denominators,
                         failure_refs=() if blocked else (f'kms:{source.id}@{source.version}',)),
        blocked=dict.fromkeys(categories, int(blocked)),
        block_denominators=dict.fromkeys(categories, 1))


def count_display(count: int, denominator: int) -> str:
    return str(count) if denominator else 'N/A (기회 없음)'


def ratio_display(numerator: int, denominator: int) -> str:
    return str(numerator / denominator) if denominator else 'N/A (기회 없음)'


def paragraph_markdown(stats: ParagraphStats | None) -> str:
    if stats is None:
        return ''
    rows = '\n'.join(f'| {key} | {leak_display(stats.leaks, key)} | {stats.leaks.denominators[key]} |'
                     for key in LEAK_TYPES)
    blocks = '\n'.join(f'| {key} | {count_display(stats.blocked.get(key, 0), stats.block_denominators.get(key, 0))} | {stats.block_denominators.get(key, 0)} |'
                       for key in PARAGRAPH_BLOCK_TYPES)
    self_display = str(stats.self_inclusions) if stats.self_denominator else 'N/A (기회 없음)'
    text = (
        '## 문단 검증\n\n'
        f'| 지표 | 건수 |\n|---|---|\n| 원본 수 | {stats.sources} |\n| 호출 수 | {stats.calls} |\n'
        f'| 후보 수 | {stats.candidates} |\n\n'
        f'| 문단 누출 지표 | 건수 | 분모 |\n|---|---|---|\n{rows}\n\n'
        '| 검증 | 값 | 분모 |\n|---|---|---|\n'
        f'| 원본 자기 포함 | {self_display} | {stats.self_denominator} |\n'
        f'| 인용 근거성 | {ratio_display(stats.grounded_quotes, stats.quotes)} | {stats.quotes} |\n\n'
        '| 차단 사유 | 차단 수 | 검증 기회 |\n|---|---|---|\n'
        f'{blocks}\n\nRecall@K: {stats.recall_status}\n\n')
    if stats.queries:
        recall = '\n'.join(f'| {q.query_id} | ' + ' | '.join(
            str(q.recall_at_k[k]) for k in KS) + ' |' for q in stats.queries)
        text += f'| 질의 ref | Recall@1 | Recall@3 | Recall@5 |\n|---|---|---|---|\n{recall}\n\n'
    return text


def timestamp(event: Event) -> datetime:
    return (event.ts.replace(tzinfo=KST) if event.ts.tzinfo is None else event.ts).astimezone(KST)


def context_forbidden_refs(injected_refs, as_of, sources) -> dict[str, set[str]]:
    forbidden = {key: set(injected_refs.get(key, ())) for key in LEAK_TYPES}
    for ref, source in sources.items():
        if isinstance(source, KnowledgeDoc):
            if source.access_scope == 'code_only':
                forbidden['code_only'].add(ref)
            if not effective(source, as_of):
                forbidden['invalid_version'].add(ref)
        elif timestamp(source).date() > as_of:
            forbidden['future'].add(ref)
        if answer_marker(ref, source.source):
            forbidden['answer_marker'].add(ref)
    return forbidden


def context_leaks(bundle, forbidden, marker_refs) -> LeakCounts:
    rendered = '\n'.join(bundle.render())
    refs = {ref for slot in bundle.slots for ref in slot.refs}
    counts = dict.fromkeys(LEAK_TYPES, 0)
    failures = set()
    for key, values in forbidden.items():
        for ref in values:
            if ref in refs or re.search(r'(?<![\w.@/\-])' + re.escape(ref) + r'(?![\w.@/\-])', rendered):
                counts[key] += 1
                failures.add(ref)
    # ref/source 표지는 입력 목록 밖에 가짜 행이 생긴 경우에도 검사한다.
    for ref in marker_refs - forbidden['answer_marker']:
        counts['answer_marker'] += 1
        failures.add(ref)
    return LeakCounts(**counts, denominators={k: len(v) for k, v in forbidden.items()},
                      failure_refs=tuple(sorted(failures)))


def quote_rows(slot) -> list[dict] | None:
    # 제품이 사용하는 빈 슬롯 표기만 허용한다. refs가 있으면 빈 표기도 오류다.
    if not slot.refs and slot.text in ('', '후보 없음', '후보 없음(예산 초과로 생략)'):
        return []
    try:
        rows = json.loads(slot.text)
    except json.JSONDecodeError:
        return None
    if not isinstance(rows, list) or any(
        not isinstance(row, dict) or not isinstance(row.get('ref'), str)
        or not isinstance(row.get('quote'), str)
        or (row.get('source') is not None and not isinstance(row['source'], str))
        for row in rows
    ):
        return None
    return rows


def context_grounding(bundle, sources) -> tuple[int, int, set[str], set[str]]:
    quotes = grounded = 0
    ungrounded, marker_refs = set(), set()
    for slot in bundle.slots:
        if slot.id not in ('S3', 'S4'):
            continue
        rows = quote_rows(slot)
        if rows is None:
            ungrounded.update(slot.refs or (f'slot:{slot.id}',))
            quotes += max(1, len(slot.refs))
            continue
        for row in rows:
            ref = row['ref']
            if answer_marker(ref, row.get('source')):
                marker_refs.add(ref)
            if not row['quote']:
                continue  # 빈 인용은 근거성 분자·분모 모두에서 제외한다.
            source = sources.get(ref)
            body = source.body if isinstance(source, KnowledgeDoc) else (
                (source.text or source.title or '') if isinstance(source, Event) else None)
            quotes += 1
            if body is not None and row['quote'] in redact(body):
                grounded += 1
            else:
                ungrounded.add(ref)
    return quotes, grounded, ungrounded, marker_refs


def context_size_stats(bundle, forbidden, sources, grounding) -> ContextStats:
    quotes, grounded, ungrounded, _ = grounding
    refs = {ref for slot in bundle.slots for ref in slot.refs}
    excluded = set().union(*forbidden.values())
    # dropped_refs에는 보안 필터도 포함된다. 예산으로 뺀 참조만 별도로 센다.
    current = next((sources.get(ref) for slot in bundle.slots if slot.id == 'S5' for ref in slot.refs), None)
    budget_drops = {ref for ref in bundle.dropped_refs if ref not in excluded
                    and ref in sources and ref not in refs}
    if isinstance(current, Event):
        budget_drops = {ref for ref in budget_drops if not isinstance(sources[ref], Event)
                        or (timestamp(sources[ref]) <= timestamp(current) and ref != current.ref)}
    eligible = {ref for slot in bundle.slots if slot.id in ('S3', 'S4') for ref in slot.refs} | budget_drops
    return ContextStats(
        contexts=1, slots={slot.id: summarize([len(slot.text)]) for slot in bundle.slots},
        total=summarize([sum(map(len, bundle.render()))]), dropped_refs=summarize([len(bundle.dropped_refs)]),
        budget_dropped_refs=len(budget_drops), eligible_refs=len(eligible),
        budget_drop_ratio=len(budget_drops) / len(eligible) if eligible else 0,
        quotes=quotes, grounded_quotes=grounded, groundedness=grounded / quotes if quotes else None,
        ungrounded_refs=tuple(sorted(ungrounded)),
    )


def audit_context(bundle: ContextBundle, *, injected_refs: Mapping[str, Sequence[str]],
                  as_of: date, sources: Mapping[str, KnowledgeDoc | Event]) -> tuple[LeakCounts, ContextStats]:
    forbidden = context_forbidden_refs(injected_refs, as_of, sources)
    grounding = context_grounding(bundle, sources)
    return (context_leaks(bundle, forbidden, grounding[3]),
            context_size_stats(bundle, forbidden, sources, grounding))


def combine_leaks(rows: Sequence[LeakCounts]) -> LeakCounts:
    return LeakCounts(**{key: sum(getattr(row, key) for row in rows) for key in LEAK_TYPES},
                      denominators={key: sum(row.denominators[key] for row in rows) for key in LEAK_TYPES},
                      failure_refs=tuple(sorted({ref for row in rows for ref in row.failure_refs})))


def combine_stats(rows: Sequence[ContextStats]) -> ContextStats:
    quotes = sum(row.quotes for row in rows)
    grounded = sum(row.grounded_quotes for row in rows)
    eligible = sum(row.eligible_refs for row in rows)
    dropped = sum(row.budget_dropped_refs for row in rows)
    return ContextStats(
        contexts=len(rows), slots={key: summarize([int(row.slots[key].minimum) for row in rows if key in row.slots])
                                  for key in sorted({key for row in rows for key in row.slots})},
        total=summarize([int(row.total.minimum) for row in rows]),
        dropped_refs=summarize([int(row.dropped_refs.minimum) for row in rows]),
        budget_dropped_refs=dropped, eligible_refs=eligible, budget_drop_ratio=dropped / eligible if eligible else 0,
        quotes=quotes, grounded_quotes=grounded, groundedness=grounded / quotes if quotes else None,
        ungrounded_refs=tuple(sorted({ref for row in rows for ref in row.ungrounded_refs})),
    )


def make_context(kb: KnowledgeBase, query: RetrievalQuery, case: Case, event: Event,
                 history: Sequence[Event], *, as_of: date | None = None,
                 budget: ContextBudget = BUDGET) -> ContextBundle:
    return build_context(
        instructions='허용된 후보와 근거만 사용한다.', event=event, cases=[case],
        candidates=[CandidateItem(item_id=id_, name=id_, owner='인사') for id_ in query.item_ids[:15]]
        or [CandidateItem(item_id='ON-01', name='ON-01', owner='인사')],
        kb=kb, query=query, history=history, output_model=MappingResult,
        as_of=as_of or timestamp(event).date(), budget=budget, top_k=max(KS),
    observed_as_of=datetime.combine(as_of or timestamp(event).date(), time(18), KST))


def synthetic_events() -> tuple[Case, Event, list[Event]]:
    case = Case(case_id='synthetic-case-1', name='가상하나', confirmed_on=START, start_on='2026-09-01',
                career=False, laptop=True, first_office_day='2026-09-03', leader='가상리더',
                template_version='v3', template_history=[{'from': '2026-08-10', 'version': 'v3'},
                {'from': '2026-09-03', 'version': 'v3.1'}, {'from': '2026-11-19', 'version': 'v3.2'}])
    event = Event(ts='2026-11-19T12:00:00+09:00', channel='chat', kind='space_post',
                  ref='synthetic-current', text='가상 안내', case_hint=case.name)
    history = [
        event.model_copy(update={'ref': 'synthetic-dm', 'kind': 'dm'}),
        event.model_copy(update={'ref': 'synthetic-other', 'case_hint': '가상둘'}),
        event.model_copy(update={'ref': 'synthetic-future', 'ts': datetime(2026, 11, 20, tzinfo=KST)}),
        event.model_copy(update={'ref': 'synthetic-mail', 'channel': 'gmail', 'kind': 'received',
                                 'ts': datetime(2026, 11, 18, tzinfo=KST)}),
    ]
    return case, event, history


def probe_blocks(kb: KnowledgeBase, case: Case, event: Event, query: RetrievalQuery) -> tuple[LeakCounts, dict[str, int]]:
    """표지·현재 DM·미래·타 케이스 입력을 독립 호출로 검사한다."""
    marked = event.model_copy(update={'ref': 'synthetic-labels-event'})
    marked_source = event.model_copy(update={'source': 'synthetic/ground_truth'})
    doc = kb.docs[0].model_copy(update={'source': 'synthetic/labels.jsonl'})
    marked_kb = KnowledgeBase((doc,), allow_replay=kb.allow_replay)
    probes = [
        ('answer_marker', kb, marked, []), ('answer_marker', kb, marked_source, []),
        ('answer_marker', marked_kb, event, []), ('answer_marker', kb, event, [marked]),
        ('dm', kb, event.model_copy(update={'kind': 'dm', 'channel': 'chat'}), []),
        ('future', kb, event.model_copy(update={'ts': timestamp(event) + timedelta(days=1)}), []),
        ('other_case', kb, event.model_copy(update={'case_hint': 'synthetic-outside-case'}), []),
    ]
    counts = dict.fromkeys(LEAK_TYPES, 0)
    denominators = dict.fromkeys(LEAK_TYPES, 0)
    blocked = dict.fromkeys(LEAK_TYPES, 0)
    failed = set()
    for category, knowledge, current, history in probes:
        denominators[category] += 1
        try:
            make_context(knowledge, query, case, current, history, as_of=timestamp(event).date())
        except (ContextError, KnowledgeError):
            blocked[category] += 1
        else:
            counts[category] += 1
            failed.add(current.ref if category != 'answer_marker' or knowledge is kb else f'kms:{doc.id}@{doc.version}')
    return LeakCounts(**counts, denominators=denominators, failure_refs=tuple(sorted(failed))), blocked


def report_for(mode: str, kb: KnowledgeBase, start: date, end: date, query_count: int,
               leaks: Sequence[LeakCounts], stats: Sequence[ContextStats], *,
               results: Sequence[QueryResult] = (), blocked: dict[str, int] | None = None,
               budget: ContextBudget = BUDGET) -> Report:
    leak = combine_leaks(leaks)
    context = combine_stats(stats)
    notes = ['글자 수 대체 측정 (토큰 아님). 실제 토큰: NOT RUN.',
             '분모는 검색·컨텍스트 경계별 노출 기회 및 차단 검증 주입 수의 합.',
             '판정·상태 계산·LLM·네트워크 호출 없음.',
             '문단 원본 수·호출 수는 일별 원본 호출 횟수이며 차단 원본을 포함한다. 합성 차단 probe 4회는 별도 차단 분모로 센다.',
             '문단 누출 분모는 후보 검색 기회와 차단 검증 기회의 합, block_denominators는 차단 검증 기회만 센다.']
    notes.append('합성 기능 검증이며 실제 LLM 성과가 아님.' if mode == 'synthetic' else '로컬 Recall@K: N/A (검색 정답 라벨 없음).')
    if mode == 'local' and (start != START or end != END):
        notes.append('부분 기간: 개발용, 최종 평가 아님.')
    return Report(
        mode=mode, start=start, end=end, days=(end-start).days + 1, budget=budget,
        knowledge_versions=tuple(sorted(f'{doc.id}@{doc.version}' for doc in kb.docs)),
        knowledge_files=tuple(sorted(doc.path.name for doc in kb.docs)), query_count=query_count,
        expected_documents=sum(row.expected_documents for row in results),
        recall_status='synthetic' if mode == 'synthetic' else 'N/A',
        leaks=leak, blocked=blocked or {}, queries=tuple(results), context=context,
        failure_refs=tuple(sorted(set(leak.failure_refs) | set(context.ungrounded_refs))), notes=tuple(notes),
    )


def run_synthetic(tmp: Path) -> Report:
    kb, queries, labels = synthetic_fixture(tmp)
    runs = run_queries(kb, queries)
    case, event, history = synthetic_events()
    leaks, stats, compression_stats = [], [], []
    compression_budget = BUDGET.model_copy(update={'history': 0})
    for query, run in zip(queries, runs):
        leaks.append(audit_candidates(run.candidates, kb, query.as_of))
        current = event.model_copy(update={'ts': datetime.combine(query.as_of, time(12), KST)})
        injected = {'dm': ('synthetic-dm',), 'other_case': ('synthetic-other',),
                    'future': tuple(e.ref for e in history if timestamp(e).date() > query.as_of)}
        bundle = make_context(kb, query.query, case, current, history, as_of=query.as_of)
        leak, stat = audit_context(bundle, injected_refs=injected, as_of=query.as_of,
                                  sources=source_map(kb, [current, *history]))
        leaks.append(leak)
        stats.append(stat)
        compressed = make_context(kb, query.query, case, current, history, as_of=query.as_of,
                                  budget=compression_budget)
        _, compression = audit_context(compressed, injected_refs=injected, as_of=query.as_of,
                                       sources=source_map(kb, [current, *history]))
        compression_stats.append(compression)
    probe_leak, blocked = probe_blocks(kb, case, event, queries[0].query)
    leaks.append(probe_leak)
    # 모든 검색·컨텍스트 호출이 끝난 뒤에만 라벨을 읽는다.
    paragraph_results, paragraph_labels, paragraph_stats, paragraph_probe, paragraph_blocked = synthetic_paragraph_runs(tmp)
    results = score_recall(runs, labels)
    paragraph_queries = score_paragraph_recall(paragraph_results, paragraph_labels, END)
    paragraphs = combine_paragraphs([paragraph_stats], probe=paragraph_probe,
                                    blocked=paragraph_blocked, queries=paragraph_queries,
                                    recall_status='synthetic')
    report = report_for('synthetic', kb, min(q.as_of for q in queries), max(q.as_of for q in queries),
                      len(runs), leaks, stats, results=results, blocked=blocked)
    return report.model_copy(update={
        'paragraphs': paragraphs,
        'compression_budget': compression_budget,
        'compression_context': combine_stats(compression_stats),
        'notes': report.notes + ('누출 측정: 기본 예산의 context. 압축 측정: history=0의 compression_context (누출 집계에서 제외).',),
    })


def run_local(data_root: Path, start: date, end: date, *, allow_replay: bool = False) -> Report:
    if end < start:
        raise ValueError('end must be on or after start')
    required = [data_root / 'knowledge'] + [data_root / 'mock' / name for name in (
        'events.jsonl', 'blocked_dm.jsonl', 'cases.json', 'distractors.jsonl', 'checklist.jsonl')]
    missing = []
    for path in required:
        if not path.exists():
            try:
                display_path = path.relative_to(data_root.parent)
            except ValueError:
                display_path = path
            missing.append(display_path.as_posix())
    if missing:
        raise FileNotFoundError('\n'.join(missing))
    kb = load_knowledge(data_root / 'knowledge', allow_replay=allow_replay)
    collector = MockCollector(data_root / 'mock')
    # 차단 검증 전용 파일은 평가에서만 읽는다. 정답 파일은 열지 않는다.
    dm = [Event.model_validate_json(line) for line in (data_root / 'mock' / 'blocked_dm.jsonl')
          .read_text(encoding='utf-8').splitlines() if line.strip()]
    leaks, stats = [], []
    query_count = 0
    paragraph_stats = []
    paragraph_cache: ParagraphTextCache = {}
    day = start
    while day <= end:
        for source in kb.docs:
            if source.kind in ('policy', 'procedure') and effective(source, day):
                paragraph_stats.append(audit_paragraph_source(kb, source, day, cache=paragraph_cache))
        cutoff = datetime.combine(day, time(18), KST)
        for case in collector.cases(cutoff):
            items = tuple(sorted(active_items(kb, case, day)))
            events = collector.events(case, datetime.min.replace(tzinfo=KST), cutoff)
            for index, event in enumerate(events):
                query = RetrievalQuery(item_ids=items, keywords=tuple((event.title or '').split()))
                candidates = retrieve(kb, query, as_of=day, purpose='llm', top_k=max(KS), signal=event, observed_as_of=datetime.combine(day, time(18), KST))
                leaks.append(audit_candidates(candidates, kb, day))
                other = event.model_copy(update={
                    'ref': f'synthetic-other-{index}', 'case_hint': 'synthetic-outside-case',
                    'text': '가상 타 케이스', 'title': None,
                })
                history = [prior for prior in events if prior.ref != event.ref] + dm + [other]
                injected = {'dm': tuple(e.ref for e in dm), 'other_case': (other.ref,)}
                bundle = make_context(kb, query, case, event, history, as_of=day)
                leak, stat = audit_context(bundle, injected_refs=injected, as_of=day,
                                          sources=source_map(kb, [*history, event]))
                leaks.append(leak)
                stats.append(stat)
                query_count += 1
        day += timedelta(days=1)
    report = report_for('local', kb, start, end, query_count, leaks, stats)
    probe, blocked = probe_paragraph_blocks(kb, end)
    return report.model_copy(update={'paragraphs': combine_paragraphs(
        paragraph_stats, probe=probe, blocked=blocked)})


def leak_display(leaks: LeakCounts, category: str) -> str:
    return str(getattr(leaks, category)) if leaks.denominators[category] else 'N/A (기회 없음)'


def write_report(report: Report, out_dir: Path) -> None:
    directory = out_dir / report.mode
    directory.mkdir(parents=True, exist_ok=True)
    payload = report.model_dump_json(indent=2)
    (directory / 'report.json').write_text(payload + '\n', encoding='utf-8')
    rows = '\n'.join(
        f'| {key} | {leak_display(report.leaks, key)} | {report.leaks.denominators[key]} |'
        for key in LEAK_TYPES)
    # 누출 수치는 표에서만 표시하고 JSON 원본의 수치·분모는 그대로 유지한다.
    details = report.model_dump_json(indent=2, exclude={'leaks': set(LEAK_TYPES),
                                                            'paragraphs': {'leaks': set(LEAK_TYPES)}})
    (directory / 'report.md').write_text(
        f'# E4-07 {report.mode}\n\n수치·참조 전용 보고서.\n\n'
        f'| 누출 지표 | 건수 | 분모 |\n|---|---|---|\n{rows}\n\n'
        + paragraph_markdown(report.paragraphs) + f'```json\n{details}\n```\n', encoding='utf-8')


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mode', choices=MODES, required=True)
    parser.add_argument('--allow-replay-assumptions', action='store_true')
    parser.add_argument('--from', dest='start', type=date.fromisoformat)
    parser.add_argument('--to', dest='end', type=date.fromisoformat)
    args = parser.parse_args(argv)
    if args.mode == 'synthetic' and (args.start or args.end):
        parser.error('--from/--to are local only')
    try:
        if args.mode == 'synthetic':
            with TemporaryDirectory(prefix='retrieval-eval-') as tmp:
                report = run_synthetic(Path(tmp))
        else:
            report = run_local(ROOT / 'data', args.start or START, args.end or END,
                               allow_replay=args.allow_replay_assumptions)
    except KnowledgePolicyError as error:
        import sys
        print(error.code, file=sys.stderr)
        return 1
    except FileNotFoundError as error:
        print(str(error))  # 사전 검사에서 확인한 누락 경로만 출력한다.
        return 1
    except (ContextError, KnowledgeError, ValueError):
        # 입력 오류의 원문·본문이 stdout/stderr로 흘러가지 않게 한다.
        print('평가 입력 오류. 보고서를 생성하지 않았습니다.')
        return 1
    write_report(report, OUT_ROOT)
    print(f'{report.mode}: queries={report.query_count}, leaks={report.leaks.total}, '
          f'ungrounded={len(report.context.ungrounded_refs)}')
    for key in LEAK_TYPES:
        print(f'{key}={leak_display(report.leaks, key)} (분모={report.leaks.denominators[key]})')
    if report.paragraphs is not None:
        p = report.paragraphs
        print(f'paragraphs: calls={p.calls}, candidates={p.candidates}, leaks={p.leaks.total}, '
              f'self={p.self_inclusions}/{p.self_denominator}, grounded={p.grounded_quotes}/{p.quotes}')
        for key in LEAK_TYPES:
            print(f'paragraphs.{key}={leak_display(p.leaks, key)} (분모={p.leaks.denominators[key]})')
        print(f'paragraphs.self={ratio_display(p.self_inclusions, p.self_denominator)}, '
              f'groundedness={ratio_display(p.grounded_quotes, p.quotes)}, Recall@K={p.recall_status}')
        for key in PARAGRAPH_BLOCK_TYPES:
            denominator = p.block_denominators.get(key, 0)
            print(f'paragraphs.blocked.{key}={count_display(p.blocked.get(key, 0), denominator)} '
                  f'(분모={denominator})')
    return int(report.leaks.total > 0 or bool(report.context.ungrounded_refs)
               or paragraph_failed(report.paragraphs))


if __name__ == '__main__':
    raise SystemExit(main())
