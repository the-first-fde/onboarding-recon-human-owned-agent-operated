"""E8-03: 신호 연결·양식 차이·영향·소급 대상을 순수 함수로 판정한다."""
from __future__ import annotations

import logging
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from datetime import date, datetime
from difflib import SequenceMatcher
from functools import lru_cache
from typing import Literal

from recon.item_ids import ITEM_ID_EXTRACT, item_id_sort_key
from recon.answer_markers import DOC_ANSWER_MARKERS as ANSWER_MARKERS, has_doc_answer_marker  # noqa: F401
from recon.deadlines import applies
from recon.drafter import TITLE_FIELD, row_cells, template_sections
from recon.judge import KST
from recon.knowledge import (
    CHECKLIST_DOC_ID, KnowledgeBase, KnowledgeDoc, KnowledgeError,
    active_items, is_retroactive,
)
from recon.models import Case, Event
from recon.mapper import redact
from recon.output import normalize_text
from recon.retriever import KIND_PRIORITY

SIGNAL_CHANNEL_KINDS = frozenset({("gmail", "received"), ("chat", "space_post")})
SIGNAL_KNOWLEDGE_KINDS = frozenset({"policy", "procedure"})
_ITEM_ROW = re.compile(rf"^\| ({ITEM_ID_EXTRACT.pattern}) \|")
Judgement = Literal["확정", "확인 필요"]
Operation = Literal["add", "modify", "remove"]
RetroStatus = Literal["반영됨", "남음", "확인 필요"]
RELEVANCE_MIN_HITS = 6
PRECOMMIT_MIN_HITS = 5
PRECOMMIT_MARGIN = 2
ITEM_METADATA_MISSING_REASON = '대상 항목 메타데이터 없음 — 후보'
COMMON_GRAM_ROW_RATIO = 0.1
DIFF_AMBIGUOUS_REASON = '관련 원본이 둘 이상'
_LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class SignalLink:
    event: Event
    knowledge: KnowledgeDoc | None
    judgement: Judgement
    reason: str | None
    evidence_refs: tuple[str, ...]


@dataclass(frozen=True)
class TemplateChange:
    item_id: str
    op: Operation
    old_version: str
    new_version: str
    evidence_refs: tuple[str, ...]


@dataclass(frozen=True)
class DiffImpact:
    change: TemplateChange
    source: KnowledgeDoc
    hits: int
    judgement: Judgement
    reason: str | None
    section: str | None
    keywords: tuple[str, ...]


def _trigrams(text: str) -> set[str]:
    text = unicodedata.normalize('NFC', text)
    compact = re.sub(r'[^가-힣A-Za-z0-9]', '', text)
    return {compact[index:index + 3] for index in range(len(compact) - 2)}


def _source_relevance(old: str, new: str, source_body: str) -> int:
    """변경 구간의 문자 3-gram과 원본의 공유 수를 센다."""
    return len(_changed_grams(old, new) & _trigrams(source_body))


def _changed_grams(old: str, new: str) -> set[str]:
    old, new = (unicodedata.normalize('NFC', text) for text in (old, new))
    changed = []
    for tag, i, j, k, l in SequenceMatcher(None, old, new, autojunk=False).get_opcodes():
        if tag != 'equal':
            changed.extend((old[i:j], new[k:l]))
    return _trigrams(' '.join(changed))


@lru_cache(maxsize=128)
def _common_grams(template: KnowledgeDoc) -> frozenset[str]:
    # Frozen documents include body content in their hash, isolating revised snapshots.
    headers, rows = set(), []
    for line in template.body.splitlines():
        if _ITEM_ROW.match(line):
            rows.append(_trigrams(redact(line)))
        elif line.lstrip().startswith('|'):
            headers.update(_trigrams(redact(line)))
    counts = Counter(gram for grams in rows for gram in grams)
    return frozenset(headers | {gram for gram, count in counts.items()
                                if count / len(rows) >= COMMON_GRAM_ROW_RATIO})


def template_source_relevance(old: str, new: str, source_body: str,
                              baseline: KnowledgeDoc) -> int:
    """제안·반영 확인의 가림 및 직전 양식 공통 문구 제외를 공유한다."""
    old, new, source_body = (redact(text) for text in (old, new, source_body))
    return len((_changed_grams(old, new) & _trigrams(source_body)) - _common_grams(baseline))


@dataclass(frozen=True)
class ImpactCandidate:
    source_doc_id: str
    source_version: str
    target_doc_id: str
    item_id: str | None
    section: str | None
    op: Operation
    origin: Literal["template_diff", "candidate"]
    evidence_refs: tuple[str, ...]


@dataclass(frozen=True)
class Impact:
    candidate: ImpactCandidate
    knowledge: KnowledgeDoc
    judgement: Judgement
    reason: str | None
    evidence_refs: tuple[str, ...]


@dataclass(frozen=True)
class RetroJudgement:
    case_id: str
    name: str
    item_id: str | None
    due: date | None
    status: RetroStatus
    reason: str | None
    evidence_refs: tuple[str, ...]


def _day(as_of: datetime) -> date:
    if as_of.tzinfo is None or as_of.utcoffset() is None:
        raise ValueError("as_of must be timezone-aware")
    return as_of.astimezone(KST).date()


def _timestamp(event: Event) -> datetime:
    # 기존 수집기·검색기와 같이 시간대 없는 입력 이벤트는 KST로 해석한다.
    return event.ts.replace(tzinfo=KST) if event.ts.utcoffset() is None else event.ts


def _ref(doc: KnowledgeDoc) -> str:
    return f"kms:{doc.id}@{doc.version}"


def _refs(*groups: Sequence[str]) -> tuple[str, ...]:
    return tuple(sorted({ref for group in groups for ref in group if ref}))


def _effective(doc: KnowledgeDoc, day: date) -> bool:
    return doc.effective_from <= day and (doc.effective_to is None or day < doc.effective_to)


def _signal_events(events: Sequence[Event], as_of: datetime) -> tuple[Event, ...]:
    unique = {}
    for event in events:
        if (event.channel, event.kind) in SIGNAL_CHANNEL_KINDS and _timestamp(event) <= as_of:
            unique.setdefault(event.ref, event)
    return tuple(sorted(unique.values(), key=lambda e: (_timestamp(e), e.ref)))


def detect_signals(events: Sequence[Event], kb: KnowledgeBase,
                   as_of: datetime) -> tuple[SignalLink, ...]:
    """공지 채널과 지식 적용일을 연결하며 다대일·일대다 연결은 보류한다."""
    kb = kb.observable(as_of)
    day = _day(as_of)
    versions = [doc for doc in kb.docs if doc.kind in SIGNAL_KNOWLEDGE_KINDS
                and doc.effective_from <= day]
    matches = []
    for event in _signal_events(events, as_of):
        docs = [doc for doc in versions if doc.effective_from == _timestamp(event).astimezone(KST).date()]
        if docs:
            matches.append((event, docs))
    counts = Counter(_ref(doc) for _, docs in matches for doc in docs)
    links = []
    for event, docs in matches:
        ambiguous = len(docs) > 1 or any(counts[_ref(doc)] > 1 for doc in docs)
        links.append(SignalLink(
            event, None if ambiguous else docs[0], "확인 필요" if ambiguous else "확정",
            "신호 후보 또는 연결 지식 판이 둘 이상" if ambiguous else None,
            _refs((event.ref,), tuple(_ref(doc) for doc in docs)),
        ))
    return tuple(links)


def _rows(doc: KnowledgeDoc) -> dict[str, str]:
    return {match[1]: line.rstrip("\r\n") for line in doc.body.splitlines(keepends=True)
            if (match := _ITEM_ROW.match(line))}


def precommit_confirmed(op: str, item_id: str | None, quote: str | None,
                       source: KnowledgeDoc, template: KnowledgeDoc) -> bool:
    """원본 인용과 제안 당시 행의 관련성으로 수정·삭제 후보를 검증한다."""
    if op not in {'modify', 'remove'} or not quote or not quote.strip():
        return False
    if source.effective_from <= template.effective_from:
        return False
    if quote not in redact(source.body):
        return False
    rows = _rows(template)
    if item_id not in rows:
        return False
    hits = {item: template_source_relevance('', row, source.body, template)
            for item, row in rows.items()}
    target_hits = hits[item_id]
    runner_up = max((score for item, score in hits.items() if item != item_id), default=0)
    return (target_hits >= PRECOMMIT_MIN_HITS and target_hits > runner_up
            and target_hits - runner_up >= PRECOMMIT_MARGIN)


def unlinked_knowledge(kb: KnowledgeBase, links: Sequence[SignalLink],
                       as_of: datetime, since: date | None = None) -> tuple[KnowledgeDoc, ...]:
    """지정한 적용일 창의 공개 지식 중 확정·모호 이벤트 후보에 없는 판을 고른다."""
    kb = kb.observable(as_of)
    day = _day(as_of)
    start = since if since is not None else day
    linked_refs = {ref for link in links for ref in link.evidence_refs}
    linked_refs.update(_ref(link.knowledge) for link in links if link.knowledge is not None)
    selected = []
    for doc in kb.docs:
        if (doc.kind not in SIGNAL_KNOWLEDGE_KINDS or doc.access_scope != "llm_allowed"
                or not start <= max(doc.effective_from, doc.observed_at.astimezone(KST).date()) <= day or not _effective(doc, day)
                or _ref(doc) in linked_refs):
            continue
        values = (doc.id, doc.source, str(doc.path), doc.body)
        if has_doc_answer_marker(*values):
            continue
        selected.append(doc)
    return tuple(sorted(selected, key=lambda doc: (doc.id, doc.version)))


def template_changes(kb: KnowledgeBase, as_of: datetime) -> tuple[TemplateChange, ...]:
    """현재 유효 양식과 직전 양식의 항목 집합 및 표 행 바이트를 비교한다."""
    kb = kb.observable(as_of)
    day = _day(as_of)
    try:
        current = kb.effective(CHECKLIST_DOC_ID, day)
        previous = [doc for doc in kb.get(CHECKLIST_DOC_ID)
                    if doc.effective_from < current.effective_from]
    except (KnowledgeError, KeyError):
        return ()
    if not previous:
        return ()
    old = max(previous, key=lambda doc: doc.effective_from)
    return _pair_changes(old, current)


def _pair_changes(old: KnowledgeDoc, current: KnowledgeDoc) -> tuple[TemplateChange, ...]:
    old_items, new_items = set(old.item_ids), set(current.item_ids)
    old_rows, new_rows = _rows(old), _rows(current)
    changes = []
    for item in sorted(old_items | new_items, key=item_id_sort_key):
        if item not in old_items:
            op = "add"
        elif item not in new_items:
            op = "remove"
        elif item in old_rows and item in new_rows and old_rows[item] != new_rows[item]:
            op = "modify"
        else:
            continue
        changes.append(TemplateChange(item, op, old.version, current.version,
                                      _refs((_ref(old), _ref(current)))))
    return tuple(changes)


def _diff_keywords(old: KnowledgeDoc, new: KnowledgeDoc, item: str,
                   source: KnowledgeDoc, section: str | None) -> tuple[str, ...]:
    title = (row_cells(new, item) or {}).get(TITLE_FIELD, '')
    peers = [normalize_text((row_cells(new, other) or {}).get(TITLE_FIELD, ''))
             for name, items in template_sections(new) if name == section
             for other in items if other != item and other not in old.item_ids]
    words = list(dict.fromkeys(word for word in re.split(r'[\s:·,()「」]+', title)
                               if 2 <= len(word) <= 12 and word == normalize_text(word)
                               and not any(word in peer for peer in peers)))
    source_grams = _trigrams(source.body)
    words.sort(key=lambda word: not bool(_trigrams(word) & source_grams))
    return tuple(words[:3])


def template_diff_impacts(kb: KnowledgeBase, as_of: datetime) -> tuple[DiffImpact, ...]:
    """관측한 연속 양식 판 차이를 적용일 창의 공개 원본과 대조한다."""
    kb = kb.observable(as_of)
    day = _day(as_of)
    try:
        versions = [doc for doc in kb.get(CHECKLIST_DOC_ID) if doc.effective_from <= day]
    except (KnowledgeError, KeyError):
        return ()
    sources = [doc for doc in kb.docs
               if doc.id != CHECKLIST_DOC_ID and doc.kind in SIGNAL_KNOWLEDGE_KINDS
               and doc.access_scope == 'llm_allowed'
               and doc.effective_from <= day
               and not has_doc_answer_marker(doc.id, doc.source, str(doc.path), doc.body)]
    impacts = []
    for old, new in zip(versions, versions[1:]):
        try:
            old = kb.version(old.id, old.version, day)
            new = kb.version(new.id, new.version, day)
            impacts.extend(_pair_impacts(old, new, sources))
        except KnowledgeError:
            _LOG.warning('template_diff_unavailable template=%s@%s..%s', old.id, old.version, new.version)
    return tuple(impacts)


def _pair_impacts(old: KnowledgeDoc, new: KnowledgeDoc,
                  sources: Sequence[KnowledgeDoc]) -> Iterator[DiffImpact]:
    old_rows, new_rows = _rows(old), _rows(new)
    for change in _pair_changes(old, new):
        ranked = [(template_source_relevance(old_rows.get(change.item_id, ''),
                                             new_rows.get(change.item_id, ''), source.body, old), source)
                  for source in sources
                  if old.effective_from < source.effective_from <= new.effective_from
                  and _effective(source, new.effective_from)]
        ranked = sorted((pair for pair in ranked if pair[0] >= RELEVANCE_MIN_HITS),
                        key=lambda pair: (-pair[0], pair[1].id, pair[1].version))
        if ranked:
            yield _diff_impact(change, old, new, ranked)


def _diff_impact(change: TemplateChange, old: KnowledgeDoc, new: KnowledgeDoc,
                 ranked: Sequence[tuple[int, KnowledgeDoc]]) -> DiffImpact:
    hits, source = ranked[0]
    section = next((name for name, items in template_sections(new)
                    if change.item_id in items), None) if change.op == 'add' else None
    keywords = _diff_keywords(old, new, change.item_id, source, section) if change.op == 'add' else ()
    reasons = []
    if len(ranked) > 1:
        reasons.append(DIFF_AMBIGUOUS_REASON)
    if change.op == 'add' and not keywords:
        reasons.append('새 항목의 고유 핵심어 없음')
    return DiffImpact(change, source, hits, '확인 필요' if reasons else '확정',
                      ' · '.join(reasons) or None, section, keywords)


def _target(candidate: ImpactCandidate) -> tuple[str, str, str, str]:
    return (candidate.target_doc_id, candidate.item_id or "", candidate.section or "", candidate.op)


def _candidate_key(candidate: ImpactCandidate) -> tuple:
    return (_target(candidate), candidate.source_doc_id, candidate.source_version,
            candidate.origin != "template_diff", candidate.evidence_refs)


def _judge_group(group: list[tuple[ImpactCandidate, KnowledgeDoc]],
                 changes: tuple[TemplateChange, ...]) -> Impact:
    ranked = sorted(group, key=lambda pair: (
        KIND_PRIORITY.index(pair[1].kind), _candidate_key(pair[0])))
    candidate, doc = ranked[0]
    # 중복 후보는 충돌이 아니다. 같은 최상위 kind의 서로 다른 근거 판만 센다.
    peers = {_ref(source) for _, source in ranked if source.kind == doc.kind}
    refs = _refs(*(c.evidence_refs + (_ref(source),) for c, source in ranked
                   if source.kind == doc.kind))
    if len(peers) > 1:
        return Impact(candidate, doc, "확인 필요", "같은 kind 충돌: 유효 근거 판이 둘 이상", refs)
    if candidate.origin == "template_diff":
        confirmed = doc.id == CHECKLIST_DOC_ID and any(
            (change.item_id, change.op, change.new_version)
            == (candidate.item_id, candidate.op, doc.version) for change in changes)
        reason = None if confirmed else "양식 판 차이와 항목 ID·op·근거 판 불일치 — 후보"
    else:
        confirmed = candidate.item_id in doc.item_ids
        reason = None if confirmed else ITEM_METADATA_MISSING_REASON
    return Impact(candidate, doc, "확정" if confirmed else "확인 필요", reason, refs)


def judge_impacts(candidates: Sequence[ImpactCandidate], kb: KnowledgeBase,
                  as_of: datetime) -> tuple[Impact, ...]:
    """유효 KMS 근거를 대상별로 모아 kind 우선순위와 메타데이터로 판정한다."""
    kb = kb.observable(as_of)
    day = _day(as_of)
    changes = template_changes(kb, as_of)
    groups = defaultdict(list)
    for candidate in sorted(candidates, key=_candidate_key):
        try:
            doc = kb.version(candidate.source_doc_id, candidate.source_version, day)
        except KnowledgeError:
            continue
        if _effective(doc, day):
            groups[_target(candidate)].append((candidate, doc))
    return tuple(_judge_group(groups[key], changes) for key in sorted(groups))


def onboarding_started(case: Case) -> date:
    """양식 첫 이력 시작일을 쓰고, 이력이 없으면 입사일로 대체한다."""
    return min((date.fromisoformat(entry["from"]) for entry in case.template_history),
               default=case.start_on)


def _retro_state(item: str | None, rule: dict | None, case: Case,
                 kb: KnowledgeBase, day: date,
                 ) -> tuple[str | None, date | None, RetroStatus, str | None]:
    if item is None:
        return None, None, "확인 필요", "반영 전 새 항목: 항목 ID 미확정"
    try:
        active = active_items(kb, case, day)
    except KnowledgeError:
        return None, None, "확인 필요", "케이스 양식 지식 판 없음 또는 이력 적용일 불일치"
    if item not in active:
        if rule is not None and rule.get("retro_due") is not None:
            due = rule["retro_due"]
            return item, date.fromisoformat(due) if isinstance(due, str) else due, "남음", None
        return None, None, "확인 필요", "케이스 활성 항목에 아직 없음"
    if rule is None:
        return item, None, "확인 필요", "규칙 없음: 적용 범위와 소급 기한 확인 필요"
    due = rule.get("retro_due")
    try:
        retroactive = is_retroactive(kb, case, item, day)
    except KnowledgeError:
        reason = "첫 양식 지식 판 없음: 소급 여부 확인 필요"
    else:
        reason = None if retroactive else "첫 양식부터 존재한 항목: 소급 여부 확인 필요"
    if reason is not None:
        if due is None:
            reason = "소급 기한 retro_due 없음"
        return item, None, "확인 필요", reason
    return item, date.fromisoformat(due) if isinstance(due, str) else due, "반영됨", None


def retro_targets(impact: Impact, cases: Sequence[Case], rules: dict,
                  kb: KnowledgeBase, as_of: datetime) -> tuple[RetroJudgement, ...]:
    """Collector가 전달한 진행 중 케이스 중 변경 전 시작한 적용 대상만 판정한다."""
    kb = kb.observable(as_of)
    day = _day(as_of)
    from recon.knowledge import is_observable
    if (impact.candidate.op != "add" or not _effective(impact.knowledge, day)
            or not is_observable(impact.knowledge, as_of, allow_replay=kb.allow_replay)):
        return ()
    item = impact.candidate.item_id
    rule = next((r for r in rules.get("items", ()) if r["id"] == item), None)
    results = []
    for case in sorted(cases, key=lambda c: (c.case_id, c.model_dump_json())):
        if onboarding_started(case) >= impact.knowledge.effective_from:
            continue
        unknown_condition = False
        try:
            if rule is not None and not applies(rule.get("condition"), case):
                continue
        except ValueError:
            unknown_condition = True
        item_id, due, status, reason = _retro_state(
            item, None if unknown_condition else rule, case, kb, day)
        if unknown_condition:
            due, status, reason = None, "확인 필요", "알 수 없는 condition: 적용 범위 확인 필요"
        refs = _refs(impact.evidence_refs, (_ref(impact.knowledge),
                     f"cases:{case.case_id}#template_history", f"cases:{case.case_id}#start_on"),
                     (f"rules/evidence_rules.yaml#{item}",) if rule is not None else ())
        results.append(RetroJudgement(case.case_id, case.name, item_id, due, status, reason, refs))
    return tuple(results)
