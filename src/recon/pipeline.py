"""하루 한 번 실행하는 진입점. 백로그: E3-06 (이종은). 출력 계약: docs/07_output_contract.md.

리플레이(eval/replay.py, E5-01 박정현)와 실제 운영(예약 실행)이 같은 함수를 부른다.
①~⑥ 단계(docs/01_architecture.md 2절)는 이 함수 안에서만 엮는다.
"""
from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
from datetime import date, datetime, timedelta, timezone
from types import MappingProxyType

from recon.item_ids import item_id_sort_key
from recon.access import AccessPolicy, ModelInputBlocked, default_access_policy
from recon.answer_markers import has_event_answer_marker
from recon.collectors import Collector, PolicyCollector, is_collectable, template_version_on
from recon.snapshot import require_collection
from recon.context import CandidateItem
from recon.deadlines import item_due
from recon.drafter import TITLE_FIELD, VERSION_SUMMARY_FIELD, row_cells
from recon.evidence import evaluate_rule
from recon.judge import KST, judge_item
from recon.knowledge import CHECKLIST_DOC_ID, KnowledgeBase, KnowledgeError, active_items, is_retroactive
from recon.mapper import Mapper, MappingOutcome, redact, should_map
from recon.models import Case, CheckState, Event, MappingResult
from recon.output import SCHEMA_VERSION, CaseStatus, EvidenceOut, ItemStatus, StatusFile
from recon.retriever import RetrievalQuery

_EVENTS_SINCE = datetime.min.replace(tzinfo=timezone(timedelta(hours=9)))
MemoKey = tuple[str, str, str, str, str, str, str, str]


def _timestamp(event: Event) -> datetime:
    return (event.ts.replace(tzinfo=KST) if event.ts.tzinfo is None else event.ts).astimezone(KST)


def _answer_marker(event: Event) -> bool:
    return has_event_answer_marker(event.ref, event.source)


@dataclass(frozen=True)
class RuleCandidates:
    items: tuple[CandidateItem, ...]
    signals: Mapping[str, frozenset[str]]

    def __iter__(self) -> Iterator[CandidateItem]:
        return iter(self.items)

    def __len__(self) -> int:
        return len(self.items)


def item_name(kb: KnowledgeBase, case: Case, item_id: str, day: date, *, fallback: str) -> str:
    """그날 케이스 양식의 항목 문구, 빈 항목의 판 요약, 규칙 제목 순으로 고른다."""
    template = kb.version(CHECKLIST_DOC_ID, template_version_on(case, day), day)
    fields = row_cells(template, item_id)
    if fields is None:
        return fallback
    if name := fields.get(TITLE_FIELD, ""):
        return name
    if summary := fields.get(VERSION_SUMMARY_FIELD, ""):
        return summary
    return fallback


def candidates_for(event: Event, case: Case, rules: dict, events: Sequence[Event],
                   as_of: datetime, *, kb: KnowledgeBase, policy: AccessPolicy | None = None) -> RuleCandidates:
    """당일 양식의 활성 항목에서 현재 ref의 후보와 signal을 함께 계산한다."""
    policy = default_access_policy() if policy is None else policy
    active = active_items(kb, case, _timestamp(event).date())
    pool = [e for e in events if is_collectable(e, policy) and not _answer_marker(e)
            and (e.case_hint is None or e.case_hint == case.name)]
    candidates, signals = [], {}
    for rule in sorted(rules["items"], key=lambda r: item_id_sort_key(r["id"])):
        if rule["id"] not in active:
            continue
        match = evaluate_rule(rule, rules["roles"], case, pool, as_of)
        selected = frozenset(hit.signal for hit in match.candidates if hit.event.ref == event.ref)
        if selected:
            candidates.append(CandidateItem(
                item_id=rule["id"], owner=rule["owner"], name=item_name(
                    kb, case, rule["id"], _timestamp(event).date(), fallback=rule["title"])))
            signals[rule["id"]] = selected
    return RuleCandidates(tuple(candidates), MappingProxyType(signals))


def run(collector: Collector, rules: dict, as_of: datetime, *,
        prev: StatusFile | None = None,
        mapper: Mapper | None = None,
        knowledge: KnowledgeBase | None = None,
        memo: dict[MemoKey, MappingOutcome] | None = None,
        holidays: frozenset[date] | set[date] | None = None,
        policy: AccessPolicy | None = None) -> StatusFile:
    """as_of 기준으로 진행 중인 모든 케이스를 판정해 status.json 한 장을 돌려준다.

    - rules  : yaml.safe_load(rules/evidence_rules.yaml) 결과
    - prev   : 전날 결과. history · days_wrong 를 이어 쌓는 데 쓴다. None 이면 첫날
    - knowledge : 매퍼 사용 시 필수. 매퍼 없이 None이면 모든 규칙과 기존 소급 기한을 쓴다
    - mapper : None 이면 LLM 을 부르지 않는다 (등급 A · H 만으로 판정)
    - memo   : 실행 내 (case_id, ref, 현재 이벤트·후보·관측 지식·history·case·policy 지문) 매핑 결과. 리플레이는 날짜 사이에 같은 dict를 전달한다
      memo는 같은 mapper 설정에서만 재사용한다.
    - holidays : 평소 기한을 앞 평일로 당길 공휴일 집합. None 이면 주말만 보정한다

    파일을 쓰지 않는다. 쓰기는 부르는 쪽이 recon.output.write_json(status_path(day)) 로 한다.
    """
    policy = default_access_policy() if policy is None else policy
    if mapper is not None and knowledge is None:
        raise ValueError("mapper requires explicit knowledge")
    if as_of.tzinfo is None or as_of.utcoffset() is None:
        raise ValueError("as_of must be timezone-aware")
    if "items" not in rules or "roles" not in rules:
        raise ValueError("rules must contain items and roles")

    collector = PolicyCollector(collector, policy)
    require_collection(collector, as_of, policy)
    knowledge = knowledge.observable(as_of) if knowledge is not None else None
    prev_items = {(c.case_id, i.item_id): i
                  for c in (prev.cases if prev else []) for i in c.items}
    memo = {} if memo is None else memo
    cases = []
    for case in collector.cases(as_of):
        events = _usable_events(collector.events(case, since=_EVENTS_SINCE, until=as_of), as_of, policy)
        checks = collector.checklist_state(case, as_of)
        mapped = (_mapped_evidence(mapper, case, rules, events, knowledge, memo, policy)
                  if mapper is not None else {})
        cases.append(_judge_case(case, rules, events, checks, as_of, prev_items, knowledge,
                                 mapped, holidays))
    return StatusFile(
        schema_version=SCHEMA_VERSION, as_of=as_of, runner="pipeline",
        rules_version=f"evidence_rules v{rules['version']} · template {rules['template']}",
        cases=cases)


def _judge_case(case: Case, rules: dict, events: list[Event],
                checks: dict[str, CheckState], as_of: datetime,
                prev_items: dict[tuple[str, str], ItemStatus],
                knowledge: KnowledgeBase | None,
                mapped: dict[str, list[EvidenceOut]],
                holidays: frozenset[date] | set[date] | None) -> CaseStatus:
    """당일 활성 규칙을 항목 ID 순으로 판정하고 계약의 요약을 붙인다."""
    today = as_of.astimezone(KST).date()
    active = active_items(knowledge, case, today) if knowledge is not None else None
    items = []
    for rule in sorted(rules["items"], key=lambda r: item_id_sort_key(r["id"])):
        if active is not None and rule["id"] not in active:
            continue
        retroactive = (knowledge is None
                       or is_retroactive(knowledge, case, rule["id"], today))
        due = item_due(rule["condition"], rule["due"], case, holidays,
                       retro_due=rule.get("retro_due") if retroactive else None)
        applicable = due is not None
        match = evaluate_rule(rule, rules["roles"], case, events, as_of) if applicable else None
        items.append(judge_item(
            rule, applies=applicable, due=due, match=match, check=checks.get(rule["id"]),
            as_of=as_of, prev=prev_items.get((case.case_id, rule["id"])),
            mapped=mapped.get(rule["id"], ())))
    return CaseStatus(
        case_id=case.case_id, name=case.name, department=case.department, start_on=case.start_on,
        template_version=template_version_on(case, today),
        summary=CaseStatus.summarize(items), items=items)


def _usable_events(events: list[Event], as_of: datetime, policy: AccessPolicy | None = None) -> list[Event]:
    """수집기 구현과 관계없이 미래 이벤트와 개인 메시지를 이중 차단한다."""
    policy = default_access_policy() if policy is None else policy
    return [event for event in events if is_collectable(event, policy) and event.ts <= as_of]


def _input_fingerprint(value) -> str:
    """Keep canonical input hashes in memo keys, never raw event or case data."""
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def _knowledge_fingerprint(kb: KnowledgeBase) -> str:
    """Conservatively hash every observable edition used by internal mapper retrieval."""
    documents = sorted(json.dumps(doc.model_dump(mode='json'),
                                  ensure_ascii=False, sort_keys=True)
                       for doc in kb.docs)
    payload = json.dumps([kb.allow_replay, documents], ensure_ascii=False)
    return hashlib.sha256(payload.encode('utf-8')).hexdigest()


def _mapped_evidence(mapper: Mapper, case: Case, rules: dict, events: Sequence[Event],
                     kb: KnowledgeBase, memo: dict[MemoKey, MappingOutcome], policy: AccessPolicy
                     ) -> dict[str, list[EvidenceOut]]:
    """이벤트 시각에 격리한 매핑 결과만 실행 메모에 보존한다."""
    pool = sorted((e for e in events if is_collectable(e, policy) and not _answer_marker(e)
                   and (e.case_hint is None or e.case_hint == case.name)
                   and should_map(e, case, mapper.general_affairs)),
                  key=lambda e: (_timestamp(e), e.ref))
    mapped: dict[str, list[EvidenceOut]] = {}
    case_key = _input_fingerprint(case.model_dump(mode='json'))
    policy_key = _input_fingerprint(sorted(policy.allowed))
    event_keys = {id(event): _input_fingerprint(event.model_dump(mode='json')) for event in pool}
    seen = set()
    for event in pool:
        if event.ref in seen:
            continue
        seen.add(event.ref)
        timestamp = _timestamp(event)
        event_kb = kb.observable(timestamp)
        selection = candidates_for(event, case, rules, events, timestamp, kb=event_kb, policy=policy)
        if not selection:
            continue
        mapper_kb = getattr(mapper, 'kb', None)
        if not isinstance(mapper_kb, KnowledgeBase):
            raise KnowledgeError('mapper_knowledge_unavailable')
        mapper_view = mapper_kb.observable(timestamp)
        candidates_key = hashlib.sha256(json.dumps(
            [item.model_dump(mode='json') for item in selection.items],
            ensure_ascii=False, sort_keys=True).encode('utf-8')).hexdigest()
        history = [e for e in pool if _timestamp(e) < timestamp]
        history_key = _input_fingerprint([
            event_keys[id(prior)] for prior in history])
        event_key = event_keys[id(event)]
        key = (case.case_id, event.ref, event_key, candidates_key,
               _knowledge_fingerprint(mapper_view), history_key, case_key, policy_key)
        if key not in memo:
            memo[key] = mapper.map(
                event, cases=[case], candidates=selection.items, history=history,
                query=RetrievalQuery(item_ids=tuple(c.item_id for c in selection)),
                as_of=timestamp.date(), policy=policy, observed_as_of=timestamp)
        outcome = memo[key]
        if (outcome.reason_code or "").startswith("model_input_blocked:"):
            raise ModelInputBlocked(outcome.reason_code.split(":", 1)[1])
        result = outcome.result
        if (outcome.status != "accepted" or result is None or result.case != case.name
                or result.confidence < MappingResult.MIN_CONFIDENCE
                or result.signal not in selection.signals.get(result.item_id, ())):
            continue
        mapped.setdefault(result.item_id, []).append(EvidenceOut(
            grade="B", role=result.signal, channel=event.channel, kind=event.kind,
            ref=event.ref, ts=timestamp, quote=redact(result.quote),
            confidence=result.confidence, title=None, actor=None, source=None))
    return mapped
