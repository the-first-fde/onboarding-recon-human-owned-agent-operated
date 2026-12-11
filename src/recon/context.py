"""E4-06: LLM 호출 없이 S1~S6 입력과 출처를 결정론적으로 조립한다."""
from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime, timedelta, timezone
import json
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from recon.item_ids import is_item_id, item_id_sort_key
from recon.answer_markers import has_event_answer_marker
from recon.knowledge import KnowledgeBase
from recon.mapper import redact
from recon.models import Case, Event
from recon.retriever import QUOTE_MAX, RetrievalQuery, retrieve

SLOT_ORDER: tuple[str, ...] = ("S1", "S2", "S3", "S4", "S5", "S6")
MAX_CANDIDATES: int = 15
_KNOWLEDGE_OMITTED = "후보 없음(예산 초과로 생략)"
_KST = timezone(timedelta(hours=9))
_NAMES = dict(zip(SLOT_ORDER, ("지시", "후보", "지식", "선행 증거", "현재 문장", "출력 스키마")))


class ContextError(ValueError):
    """본문을 포함하지 않는 입력·격리·예산 오류."""


class CandidateItem(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    item_id: str
    name: str
    owner: str


class ContextBudget(BaseModel):
    """슬롯 본문과 전체 렌더(제목·구분자 포함)의 글자 수 상한."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    total: int = Field(default=6000, ge=0)
    knowledge: int = Field(default=1500, ge=0)
    history: int = Field(default=1000, ge=0)


class Slot(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    name: str
    text: str
    chars: int
    refs: tuple[str, ...] = ()


class ContextBundle(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    slots: tuple[Slot, ...]
    dropped_refs: tuple[str, ...]
    total_chars: int
    as_of: date

    def render(self) -> tuple[str, str]:
        """system=S1+S6, user=S2~S5. 제목과 구분자도 전체 예산에 센다."""
        return _render(self.slots)


def _render(slots: Sequence[Slot]) -> tuple[str, str]:
    sections = {s.id: f"[{s.id}: {s.name}]\n{s.text}" for s in slots}
    return ("\n\n".join(sections[id_] for id_ in ("S1", "S6")),
            "\n\n".join(sections[id_] for id_ in ("S2", "S3", "S4", "S5")))


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def _slot(id_: str, text: str, refs: tuple[str, ...] = ()) -> Slot:
    return Slot(id=id_, name=_NAMES[id_], text=text, chars=len(text), refs=refs)


def _guard_answer_markers(ref: str | None, source: str | None) -> None:
    if has_event_answer_marker(ref, source):
        raise ContextError("answer markers are forbidden")


def _timestamp(event: Event) -> datetime:
    ts = event.ts
    return (ts.replace(tzinfo=_KST) if ts.tzinfo is None else ts).astimezone(_KST)


def _redact_fields(row: dict) -> dict:
    """출처 ref는 보존하고 자유 텍스트 필드만 가린다."""
    return {key: redact(value) if isinstance(value, str) and key != "ref" else value
            for key, value in row.items()}


def _rows_slot(id_: str, rows: list[dict], *, empty: str = "") -> Slot:
    return _slot(id_, _dump(rows) if rows else empty, tuple(row["ref"] for row in rows))


def _compress(
    id_: str, rows: list[dict], limit: int, *, oldest: bool, empty: str = "",
) -> tuple[Slot, tuple[str, ...]]:
    """로컬 행 dict를 순위대로 제거한 후 직렬화한다. 입력 이벤트는 변경하지 않는다."""
    slot = _rows_slot(id_, rows, empty=empty)
    dropped = []
    while slot.chars > limit and rows:
        dropped.append(rows.pop(0 if oldest else -1)["ref"])
        slot = _rows_slot(id_, rows, empty=_KNOWLEDGE_OMITTED if id_ == "S3" else "")
    if slot.chars > limit:
        slot = _slot(id_, "")  # 고정된 빈 검색·생략 표기도 예산에 들어가지 않는 경우.
    return slot, tuple(dropped)


def _select_history(
    history: Sequence[Event], event: Event, cases: Sequence[Case],
) -> tuple[list[dict], tuple[str, ...]]:
    allowed_names = {case.name for case in cases}
    rows, dropped = [], []
    # 같은 시각·ref의 입력도 본문 직렬화를 최종 타이브레이커로 쓴다.
    ordered = sorted(history, key=lambda prior: (
        _timestamp(prior), prior.ref, prior.model_dump_json(),
    ))
    for prior in ordered:
        _guard_answer_markers(prior.ref, prior.source)
        if (prior.kind == "dm" or _timestamp(prior) > _timestamp(event)
                or prior.ref == event.ref
                or (prior.case_hint is not None and prior.case_hint not in allowed_names)):
            dropped.append(prior.ref)
            continue
        rows.append({
            "ref": prior.ref, "ts": _timestamp(prior).isoformat(),
            "channel": prior.channel, "kind": prior.kind,
            "quote": redact(prior.text or prior.title or "")[:QUOTE_MAX],
        })
    return rows, tuple(dropped)


def _knowledge_rows(
    kb: KnowledgeBase, query: RetrievalQuery, event: Event, as_of: date,
    top_k: int, observed_as_of: datetime,
) -> list[dict]:
    # 제외되는 문서도 정답 표지가 있는 입력이면 거부한다.
    for doc in kb.docs:
        _guard_answer_markers(f"{doc.id}@{doc.version}", doc.source)
    candidates = retrieve(kb, query, as_of=as_of, purpose="llm", top_k=top_k, signal=event, observed_as_of=observed_as_of)
    rows = []
    for candidate in candidates:
        _guard_answer_markers(candidate.ref, candidate.source)
        parts = [candidate.doc_id, candidate.version]
        if (candidate.ref != f"kms:{candidate.doc_id}@{candidate.version}"
                or any(not part or "@" in part or any(char.isspace() for char in part)
                       for part in parts)):
            raise ContextError("knowledge ref must use id@version")
        rows.append(_redact_fields({
            "ref": candidate.ref, "source": candidate.source, "version": candidate.version,
            "quote": redact(candidate.quote)[:QUOTE_MAX],
        }))
    return rows


def build_context(
    *, instructions: str, event: Event, cases: Sequence[Case],
    candidates: Sequence[CandidateItem], kb: KnowledgeBase, query: RetrievalQuery,
    history: Sequence[Event], output_model: type[BaseModel], as_of: date,
    budget: ContextBudget = ContextBudget(), top_k: int = 5, observed_as_of: datetime | None = None,
) -> ContextBundle:
    """권한·시점 제한 → 가림 → 행 단위 압축 → 불변 슬롯을 반환한다.

    전체 예산은 S3의 낮은 검색 순위부터, 이어 S4의 오래된 이력부터 줄인다.
    S1과 S6은 변경하지 않으며 개인정보 패턴이 있으면 입력을 거부한다.
    history는 호출자가 케이스 범위로 선별한다. case_hint 없는 이벤트는 포함된다.
    """
    if observed_as_of is None:
        raise ValueError('observed_as_of is required')
    if type(as_of) is not date:
        raise ContextError("as_of must be a date")
    if not isinstance(top_k, int) or isinstance(top_k, bool) or top_k < 1:
        raise ContextError("top_k must be a positive integer")
    _guard_answer_markers(event.ref, event.source)
    if event.kind == "dm":
        raise ContextError("current DM is forbidden")
    if _timestamp(event).date() > as_of:
        raise ContextError("current event is after as_of")
    if event.case_hint is not None and event.case_hint not in {case.name for case in cases}:
        raise ContextError("current event is outside allowed case names")
    ids = [candidate.item_id for candidate in candidates]
    if (not 1 <= len(ids) <= MAX_CANDIDATES or len(ids) != len(set(ids))
            or any(not is_item_id(id_) for id_ in ids)):
        raise ContextError("candidates must contain 1..15 unique ON-01..9999 items")
    if not isinstance(output_model, type) or not issubclass(output_model, BaseModel):
        raise ContextError("output_model must be a Pydantic model")

    knowledge_rows = _knowledge_rows(kb, query, event, as_of, top_k, observed_as_of)
    history_rows, history_filtered = _select_history(history, event, cases)
    knowledge, knowledge_dropped = _compress(
        "S3", knowledge_rows, budget.knowledge, oldest=False, empty="후보 없음")
    prior, history_dropped = _compress("S4", history_rows, budget.history, oldest=True)
    current = _redact_fields({
        "ts": _timestamp(event).isoformat(), "channel": event.channel, "kind": event.kind,
        "ref": event.ref, "actor": event.actor, "title": event.title, "text": event.text,
    })
    slots = [
        _slot("S1", instructions),
        _slot("S2", _dump({
            "cases": sorted({redact(case.name) for case in cases}),
            "items": [_redact_fields(candidate.model_dump()) for candidate in sorted(
                candidates, key=lambda candidate: item_id_sort_key(candidate.item_id))],
        })),
        knowledge, prior,
        _slot("S5", _dump(current), (event.ref,)),
        _slot("S6", _dump(output_model.model_json_schema())),
    ]
    if any(redact(slots[index].text) != slots[index].text for index in (0, 5)):
        raise ContextError("write slots contain personal data patterns")

    dropped = list(knowledge_dropped + history_filtered + history_dropped)
    for index, rows in ((2, knowledge_rows), (3, history_rows)):
        while sum(map(len, _render(slots))) > budget.total and slots[index].chars:
            if rows:
                dropped.append(rows.pop(0 if index == 3 else -1)["ref"])
                slots[index] = _rows_slot(
                    slots[index].id, rows, empty=_KNOWLEDGE_OMITTED if index == 2 else "")
                # 생략 표기에도 슬롯 예산을 적용한다.
                if not rows and slots[index].chars > (budget.knowledge if index == 2 else budget.history):
                    slots[index] = _slot(slots[index].id, "")
            else:
                slots[index] = _slot(slots[index].id, "")
    total = sum(map(len, _render(slots)))
    if total > budget.total:
        raise ContextError("fixed slots exceed total character budget")
    return ContextBundle(slots=tuple(slots), dropped_refs=tuple(sorted(set(dropped))),
                         total_chars=total, as_of=as_of)
