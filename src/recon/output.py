"""출력 계약 모델: status.json · manifest.json · bundle.json · score.json · freshness.json.

문서: docs/07_output_contract.md (이 파일과 문서가 다르면 문서를 먼저 고치고 같은 PR에서 맞춘다)

- 백엔드(E3 · E5)는 이 모델로 만들고 write_json 으로만 쓴다. 손으로 dict 를 만들지 않는다 (07 5절 4)
- 프론트(E7)는 schemas/*.schema.json 을 보고 읽는다. 판정은 하지 않는다 (07 1절)
- 키 이름을 바꾸거나 지우면 SCHEMA_VERSION 을 올리고 scripts/export_schemas.py 를 다시 돌린다
"""
from __future__ import annotations

import json
import re
from datetime import date, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from recon.item_ids import ITEM_ID_PATTERN, item_id_sort_key
from recon.clock import kst_date
from recon.models import Mismatch, Status

if TYPE_CHECKING:
    from recon.knowledge import KnowledgeDoc

SCHEMA_VERSION = "1.0"

# 07 4절 값 목록. 「다시 확인 후 완료」는 status 값이 아니다
OutStatus = Literal["완료", "늦게 완료", "진행 중", "지연", "예정", "해당 없음"]
OutMismatch = Literal["체크 제안", "근거 확인", "날짜 차이", "막힘 신호"]
Phase = Literal[
    "합격 확정 직후", "입사 전 D-14", "입사 전 D-7", "입사 전 D-3 ~ D-1", "첫날 오전 · 공통",
    "첫날 오후 · 팀별", "첫 주", "30일", "60일", "90일 · 수습 종료",
]
Tier = Literal["auto", "partial", "manual"]
Party = Literal["인사", "총무", "리더", "버디", "입사자", "대표"]
OUT_STATUSES: tuple[str, ...] = OutStatus.__args__  # type: ignore[attr-defined]
OUT_MISMATCHES: tuple[str, ...] = OutMismatch.__args__  # type: ignore[attr-defined]
DONE_STATUSES = {"완료", "늦게 완료"}


class _Strict(BaseModel):
    # 07 5절 2: 키를 빼지 않는다 → 기본값을 두지 않고 모든 키를 필수로 둔다. 모르는 키도 막는다
    model_config = ConfigDict(extra="forbid")


class Checkbox(_Strict):
    checked: bool
    checked_on: date | None


class EvidenceOut(_Strict):
    grade: Literal["A", "B", "H"]      # H: 사람이 체크박스로 확인 (manual 항목)
    role: Literal["start", "done", "blocker"]
    channel: Literal["gmail", "chat", "calendar", "notion", "form", "drive", "checklist"]
    kind: str
    ref: str
    ts: datetime
    title: str | None
    quote: str | None = Field(max_length=60)   # redact() 를 거친 값만
    actor: str | None
    confidence: float | None = Field(ge=0.0, le=1.0)
    source: str | None

    @model_validator(mode="after")
    def _grade_rules(self) -> "EvidenceOut":
        if (self.grade == "B") != (self.confidence is not None):
            raise ValueError("confidence 는 등급 B 에만 넣는다")
        if (self.grade == "H") != (self.channel == "checklist"):
            raise ValueError("등급 H 는 channel=checklist 와 짝이다")
        return self


class HistoryOut(_Strict):
    """상태 · 불일치 · 체크박스 중 하나라도 바뀐 날만 한 줄 (07 3절). 「다시 확인 후 완료」를 화면에 보여 주는 근거."""

    date: date
    status: OutStatus
    mismatch: list[OutMismatch]
    checked: bool


class Suggestion(_Strict):
    action: Literal["check", "ask", "fix_date", "review"]
    target: str | None
    text: str
    template: str | None


class ItemStatus(_Strict):
    item_id: str = Field(pattern=ITEM_ID_PATTERN)
    title: str
    phase: Phase
    owner: Party
    together: list[Party]
    tier: Tier
    applies: bool
    due: date | None
    status: OutStatus
    completed_on: date | None
    checkbox: Checkbox
    mismatch: list[OutMismatch]
    days_wrong: int = Field(ge=0)
    evidence: list[EvidenceOut]
    history: list[HistoryOut]
    suggestions: list[Suggestion]   # 인사 담당자에게 올릴 제안. 없으면 [] (07 8절 합의: 배열)

    @model_validator(mode="after")
    def _consistent(self) -> "ItemStatus":
        sid = self.item_id
        if not self.applies and (self.status != "해당 없음" or self.due is not None):
            raise ValueError(f"{sid}: applies=false 면 status=해당 없음 · due=null")
        if self.applies and self.status == "해당 없음":
            raise ValueError(f"{sid}: 해당 없음인데 applies=true")
        if (self.status in DONE_STATUSES) != (self.completed_on is not None):
            raise ValueError(f"{sid}: completed_on 은 완료 · 늦게 완료일 때만, 그때는 반드시")
        if self.status in DONE_STATUSES:
            done = [e for e in self.evidence if e.role == "done"]
            if not done:
                raise ValueError(f"{sid}: 완료 상태인데 done 증거가 없음 (CLAUDE.md 5)")
            if self.completed_on not in {kst_date(e.ts) for e in done}:
                # all_of 매치는 마지막 조건이 만족된 시각이 증거 시각이라, 「가장 이른 done 증거」가 아닐 수 있다 (07 3절)
                raise ValueError(f"{sid}: completed_on 은 done 증거 가운데 하나의 날짜여야 한다 (02 2절)")
            if self.due and (self.completed_on > self.due) != (self.status == "늦게 완료"):
                raise ValueError(f"{sid}: 완료일 > 기한 이면 늦게 완료, 아니면 완료 (02 2절)")
        if [e.ts for e in self.evidence] != sorted(e.ts for e in self.evidence):
            raise ValueError(f"{sid}: evidence 는 시각 순")
        days = [h.date for h in self.history]
        if days != sorted(days) or len(days) != len(set(days)):
            raise ValueError(f"{sid}: history 는 날짜 순 · 하루 한 줄")
        if self.history:
            last = self.history[-1]
            if (last.status, last.mismatch, last.checked) != (self.status, self.mismatch, self.checkbox.checked):
                raise ValueError(f"{sid}: history 마지막 줄이 지금 status · mismatch · checkbox 와 다름")
        if len(set(self.mismatch)) != len(self.mismatch):
            raise ValueError(f"{sid}: mismatch 가 겹침")
        return self


class Summary(_Strict):
    status: dict[OutStatus, int]
    mismatch: dict[OutMismatch, int]

    @model_validator(mode="after")
    def _all_keys(self) -> "Summary":
        # 07 3절: 6개 · 4개 키를 항상 다 넣는다 (0도)
        if set(self.status) != set(OUT_STATUSES) or set(self.mismatch) != set(OUT_MISMATCHES):
            raise ValueError("summary 에는 상태 6개 · 불일치 4개 키가 모두 있어야 한다")
        return self


class CaseStatus(_Strict):
    case_id: str
    name: str
    department: str | None = None
    start_on: date
    template_version: str
    summary: Summary
    items: list[ItemStatus]

    @model_validator(mode="after")
    def _summary_matches_items(self) -> "CaseStatus":
        ids = [i.item_id for i in self.items]
        if ids != sorted(ids, key=item_id_sort_key) or len(ids) != len(set(ids)):
            raise ValueError("items 는 item_id 순서, 겹치지 않게")
        for s in OUT_STATUSES:
            if self.summary.status[s] != sum(i.status == s for i in self.items):
                raise ValueError(f"summary.status[{s}] 가 items 와 다름")
        for m in OUT_MISMATCHES:
            if self.summary.mismatch[m] != sum(m in i.mismatch for i in self.items):
                raise ValueError(f"summary.mismatch[{m}] 가 items 와 다름")
        return self

    @staticmethod
    def summarize(items: list[ItemStatus]) -> Summary:
        """백엔드가 summary 를 손으로 세지 않게."""
        return Summary(status={s: sum(i.status == s for i in items) for s in OUT_STATUSES},
                       mismatch={m: sum(m in i.mismatch for i in items) for m in OUT_MISMATCHES})


Runner = Literal["pipeline", "baseline", "sample"]


class StatusFile(_Strict):
    schema_version: Literal["1.0"]
    as_of: datetime
    runner: Runner           # 누가 만들었나: 엔진(pipeline) · 체크박스 기준선(baseline) · 손으로 만든 샘플
    rules_version: str
    cases: list[CaseStatus]


class ManifestCase(_Strict):
    case_id: str
    name: str


class Manifest(_Strict):
    schema_version: Literal["1.0"]
    generated_at: datetime
    from_: date = Field(alias="from")
    to: date
    at: str = Field(pattern=r"^\d{2}:\d{2}$")
    cases: list[ManifestCase]
    dates: list[date]
    runner: Runner
    mapper: str | None        # 등급 B 매핑에 쓴 매퍼 (예: "claude-sonnet-5-5 · prompts/mapping_v1"). 없으면 null
    rules_version: str

    model_config = ConfigDict(extra="forbid", populate_by_name=True)


RunLimit = Literal["partial_range", "fake_mapper", "call_budget_exceeded", "draft_disabled", "draft_cache_miss", "draft_failed",
                   "freshness_failed",
                   "custom_component"]


class RunSummary(_Strict):
    """리플레이 한 번의 실행 조건 (run.json, 07 6절). 판정 결과가 아니다.

    채점기는 이것으로 「제출 수치로 써도 되는 실행인가」를 본다. limits 가 비어 있지 않으면 기능 검증용이다 (#79 리뷰)."""
    schema_version: Literal["1.0"]
    generated_at: datetime
    runner: Runner
    from_: date = Field(alias="from")
    to: date
    at: str = Field(pattern=r"^\d{2}:\d{2}$")
    full_range: bool                     # 08-10 ~ 11-23 전체인가 (부분 기간은 history 가 다르다)
    mapper_mode: Literal["none", "fake", "cached", "anthropic", "custom"]    # custom: 코드에서 직접 넘긴 매퍼
    drafter_mode: Literal["none", "cached", "anthropic", "custom"]
    api_calls: int = Field(ge=0)         # 실제 매퍼 API 호출 (캐시 적중 제외)
    blocked_events: int = Field(ge=0)    # 호출 상한으로 매핑하지 못한 이벤트
    cache_hits: int = Field(ge=0)
    cache_writes: int = Field(ge=0)
    freshness_failed: list[date]         # freshness.json 을 만들지 못한 날
    limits: list[RunLimit]               # 측정으로 쓰기 전에 볼 것. 비면 조건을 모두 채운 실행

    model_config = ConfigDict(extra="forbid", populate_by_name=True)


class Bundle(_Strict):
    manifest: Manifest
    days: dict[date, StatusFile]

    @model_validator(mode="after")
    def _days_match_manifest(self) -> "Bundle":
        if sorted(self.days) != sorted(self.manifest.dates):
            raise ValueError("bundle.days 의 날짜가 manifest.dates 와 다름")
        return self


class Count(_Strict):
    match: int = Field(ge=0)
    total: int = Field(ge=0)


class M1(_Strict):
    auto: Count
    all: Count


class WrongItem(_Strict):
    item_id: str
    truth: str
    judged: str
    reason: str


class ScoreFile(_Strict):
    as_of: datetime
    m1: M1
    m2: Count
    m3: dict[str, int | None]
    m4: dict[Literal["item_days"], int]
    m5: dict[Literal["false_positive"], int]
    wrong: list[WrongItem]


# ── freshness.json: 최신화 대사 (E8-02 · docs/07 9절 · ADR-006 · ADR-007) ──────────
#
# 원칙: 제안은 「그날 엔진이 알 수 있는 것」만 담는다. 담당자가 나중에 붙일 항목 ID · 판 표시 같은 사후 정보를
# 제안 · 반영 기준에 미리 넣지 않는다. 새 항목의 ID 는 반영 확인에서 원본을 읽고 채운다(new_item_id).

Judgement = Literal["확정", "확인 필요"]
ReflectionStatus = Literal["반영됨", "남음", "반영하지 않음", "확인 필요"]
RetroStatus = Literal["반영됨", "남음", "확인 필요"]
CheckMethod = Literal["item_presence", "new_item", "field_values", "field_contains", "template_version", "text"]
JUDGEMENTS: tuple[str, ...] = Judgement.__args__  # type: ignore[attr-defined]
REFLECTION_STATUSES: tuple[str, ...] = ReflectionStatus.__args__  # type: ignore[attr-defined]
RETRO_STATUSES: tuple[str, ...] = RetroStatus.__args__  # type: ignore[attr-defined]
CHECK_METHODS: tuple[str, ...] = CheckMethod.__args__  # type: ignore[attr-defined]
PROPOSAL_ID = r"^[A-Za-z0-9][A-Za-z0-9._@/-]*$"
ITEM_ID = ITEM_ID_PATTERN
ANCHOR = re.compile(rf"^(?:{ITEM_ID_PATTERN[1:-1]}|new-\d+|part-\d+)$")
VERSION_TAG = re.compile(r"\(\s*v\d+(?:\.\d+)*\s*\)")


def normalize_text(s: str) -> str:
    """반영 확인 문자열 비교 전 정규화 (07 9절). 엔진(E8-06)과 화면 · 테스트가 같은 함수를 쓴다.

    판 표시 「(v3.2)」 를 지우고, 공백을 하나로 줄이고, 부호 앞 공백과 끝 마침표를 뗀다. 그 밖은 그대로."""
    s = VERSION_TAG.sub(" ", s)
    s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r" ([.,])", r"\1", s)          # 판 표시를 지운 자리에 남은 「 .」
    return s.rstrip(".").strip()


def make_proposal_id(target_doc_id: str, source: "KnowledgeRef", anchor: str, op: str) -> str:
    """변경 제안 ID 공통 규칙 (07 9절). 엔진 · 출력 · 채점이 이 함수 하나로 만든다.

    {target doc_id}@{source doc_id}@{source version}/{anchor}/{op}
    anchor: 기존 항목이면 item_id(ON-xx), 새로 넣는 것이면 new-N, 항목이 아닌 문단을 고치면 part-N.
    KMS 는 (id, version) 으로 판을 가리키므로 근거 문서 id 까지 넣어 서로 다른 근거끼리 겹치지 않게 한다."""
    if not ANCHOR.fullmatch(anchor):
        raise ValueError(f"anchor 는 ON-xx · new-N · part-N: {anchor}")
    return f"{target_doc_id}@{source.doc_id}@{source.version}/{anchor}/{op}"


def _need_reason(judgement: str, reason: str | None, where: str) -> None:
    # ADR-007 3: 정보가 모자라 확정하지 못하면 「확인 필요」 + 이유. 확정이면 이유를 두지 않는다
    if (judgement == "확인 필요") != bool(reason and reason.strip()):
        raise ValueError(f"{where}: judgement=확인 필요 일 때만 reason 을 쓴다 (그때는 반드시)")


def _need_status_reason(status: str, reason: str | None, where: str) -> None:
    # 반영 확인 · 소급 대상도 같다: 확인 필요면 이유 필수, 아니면 비운다
    if (status == "확인 필요") != bool(reason and reason.strip()):
        raise ValueError(f"{where}: status=확인 필요 일 때만 reason 을 쓴다 (그때는 반드시)")


def _no_blank(refs: list[str], where: str) -> None:
    if any(not r.strip() for r in refs):
        raise ValueError(f"{where}: evidence_refs 에 빈 값")


class KnowledgeRef(_Strict):
    """근거가 된 지식 한 판을 가리키는 값. KnowledgeDoc(E3-07) 의 id · version · 기간을 그대로 옮긴다.

    doc_id 는 KnowledgeDoc.id 와 **같은 값**이다 (이름만 출력 안에서 signal_id · proposal_id 와 구분하려고 doc_id).
    엔진은 손으로 채우지 말고 KnowledgeRef.of(doc) 로 만든다. effective_from ~ effective_to 가 판별 유효 범위."""

    doc_id: str
    version: str
    effective_from: date
    effective_to: date | None

    @classmethod
    def of(cls, doc: "KnowledgeDoc") -> "KnowledgeRef":
        return cls(doc_id=doc.id, version=doc.version, effective_from=doc.effective_from,
                   effective_to=doc.effective_to)

    @model_validator(mode="after")
    def _range(self) -> "KnowledgeRef":
        if self.effective_to is not None and self.effective_to <= self.effective_from:
            raise ValueError(f"{self.doc_id}@{self.version}: effective_to 는 effective_from 보다 뒤")
        return self


class ChangeSignal(_Strict):
    """변경 신호: 공지 메일 · 스페이스 공지 같은 업무 채널 이벤트. signal_id 는 이벤트 ref 그대로."""

    signal_id: str
    channel: Literal["gmail", "chat", "notion", "drive"]
    kind: str
    ts: datetime
    title: str | None
    actor: str | None
    knowledge: KnowledgeRef | None   # 연결된 새 지식 판. 못 찾으면 null → 확인 필요
    judgement: Judgement
    reason: str | None

    @model_validator(mode="after")
    def _rules(self) -> "ChangeSignal":
        if self.channel == "chat" and self.kind == "dm":
            raise ValueError(f"{self.signal_id}: 개인 메시지는 신호가 될 수 없다 (docs/04 S4)")
        if self.knowledge is None and self.judgement == "확정":
            raise ValueError(f"{self.signal_id}: 지식 판을 연결하지 못했으면 확인 필요")
        _need_reason(self.judgement, self.reason, self.signal_id)
        return self


class Target(_Strict):
    """고칠 위치와 고칠 사람. 기존 항목이면 item_id, 새로 넣거나 항목이 아닌 문단이면 section."""

    doc_id: str
    title: str
    version: str | None        # 제안할 때 읽은 원본 판 (양식 v3.1 등). 판이 없는 문서면 null
    item_id: str | None = Field(pattern=ITEM_ID)
    section: str | None
    owner: str                 # 원본을 고칠 사람 (인사 담당자 · 경영관리 담당 …). 초안을 받는 쪽

    @model_validator(mode="after")
    def _where(self) -> "Target":
        if not (self.item_id or self.section):
            raise ValueError(f"{self.doc_id}: item_id · section 가운데 하나는 있어야 한다")
        return self


class ReflectionCheck(_Strict):
    """반영 확인 기준 (ADR-006 4 · 07 9절). 문자열은 normalize_text 뒤에 비교한다."""

    method: CheckMethod
    item_id: str | None = Field(pattern=ITEM_ID)
    expect_present: bool | None
    keywords: list[str]
    fields: dict[str, str]
    version: str | None
    text: str | None

    @model_validator(mode="after")
    def _by_method(self) -> "ReflectionCheck":
        m = self.method
        needs = {
            "item_presence": self.item_id is not None and self.expect_present is not None,
            "new_item": bool(self.keywords) and self.item_id is None,
            "field_values": self.item_id is not None and bool(self.fields),
            "field_contains": self.item_id is not None and bool(self.fields),
            "template_version": bool(self.version),
            "text": bool(self.text),
        }
        if not needs[m]:
            raise ValueError(f"{m}: 필요한 칸이 비었음 (07 9절 check 표)")
        if m != "item_presence" and self.expect_present is not None:
            raise ValueError("expect_present 는 item_presence 에만")
        if m != "new_item" and self.keywords:
            raise ValueError("keywords 는 new_item 에만")
        if m not in {"field_values", "field_contains"} and self.fields:
            raise ValueError("fields 는 field_values · field_contains 에만")
        if m != "template_version" and self.version is not None:
            raise ValueError("version 은 template_version 에만")
        if m != "text" and self.text is not None:
            raise ValueError("text 는 method=text 에만")
        return self


class Decision(_Strict):
    """「반영하지 않음」 결정. 담당자가 파파라치 전용 저장소에 남긴다 (리플레이: data/mock/decisions.jsonl).

    한 번 남긴 결정은 다시 묻지 않는다 (ADR-006 4). ref 는 그 기록의 위치 (노션 행 ID 또는 decisions.jsonl 줄)."""

    proposal_id: str = Field(pattern=PROPOSAL_ID)
    decision: Literal["반영하지 않음"]
    by: str
    at: datetime
    note: str | None
    ref: str


class Reflection(_Strict):
    status: ReflectionStatus
    checked_on: date | None    # 마지막으로 원본을 읽어 대조한 날. 아직이면 null (그때는 남음)
    observed_version: str | None   # 그때 읽은 원본 판
    observed: str | None       # 원본에서 본 값 (redact 뒤, 표시용)
    new_item_id: str | None = Field(pattern=ITEM_ID)   # new_item 이 반영됐을 때 원본에서 찾은 항목 ID
    reason: str | None         # status=확인 필요 일 때만, 그때는 반드시 (ADR-007 3)
    decision: Decision | None  # status=반영하지 않음 일 때만, 그때는 반드시

    @model_validator(mode="after")
    def _rules(self) -> "Reflection":
        _need_status_reason(self.status, self.reason, "reflection")
        if (self.status == "반영하지 않음") != (self.decision is not None):
            raise ValueError("decision 은 status=반영하지 않음 일 때만, 그때는 반드시")
        if self.checked_on is None and self.status not in {"남음", "반영하지 않음"}:
            raise ValueError("원본을 아직 읽지 않았으면(checked_on=null) 남음 또는 반영하지 않음")
        if self.new_item_id is not None and self.status != "반영됨":
            raise ValueError("new_item_id 는 반영됨 일 때만")
        return self


class RetroTarget(_Strict):
    """소급 대상: 바뀐 내용이 생기기 전에 온보딩을 시작한 진행 중 입사자 (ADR-007 3).

    status 는 「그 사람 체크리스트에 반영됐나」다. 항목을 실제로 끝냈는지는 status.json 이 판정한다."""

    case_id: str
    name: str
    item_id: str | None = Field(pattern=ITEM_ID)   # 새 항목이면 반영 전에는 null
    due: date | None           # 정해진 소급 기한. 없으면 null → status=확인 필요 (반영됨이면 null 이어도 된다)
    status: RetroStatus
    reason: str | None         # status=확인 필요 일 때만, 그때는 반드시 (ADR-007 3)
    evidence_refs: list[str] = Field(min_length=1)

    @model_validator(mode="after")
    def _due(self) -> "RetroTarget":
        _need_status_reason(self.status, self.reason, f"retro {self.case_id}/{self.item_id}")
        _no_blank(self.evidence_refs, f"retro {self.case_id}/{self.item_id}")
        if self.due is None and self.status == "남음":
            raise ValueError(f"{self.case_id}/{self.item_id}: 소급 기한이 없으면 확인 필요 (ADR-007 3)")
        return self


class ChangeProposal(_Strict):
    """수정 초안 한 건. 원본은 사람이 고친다 (ADR-006). proposal_id 는 날마다 같아야 한다:
    {target.doc_id}@{source.version}/{기존 항목 item_id 또는 new-N}/{op}"""

    proposal_id: str = Field(pattern=PROPOSAL_ID)
    signal_id: str | None
    source: KnowledgeRef
    target: Target
    op: Literal["add", "modify", "remove"]
    current: str | None        # 지금 내용. add 면 null
    proposed: str | None       # 바꿀 내용. remove 면 null
    check: ReflectionCheck
    evidence_refs: list[str] = Field(min_length=1)   # CLAUDE.md 5: 근거 없는 제안은 없다
    quote: str | None = Field(max_length=60)          # 근거 지식 원문 인용 (redact 뒤)
    judgement: Judgement
    reason: str | None
    retro: list[RetroTarget]
    reflection: Reflection

    @model_validator(mode="after")
    def _rules(self) -> "ChangeProposal":
        pid, t, c = self.proposal_id, self.target, self.check
        if self.op == "add":
            if self.current is not None or not self.proposed:
                raise ValueError(f"{pid}: add 는 current=null · proposed 필수")
            if t.item_id is not None or c.item_id is not None:
                raise ValueError(f"{pid}: add 는 항목 ID 를 미리 쓰지 않는다 (담당자가 붙인다) — section 으로")
            if c.method not in {"new_item", "text"}:
                raise ValueError(f"{pid}: add 의 반영 확인은 new_item 또는 text")
        if self.op == "remove" and (self.proposed is not None or not self.current):
            raise ValueError(f"{pid}: remove 는 proposed=null · current 필수")
        if self.op == "modify" and not (self.current and self.proposed):
            raise ValueError(f"{pid}: modify 는 current · proposed 둘 다")
        _no_blank(self.evidence_refs, pid)
        anchor = pid.partition("/")[2].partition("/")[0]
        if not ANCHOR.fullmatch(anchor) or pid != make_proposal_id(t.doc_id, self.source, anchor, self.op):
            raise ValueError(f"{pid}: proposal_id 가 target · source · op 와 맞지 않음 (make_proposal_id 로 만든다)")
        if t.item_id is not None and anchor != t.item_id:
            raise ValueError(f"{pid}: 기존 항목 제안의 기준은 target.item_id")
        if t.item_id is None and anchor.startswith("ON-"):
            raise ValueError(f"{pid}: 항목이 없는 제안의 기준은 new-N 또는 part-N")
        if anchor.startswith("new-") != (self.op == "add"):
            raise ValueError(f"{pid}: new-N 은 add 에만, add 는 new-N 으로")
        if self.op != "add" and c.method == "new_item":
            raise ValueError(f"{pid}: new_item 은 add 에만")
        if c.item_id is not None and c.item_id != t.item_id:
            raise ValueError(f"{pid}: check.item_id 와 target.item_id 가 다름")
        _need_reason(self.judgement, self.reason, pid)
        r = self.reflection
        if r.decision is not None and r.decision.proposal_id != pid:
            raise ValueError(f"{pid}: decision.proposal_id 가 다름")
        if r.new_item_id is not None and c.method != "new_item":
            raise ValueError(f"{pid}: new_item_id 는 new_item 제안에만")
        keys = [(x.case_id, x.item_id) for x in self.retro]
        if len(keys) != len(set(keys)):
            raise ValueError(f"{pid}: retro 가 겹침")
        for x in self.retro:
            if x.item_id is None and self.op != "add":
                raise ValueError(f"{pid}: 기존 항목 제안의 retro 에는 item_id 가 있어야 한다")
            if x.item_id is not None and self.op == "add" and x.item_id != r.new_item_id:
                raise ValueError(f"{pid}: 새 항목 retro 의 item_id 는 reflection.new_item_id 와 같아야 한다")
            if x.item_id is not None and t.item_id is not None and x.item_id != t.item_id:
                raise ValueError(f"{pid}: retro.item_id 가 target.item_id 와 다름")
        return self


class FreshnessSummary(_Strict):
    signals: int = Field(ge=0)
    judgement: dict[Judgement, int]
    reflection: dict[ReflectionStatus, int]
    retro: dict[RetroStatus, int]

    @model_validator(mode="after")
    def _all_keys(self) -> "FreshnessSummary":
        if (set(self.judgement) != set(JUDGEMENTS) or set(self.reflection) != set(REFLECTION_STATUSES)
                or set(self.retro) != set(RETRO_STATUSES)):
            raise ValueError("summary 에는 judgement 2개 · reflection 4개 · retro 3개 키가 모두 있어야 한다")
        return self


class FreshnessFile(_Strict):
    schema_version: Literal["1.0"]
    as_of: datetime
    runner: Runner
    rules_version: str
    knowledge_version: str     # 읽은 지식 묶음 표시 (예: "knowledge · v3.2 · 2026-11-19")
    signals: list[ChangeSignal]
    proposals: list[ChangeProposal]
    summary: FreshnessSummary

    @model_validator(mode="after")
    def _consistent(self) -> "FreshnessFile":
        sids = [s.signal_id for s in self.signals]
        if len(sids) != len(set(sids)):
            raise ValueError("signal_id 가 겹침")
        if [s.ts for s in self.signals] != sorted(s.ts for s in self.signals):
            raise ValueError("signals 는 시각 순")
        pids = [p.proposal_id for p in self.proposals]
        if pids != sorted(pids) or len(pids) != len(set(pids)):
            raise ValueError("proposals 는 proposal_id 순서, 겹치지 않게")
        today = kst_date(self.as_of)
        for s in self.signals:
            if s.ts > self.as_of:
                raise ValueError(f"{s.signal_id}: as_of 뒤의 신호")
        by_id = {s.signal_id: s for s in self.signals}
        for p in self.proposals:
            pid, r = p.proposal_id, p.reflection
            if p.signal_id is not None:
                sig = by_id.get(p.signal_id)
                if sig is None:
                    raise ValueError(f"{pid}: signal_id {p.signal_id} 가 signals 에 없음")
                # source 를 못 정한 신호는 제안을 만들지 않고 signal 에 확인 필요 + 이유만 남긴다 (07 9절)
                if sig.knowledge is None:
                    raise ValueError(f"{pid}: 지식 판을 못 찾은 신호에는 제안을 만들지 않는다")
                if p.source != sig.knowledge:
                    raise ValueError(f"{pid}: source 가 신호의 지식 판과 다름")
            if p.source.effective_from > today:
                raise ValueError(f"{pid}: as_of 에 아직 적용되지 않은 지식 판")
            if r.checked_on is not None and r.checked_on > today:
                raise ValueError(f"{pid}: as_of 뒤에 원본을 대조함")
            if r.decision is not None and r.decision.at > self.as_of:
                raise ValueError(f"{pid}: as_of 뒤의 결정")
        if self.summary != FreshnessFile.summarize(self.signals, self.proposals):
            raise ValueError("summary 가 signals · proposals 와 다름")
        return self

    @staticmethod
    def summarize(signals: list[ChangeSignal], proposals: list[ChangeProposal]) -> FreshnessSummary:
        """백엔드가 summary 를 손으로 세지 않게. judgement 는 제안 기준으로 센다."""
        retro = [r for p in proposals for r in p.retro]
        return FreshnessSummary(
            signals=len(signals),
            judgement={j: sum(p.judgement == j for p in proposals) for j in JUDGEMENTS},
            reflection={s: sum(p.reflection.status == s for p in proposals) for s in REFLECTION_STATUSES},
            retro={s: sum(r.status == s for r in retro) for s in RETRO_STATUSES})


# ── 읽기 · 쓰기 (양쪽이 같은 함수를 쓴다) ─────────────────────────────

OUT_DIR = Path("out")


def replay_dir(runner: str, out_dir: Path = OUT_DIR) -> Path:
    """판정기별 리플레이 폴더: out/replay/<runner>/ (07 2절). 엔진 · 기준선 결과가 서로 덮어쓰지 않게."""
    return out_dir / "replay" / runner


def run_summary_path(run_dir: Path) -> Path:
    """리플레이 실행 조건: <run_dir>/run.json (07 6절). manifest.json 옆에 둔다."""
    return run_dir / "run.json"


def status_path(day: date, run_dir: Path) -> Path:
    """run_dir(= replay_dir(...)) 아래 그날 파일: <run_dir>/<YYYY-MM-DD>/status.json"""
    return run_dir / day.isoformat() / "status.json"


def freshness_path(day: date, run_dir: Path) -> Path:
    """그날 최신화 결과: <run_dir>/<YYYY-MM-DD>/freshness.json (07 9절). status.json 옆에 둔다."""
    return run_dir / day.isoformat() / "freshness.json"


def write_json(model: BaseModel, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(model.model_dump(mode="json", by_alias=True), ensure_ascii=False, indent=2)
    path.write_text(text + "\n", encoding="utf-8", newline="\n")


def read_status(path: Path) -> StatusFile:
    return StatusFile.model_validate_json(path.read_text(encoding="utf-8"))


def read_freshness(path: Path) -> FreshnessFile:
    return FreshnessFile.model_validate_json(path.read_text(encoding="utf-8"))


# models.py 의 Status · Mismatch 문자열과 계약 값이 같은지 (tests/test_output_contract.py 가 확인)
_MODEL_STATUSES = {s.value for s in Status} - {"다시 확인 후 완료"}
_MODEL_MISMATCHES = {m.value for m in Mismatch}


class RunStatusStep(_Strict):
    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    node: Literal["collect", "classify_signal", "select_template", "draft", "judge_rules",
                  "verify_reflection"]
    status: Literal["ok", "stopped", "failed"]
    reason: str | None

    @model_validator(mode="after")
    def _approved_result(self) -> "RunStatusStep":
        from recon.workflow.state import StepResult

        StepResult.model_validate(self.model_dump())
        return self


class RunStatusView(_Strict):
    """Public, content-free summary of a workflow execution."""

    model_config = ConfigDict(extra="forbid", hide_input_in_errors=True)

    contract_version: Literal["run-status.v1"]
    run_id: str = Field(pattern=r"^run-[0-9a-f]{32}$")
    mode: Literal["evaluation"]
    as_of: datetime
    signal_ref: str
    lifecycle: Literal["running", "completed", "failed"]
    analysis: Literal["analyzed", "not_applicable", "needs_review", "not_measured", "unsupported"] | None
    reason: str | None
    steps: tuple[RunStatusStep, ...]
    proposal_ids: tuple[str, ...]
    graph_version: str
    state_schema_version: str
    rules_version: str
    knowledge_version: str
    prompt_version: str | None
    created_at: datetime
    updated_at: datetime

    @model_validator(mode="after")
    def _approved_summary(self) -> "RunStatusView":
        from recon.access import is_safe_ref
        from recon.clock import aware
        from recon.workflow.state import ABANDONABLE_REASONS, COMPLETED_REASONS, FAILED_REASONS, WorkflowState

        if not all(is_safe_ref(value) for value in (self.signal_ref, self.graph_version,
                   self.state_schema_version, self.rules_version, self.knowledge_version)):
            raise ValueError("unsafe run reference")
        if self.prompt_version is not None and not is_safe_ref(self.prompt_version):
            raise ValueError("unsafe prompt version")
        if self.lifecycle == "running":
            valid = self.analysis is None and self.reason in {None, "checkpoint_invalid"}
        elif self.lifecycle == "completed":
            valid = self.reason in COMPLETED_REASONS and self.analysis == COMPLETED_REASONS[self.reason]
        else:
            valid = self.analysis is None and self.reason in FAILED_REASONS | ABANDONABLE_REASONS | {
                "checkpoint_write_refused", "node_failed",
            }
        if not valid:
            raise ValueError("invalid run outcome")
        self.proposal_ids = WorkflowState._sorted_ids(self.proposal_ids)
        self.as_of = aware(self.as_of)
        self.created_at = aware(self.created_at)
        self.updated_at = aware(self.updated_at)
        return self
