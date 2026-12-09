"""④ 자유 문장 → 항목 연결 (LLM). 이 모듈 밖에서 LLM을 부르지 않는다 (ADR-004).

프롬프트: prompts/map_message.v2.md · 출력: MappingResult · 백로그: E4 (이종은).
"""
from __future__ import annotations

import hmac
import json
import logging
import os
import re
import secrets
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Literal, Protocol

from pydantic import BaseModel, ConfigDict

from recon.access import (AccessPolicy, FailClosedError, GuardedClient, ModelInputBlocked,
                          default_access_policy, enforce_model_input, is_safe_ref)
from recon.models import Case, Event, MappingResult

_KST = timezone(timedelta(hours=9))
_UNSAFE_REF_KEY = secrets.token_bytes(32)
_SPACE_KINDS = frozenset({"space_post", "space_reply"})
_PATTERNS = (
    re.compile(r"(?<!\d)\d{6}-?[1-4]\d{6}(?!\d)"),     # 주민등록번호
    re.compile(
        r"(?<!\d)(?:(?:01[016789]|02|0[3-6][1-5]|070)[- .]?\d{3,4}"
        r"|1[568]\d{2})[- .]?\d{4}(?!\d)"
    ),
)

_EMAIL_DOMAIN = re.compile(r"@[\w-]+\.[\w.-]+")
_EMAIL_LOCAL = re.compile(r"[\w.!#$%&'*+/=?^`{|}~-]")


def redact(text: str) -> str:
    """LLM에 보내기 전 개인정보 패턴을 가린다 (docs/04_security.md S3)."""
    for p in _PATTERNS:
        text = p.sub("[가림]", text)
    # Find domains once, then extend left to the previous consumed boundary.
    # Each character participates in at most one extension, including long locals.
    pieces, consumed = [], 0
    for match in _EMAIL_DOMAIN.finditer(text):
        start = match.start()
        while start > consumed and _EMAIL_LOCAL.fullmatch(text[start - 1]):
            start -= 1
        if start == match.start():
            continue
        pieces.extend((text[consumed:start], "[가림]"))
        consumed = match.end()
    pieces.append(text[consumed:])
    return "".join(pieces)


def safe_event_ref(ref: str) -> str:
    """Preserve trusted refs; use the same process-private identifier everywhere else."""
    if is_safe_ref(ref):
        return ref
    return "ref-unsafe:" + hmac.new(
        _UNSAFE_REF_KEY, ref.encode("utf-8", errors="surrogatepass"), "sha256").hexdigest()[:12]


def should_map(event: Event, case: Case, general_affairs: Collection[str]) -> bool:
    """매핑 대상 사전 필터: 채널 · 기간 · 스페이스 작성자 또는 이름 (E4-02)."""
    if not case.name.strip():
        return False
    if isinstance(general_affairs, str):
        raise TypeError("general_affairs must be a collection of names, not str")
    if event.channel != "chat" or not event.text or not event.text.strip():
        return False

    timestamp = event.ts
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=_KST)
    if timestamp.astimezone(_KST).date() < case.confirmed_on:
        return False

    if event.kind == "dm":
        return False  # S4 개인 메시지는 읽지 않는다 (#10)
    if event.kind in _SPACE_KINDS:
        return event.actor == case.name or case.name in event.text
    return False


# context와 retriever가 redact를 참조하므로 런타임 import는 map 안에서 한다.
if TYPE_CHECKING:
    from recon.context import CandidateItem, ContextBudget
    from recon.knowledge import KnowledgeBase
    from recon.retriever import RetrievalQuery

PROMPT_VERSION: str = "map_message.v2"
MAX_ATTEMPTS: int = 2
ANTHROPIC_MAX_TOKENS: int = 2048
ANTHROPIC_EFFORT: str = "low"
OutcomeStatus = Literal["accepted", "needs_review", "rejected", "filtered"]
NoCandidateCause = Literal["case_and_item_null", "item_null", "case_null", "unrelated"]
_LOG = logging.getLogger(__name__)


class LlmClient(Protocol):
    model: str

    def complete(self, system: str, user: str) -> str:
        """JSON 응답 하나를 반환한다."""
        ...


@dataclass(frozen=True)
class AnthropicClient:
    """명시적으로 주입할 때만 사용하는 어댑터. SDK와 인증은 호출 시 로드한다."""

    model: str = field(default_factory=lambda: os.environ.get(
        "RECON_LLM_MODEL", "claude-haiku-5-5"))

    def complete(self, system: str, user: str) -> str:
        enforce_model_input(system, user)
        from anthropic import Anthropic

        # SDK 자체의 재시도를 끄고 Mapper의 총 호출 상한을 지킨다.
        with Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"),
                       max_retries=0) as client:
            message = client.messages.create(
                model=self.model, max_tokens=ANTHROPIC_MAX_TOKENS,
                output_config={"effort": ANTHROPIC_EFFORT}, system=system,
                messages=[{"role": "user", "content": user}],
            )
        return "".join(block.text for block in message.content if block.type == "text")


class MappingOutcome(BaseModel):
    """매핑 결과. rejected + no_candidate는 정상적인 「관계없음」 응답이다.

    result.reason은 개인정보 보호를 위한 고정 문구이며, 근거는 quote에 담는다.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")

    status: OutcomeStatus
    result: MappingResult | None = None
    reason_code: str | None = None
    no_candidate_cause: NoCandidateCause | None = None
    event_ref: str
    prompt_version: str = PROMPT_VERSION
    model: str
    attempts: int


def load_prompt(version: str = PROMPT_VERSION) -> str:
    """저장된 버전의 지시·합성 예시를 읽는다."""
    if not re.fullmatch(r"map_message\.v[0-9]+", version):
        raise ValueError("invalid prompt version")
    path = Path(__file__).resolve().parents[2] / "prompts" / f"{version}.md"
    return path.read_text(encoding="utf-8")


class _InvalidSignal(ValueError):
    """signal 허용 값 위반은 일반 스키마 오류와 달리 재시도하지 않는다."""


def _parse(raw: str) -> MappingResult:
    value = json.loads(raw)
    if (isinstance(value, dict) and "signal" in value
            and value["signal"] not in ("done", "blocker", "question", "unrelated")):
        raise _InvalidSignal("signal_not_allowed")
    return MappingResult.model_validate(value)


def _validate(result: MappingResult, *, case_names: Collection[str],
              item_ids: Collection[str], redacted_title: str, redacted_text: str) -> str | None:
    if result.item_id is not None and result.item_id not in item_ids:
        return "item_not_allowed"
    if result.case is not None and result.case not in case_names:
        return "case_not_allowed"
    if result.item_id is None or result.case is None or result.signal == "unrelated":
        return "no_candidate"
    if not result.quote.strip() or not any(
        result.quote in value for value in (redacted_title, redacted_text)
    ):
        return "quote_not_in_input"
    return None


def _no_candidate_cause(result: MappingResult) -> NoCandidateCause:
    """no_candidate 검증 결과에 한해 null 우선순위로 원인을 기록한다."""
    if result.case is None and result.item_id is None:
        return "case_and_item_null"
    if result.item_id is None:
        return "item_null"
    if result.case is None:
        return "case_null"
    return "unrelated"


def _default_budget() -> ContextBudget:
    from recon.context import ContextBudget
    return ContextBudget()


@dataclass(frozen=True)
class Mapper:
    client: LlmClient
    kb: KnowledgeBase
    general_affairs: Collection[str]
    instructions: str = field(default_factory=load_prompt)
    budget: ContextBudget = field(default_factory=_default_budget)
    policy: AccessPolicy = field(default_factory=default_access_policy)
    gate_blocked: int = field(default=0, init=False, compare=False)

    def map(self, event: Event, *, cases: Sequence[Case],
            candidates: Sequence[CandidateItem], history: Sequence[Event],
            query: RetrievalQuery, as_of: date, policy: AccessPolicy | None = None,
            observed_as_of: datetime | None = None) -> MappingOutcome:
        from recon.context import ContextError, build_context
        from recon.collectors import is_collectable

        if observed_as_of is None:
            raise ValueError('observed_as_of is required')
        policy = self.policy if policy is None else policy

        safe_ref = safe_event_ref(event.ref)

        def finish(status: OutcomeStatus, reason: str | None, attempts: int,
                   result: MappingResult | None = None, *,
                   no_candidate_cause: NoCandidateCause | None = None) -> MappingOutcome:
            outcome = MappingOutcome(
                status=status, reason_code=reason, result=result, event_ref=safe_ref,
                model=self.client.model, attempts=attempts,
                no_candidate_cause=no_candidate_cause,
            )
            _LOG.info("event_ref=%s status=%s reason_code=%s attempts=%s "
                      "model=%s prompt_version=%s no_candidate_cause=%s",
                      outcome.event_ref, outcome.status, outcome.reason_code,
                      outcome.attempts, outcome.model, outcome.prompt_version,
                      outcome.no_candidate_cause)
            return outcome

        if safe_ref != event.ref:
            return finish("filtered", "unsafe_ref", 0)
        if not is_collectable(event, policy):
            return finish("filtered", "source_not_allowed", 0)
        history = [prior for prior in history if is_collectable(prior, policy)]
        allowed = [case for case in cases if should_map(event, case, self.general_affairs)]
        if not allowed:
            return finish("filtered", "not_mappable", 0)
        try:
            bundle = build_context(
                instructions=self.instructions, event=event, cases=allowed,
                candidates=candidates, kb=self.kb, query=query, history=history,
                as_of=as_of, observed_as_of=observed_as_of, budget=self.budget, output_model=MappingResult,
            )
        except ContextError:
            return finish("rejected", "context_error", 0)
        system, user = bundle.render()
        current = next(slot for slot in bundle.slots if slot.id == "S5")
        redacted_input = json.loads(current.text)
        redacted_title = redacted_input["title"] or ""
        redacted_text = redacted_input["text"] or ""
        client = GuardedClient(self.client)
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                raw = client.complete(system, user)
            except ModelInputBlocked as error:
                object.__setattr__(self, "gate_blocked", self.gate_blocked + 1)
                return finish("rejected", f"model_input_blocked:{error.code}", 0)
            except FailClosedError:
                raise
            except Exception:
                # 외부 클라이언트의 예외 메시지·traceback에 본문이 있을 수 있다.
                reason = "client_error"
            else:
                try:
                    result = _parse(raw)
                except _InvalidSignal:
                    return finish("rejected", "signal_not_allowed", attempt)
                except (ValueError, TypeError):
                    reason = "invalid_response"
                else:
                    reason = _validate(result, case_names={case.name for case in allowed},
                                       item_ids={item.item_id for item in candidates},
                                       redacted_title=redacted_title,
                                       redacted_text=redacted_text)
                    if reason:
                        cause = _no_candidate_cause(result) if reason == "no_candidate" else None
                        return finish("rejected", reason, attempt, no_candidate_cause=cause)
                    # 모델의 자유 reason에는 본문 복사나 개인정보가 있을 수 있다.
                    # 인용만 보존하고 설명은 검증 결과의 고정 문구로 바꾼다.
                    safe_result = result.model_copy(update={"reason": "검증된 문장 매핑 후보."})
                    status = ("needs_review" if result.confidence < MappingResult.MIN_CONFIDENCE
                              else "accepted")
                    return finish(status, None, attempt, safe_result)
        return finish("rejected", reason, MAX_ATTEMPTS)
