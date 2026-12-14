"""E8-05: 가린 지식으로 수정 후보를 받고 코드로 검증한다."""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path
from typing import Callable, Literal

from pydantic import BaseModel, ConfigDict, ValidationError

from recon.item_ids import ITEM_ID_EXTRACT
from recon.access import FailClosedError, GuardedClient, ModelInputBlocked, enforce_model_input
from recon.answer_markers import DOC_ANSWER_MARKERS, has_doc_answer_marker
from recon.context import ContextError
from recon.knowledge import KnowledgeDoc, is_observable
from recon.clock import kst_date
from recon.mapper import LlmClient, redact
from recon.output import ReflectionCheck, normalize_text

TITLE_FIELD = "항목"
VERSION_SUMMARY_FIELD = "이 판 내용(변경기록 요약)"
PROMPT_VERSION = "draft_change.v5"
KEYWORD_MAX_CHARS = 12
DRAFT_MODEL = "claude-sonnet-5-5"
DRAFT_MAX_TOKENS = 4096
_LOG = logging.getLogger(__name__)
_ROW = re.compile(rf"^\|\s*({ITEM_ID_EXTRACT.pattern})\s*\|")
ANSWER_MARKERS = DOC_ANSWER_MARKERS
_CONTEXT_CODES = frozenset({"knowledge_access_denied", "future_knowledge", "answer_markers",
                            "private_template_columns"})
_STOP_REASONS = frozenset({"end_turn", "max_tokens", "stop_sequence", "tool_use", "pause_turn", "refusal"})
_PRIVATE_COLUMNS = ("개인 이메일", "연락처", "주민", "생년월일", "연봉", "처우", "비상연락", "현주소")
_CHECK_METHODS = {"modify": {"field_contains", "field_values"},
                  "add": {"new_item"}, "remove": {"item_presence"}}


class DraftItem(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    item_id: str | None
    section: str | None
    op: Literal["modify", "add", "remove"]
    proposed: str | None
    check: ReflectionCheck
    quote: str | None


class DraftResult(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")
    drafts: list[DraftItem]


class _DraftEnvelope(BaseModel):
    """캐시와 파싱 경계에서 최상위 형식만 검증한다. 원소는 개별 검증한다."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    drafts: list[object]


def _parse_envelope(raw: str) -> _DraftEnvelope:
    match = re.fullmatch(r"```(?:json)?[ \t]*\r?\n([\s\S]*?)\r?\n```", raw.strip())
    payload = match[1] if match else raw
    return _DraftEnvelope.model_validate_json(payload)


def _draft_model() -> str:
    return os.environ.get("RECON_DRAFT_MODEL", DRAFT_MODEL)


@dataclass(frozen=True)
class DraftOutcome:
    drafts: tuple[DraftItem, ...]
    rejected: tuple[tuple[int, str], ...]
    model: str
    prompt_version: str
    attempts: int


@dataclass(frozen=True)
class AnthropicDraftClient:
    """초안 전용 응답 한도. SDK와 인증은 명시적인 complete 호출 때만 읽는다."""

    model: str = field(default_factory=_draft_model)
    request_observer: Callable[[], None] | None = field(default=None, repr=False, compare=False)
    usage_observer: Callable[[int | None, int | None], None] | None = field(default=None, repr=False, compare=False)

    def complete(self, system: str, user: str) -> str:
        enforce_model_input(system, user)
        from anthropic import Anthropic

        with Anthropic(api_key=os.environ.get("ANTHROPIC_API_KEY"), max_retries=0) as client:
            # Count SDK request attempts, including failed create calls, but not
            # cache hits or failures to construct/enter the SDK client.
            if self.request_observer is not None:
                try:
                    self.request_observer()
                except Exception as error:
                    _LOG.debug("draft_request_counter_failed %s", type(error).__name__)
            message = client.messages.create(
                model=self.model, max_tokens=DRAFT_MAX_TOKENS, system=system,
                messages=[{"role": "user", "content": user}],
            )
        if self.usage_observer is not None:
            try:
                usage = getattr(message, "usage", None)
                if usage is not None:
                    counts = (getattr(usage, "input_tokens", None), getattr(usage, "output_tokens", None))
                    if all(type(value) is int and value >= 0 for value in counts):
                        self.usage_observer(*counts)
                    else:
                        self.usage_observer(None, None)
            except Exception as error:
                _LOG.debug("draft_usage_counter_failed %s", type(error).__name__)
        reason = message.stop_reason if message.stop_reason in _STOP_REASONS else "other"
        _LOG.info("draft_stop_%s", reason)
        return "".join(block.text for block in message.content if block.type == "text")


def template_rows(template: KnowledgeDoc) -> dict[str, str]:
    return {match[1]: line for line in template.body.splitlines()
            if (match := _ROW.match(line)) and match[1] in template.item_ids}


def template_sections(template: KnowledgeDoc) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """## 제목과 그 아래 허용된 항목을 본문 순서로 선택한다."""
    sections: list[tuple[str, list[str]]] = []
    for line in template.body.splitlines():
        heading = re.fullmatch(r"##[ \t]+(.+?)\s*", line)
        if heading:
            sections.append((heading[1], []))
        elif sections and (row := _ROW.match(line)) and row[1] in template.item_ids:
            sections[-1][1].append(row[1])
    return tuple((section, tuple(items)) for section, items in sections)


def template_headers(template: KnowledgeDoc) -> tuple[str, ...]:
    for line in template.body.splitlines():
        if not line.startswith("|") or _ROW.match(line):
            continue
        cells = tuple(cell.strip() for cell in line.strip().strip("|").split("|"))
        if cells and not all(re.fullmatch(r":?-+:?", cell) for cell in cells):
            return cells
    return ()


def row_cells(template, item_id) -> dict[str, str] | None:
    row = template_rows(template).get(item_id)
    if row is None:
        return None
    cells = [cell.strip() for cell in re.split(r'(?<!\\)\|', row.strip().strip('|'))]
    return dict(zip(template_headers(template), cells))


def _guard_document(doc: KnowledgeDoc, as_of: date | datetime | None, *, allow_replay: bool = False) -> None:
    if doc.access_scope != "llm_allowed":
        raise ContextError("knowledge_access_denied")
    day = kst_date(as_of) if isinstance(as_of, datetime) else as_of
    if as_of is not None and (doc.effective_from > day or not is_observable(doc, as_of, allow_replay=allow_replay)):
        raise ContextError("future_knowledge")
    values = (doc.id, doc.source, str(doc.path), doc.body)
    if has_doc_answer_marker(*values):
        raise ContextError("answer_markers")


def build_draft_context(source: KnowledgeDoc, template: KnowledgeDoc, *,
                        as_of: date | datetime | None = None, allow_replay: bool = False) -> tuple[str, str]:
    """Require an explicit execution cutoff before building any draft context."""
    if as_of is None:
        raise ContextError('as_of is required')
    _guard_document(source, as_of, allow_replay=allow_replay)
    _guard_document(template, as_of, allow_replay=allow_replay)
    headers = template_headers(template)
    if any(marker in header for header in headers for marker in _PRIVATE_COLUMNS):
        raise ContextError("private_template_columns")
    prompt = Path(__file__).resolve().parents[2] / "prompts" / f"{PROMPT_VERSION}.md"
    instructions, examples = prompt.read_text(encoding="utf-8").split("\n[S2: Few-shot Examples]\n", 1)
    system = f"[S1: Instructions]\n{instructions}\n\n[S3: Output Schema]\n"
    prompt_schema = json.loads(prompt.with_suffix(".schema.json").read_text(encoding="utf-8"))
    system += json.dumps(prompt_schema, ensure_ascii=False, sort_keys=True)
    selected = {"id": template.id, "version": template.version, "headers": headers,
                "rows": template_rows(template),
                "sections": [{"section": name, "item_ids": items}
                             for name, items in template_sections(template)]}
    selected_text = json.dumps(selected, ensure_ascii=False)
    if any(int(match.group()[3:]) >= 100
           for text in (source.body, selected_text) for match in ITEM_ID_EXTRACT.finditer(text)):
        raise ContextError("unsupported_prompt_item_id")
    user = f"[S2: Few-shot Examples]\n{examples.strip()}\n\n[S4: Authorized History]\n[]"
    user += "\n\n[S5: Retrieved Knowledge]\n" + json.dumps(
        {"id": source.id, "version": source.version, "body": redact(source.body)}, ensure_ascii=False)
    user += "\n\n[S6: Redacted Input]\n" + redact(selected_text)
    return system, redact(user)


def _operation_error(item: DraftItem, template: KnowledgeDoc) -> str | None:
    if item.op == "add" and item.item_id is not None:
        return "add_item_id"
    if item.op != "add" and item.item_id not in template_rows(template):
        return "item_not_in_template"
    if item.check.item_id != item.item_id:
        return "check_item_mismatch"
    if (item.check.method not in _CHECK_METHODS[item.op]
            or (item.op == "remove" and item.check.expect_present is not False)):
        return "check_operation"
    if (item.op == "remove" and item.proposed is not None
            or item.op != "remove" and not (item.proposed and item.proposed.strip())):
        return "proposed_operation"
    if item.op == "add" and not (item.section and item.section.strip()):
        return "section_required"
    sections = {normalize_text(name) for name, _ in template_sections(template)}
    check_section = item.op == "add" or bool(item.section and item.section.strip() and sections)
    if check_section and normalize_text(item.section) not in sections:
        return "section_unknown"
    return None


def _keywords_error(item: DraftItem) -> str | None:
    if item.check.method != "new_item":
        return None
    keywords = [normalize_text(word) for word in item.check.keywords]
    if (keywords != item.check.keywords or len(set(keywords)) != len(keywords)
            or not 1 <= len(keywords) <= 3 or any(
            not 1 <= len(word) <= KEYWORD_MAX_CHARS or any(mark in word for mark in ":·,")
            for word in keywords)):
        return "keywords_format"
    return None


def _check_content_error(item: DraftItem, template: KnowledgeDoc) -> str | None:
    if error := _keywords_error(item):
        return error
    if VERSION_SUMMARY_FIELD in item.check.fields:
        return "version_summary_field"
    if set(item.check.fields) - set(template_headers(template)):
        return "unknown_field"
    values = list(item.check.fields.values()) + item.check.keywords
    if any(not value.strip() or value not in (item.proposed or "") for value in values):
        return "check_not_in_proposed"
    if any(redact(value) != value for value in (item.proposed or "", item.section or "")):
        return "unredacted_output"
    return None


def _candidate_error(item: DraftItem, source: KnowledgeDoc, template: KnowledgeDoc) -> str | None:
    operation_error = _operation_error(item, template)
    if operation_error:
        return operation_error
    if item.quote is not None and len(item.quote) > 60:
        return "quote_too_long"
    if item.quote is not None and (not item.quote.strip() or item.quote not in redact(source.body)):
        return "quote_not_in_source"
    return _check_content_error(item, template)


def validate_drafts(result: DraftResult, source: KnowledgeDoc, template: KnowledgeDoc
                    ) -> tuple[tuple[DraftItem, ...], tuple[tuple[int, str], ...]]:
    return _validate_items(result.drafts, source, template)


def _validate_items(items: Sequence[object], source: KnowledgeDoc, template: KnowledgeDoc
                    ) -> tuple[tuple[DraftItem, ...], tuple[tuple[int, str], ...]]:
    valid, rejected = [], []
    for index, raw in enumerate(items, 1):
        try:
            item = DraftItem.model_validate(raw)
        except ValidationError:
            rejected.append((index, "item_schema"))
            continue
        reason = _candidate_error(item, source, template)
        if reason:
            rejected.append((index, reason))
        else:
            valid.append(item)
    return tuple(valid), tuple(rejected)


class Drafter:
    def __init__(self, client: LlmClient, max_attempts: int = 2):
        if max_attempts < 1:
            raise ValueError("max_attempts must be positive")
        self.client, self.max_attempts = client, max_attempts
        self.attempt_results: dict[tuple[str, str], tuple[int, str]] = {}
        self._attempt_sequence = 0
        self.gate_blocked = 0
        self.rejected_only = 0
        self.cache_misses = 0   # 저장된 초안이 없어 건너뛴 횟수. 리플레이가 run.json limits 에 남긴다 (E5-07)
        self.failures = 0       # 프롬프트 읽기 · 클라이언트 실패로 초안을 못 받은 횟수 (E5-08, draft_failed)

    def attempt_mark(self) -> int:
        """현재 시도 위치를 반환해 이후 원본별 결과를 조회한다."""
        return self._attempt_sequence

    def attempt_status(self, doc_id: str, version: str, since: int) -> str | None:
        result = self.attempt_results.get((doc_id, version))
        return result[1] if result is not None and result[0] > since else None

    def draft(self, source: KnowledgeDoc, template: KnowledgeDoc, *,
              as_of: date | datetime | None = None, allow_replay: bool = False) -> DraftOutcome:
        self._attempt_sequence += 1
        sequence = self._attempt_sequence
        key = (source.id, source.version)
        def record(status: str) -> None:
            self.attempt_results[key] = (sequence, status)

        record("context_error")
        try:
            system, user = build_draft_context(source, template, as_of=as_of, allow_replay=allow_replay)
        except ContextError as error:
            if str(error) == "unsupported_prompt_item_id":
                self.failures += 1
                record("unsupported_prompt_item_id")
                _LOG.warning("draft_context_rejected code=unsupported_prompt_item_id")
                return DraftOutcome((), (), self.client.model, PROMPT_VERSION, 0)
            code = str(error) if str(error) in _CONTEXT_CODES else "context_error"
            _LOG.warning("draft_context_rejected code=%s exception=%s", code, type(error).__name__)
            return DraftOutcome((), (), self.client.model, PROMPT_VERSION, 0)
        except OSError as error:
            _LOG.warning("draft_context_rejected code=prompt_read_failed exception=%s", type(error).__name__)
            self.failures += 1
            record("prompt_read_failed")
            return DraftOutcome((), (), self.client.model, PROMPT_VERSION, 0)
        client_failed = False
        client = GuardedClient(self.client)
        for attempt in range(1, self.max_attempts + 1):
            try:
                result = _parse_envelope(client.complete(system, user))
            except ModelInputBlocked as error:
                self.gate_blocked += 1
                self.failures += 1
                record(f"model_input_blocked:{error.code}")
                _LOG.warning("draft_input_blocked code=%s", error.code)
                return DraftOutcome((), (), self.client.model, PROMPT_VERSION, 0)
            except FailClosedError:
                raise
            except LookupError as error:
                _LOG.warning("draft_cache_miss exception=%s", type(error).__name__)
                self.cache_misses += 1
                record("cache_miss")
                return DraftOutcome((), (), self.client.model, PROMPT_VERSION, attempt)
            except ValidationError as error:
                _LOG.warning("draft_schema_failed exception=%s", type(error).__name__)
                continue
            except Exception as error:
                # 외부 클라이언트 예외에는 본문·인증 정보가 들어갈 수 있다.
                _LOG.warning("draft_client_failed exception=%s", type(error).__name__)
                client_failed = True
                continue
            drafts, rejected = _validate_items(result.drafts, source, template)
            for index, reason in rejected:
                _LOG.warning("draft_rejected index=%d code=%s", index, reason)
            if not drafts:
                _LOG.warning("draft_no_valid_candidates")
            status = "valid" if drafts else "rejected_only" if rejected else "empty"
            if status == "rejected_only":
                self.rejected_only += 1
            record(status)
            return DraftOutcome(drafts, rejected, self.client.model, PROMPT_VERSION, attempt)
        if client_failed:   # 형식 오류만으로 끝난 경우는 모델 응답 결과라 세지 않는다
            self.failures += 1
        record("client_failed" if client_failed else "schema_failed")
        return DraftOutcome((), (), self.client.model, PROMPT_VERSION, self.max_attempts)


class CachedClient:
    # Keep the legacy cache fields in __dict__ for adapters that initialize them directly.
    __slots__ = ("__dict__", "__weakref__", "cache_observer")

    def __init__(self, inner: LlmClient | None, cache_dir: Path, *, model: str | None = None,
                 cache_observer: Callable[[bool], None] | None = None):
        if cache_dir.resolve().parts[-3:] != ("data", "mock", "llm_cache"):
            raise ValueError("cache_dir must be data/mock/llm_cache")
        self.inner, self.cache_dir = inner, cache_dir
        self.model = inner.model if inner else (model or _draft_model())
        self.cache_observer = cache_observer

    def _observe_cache(self, hit: bool) -> None:
        observer = getattr(self, "cache_observer", None)
        if observer is not None:
            try:
                observer(hit)
            except Exception as error:
                _LOG.debug("draft_cache_counter_failed %s", type(error).__name__)

    def complete(self, system: str, user: str) -> str:
        enforce_model_input(system, user)
        metadata = {"model": self.model, "prompt_version": PROMPT_VERSION}
        payload = json.dumps([self.model, PROMPT_VERSION, system, user], ensure_ascii=False)
        key = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        path = self.cache_dir / f"{key}.json"
        try:
            cached = json.loads(path.read_text(encoding="utf-8"))
            if all(cached.get(k) == v for k, v in metadata.items()) and isinstance(cached.get("response"), str):
                _parse_envelope(cached["response"])
                self._observe_cache(True)
                return cached["response"]
        except (OSError, ValueError, AttributeError):
            pass
        self._observe_cache(False)
        if self.inner is None:
            raise LookupError("draft_cache_miss")
        response = self.inner.complete(system, user)
        _parse_envelope(response)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(metadata | {"response": response}, ensure_ascii=False), encoding="utf-8", newline="\n")
        return response
