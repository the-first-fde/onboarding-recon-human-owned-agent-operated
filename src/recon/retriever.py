"""E4-05: 시점과 권한을 제한하는 결정론적 KMS 후보 검색."""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from recon.item_ids import item_id_sort_key
from recon.answer_markers import has_doc_answer_marker
from recon.knowledge import KnowledgeBase, KnowledgeDoc, KnowledgeKind, is_observable
from recon.mapper import redact
from recon.models import Event

QUOTE_MAX: int = 60
KIND_PRIORITY: tuple[str, ...] = (
    "policy", "procedure", "rule", "template", "history", "glossary",
)
Purpose = Literal["llm", "code"]
_KST = timezone(timedelta(hours=9))
KEYWORDS_MAX: int = 20
_STOPWORDS = frozenset(("그리고", "또는", "대한", "위한", "관련", "있는", "없는", "한다", "가림"))
_SUFFIXES = tuple(sorted((
    "에서는", "으로는", "에게는", "으로", "에서", "에게", "까지", "부터", "하고",
    "하며", "한다", "해야", "입니다", "합니다", "은", "는", "이", "가", "을", "를",
    "의", "에", "와", "과", "도", "로",
), key=len, reverse=True))


class RetrievalQuery(BaseModel):
    """메타데이터 또는 키워드 조건을 하나 이상 가진 검색 질의."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    item_ids: tuple[str, ...] = ()
    doc_ids: tuple[str, ...] = ()
    kinds: tuple[KnowledgeKind, ...] = ()
    keywords: tuple[str, ...] = ()

    @field_validator("keywords", "item_ids", "doc_ids")
    @classmethod
    def _strip_nonempty_values(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        stripped = tuple(value.strip() for value in values)
        if any(not value for value in stripped):
            raise ValueError("query values must not be blank")
        return stripped

    @model_validator(mode="after")
    def _has_condition(self) -> RetrievalQuery:
        if not any((self.item_ids, self.doc_ids, self.kinds, self.keywords)):
            raise ValueError("query must contain at least one condition")
        return self


class Candidate(BaseModel):
    """출처와 가림 처리된 인용을 가진 불변 후보. 상태 판정은 하지 않는다."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    doc_id: str
    kind: KnowledgeKind
    title: str
    source: str
    version: str
    effective_from: date
    effective_to: date | None
    matched_item_ids: tuple[str, ...]
    score: int
    ref: str
    quote: str = Field(max_length=QUOTE_MAX)


class Paragraph(BaseModel):
    """원문 문단과 해당 문서 판 안에서만 유효한 식별자.

    순번 기반 p<n> 앵커는 문단 추가·삭제에 따라 판 사이에서 달라질 수 있다.
    """

    model_config = ConfigDict(frozen=True, extra="forbid")
    anchor: str
    text: str


class ParagraphCandidate(Candidate):
    """문단 ref를 가진 읽기 전용 검색 후보."""

    paragraph: str


class RelatedParagraphs(BaseModel):
    """변경 원본 문단과 그에 관련된 후보 묶음."""

    model_config = ConfigDict(frozen=True, extra="forbid")
    source_ref: str
    source_quote: str = Field(max_length=QUOTE_MAX)
    keywords: tuple[str, ...]
    candidates: tuple[ParagraphCandidate, ...]


def _validate_inputs(as_of: date, purpose: Purpose, top_k: int) -> None:
    if isinstance(as_of, datetime):
        raise ValueError("as_of must be a date, not datetime")
    if top_k < 1:
        raise ValueError("top_k must be at least 1")
    if purpose not in ("llm", "code"):
        raise ValueError("purpose must be llm or code")


def _blocked_signal(signal: Event | None, as_of: date) -> bool:
    if signal is None:
        return False
    if signal.kind == "dm":
        return True
    timestamp = signal.ts
    if timestamp.tzinfo is None:
        timestamp = timestamp.replace(tzinfo=_KST)
    return timestamp.astimezone(_KST).date() > as_of


def _observation_cutoff(day: date, observed_as_of: datetime | None) -> datetime:
    if observed_as_of is None:
        raise ValueError('observed_as_of is required for date-based retrieval')
    if observed_as_of.utcoffset() is None:
        raise ValueError('observed_as_of must be timezone-aware')
    if observed_as_of.astimezone(_KST).date() != day:
        raise ValueError('observed_as_of must match as_of KST date')
    return observed_as_of


def _is_accessible(doc: KnowledgeDoc, as_of: date, purpose: Purpose) -> bool:
    return is_effective(doc, as_of) and (
        purpose == "code" or doc.access_scope != "code_only"
    )


def is_effective(doc: KnowledgeDoc, as_of: date) -> bool:
    return doc.effective_from <= as_of and (
        doc.effective_to is None or as_of < doc.effective_to
    )


def _score(doc: KnowledgeDoc, query: RetrievalQuery) -> int:
    title, body = doc.title.casefold(), doc.body.casefold()
    return (
        3 * len(set(doc.item_ids) & set(query.item_ids))
        + 3 * (doc.id in query.doc_ids)
        + (doc.kind in query.kinds)
        + sum(2 * (keyword in title) + (keyword in body)
              for keyword in {word.casefold() for word in query.keywords})
    )


def _quote(body: str, keywords: tuple[str, ...]) -> str:
    return _quote_normalized(body, tuple(word.casefold() for word in keywords))


def _quote_normalized(body: str, words: tuple[str, ...]) -> str:
    lines = [line.strip() for line in body.splitlines() if line.strip()]
    line = next(
        (line for line in lines if any(word in line.casefold() for word in words)),
        lines[0] if lines else "",
    )
    return redact(line)[:QUOTE_MAX]


def retrieve(
    kb: KnowledgeBase,
    query: RetrievalQuery,
    *,
    as_of: date,
    purpose: Purpose = "llm",
    top_k: int = 5,
    signal: Event | None = None,
    observed_as_of: datetime | None = None,
) -> tuple[Candidate, ...]:
    """주어진 지식 집합에서 유효하고 권한이 있는 양수 점수 후보만 반환한다."""
    _validate_inputs(as_of, purpose, top_k)
    kb = kb.observable(_observation_cutoff(as_of, observed_as_of))
    if _blocked_signal(signal, as_of):
        return ()

    return rank_documents(kb.docs, query, as_of=as_of, purpose=purpose, top_k=top_k)


def rank_documents(docs, query: RetrievalQuery, *, as_of: date, purpose: Purpose, top_k: int):
    """Rank content with applicability/access filters; observation is audited by the caller."""
    candidates = []
    for doc in docs:
        if not _is_accessible(doc, as_of, purpose):
            continue
        score = _score(doc, query)
        if score <= 0:
            continue
        candidates.append(Candidate(
            doc_id=doc.id, kind=doc.kind, title=doc.title, source=doc.source,
            version=doc.version, effective_from=doc.effective_from,
            effective_to=doc.effective_to,
            matched_item_ids=tuple(sorted(set(doc.item_ids) & set(query.item_ids), key=item_id_sort_key)),
            score=score, ref=f"kms:{doc.id}@{doc.version}", quote=_quote(doc.body, query.keywords),
        ))
    candidates.sort(key=lambda candidate: (
        -candidate.score, KIND_PRIORITY.index(candidate.kind), candidate.doc_id,
    ))
    return tuple(candidates[:top_k])


def _table_cells(line: str) -> tuple[str, ...]:
    if not line.strip().startswith("|"):
        return ()
    row = line.strip().removeprefix("|").removesuffix("|")
    return tuple(cell.strip() for cell in row.split("|"))


def _table_separator(line: str) -> bool:
    cells = _table_cells(line)
    return bool(cells) and all(
        len(cell.strip(":")) >= 3 and set(cell.strip(":")) == {"-"} for cell in cells
    )


def _content_lines(body: str) -> tuple[str, ...]:
    lines = []
    in_comment = False
    for raw in body.splitlines():
        line = raw.strip()
        if in_comment or line.startswith("<!--"):
            in_comment = "-->" not in line
            lines.append("")
            continue
        lines.append("" if line.startswith("#") else line)
    return tuple(lines)


def split_paragraphs(doc: KnowledgeDoc) -> tuple[Paragraph, ...]:
    """표 행 및 빈 줄로 나뉜 산문을 본문 순서대로 나눈다.

    앵커는 해당 문서 판 안에서만 유효하며 p<n>은 판 사이의 동일성을 보장하지 않는다.
    """
    paragraphs = []
    used_item_anchors: set[str] = set()
    prose: list[str] = []
    lines = _content_lines(doc.body)
    for index, line in enumerate((*lines, "")):
        cells = _table_cells(line)
        if not line or cells:
            if prose:
                paragraphs.append(Paragraph(anchor=f"p{len(paragraphs) + 1}", text="\n".join(prose)))
                prose = []
        else:
            prose.append(line)
            continue
        if not cells or _table_separator(line):
            continue
        if index + 1 < len(lines) and _table_separator(lines[index + 1]):
            continue
        anchor = f"p{len(paragraphs) + 1}"
        if cells[0] in doc.item_ids and cells[0] not in used_item_anchors:
            anchor = cells[0]
            used_item_anchors.add(anchor)
        paragraphs.append(Paragraph(anchor=anchor, text=line))
    return tuple(paragraphs)


def _keyword_token(token: str) -> str:
    for suffix in _SUFFIXES:
        if token.endswith(suffix) and len(token) - len(suffix) >= 2:
            return token[:-len(suffix)]
    return token


def extract_keywords(text: str) -> tuple[str, ...]:
    """한글·영문·숫자 토큰에 고정 꼬리/불용어 규칙을 적용한다."""
    chars = (
        char if ("가" <= char <= "힣" or "a" <= char <= "z" or "0" <= char <= "9")
        else " " for char in text.casefold()
    )
    keywords: list[str] = []
    for token in "".join(chars).split():
        word = _keyword_token(token)
        if len(word) < 2 or token in _STOPWORDS or word in _STOPWORDS or word in keywords:
            continue
        keywords.append(word)
        if len(keywords) == KEYWORDS_MAX:
            break
    return tuple(keywords)


def has_answer_markers(doc: KnowledgeDoc) -> bool:
    """문서의 정답 표지를 검색과 평가에서 같은 기준으로 검사한다."""
    return has_doc_answer_marker(doc.id, doc.source, doc.path, doc.body)


def _paragraph_candidate(
    doc: KnowledgeDoc, paragraph: Paragraph, query: RetrievalQuery,
    words: tuple[str, ...],
) -> ParagraphCandidate | None:
    matched = (paragraph.anchor,) if paragraph.anchor in query.item_ids else ()
    text = paragraph.text.casefold()
    score = 3 * bool(matched) + sum(word in text for word in words)
    if score <= 0:
        return None
    return ParagraphCandidate(
        doc_id=doc.id, kind=doc.kind, title=doc.title, source=doc.source,
        version=doc.version, effective_from=doc.effective_from, effective_to=doc.effective_to,
        matched_item_ids=matched, score=score,
        ref=f"kms:{doc.id}@{doc.version}#{paragraph.anchor}",
        quote=_quote_normalized(paragraph.text, words), paragraph=paragraph.anchor,
    )


def retrieve_paragraphs(
    kb: KnowledgeBase, query: RetrievalQuery, *, as_of: date,
    purpose: Purpose = "llm", top_k: int = 5, signal: Event | None = None,
    exclude_doc_ids: tuple[str, ...] = (),
    observed_as_of: datetime | None = None,
) -> tuple[ParagraphCandidate, ...]:
    """유효한 문단을 검색하며 문서 ID와 종류는 필터로만 사용한다."""
    _validate_inputs(as_of, purpose, top_k)
    kb = kb.observable(_observation_cutoff(as_of, observed_as_of))
    if not query.item_ids and not query.keywords:
        raise ValueError("paragraph query requires item_ids or keywords")
    if _blocked_signal(signal, as_of):
        return ()
    return rank_paragraphs(kb.docs, query, as_of=as_of, purpose=purpose, top_k=top_k,
                           exclude_doc_ids=exclude_doc_ids)


def rank_paragraphs(docs, query: RetrievalQuery, *, as_of: date, purpose: Purpose,
                    top_k: int, exclude_doc_ids: tuple[str, ...] = ()):
    """Shared content ranking for guarded retrieval and explicitly audited diagnostics."""
    words = tuple(dict.fromkeys(word.casefold() for word in query.keywords))
    candidates = []
    for doc in docs:
        if not _is_accessible(doc, as_of, purpose) or has_answer_markers(doc):
            continue
        if doc.id in exclude_doc_ids or (query.doc_ids and doc.id not in query.doc_ids):
            continue
        if query.kinds and doc.kind not in query.kinds:
            continue
        for index, paragraph in enumerate(split_paragraphs(doc)):
            candidate = _paragraph_candidate(doc, paragraph, query, words)
            if candidate is not None:
                candidates.append((candidate, index))
    candidates.sort(key=lambda entry: (
        -entry[0].score, KIND_PRIORITY.index(entry[0].kind), entry[0].doc_id, entry[1],
    ))
    return tuple(candidate for candidate, _ in candidates[:top_k])


def _validate_source(source: KnowledgeDoc, as_of: date) -> None:
    if source.access_scope == "code_only":
        raise ValueError("knowledge_access_denied")
    if source.effective_from > as_of:
        raise ValueError("future_knowledge")
    if has_answer_markers(source):
        raise ValueError("answer_markers")


def related_paragraphs(
    kb: KnowledgeBase, source: KnowledgeDoc, *, as_of: date,
    purpose: Purpose = "llm", top_k: int = 5, signal: Event | None = None,
    observed_as_of: datetime | None = None,
) -> tuple[RelatedParagraphs, ...]:
    """변경 원본 문단별로 자신을 제외한 관련 후보를 모은다."""
    _validate_inputs(as_of, purpose, top_k)
    kb = kb.observable(_observation_cutoff(as_of, observed_as_of))
    _validate_source(source, as_of)
    if not is_observable(source, _observation_cutoff(as_of, observed_as_of),
                         allow_replay=kb.allow_replay):
        raise ValueError('future_knowledge')
    if _blocked_signal(signal, as_of):
        return ()
    results = []
    for paragraph in split_paragraphs(source):
        keywords = extract_keywords(redact(paragraph.text))
        candidates = retrieve_paragraphs(
            kb, RetrievalQuery(keywords=keywords), as_of=as_of, purpose=purpose,
            top_k=top_k, signal=signal, exclude_doc_ids=(source.id,), observed_as_of=observed_as_of,
        ) if keywords else ()
        results.append(RelatedParagraphs(
            source_ref=f"kms:{source.id}@{source.version}#{paragraph.anchor}",
            source_quote=_quote(paragraph.text, keywords), keywords=keywords, candidates=candidates,
        ))
    return tuple(results)


# Compatibility for existing callers; diagnostic clients use the public name.
_is_effective = is_effective
