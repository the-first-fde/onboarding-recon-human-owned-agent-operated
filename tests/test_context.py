"""E4-06: 합성 입력만 사용하는 Context Builder 계약·격리 검증."""
from collection_helpers import synthetic_cutoff
import ast
import inspect
import json
from datetime import date
from pathlib import Path

import pytest
import yaml
from pydantic import BaseModel, ValidationError

import recon.context as context
from recon.context import (
    CandidateItem, ContextBudget, ContextError, SLOT_ORDER, build_context,
)
from recon.knowledge import KnowledgeBase, load_knowledge
from recon.mapper import redact
from recon.models import Case, Event, MappingResult
from recon.retriever import RetrievalQuery

DAY = date(2026, 11, 19)


class Draft(BaseModel):
    draft: str


def event(ref="current", **changes):
    return Event(**({
        "ts": "2026-11-19T12:00:00+09:00", "channel": "chat",
        "kind": "space_post", "ref": ref, "source": "synthetic/chat",
        "text": "가상 안내", "case_hint": "가상하나",
    } | changes))


@pytest.fixture
def inputs(tmp_path):
    rows = [
        {"id": "checklist", "version": version,
         "effective_from": start, "effective_to": end, "body": version + " 안내"}
        for version, start, end in [
            ("v3", "2026-07-01", "2026-09-03"),
            ("v3.1", "2026-09-03", "2026-11-19"),
            ("v3.2", "2026-11-19", None),
        ]
    ] + [
        {"id": "alpha", "body": "가" * 80},
        {"id": "omega", "body": "다른 가상 지식"},
        {"id": "private", "access_scope": "code_only", "body": "PRIVATE_SENTINEL"},
    ]
    for index, changes in enumerate(rows):
        meta = {"observed_at": "2000-01-01T00:00:00+09:00",
            "kind": "policy", "title": "가상 규칙", "source": "synthetic/policy",
            "version": "v1", "effective_from": "2026-01-01", "effective_to": None,
            "item_ids": ["ON-01"], "access_scope": "llm_allowed",
        'observed_basis': 'manifest', 'observed_precision': 'second', 'observed_kind': 'observed'} | changes
        body = meta.pop("body")
        (tmp_path / f"{index}.md").write_text(
            "---\n" + yaml.safe_dump(meta, allow_unicode=True) + "---\n" + body,
            encoding="utf-8",
        )
    cases = [Case(
        case_id=f"case-{index}", name=name, confirmed_on="2026-10-01",
        start_on="2026-11-01", career=False, laptop=True,
        first_office_day="2026-11-02", leader="LEADER_SENTINEL", buddy="BUDDY_SENTINEL",
    ) for index, name in enumerate(("가상하나", "가상둘"))]
    return dict(
        instructions="가상 문장을 후보 항목에 연결한다. 예시: 가상 안내 → ON-01.",
        event=event(), cases=cases,
        candidates=[CandidateItem(item_id="ON-02", name="가상 두번째", owner="인사"),
                    CandidateItem(item_id="ON-01", name="가상 첫번째", owner="총무")],
        kb=load_knowledge(tmp_path), query=RetrievalQuery(item_ids=("ON-01",)),
        history=[event("old", ts="2026-11-18T12:00:00+09:00"),
                 event("recent", ts="2026-11-19T11:00:00+09:00")],
        output_model=MappingResult, as_of=DAY,
    observed_as_of=synthetic_cutoff(DAY))


def slot(bundle, id_):
    return next(s for s in bundle.slots if s.id == id_)


def test_order_determinism_provenance_and_render(inputs):
    first = build_context(**inputs)
    shuffled = inputs | {
        "cases": list(reversed(inputs["cases"])),
        "candidates": list(reversed(inputs["candidates"])),
        "history": list(reversed(inputs["history"])),
        "kb": KnowledgeBase(tuple(reversed(inputs["kb"].docs))),
    }
    second = build_context(**shuffled)
    assert first.model_dump_json() == second.model_dump_json()
    assert first.render() == second.render()
    assert tuple(s.id for s in first.slots) == SLOT_ORDER == tuple(f"S{i}" for i in range(1, 7))
    assert slot(first, "S1").text == inputs["instructions"]
    system, user = first.render()
    assert system.index(inputs["instructions"]) < system.index('"properties"')
    assert [user.index(slot(first, id_).text) for id_ in ("S2", "S3", "S4", "S5")] == sorted(
        user.index(slot(first, id_).text) for id_ in ("S2", "S3", "S4", "S5"))
    assert slot(first, "S5").refs == ("current",)
    assert slot(first, "S4").refs == ("old", "recent")
    assert set(slot(first, "S3").refs) == {"kms:alpha@v1", "kms:checklist@v3.2", "kms:omega@v1"}
    assert first.total_chars == sum(map(len, first.render()))
    assert all(s.chars == len(s.text) for s in first.slots)
    assert "LEADER_SENTINEL" not in user and "BUDDY_SENTINEL" not in user
    assert "confirmed_on" not in slot(first, "S2").text
    assert "PRIVATE_SENTINEL" not in user
    assert "v3.1" not in user


@pytest.mark.parametrize("model", [MappingResult, Draft])
def test_caller_schema_and_frozen_models(inputs, model):
    bundle = build_context(**(inputs | {"output_model": model}))
    assert json.loads(slot(bundle, "S6").text) == model.model_json_schema()
    for obj, field, value in [
        (bundle, "total_chars", 0), (bundle.slots[0], "text", "changed"),
        (inputs["candidates"][0], "name", "changed"), (ContextBudget(), "total", 0),
    ]:
        with pytest.raises(ValidationError):
            setattr(obj, field, value)


def test_redaction_for_all_rendered_fields_and_quote_limits(inputs):
    pii = " ".join(("-".join(("010", "0000", "0000")), "fake@example.com",
                    "-".join(("900101", "1234567"))))
    kb = KnowledgeBase(tuple(doc.model_copy(update={"body": pii + "가" * 80,
                                                   "source": "fake@example.com"})
                             for doc in inputs["kb"].docs))
    bundle = build_context(**(inputs | {
        "kb": kb, "event": event(text=pii, actor="fake@example.com", title=pii),
        "history": [event("prior", text=pii + "가" * 80)],
        "candidates": [CandidateItem(item_id="ON-01", name=pii, owner=pii)],
    }))
    rendered = "".join(bundle.render())
    # 검증된 출처 ref는 보존하고, 자유 텍스트의 개인정보 부재를 검사한다.
    without_refs = rendered
    for section in bundle.slots:
        for ref in section.refs:
            without_refs = without_refs.replace(ref, "REFERENCE")
    assert redact(without_refs) == without_refs
    assert pii not in rendered
    assert "[가림]" in rendered
    for id_ in ("S3", "S4"):
        assert all(len(row["quote"]) <= context.QUOTE_MAX for row in json.loads(slot(bundle, id_).text))


@pytest.mark.parametrize("changes", [
    {"kind": "dm"}, {"ts": "2026-11-20T00:00:00+09:00"},
    {"ts": "2026-11-19T15:00:00+00:00"},
])
def test_current_event_rejected_without_body_in_error(inputs, changes):
    with pytest.raises(ContextError) as exc:
        build_context(**(inputs | {"event": event(text="SECRET_BODY", **changes)}))
    assert "SECRET_BODY" not in str(exc.value)


def test_history_filters_and_kst_comparison(inputs):
    history = [event("dm", kind="dm"), event("future", ts="2026-11-19T12:00:01+09:00"),
               event("other", case_hint="다른 가상인"), event("case-id", case_hint="case-0"),
               event("unknown", case_hint=None), event("utc", ts="2026-11-19T02:59:00+00:00"),
               event("naive", ts="2026-11-19T11:58:00"), event("current")]
    bundle = build_context(**(inputs | {"history": history}))
    assert set(slot(bundle, "S4").refs) == {"unknown", "utc", "naive"}
    assert {"dm", "future", "other", "case-id", "current"} <= set(bundle.dropped_refs)


def test_retrieve_is_called_with_llm_and_current_signal(inputs, monkeypatch):
    original = context.retrieve
    calls = []
    def spy(kb, query, **kwargs):
        calls.append(kwargs)
        return original(kb, query, **kwargs)
    monkeypatch.setattr(context, "retrieve", spy)
    build_context(**inputs)
    assert calls == [dict(as_of=DAY, purpose="llm", top_k=5, signal=inputs["event"], observed_as_of=synthetic_cutoff(DAY))]
    assert "purpose" not in inspect.signature(build_context).parameters


def test_version_boundaries_and_empty_knowledge(inputs):
    for day, expected in [("2026-09-02", "v3"), ("2026-09-03", "v3.1"),
                          ("2026-11-19", "v3.2")]:
        bundle = build_context(**(inputs | {
            "as_of": date.fromisoformat(day), "observed_as_of": synthetic_cutoff(date.fromisoformat(day)), "event": event(ts=day + "T12:00:00"),
            "history": [], "query": RetrievalQuery(doc_ids=("checklist",)),
        }))
        assert slot(bundle, "S3").refs == ("kms:checklist@" + expected,)
    bundle = build_context(**(inputs | {"kb": KnowledgeBase(())}))
    assert slot(bundle, "S3").refs == ()
    assert "후보 없음" in slot(bundle, "S3").text


def test_slot_and_total_budgets_drop_lowest_rank_and_oldest(inputs):
    full = build_context(**inputs)
    knowledge_rows = json.loads(slot(full, "S3").text)
    one_knowledge = len(json.dumps(knowledge_rows[:1], ensure_ascii=False, sort_keys=True,
                                   separators=(",", ":")))
    history_rows = json.loads(slot(full, "S4").text)
    one_history = len(json.dumps(history_rows[-1:], ensure_ascii=False, sort_keys=True,
                                 separators=(",", ":")))
    small = build_context(**inputs, budget=ContextBudget(
        total=6000, knowledge=one_knowledge, history=one_history))
    assert slot(small, "S3").refs == slot(full, "S3").refs[:1]
    assert slot(small, "S4").refs == ("recent",)
    assert set(slot(full, "S3").refs[1:]) | {"old"} <= set(small.dropped_refs)
    assert slot(small, "S3").chars <= one_knowledge
    assert slot(small, "S4").chars <= one_history
    # 전체 예산에서도 S3의 낮은 순위, S4의 오래된 이력부터 뺀다.
    reduced = build_context(**inputs, budget=ContextBudget(total=full.total_chars - 1))
    assert slot(reduced, "S3").refs == slot(full, "S3").refs[:-1]
    assert slot(reduced, "S4").refs == slot(full, "S4").refs
    assert reduced.total_chars <= full.total_chars - 1
    assert reduced.dropped_refs == slot(full, "S3").refs[-1:]
    no_knowledge = build_context(**inputs, budget=ContextBudget(knowledge=0))
    reduced_history = build_context(**inputs, budget=ContextBudget(
        total=no_knowledge.total_chars - 1, knowledge=0))
    assert slot(reduced_history, "S4").refs == ("recent",)
    assert set(reduced_history.dropped_refs) == set(slot(full, "S3").refs) | {"old"}
    with pytest.raises(ContextError):
        build_context(**inputs, budget=ContextBudget(total=1))
    assert build_context(**inputs, budget=ContextBudget(total=full.total_chars)) == full


@pytest.mark.parametrize("location", ["event", "history", "kb"])
@pytest.mark.parametrize("field", ["ref", "source"])
@pytest.mark.parametrize("marker", ["ground_truth", "LABELS"])
def test_answer_markers_fail_even_in_excluded_inputs(inputs, location, field, marker):
    if location == "kb":
        update = {"id" if field == "ref" else field: "synthetic/" + marker}
        kb = KnowledgeBase(tuple(doc.model_copy(update=update) for doc in inputs["kb"].docs))
        changes = {"kb": kb}
    else:
        blocked = event(**{field: "synthetic/" + marker, "kind": "dm", "text": "SECRET_BODY"})
        changes = {location: [blocked] if location == "history" else blocked}
    with pytest.raises(ContextError) as exc:
        build_context(**(inputs | changes))
    assert "SECRET_BODY" not in str(exc.value)


@pytest.mark.parametrize("ids", [[], [f"ON-{i:02d}" for i in range(1, 17)],
                                 ["ON-00"], ["ON-057"], ["ON-1"], ["ON-01", "ON-01"]])
def test_invalid_candidates(inputs, ids):
    with pytest.raises(ContextError):
        build_context(**(inputs | {"candidates": [
            CandidateItem(item_id=id_, name="가상 항목", owner="총무") for id_ in ids]}))


def test_unredactable_write_slots_are_rejected(inputs):
    with pytest.raises(ContextError):
        build_context(**(inputs | {"instructions": "가상 연락 fake@example.com"}))


def test_no_io_or_logging(inputs, monkeypatch, capsys, caplog):
    def forbidden(*args, **kwargs):
        pytest.fail("Context builder must not perform I/O")
    monkeypatch.setattr("builtins.open", forbidden)
    monkeypatch.setattr(Path, "open", forbidden)
    assert build_context(**inputs)
    assert capsys.readouterr() == ("", "") and caplog.text == ""


def test_only_local_dependencies():
    tree = ast.parse(Path(context.__file__).read_text(encoding="utf-8"))
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.add(node.module)
    assert imports <= {"__future__", "collections.abc", "datetime", "json", "typing",
                       "pydantic", "recon.models", "recon.mapper", "recon.knowledge",
                       "recon.retriever", "recon.item_ids", "recon.answer_markers"}


def test_original_refs_are_rendered_even_with_at_sign(inputs):
    bundle = build_context(**(inputs | {
        "event": event("notice@v1.0"),
        "history": [event("prior@v1.0")],
    }))
    for id_ in ("S3", "S4", "S5"):
        section = slot(bundle, id_)
        payload = json.loads(section.text)
        rows = payload if isinstance(payload, list) else [payload]
        assert tuple(row["ref"] for row in rows) == section.refs
        assert all(ref in bundle.render()[1] for ref in section.refs)
    assert "kms:checklist@v3.2" in slot(bundle, "S3").text


@pytest.mark.parametrize("update", [{"id": "bad@id"}, {"version": ""},
                                     {"version": "bad version"}])
def test_invalid_knowledge_ref_format_is_rejected(inputs, update):
    doc = inputs["kb"].docs[0].model_copy(update=update)
    with pytest.raises(ContextError):
        build_context(**(inputs | {"kb": KnowledgeBase((doc,))}))


def test_current_metadata_allowlist(inputs):
    bundle = build_context(**(inputs | {"event": event(
        source="SOURCE_SENTINEL", target="TARGET_SENTINEL", case_hint="가상하나",
    )}))
    current = json.loads(slot(bundle, "S5").text)
    assert set(current) == {"ts", "channel", "kind", "ref", "actor", "title", "text"}
    assert "SOURCE_SENTINEL" not in slot(bundle, "S5").text
    assert "TARGET_SENTINEL" not in slot(bundle, "S5").text


def test_current_event_outside_allowed_case_names_is_rejected(inputs):
    with pytest.raises(ContextError) as exc:
        build_context(**(inputs | {"event": event(case_hint="다른 가상인", text="SECRET_BODY")}))
    assert "SECRET_BODY" not in str(exc.value)
    assert build_context(**(inputs | {"event": event(case_hint=None)}))


def test_empty_knowledge_distinguishes_no_match_from_budget_omission(inputs):
    marker = "후보 없음(예산 초과로 생략)"
    budget = ContextBudget(knowledge=len(marker))
    truncated = build_context(**inputs, budget=budget)
    empty = build_context(**(inputs | {"kb": KnowledgeBase(())}), budget=budget)
    assert slot(truncated, "S3").text == marker
    assert slot(empty, "S3").text == "후보 없음"
    assert slot(truncated, "S3").chars <= budget.knowledge
    full = build_context(**inputs)
    assert set(truncated.dropped_refs) == set(slot(full, "S3").refs)
    assert slot(build_context(**inputs, budget=ContextBudget(knowledge=0)), "S3").text == ""
    # 전체 예산으로 마지막 행을 제거했을 때도 생략 표기를 유지한다.
    reduced = build_context(**inputs, budget=ContextBudget(total=truncated.total_chars))
    assert slot(reduced, "S3").text == marker
    assert slot(reduced, "S4").refs == slot(full, "S4").refs
    assert set(reduced.dropped_refs) == set(slot(full, "S3").refs)


@pytest.mark.parametrize("ref", [
    "alpha@v1", "other:alpha@v1", "KMS:alpha@v1", "kms:omega@v1",
    "kms:alpha@v2", "kms:alpha@v1@extra", "kms:@v1", "kms:alpha@",
    " kms:alpha@v1", "kms:alpha@v1 ",
])
def test_candidate_ref_must_match_kms_doc_id_and_version(inputs, monkeypatch, ref):
    candidate = context.retrieve(
        inputs["kb"], RetrievalQuery(doc_ids=("alpha",)), as_of=DAY,
    observed_as_of=synthetic_cutoff(DAY))[0]
    monkeypatch.setattr(context, "retrieve", lambda *args, **kwargs: (
        candidate.model_copy(update={"ref": ref}),
    ))
    with pytest.raises(ContextError, match="^knowledge ref must use id@version$"):
        build_context(**inputs)


def test_kms_refs_preserved_in_s3_and_current_event_ref_unchanged(inputs):
    bundle = build_context(**inputs)
    knowledge = slot(bundle, "S3")
    expected = ("kms:alpha@v1", "kms:checklist@v3.2", "kms:omega@v1")
    assert knowledge.refs == expected
    assert tuple(row["ref"] for row in json.loads(knowledge.text)) == expected
    assert all(ref in bundle.render()[1] for ref in expected)
    assert slot(bundle, "S5").refs == (inputs["event"].ref,)
    assert json.loads(slot(bundle, "S5").text)["ref"] == inputs["event"].ref


def test_extended_candidates_order(inputs):
    candidates = [CandidateItem(item_id=item_id, name="합성 항목", owner="총무")
                  for item_id in ("ON-100", "ON-57")]
    bundle = build_context(**(inputs | {"candidates": candidates}))
    text = slot(bundle, "S2").text
    assert text.index("ON-57") < text.index("ON-100")
