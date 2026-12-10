"""E4-05: tmp_path 합성 지식만 사용하는 후보 검색 검증."""
from collection_helpers import synthetic_cutoff
import ast
from datetime import date, datetime
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

import recon.retriever as retriever
from recon.knowledge import KnowledgeBase, load_knowledge
from recon.models import Event
from recon.retriever import Candidate, RetrievalQuery, retrieve

DAY = date(2026, 11, 19)


@pytest.fixture
def knowledge_factory(tmp_path):
    def build(rows):
        for index, changes in enumerate(rows):
            meta = {"observed_at": "2000-01-01T00:00:00+09:00",
                "id": f"doc-{index}", "kind": "policy", "title": "Synthetic policy",
                "source": "synthetic/policy.md", "version": "v1",
                "effective_from": "2026-01-01", "effective_to": None,
                "item_ids": ["ON-01"], "access_scope": "llm_allowed",
            'observed_basis': 'manifest', 'observed_precision': 'second', 'observed_kind': 'observed'} | changes
            body = meta.pop("body", "Synthetic knowledge\n")
            (tmp_path / f"{index}.md").write_text(
                "---\n" + yaml.safe_dump(meta) + "---\n" + body, encoding="utf-8",
            )
        return load_knowledge(tmp_path)
    return build


@pytest.fixture
def versions(knowledge_factory):
    return knowledge_factory([
        {"observed_at": "2000-01-01T00:00:00+09:00", "id": "checklist", "kind": "template", "version": version,
         "effective_from": start, "effective_to": end, 'observed_basis': 'manifest', 'observed_precision': 'second', 'observed_kind': 'observed'}
        for version, start, end in [
            ("v3", "2026-07-01", "2026-09-03"),
            ("v3.1", "2026-09-03", "2026-11-19"),
            ("v3.2", "2026-11-19", None),
        ]
    ] + [
        {"id": "policy"}, {"id": "glossary", "kind": "glossary"},
        {"id": "internal", "access_scope": "code_only"},
    ])


@pytest.mark.parametrize(("day", "expected"), [
    ("2026-06-30", None), ("2026-07-01", "v3"), ("2026-09-02", "v3"),
    ("2026-09-03", "v3.1"), ("2026-11-18", "v3.1"),
    ("2026-11-19", "v3.2"), ("2027-01-01", "v3.2"),
])
def test_effective_versions(versions, day, expected):
    result = retrieve(versions, RetrievalQuery(doc_ids=("checklist",)), as_of=date.fromisoformat(day), observed_as_of=synthetic_cutoff(date.fromisoformat(day)))
    assert isinstance(result, tuple)
    assert [c.version for c in result] == ([] if expected is None else [expected])


@pytest.mark.parametrize("day,version,effective_to", [
    (date(2026, 9, 2), "v3", date(2026, 9, 3)),
    (date(2026, 11, 18), "v3.1", date(2026, 11, 19)),
    (DAY, "v3.2", None),
])
def test_candidate_preserves_effective_to_and_kms_ref(versions, day, version, effective_to):
    candidate, = retrieve(versions, RetrievalQuery(doc_ids=("checklist",)), as_of=day, observed_as_of=synthetic_cutoff(day))
    assert candidate.version == version
    assert candidate.effective_to == effective_to
    assert candidate.model_dump()["effective_to"] == effective_to
    assert candidate.ref == f"kms:checklist@{version}"


def test_scores_metadata_and_provenance(knowledge_factory):
    kb = knowledge_factory([{
        "id": "sample", "title": "ALPHA beta", "body": "alpha alpha\nBETA details",
        "item_ids": ["ON-02", "ON-01"],
    }, {"id": "irrelevant", "item_ids": [], "kind": "history"}])
    query = RetrievalQuery(item_ids=("ON-01", "ON-02"), doc_ids=("sample",),
                           kinds=("policy",), keywords=("alpha", "beta"))
    result = retrieve(kb, query, as_of=DAY, observed_as_of=synthetic_cutoff(DAY))
    assert len(result) == 1
    assert result[0].model_dump() == {
        "doc_id": "sample", "kind": "policy", "title": "ALPHA beta",
        "source": "synthetic/policy.md", "version": "v1", "effective_from": date(2026, 1, 1),
        "effective_to": None, "matched_item_ids": ("ON-01", "ON-02"), "score": 16,
        "ref": "kms:sample@v1", "quote": "alpha alpha",
    }
    assert retrieve(kb, RetrievalQuery(keywords=("missing",)), as_of=DAY, observed_as_of=synthetic_cutoff(DAY)) == ()


@pytest.mark.parametrize("field,value,expected", [
    ("item_ids", ("ON-01",), ["policy", "checklist", "glossary"]),
    ("doc_ids", ("checklist",), ["checklist"]),
    ("kinds", ("template",), ["checklist"]),
])
def test_metadata_only(versions, field, value, expected):
    result = retrieve(versions, RetrievalQuery(**{field: value}), as_of=DAY, observed_as_of=synthetic_cutoff(DAY))
    assert [c.doc_id for c in result] == expected


def test_order_and_top_k_are_independent_of_input_order(knowledge_factory):
    kinds = ("policy", "procedure", "rule", "template", "history", "glossary")
    kb = knowledge_factory([
        {"id": id_, "kind": kind, "body": "Beta match\nAlpha match"}
        for kind in reversed(kinds) for id_ in (f"z-{kind}", f"a-{kind}")
    ] + [{"id": "winner", "title": "Alpha Beta", "body": "Beta match\nAlpha match"}])
    query = RetrievalQuery(keywords=("alpha", "beta"))
    result = retrieve(kb, query, as_of=DAY, top_k=20, observed_as_of=synthetic_cutoff(DAY))
    assert [c.doc_id for c in result] == ["winner"] + [
        f"{prefix}-{kind}" for kind in kinds for prefix in ("a", "z")
    ]
    reverse = retrieve(KnowledgeBase(tuple(reversed(kb.docs))),
                       RetrievalQuery(keywords=("beta", "alpha")), as_of=DAY, top_k=20, observed_as_of=synthetic_cutoff(DAY))
    assert reverse == result
    assert retrieve(kb, query, as_of=DAY, top_k=2, observed_as_of=synthetic_cutoff(DAY)) == result[:2]


@pytest.mark.parametrize("body,keywords,expected", [
    ("\n First line\nMatching KEYWORD\n", ("keyword",), "Matching KEYWORD"),
    ("\n First line\nSecond line", ("absent",), "First line"),
    ("\n First line\nSecond line", (), "First line"),
    ("\n \t\n", (), ""),
    ("", (), ""),
    ("연락 " + "-".join(("010", "0000", "0000")) + " fake@example.com "
     + "-".join(("900101", "1234567")) + " " + "가" * 80,
     (), ("연락 [가림] [가림] [가림] " + "가" * 80)[:60]),
    ("가" * 55 + " fake@example.com", (), ("가" * 55 + " [가림]")[:60]),
])
def test_quote_selection_redaction_and_limit(knowledge_factory, body, keywords, expected):
    kb = knowledge_factory([{"body": body}])
    candidate, = retrieve(kb, RetrievalQuery(item_ids=("ON-01",), keywords=keywords), as_of=DAY, observed_as_of=synthetic_cutoff(DAY))
    assert candidate.quote == expected
    assert len(candidate.quote) <= 60


def test_access_scope(versions):
    query = RetrievalQuery(doc_ids=("internal",))
    assert retrieve(versions, query, as_of=DAY, observed_as_of=synthetic_cutoff(DAY)) == ()
    assert retrieve(versions, query, as_of=DAY, purpose="llm", observed_as_of=synthetic_cutoff(DAY)) == ()
    assert [c.doc_id for c in retrieve(versions, query, as_of=DAY, purpose="code", observed_as_of=synthetic_cutoff(DAY))] == ["internal"]


@pytest.mark.parametrize("kind,ts,blocked", [
    ("dm", "2026-11-19T12:00:00+09:00", True),
    ("dm", "2026-11-18T12:00:00+09:00", True),
    ("space_post", "2026-11-20T00:00:00+09:00", True),
    ("space_post", "2026-11-19T23:59:59+09:00", False),
    ("space_post", "2026-11-19T15:00:00+00:00", True),
    ("space_post", "2026-11-19T14:59:59+00:00", False),
    ("space_post", "2026-11-20T00:00:00", True),
    ("space_post", "2026-11-19T23:59:59", False),
])
def test_signal_guard(versions, kind, ts, blocked):
    signal = Event(ts=ts, channel="chat", kind=kind, ref="synthetic-event",
                   actor="가상 총무", target="가상 인사", text="가상 입사자 변경 안내")
    result = retrieve(versions, RetrievalQuery(doc_ids=("checklist",)), as_of=DAY, signal=signal, observed_as_of=synthetic_cutoff(DAY))
    assert bool(result) is not blocked


def test_empty_query_and_invalid_top_k(versions):
    with pytest.raises(ValueError):
        RetrievalQuery()
    for top_k in (0, -1):
        with pytest.raises(ValueError):
            retrieve(versions, RetrievalQuery(item_ids=("ON-01",)), as_of=DAY, top_k=top_k, observed_as_of=synthetic_cutoff(DAY))


@pytest.mark.parametrize("field", ["keywords", "item_ids", "doc_ids"])
@pytest.mark.parametrize("values", [("",), ("  ",), ("valid", ""), ("valid", " \t\n")])
def test_query_rejects_each_blank_value(field, values):
    with pytest.raises(ValueError):
        RetrievalQuery(kinds=("policy",), **{field: values})


@pytest.mark.parametrize("field,value", [
    ("keywords", "alpha"), ("item_ids", "ON-01"), ("doc_ids", "sample"),
])
@pytest.mark.parametrize("padding", ["leading", "trailing", "both"])
def test_query_strips_each_value_before_matching(knowledge_factory, field, value, padding):
    kb = knowledge_factory([{"id": "sample", "title": "ALPHA", "body": "First line\nalpha details"}])
    padded = {"leading": " " + value, "trailing": value + " ", "both": "\t " + value + " \n"}[padding]
    query = RetrievalQuery(**{field: (padded,)})
    assert getattr(query, field) == (value,)
    expected = retrieve(kb, RetrievalQuery(**{field: (value,)}), as_of=DAY, observed_as_of=synthetic_cutoff(DAY))
    assert expected
    assert retrieve(kb, query, as_of=DAY, observed_as_of=synthetic_cutoff(DAY)) == expected


@pytest.mark.parametrize("timestamp", [
    "2026-11-19T00:00:00", "2026-11-19T12:00:00+09:00",
])
@pytest.mark.parametrize("empty_kb", [False, True])
def test_retrieve_rejects_datetime_as_of(versions, timestamp, empty_kb):
    kb = KnowledgeBase(()) if empty_kb else versions
    with pytest.raises(ValueError):
        retrieve(kb, RetrievalQuery(item_ids=("ON-01",)), as_of=datetime.fromisoformat(timestamp), observed_as_of=synthetic_cutoff(datetime.fromisoformat(timestamp)))


def test_invalid_purpose_is_rejected(versions):
    with pytest.raises(ValueError):
        retrieve(versions, RetrievalQuery(item_ids=("ON-01",)), as_of=DAY, purpose="invalid", observed_as_of=synthetic_cutoff(DAY))


def test_duplicate_query_item_ids_do_not_duplicate_matches_or_score(versions):
    result = retrieve(versions, RetrievalQuery(item_ids=("ON-01", "ON-01")), as_of=DAY, observed_as_of=synthetic_cutoff(DAY))
    assert result == retrieve(versions, RetrievalQuery(item_ids=("ON-01",)), as_of=DAY, observed_as_of=synthetic_cutoff(DAY))
    assert result
    assert all(candidate.matched_item_ids == ("ON-01",) for candidate in result)


def test_models_are_frozen_and_candidates_have_no_judgment_fields(versions):
    query = RetrievalQuery(item_ids=("ON-01",))
    candidate = retrieve(versions, query, as_of=DAY, observed_as_of=synthetic_cutoff(DAY))[0]
    assert set(Candidate.model_fields) == {
        "doc_id", "kind", "title", "source", "version", "effective_from", "effective_to",
        "matched_item_ids", "score", "ref", "quote",
    }
    with pytest.raises(ValidationError):
        query.keywords = ("changed",)
    with pytest.raises(ValidationError):
        candidate.quote = "changed"
    with pytest.raises(ValidationError):
        Candidate(**(candidate.model_dump() | {"quote": "가" * 61}))


def test_retrieval_uses_only_supplied_kb_without_io(versions, monkeypatch, capsys, caplog):
    def forbidden(*args, **kwargs):
        pytest.fail("Retrieval must not perform file I/O")
    monkeypatch.setattr("builtins.open", forbidden)
    monkeypatch.setattr(Path, "open", forbidden)
    assert retrieve(KnowledgeBase(()), RetrievalQuery(item_ids=("ON-01",)), as_of=DAY, observed_as_of=synthetic_cutoff(DAY)) == ()
    assert retrieve(versions, RetrievalQuery(doc_ids=("checklist",)), as_of=DAY, observed_as_of=synthetic_cutoff(DAY))
    assert capsys.readouterr() == ("", "") and caplog.text == ""


def test_module_has_only_local_dependencies():
    tree = ast.parse(Path(retriever.__file__).read_text(encoding="utf-8"))
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.add(node.module)
    assert imports <= {
        "__future__", "datetime", "typing", "pydantic",
        "recon.knowledge", "recon.mapper", "recon.models", "recon.answer_markers", "recon.item_ids",
    }


def test_paragraph_splitting_mixed_markdown(knowledge_factory):
    kb = knowledge_factory([{"item_ids": ["ON-01"], "body": (
        "# Heading\n<!-- comment -->\nFirst line\nSecond line\n\n"
        "| Item | Detail |\n| :--- | ---: |\n| ON-01 | Alpha |\n"
        "| ON-02 | Beta |\n\n## More\nLast line\n"
    )}])
    paragraphs = retriever.split_paragraphs(kb.docs[0])
    assert [(p.anchor, p.text) for p in paragraphs] == [
        ("p1", "First line\nSecond line"), ("ON-01", "| ON-01 | Alpha |"),
        ("p3", "| ON-02 | Beta |"), ("p4", "Last line"),
    ]
    with pytest.raises(ValidationError):
        paragraphs[0].text = "changed"
    with pytest.raises(ValidationError):
        retriever.Paragraph(anchor="p1", text="text", extra="forbidden")


@pytest.mark.parametrize("body,expected", [
    ("", []), ("# Only\n<!-- hidden -->", []),
    ("<!--\nhidden\n-->\nVisible", [("p1", "Visible")]),
    ("Item | Detail\n--- | ---\nON-01 | Alpha",
     [("p1", "Item | Detail\n--- | ---\nON-01 | Alpha")]),
    ("One\n\nTwo", [("p1", "One"), ("p2", "Two")]),
])
def test_paragraph_splitting_boundaries(knowledge_factory, body, expected):
    kb = knowledge_factory([{"body": body}])
    assert [(p.anchor, p.text) for p in retriever.split_paragraphs(kb.docs[0])] == expected


def test_paragraph_scores_filters_provenance_and_quotes(knowledge_factory):
    kb = knowledge_factory([
        {"id": "target", "kind": "template", "body": (
            "| Item | Text |\n| --- | --- |\n| ON-01 | ALPHA beta |\n\n"
            "First line\nalpha fake@example.com " + "가" * 80
        )},
        {"id": "title-only", "title": "alpha beta", "body": "Nothing relevant"},
        {"id": "other", "body": "alpha beta"},
    ])
    query = RetrievalQuery(item_ids=("ON-01", "ON-01"), keywords=("alpha", "ALPHA", "beta"),
                           doc_ids=("target",), kinds=("template",))
    result = retriever.retrieve_paragraphs(kb, query, as_of=DAY, observed_as_of=synthetic_cutoff(DAY))
    assert [c.score for c in result] == [5, 1]
    assert [c.paragraph for c in result] == ["ON-01", "p2"]
    assert result[0].model_dump() == {
        "doc_id": "target", "kind": "template", "title": "Synthetic policy",
        "source": "synthetic/policy.md", "version": "v1",
        "effective_from": date(2026, 1, 1), "effective_to": None,
        "matched_item_ids": ("ON-01",), "score": 5,
        "ref": "kms:target@v1#ON-01", "quote": "| ON-01 | ALPHA beta |",
        "paragraph": "ON-01",
    }
    assert result[1].quote == ("alpha [가림] " + "가" * 80)[:60]
    assert result[1].matched_item_ids == ()
    assert retriever.retrieve_paragraphs(kb, query, as_of=DAY, top_k=1, observed_as_of=synthetic_cutoff(DAY)) == result[:1]
    assert retriever.retrieve_paragraphs(
        kb, query, as_of=DAY, exclude_doc_ids=("target",),
    observed_as_of=synthetic_cutoff(DAY)) == ()
    assert retriever.retrieve_paragraphs(
        kb, RetrievalQuery(keywords=("alpha",), doc_ids=("title-only",)), as_of=DAY,
    observed_as_of=synthetic_cutoff(DAY)) == ()
    assert retriever.retrieve_paragraphs(
        kb, RetrievalQuery(keywords=("alpha",), doc_ids=("target",), kinds=("policy",)),
        as_of=DAY,
    observed_as_of=synthetic_cutoff(DAY)) == ()


def test_paragraph_sort_is_stable_and_uses_body_order(knowledge_factory):
    kb = knowledge_factory([
        {"id": prefix + kind, "kind": kind, "body": "alpha first\n\nalpha second"}
        for kind in reversed(retriever.KIND_PRIORITY) for prefix in ("z-", "a-")
    ] + [{"id": "winner", "body": "alpha beta"}])
    query = RetrievalQuery(keywords=("alpha", "beta"))
    result = retriever.retrieve_paragraphs(kb, query, as_of=DAY, top_k=50, observed_as_of=synthetic_cutoff(DAY))
    assert [(c.doc_id, c.paragraph) for c in result] == [("winner", "p1")] + [
        (prefix + kind, paragraph) for kind in retriever.KIND_PRIORITY
        for prefix in ("a-", "z-") for paragraph in ("p1", "p2")
    ]
    assert retriever.retrieve_paragraphs(
        KnowledgeBase(tuple(reversed(kb.docs))), query, as_of=DAY, top_k=50,
    observed_as_of=synthetic_cutoff(DAY)) == result


@pytest.mark.parametrize("day,version", [
    (date(2026, 6, 30), None), (date(2026, 7, 1), "v3"),
    (date(2026, 9, 2), "v3"), (date(2026, 9, 3), "v3.1"),
    (date(2026, 11, 18), "v3.1"), (DAY, "v3.2"),
])
def test_paragraph_effective_versions(versions, day, version):
    result = retriever.retrieve_paragraphs(
        versions, RetrievalQuery(keywords=("Synthetic",), doc_ids=("checklist",)), as_of=day,
    observed_as_of=synthetic_cutoff(day))
    assert [c.version for c in result] == ([] if version is None else [version])


def test_paragraph_access_scope(versions):
    query = RetrievalQuery(keywords=("Synthetic",), doc_ids=("internal",))
    assert retriever.retrieve_paragraphs(versions, query, as_of=DAY, observed_as_of=synthetic_cutoff(DAY)) == ()
    assert len(retriever.retrieve_paragraphs(versions, query, as_of=DAY, purpose="code", observed_as_of=synthetic_cutoff(DAY))) == 1


def test_extract_keywords_fixed_rules():
    assert retriever.extract_keywords("보안을 장비에서 보안 ALPHA alpha 2026, x! 그리고") == (
        "보안", "장비", "alpha", "2026",
    )
    assert retriever.extract_keywords("a ! 1 그리고") == ()
    tokens = tuple(f"token{n}" for n in range(retriever.KEYWORDS_MAX + 5))
    assert retriever.extract_keywords(" ".join(tokens)) == tokens[:retriever.KEYWORDS_MAX]
    assert retriever.extract_keywords("장비에서는") == ("장비",)


@pytest.mark.parametrize("text,expected", [
    ("연차 휴가 신청", ("연차", "휴가", "신청")),
    ("수습 평가 기준", ("수습", "평가", "기준")),
    ("회의 일정 안내", ("회의", "일정", "안내")),
    ("동의 절차 안내", ("동의", "절차", "안내")),
    ("결과 확인 안내", ("결과", "확인", "안내")),
    ("제도 안내", ("제도", "안내")),
    ("노트북을", ("노트북",)),
    ("수령한다", ("수령",)),
    ("보안이", ("보안",)),
])
def test_r69_keywords_preserve_two_character_stems(text, expected):
    assert retriever.extract_keywords(text) == expected


def test_related_source_order_exclusion_and_empty_keywords(knowledge_factory):
    kb = knowledge_factory([
        {"id": "source", "version": "old", "effective_to": "2026-11-19", "body": "alpha"},
        {"id": "source", "version": "new", "effective_from": "2026-11-19",
         "body": "alpha fake@example.com\n\na !\n\nbeta"},
        {"id": "target", "body": "alpha\n\nbeta"},
    ])
    source = kb.effective("source", DAY)
    result = retriever.related_paragraphs(kb, source, as_of=DAY, observed_as_of=synthetic_cutoff(DAY))
    assert [r.source_ref for r in result] == [f"kms:source@new#p{i}" for i in (1, 2, 3)]
    assert result[0].source_quote == "alpha [가림]"
    assert result[1].keywords == () and result[1].candidates == ()
    assert [c.paragraph for c in result[0].candidates] == ["p1"]
    assert [c.paragraph for c in result[2].candidates] == ["p2"]
    assert all(c.doc_id != "source" for r in result for c in r.candidates)
    # Exclusion applies to all versions, even when an older source is supplied.
    assert all(c.doc_id != "source" for r in retriever.related_paragraphs(
        kb, kb.get("source")[0], as_of=DAY,
    observed_as_of=synthetic_cutoff(DAY)) for c in r.candidates)
    with pytest.raises(ValidationError):
        result[0].source_quote = "changed"
    with pytest.raises(ValidationError):
        retriever.RelatedParagraphs(**(result[0].model_dump() | {"source_quote": "x" * 61}))
    with pytest.raises(ValidationError):
        retriever.RelatedParagraphs(**(result[0].model_dump() | {"extra": True}))
    with pytest.raises(ValidationError):
        result[0].candidates[0].paragraph = "changed"


@pytest.mark.parametrize("purpose", ["llm", "code"])
@pytest.mark.parametrize("changes,reason", [
    ({"access_scope": "code_only"}, "knowledge_access_denied"),
    ({"effective_from": date(2026, 11, 20)}, "future_knowledge"),
    ({"id": "ground_truth/hidden"}, "answer_markers"),
    ({"source": "hidden/labels.jsonl"}, "answer_markers"),
    ({"path": Path("hidden/ground_truth/doc.md")}, "answer_markers"),
    ({"body": "hidden labels.jsonl"}, "answer_markers"),
    ({"body": "hidden ground_truth/answer"}, "answer_markers"),
    ({"path": Path(r"hidden\ground_truth\doc.md")}, "answer_markers"),
])
def test_related_rejects_unsafe_sources(knowledge_factory, changes, reason, purpose):
    kb = knowledge_factory([{"body": "alpha"}])
    source = kb.docs[0].model_copy(update=changes)
    with pytest.raises(ValueError) as error:
        retriever.related_paragraphs(kb, source, as_of=DAY, purpose=purpose, observed_as_of=synthetic_cutoff(DAY))
    assert str(error.value) == reason


@pytest.mark.parametrize("field", ["id", "source", "path", "body"])
def test_paragraph_search_skips_answer_documents(knowledge_factory, field):
    kb = knowledge_factory([{"body": "alpha"}, {"body": "alpha"}])
    unsafe = kb.docs[0].model_copy(update={field: "ground_truth/alpha"})
    result = retriever.retrieve_paragraphs(
        KnowledgeBase((unsafe, kb.docs[1])), RetrievalQuery(keywords=("alpha",)), as_of=DAY,
    observed_as_of=synthetic_cutoff(DAY))
    assert [c.doc_id for c in result] == [kb.docs[1].id]


@pytest.mark.parametrize("kind,ts,blocked", [
    ("dm", "2026-11-18T12:00:00+09:00", True),
    ("space_post", "2026-11-19T15:00:00+00:00", True),
    ("space_post", "2026-11-19T14:59:59+00:00", False),
    ("space_post", "2026-11-20T00:00:00", True),
    ("space_post", "2026-11-19T23:59:59", False),
])
def test_paragraph_signal_guards(knowledge_factory, kind, ts, blocked):
    kb = knowledge_factory([{"id": "source", "body": "alpha"}, {"body": "alpha"}])
    signal = Event(ts=ts, channel="chat", kind=kind, ref="synthetic-event")
    assert bool(retriever.retrieve_paragraphs(
        kb, RetrievalQuery(keywords=("alpha",)), as_of=DAY, signal=signal,
    observed_as_of=synthetic_cutoff(DAY))) is not blocked
    assert bool(retriever.related_paragraphs(kb, kb.docs[-1], as_of=DAY, signal=signal, observed_as_of=synthetic_cutoff(DAY))) is not blocked


@pytest.mark.parametrize("overrides", [
    {"as_of": datetime(2026, 11, 19)}, {"top_k": 0}, {"top_k": -1}, {"purpose": "invalid"},
])
def test_paragraph_apis_reject_invalid_arguments(knowledge_factory, overrides):
    kb = knowledge_factory([{"body": "alpha"}])
    options = {"as_of": DAY} | overrides
    with pytest.raises(ValueError):
        retriever.retrieve_paragraphs(KnowledgeBase(()), RetrievalQuery(keywords=("alpha",)), **options)
    with pytest.raises(ValueError):
        retriever.related_paragraphs(KnowledgeBase(()), kb.docs[0], **options)


@pytest.mark.parametrize("query", [RetrievalQuery(doc_ids=("sample",)), RetrievalQuery(kinds=("policy",))])
def test_paragraph_search_requires_item_or_keyword(query):
    with pytest.raises(ValueError):
        retriever.retrieve_paragraphs(KnowledgeBase(()), query, as_of=DAY, observed_as_of=synthetic_cutoff(DAY))


def test_paragraph_apis_do_no_io_or_logging(knowledge_factory, monkeypatch, capsys, caplog):
    kb = knowledge_factory([{"body": "alpha"}, {"body": "alpha"}])
    def forbidden(*args, **kwargs):
        pytest.fail("Paragraph retrieval must not perform file I/O")
    monkeypatch.setattr("builtins.open", forbidden)
    monkeypatch.setattr(Path, "open", forbidden)
    assert retriever.related_paragraphs(kb, kb.docs[0], as_of=DAY, observed_as_of=synthetic_cutoff(DAY))
    assert retriever.retrieve_paragraphs(kb, RetrievalQuery(keywords=("alpha",)), as_of=DAY, observed_as_of=synthetic_cutoff(DAY))
    assert capsys.readouterr() == ("", "") and caplog.text == ""


def test_empty_first_table_cell_does_not_use_second_cell_as_anchor(knowledge_factory):
    kb = knowledge_factory([{"body": "| Item | Text |\n| --- | --- |\n|| ON-01 |"}])
    assert [p.anchor for p in retriever.split_paragraphs(kb.docs[0])] == ["p1"]


def test_paragraph_item_only_quote_fallback_and_source_quote_limit(knowledge_factory):
    body = "| Item | Text |\n| --- | --- |\n| ON-01 | fake@example.com " + "가" * 80 + " |"
    kb = knowledge_factory([{"id": "source", "body": body}])
    candidate, = retriever.retrieve_paragraphs(kb, RetrievalQuery(item_ids=("ON-01",)), as_of=DAY, observed_as_of=synthetic_cutoff(DAY))
    assert candidate.score == 3
    assert candidate.quote == ("| ON-01 | [가림] " + "가" * 80 + " |")[:60]
    related, = retriever.related_paragraphs(kb, kb.docs[0], as_of=DAY, observed_as_of=synthetic_cutoff(DAY))
    assert related.source_quote == candidate.quote
    assert related.candidates == ()


def test_r1_related_keywords_redact_personal_fragments(knowledge_factory):
    # 합성 이름을 포함하는 이메일과 가짜 연락처만 사용한다.
    email = "가상누리@example.org"
    phone = "-".join(("010", "0000", "1234"))
    kb = knowledge_factory([
        {"id": "source", "body": f"alpha {email} {phone}"},
        {"id": "target", "body": "alpha"},
    ])
    related, = retriever.related_paragraphs(kb, kb.get("source")[0], as_of=DAY, observed_as_of=synthetic_cutoff(DAY))
    assert related.keywords == ("alpha",)
    assert related.candidates
    serialized = related.model_dump_json()
    for fragment in (email, "가상누리", "example", "org", phone, "010", "0000", "1234"):
        assert fragment not in " ".join(related.keywords)
        assert fragment not in serialized
    assert "가림" not in related.keywords


@pytest.mark.parametrize("middle", ["A | B 중 택일", r"A \| B 중 택일"])
def test_r1_inline_pipe_is_prose(knowledge_factory, middle):
    body = f"First line\n{middle}\nLast line"
    kb = knowledge_factory([{"body": body}])
    assert [(p.anchor, p.text) for p in retriever.split_paragraphs(kb.docs[0])] == [("p1", body)]


def test_r1_repeated_item_rows_have_unique_refs(knowledge_factory):
    kb = knowledge_factory([{"body": (
        "Intro\n\n| Item | Detail |\n| --- | --- |\n"
        "| ON-01 | alpha first |\n| ON-01 | alpha second |\n| ON-01 | alpha third |"
    )}])
    assert [p.anchor for p in retriever.split_paragraphs(kb.docs[0])] == ["p1", "ON-01", "p3", "p4"]
    candidates = retriever.retrieve_paragraphs(kb, RetrievalQuery(keywords=("alpha",)), as_of=DAY, observed_as_of=synthetic_cutoff(DAY))
    assert [c.paragraph for c in candidates] == ["ON-01", "p3", "p4"]
    assert len({c.ref for c in candidates}) == 3
    item_only = retriever.retrieve_paragraphs(kb, RetrievalQuery(item_ids=("ON-01",)), as_of=DAY, observed_as_of=synthetic_cutoff(DAY))
    assert [c.paragraph for c in item_only] == ["ON-01"]


@pytest.mark.parametrize("comment", ["<!-- hidden -->", "<!--\nhidden\n-->"])
def test_r1_comments_split_prose(knowledge_factory, comment):
    kb = knowledge_factory([{"body": f"First line\n{comment}\nLast line"}])
    assert [(p.anchor, p.text) for p in retriever.split_paragraphs(kb.docs[0])] == [
        ("p1", "First line"), ("p2", "Last line"),
    ]


def test_r1_query_keywords_are_casefolded_once(knowledge_factory):
    calls = []
    class CountedKeyword(str):
        def casefold(self):
            calls.append(str(self))
            return super().casefold()
    kb = knowledge_factory([
        {"body": "alpha\n\nalpha beta"}, {"body": "beta\n\nalpha"},
    ])
    query = RetrievalQuery(keywords=("alpha",)).model_copy(update={
        "keywords": (CountedKeyword("ALPHA"), CountedKeyword("BETA")),
    })
    candidates = retriever.retrieve_paragraphs(kb, query, as_of=DAY, observed_as_of=synthetic_cutoff(DAY))
    assert [c.score for c in candidates] == [2, 1, 1, 1]
    assert calls == ["ALPHA", "BETA"]
