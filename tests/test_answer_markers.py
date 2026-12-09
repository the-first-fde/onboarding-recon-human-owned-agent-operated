"""E4-10: 합성 값으로 문서·이벤트 표지 경계와 기존 사용처를 검증한다."""
from collection_helpers import synthetic_cutoff
import ast
import importlib
import os
from pathlib import Path
import subprocess
import sys
from datetime import date, datetime, timezone

import pytest


@pytest.mark.parametrize("values,expected", [
    ((), False), ((None, "", 0), False), (("hr/labels-guide",), False),
    (("ground_truth",), False), (("data/mock/labels.jsonl",), True),
    ((r"synthetic\ground_truth\answers.md",), True),
    (("GROUND_TRUTH/x",), True), ((None, "LABELS.JSONL"), True),
    ((Path("synthetic/GROUND_TRUTH/answers.md"),), True),
])
def test_document_marker_boundaries(values, expected):
    from recon.answer_markers import has_doc_answer_marker
    assert has_doc_answer_marker(*values) is expected


@pytest.mark.parametrize("values,expected", [
    ((), False), ((None, "", 0), False), (("synthetic/policy",), False),
    (("hr/labels-guide",), True), (("prefixGROUND_TRUTHsuffix",), True),
    ((None, "prefixLABELSsuffix"), True),
    ((Path("synthetic/labels-guide"),), True),
])
def test_event_marker_boundaries(values, expected):
    from recon.answer_markers import has_event_answer_marker
    assert has_event_answer_marker(*values) is expected


def test_constants_and_dependency_isolation():
    from recon import answer_markers
    assert answer_markers.DOC_ANSWER_MARKERS == ("ground_truth/", "labels.jsonl")
    assert answer_markers.EVENT_ANSWER_MARKERS == ("ground_truth", "labels")
    tree = ast.parse(Path(answer_markers.__file__).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            assert all(alias.name.split(".")[0] in sys.stdlib_module_names
                       for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0
            assert node.module and node.module.split(".")[0] in sys.stdlib_module_names


@pytest.mark.parametrize("module", [
    "recon.drafter", "recon.freshness", "recon.retriever", "recon.context",
    "recon.pipeline", "eval.retrieval_eval", "eval.mapper_eval", "recon.knowledge",
])
def test_fresh_interpreter_import(module):
    root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(root / "src"), str(root))))
    result = subprocess.run(
        [sys.executable, "-c", f"import {module}"], cwd=root, env=env,
        capture_output=True, text=True, encoding='utf-8', timeout=30,
    )
    assert result.returncode == 0, result.stderr


@pytest.fixture
def document():
    from recon.knowledge import KnowledgeDoc
    return KnowledgeDoc(observed_at="2000-01-01T00:00:00+09:00",
        id="synthetic", kind="policy", title="Synthetic policy",
        source="synthetic/policy", version="v1", effective_from=date(2026, 1, 1),
        item_ids=("ON-01",), access_scope="llm_allowed", body="Synthetic policy",
        path=Path("synthetic/policy.md"),
    observed_basis='manifest', observed_precision='second', observed_kind='observed')


@pytest.mark.parametrize("field", ["id", "source", "path", "body"])
@pytest.mark.parametrize("marker", ["LABELS.JSONL", r"synthetic\GROUND_TRUTH\answers.md"])
def test_document_consumers_block_uppercase(document, field, marker):
    from recon import drafter, freshness, retriever
    from recon.context import ContextError
    from recon.knowledge import KnowledgeBase
    marked = document.model_copy(update={field: Path(marker) if field == "path" else marker})
    kb = KnowledgeBase((marked,))
    day = date(2026, 11, 19)
    query = retriever.RetrievalQuery(item_ids=("ON-01",), keywords=("policy",))
    assert retriever.has_answer_markers(marked)
    assert retriever.retrieve_paragraphs(kb, query, as_of=day, observed_as_of=synthetic_cutoff(day)) == ()
    with pytest.raises(ValueError, match="^answer_markers$"):
        retriever.related_paragraphs(kb, marked, as_of=day, observed_as_of=synthetic_cutoff(day))
    with pytest.raises(ContextError, match="^answer_markers$"):
        drafter._guard_document(marked, day)
    assert freshness.unlinked_knowledge(kb, (), datetime(2026, 11, 19, tzinfo=timezone.utc),
                                      since=date(2026, 1, 1)) == ()
    # 선택지 1: 문서 단위 retrieve()의 기존 동작은 유지한다.
    assert len(retriever.retrieve(kb, query, as_of=day, observed_as_of=synthetic_cutoff(day))) == 1


@pytest.mark.parametrize("field", ["ref", "source"])
@pytest.mark.parametrize("marker,expected", [
    ("LABELS.JSONL", 1), (r"synthetic\GROUND_TRUTH\answers.md", 1),
    ("hr/labels-guide", 0),
])
def test_candidate_string_markers(document, field, marker, expected):
    from eval.retrieval_eval import audit_candidates
    from recon.knowledge import KnowledgeBase
    from recon.retriever import RetrievalQuery, retrieve
    day = date(2026, 11, 19)
    candidate, = retrieve(KnowledgeBase((document,)),
                          RetrievalQuery(item_ids=("ON-01",)), as_of=day, observed_as_of=synthetic_cutoff(day))
    marked = candidate.model_copy(update={field: marker})
    assert audit_candidates((marked,), KnowledgeBase(()), day).answer_marker == expected


def test_labels_guide_keeps_document_event_distinction(document):
    from recon import drafter, freshness, retriever
    from recon.knowledge import KnowledgeBase
    doc = document.model_copy(update={"source": "hr/labels-guide"})
    day = date(2026, 11, 19)
    kb = KnowledgeBase((doc,))
    assert not retriever.has_answer_markers(doc)
    assert retriever.retrieve_paragraphs(kb, retriever.RetrievalQuery(keywords=("policy",)),
                                        as_of=day, observed_as_of=synthetic_cutoff(day))
    drafter._guard_document(doc, day)
    assert freshness.unlinked_knowledge(kb, (), datetime(2026, 11, 19, tzinfo=timezone.utc),
                                      since=date(2026, 1, 1)) == (doc,)


@pytest.mark.parametrize("field", ["ref", "source"])
@pytest.mark.parametrize("value,expected", [
    ("hr/labels-guide", True), ("prefixGROUND_TRUTHsuffix", True),
    ("synthetic/policy", False),
])
def test_event_wrappers(field, value, expected):
    from eval.retrieval_eval import answer_marker
    from recon.context import ContextError, _guard_answer_markers
    from recon.models import Event
    from recon.pipeline import _answer_marker
    event = Event(ts=datetime(2026, 11, 19, tzinfo=timezone.utc), channel="gmail", kind="received",
                  ref="synthetic-event", source=None).model_copy(update={field: value})
    assert _answer_marker(event) is expected
    assert answer_marker(event.ref, event.source) is expected
    if expected:
        with pytest.raises(ContextError, match="^answer markers are forbidden$"):
            _guard_answer_markers(event.ref, event.source)
    else:
        assert _guard_answer_markers(event.ref, event.source) is None


def test_compatibility_aliases():
    from recon.answer_markers import DOC_ANSWER_MARKERS
    drafter = importlib.import_module("recon.drafter")
    freshness = importlib.import_module("recon.freshness")
    pipeline = importlib.import_module("recon.pipeline")
    mapper_eval = importlib.import_module("eval.mapper_eval")
    assert freshness.ANSWER_MARKERS is drafter.ANSWER_MARKERS is DOC_ANSWER_MARKERS
    assert mapper_eval._answer_marker is pipeline._answer_marker
