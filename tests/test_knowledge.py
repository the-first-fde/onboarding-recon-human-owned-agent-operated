"""E3-07/E3-08: 합성 지식 로더·정답 격리와 로컬 지식 메타데이터를 검증한다."""
import ast
from dataclasses import FrozenInstanceError
from datetime import date, datetime
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

import recon.knowledge as knowledge
from eval.item_ids import DATAPACK_ITEM_IDS
from recon.item_ids import is_item_id
from recon.knowledge import (
    ACCESS_SCOPES, KIND_VALUES, KnowledgeError,
    load_knowledge, parse_knowledge_file,
)

BODY = "SYNTHETIC_BODY_SENTINEL\n# Synthetic knowledge\n"
META = {"observed_at": "2000-01-01T00:00:00+09:00",
    "id": "sample-policy", "kind": "policy", "title": "Synthetic policy",
    "source": "synthetic/policy.md", "version": "v1",
    "effective_from": "2026-01-01", "effective_to": "2026-02-01",
    "item_ids": ["ON-01", "ON-56"], "access_scope": "llm_allowed",
'observed_basis': 'manifest', 'observed_precision': 'second', 'observed_kind': 'observed'}
LOCAL_KNOWLEDGE = Path(__file__).resolve().parents[1] / "data/knowledge"


def write_doc(root, name="sample.md", *, omit=(), **changes):
    path = root / name
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = META | changes
    for key in omit:
        meta.pop(key)
    path.write_text("---\n" + yaml.safe_dump(meta) + "---\n" + BODY, encoding="utf-8")
    return path


def assert_error(path, field):
    with pytest.raises(KnowledgeError) as caught:
        parse_knowledge_file(path)
    message = str(caught.value)
    assert str(path) in message
    assert field in message
    assert BODY.splitlines()[0] not in message


def test_model_values_and_immutability(tmp_path):
    path = write_doc(tmp_path)
    doc = parse_knowledge_file(path)
    assert doc.model_dump() == META | {
        "effective_from": date(2026, 1, 1), "effective_to": date(2026, 2, 1),
        "item_ids": ("ON-01", "ON-56"), "body": BODY, "path": path,
        "observed_at": datetime.fromisoformat(META['observed_at']),
        "observed_kind": "observed", "observed_precision": "second", "observed_basis": "manifest",
    }
    with pytest.raises(ValidationError):
        doc.title = "Changed"
    with pytest.raises(ValidationError):
        type(doc)(**(doc.model_dump() | {"unknown": "value"}))
    base = load_knowledge(tmp_path)
    with pytest.raises((FrozenInstanceError, AttributeError, ValidationError)):
        base.docs = ()


@pytest.mark.parametrize("kind", ["policy", "procedure", "rule", "template", "history", "glossary"])
@pytest.mark.parametrize("scope", ["llm_allowed", "code_only"])
def test_allowed_enums(tmp_path, kind, scope):
    doc = parse_knowledge_file(write_doc(tmp_path, kind=kind, access_scope=scope))
    assert doc.kind == kind
    assert doc.access_scope == scope
    assert kind in KIND_VALUES and scope in ACCESS_SCOPES
    assert all(is_item_id(f"ON-{n:02d}") for n in range(1, 57))


@pytest.mark.parametrize("field", [key for key in META if key != "effective_to"])
def test_required_fields(tmp_path, field):
    assert_error(write_doc(tmp_path, omit=(field,)), field)


@pytest.mark.parametrize(("field", "value"), [
    ("id", ""), ("id", "  "), ("id", 1), ("kind", "unknown"),
    ("title", None), ("version", 3), ("source", None),
    ("access_scope", "public"), ("extra_field", "value"),
    ("body", "injected"), ("path", "injected"),
    ("effective_from", "2026/01/01"), ("effective_from", "20260101"),
    ("effective_from", "2026-1-1"), ("effective_from", "2026-02-30"),
    ("effective_from", "2026-01-01T00:00:00"), ("effective_from", 0),
    ("effective_from", None), ("effective_to", "2026/02/01"),
    ("effective_to", "2026-01-01"), ("effective_to", "2025-12-31"),
    ("item_ids", ["ON-057"]), ("item_ids", ["ON-00"]),
    ("item_ids", ["ON-1"]), ("item_ids", "ON-01"), ("item_ids", [1]),
])
def test_invalid_metadata(tmp_path, field, value):
    assert_error(write_doc(tmp_path, **{field: value}), field)


@pytest.mark.parametrize("header", ["", "---\nid: sample\n", "---\n[invalid\n---\n", "---\n- list\n---\n"])
def test_invalid_front_matter(tmp_path, header):
    path = tmp_path / "invalid.md"
    path.write_text(header + BODY, encoding="utf-8")
    assert_error(path, "front_matter")


@pytest.mark.parametrize("value", ["9" * 5000, "[" * 1100 + "0" + "]" * 1100],
                         ids=["5000-digit-integer", "1100-level-array"])
def test_yaml_parser_exceptions_are_safe_errors(tmp_path, value, capsys, caplog):
    path = tmp_path / "invalid.md"
    path.write_text("---\ntitle: " + value + "\n---\n" + BODY, encoding="utf-8")
    with pytest.raises(KnowledgeError) as caught:
        parse_knowledge_file(path)
    assert str(caught.value) == f"{path}: front_matter: invalid YAML"
    assert caught.value.__suppress_context__
    assert caught.value.__cause__ is None
    assert capsys.readouterr() == ("", "")
    assert caplog.text == ""


def test_yaml_dates_open_end_and_empty_items(tmp_path):
    path = write_doc(tmp_path, omit=("effective_to",), item_ids=[])
    text = path.read_text().replace("'2026-01-01'", "2026-01-01")
    path.write_text(text, encoding="utf-8")
    doc = parse_knowledge_file(path)
    assert doc.effective_from == date(2026, 1, 1)
    assert doc.effective_to is None
    assert doc.item_ids == ()
    assert parse_knowledge_file(write_doc(tmp_path, effective_to=None)).effective_to is None


@pytest.mark.parametrize("value", ["2026-02-30", "2026-13-01", "2026-01-01T00:00:00Z"])
def test_invalid_unquoted_yaml_dates_are_safe_errors(tmp_path, value, capsys, caplog):
    path = write_doc(tmp_path)
    text = path.read_text().replace("'2026-01-01'", value)
    path.write_text(text, encoding="utf-8")
    with pytest.raises(KnowledgeError) as caught:
        parse_knowledge_file(path)
    assert str(path) in str(caught.value)
    assert "effective_from" in str(caught.value)
    assert BODY.splitlines()[0] not in str(caught.value)
    assert capsys.readouterr() == ("", "")
    assert caplog.text == ""


def test_lookup_order_boundaries_gaps_and_missing(tmp_path):
    for name, version, start, end in [
        ("a.md", "v3", "2026-04-01", None),
        ("z.md", "v1", "2026-01-01", "2026-02-01"),
        ("nested/b.md", "v2", "2026-02-01", "2026-03-01"),
    ]:
        write_doc(tmp_path, name, version=version, effective_from=start, effective_to=end)
    write_doc(tmp_path, "other.md", id="aaa")
    base = load_knowledge(tmp_path)
    assert isinstance(base.get("sample-policy"), tuple)
    assert [d.version for d in base.get("sample-policy")] == ["v1", "v2", "v3"]
    expected = [
        ("aaa", date(2026, 1, 1)),
        ("sample-policy", date(2026, 1, 1)),
        ("sample-policy", date(2026, 2, 1)),
        ("sample-policy", date(2026, 4, 1)),
    ]
    for candidate in (base, knowledge.KnowledgeBase(tuple(reversed(base.docs)))):
        assert [(d.id, d.effective_from) for d in candidate.for_item("ON-01")] == expected
    assert base.for_item("ON-02") == ()
    with pytest.raises(KeyError, match="missing-id"):
        base.get("missing-id")


@pytest.mark.parametrize(("version", "start", "end"), [
    ("v1", "2026-03-01", None),
    ("v2", "2026-01-15", "2026-03-01"),
    ("v2", "2025-12-01", "2026-03-01"),
    ("v2", "2026-01-01", "2026-02-01"),
])
def test_duplicate_or_overlapping_versions(tmp_path, version, start, end):
    first = write_doc(tmp_path, "first.md")
    second = write_doc(tmp_path, "second.md", version=version, effective_from=start, effective_to=end)
    with pytest.raises(KnowledgeError) as caught:
        load_knowledge(tmp_path)
    assert str(first) in str(caught.value) and str(second) in str(caught.value)


def test_open_interval_overlaps_later_version(tmp_path):
    write_doc(tmp_path, effective_to=None)
    write_doc(tmp_path, "later.md", version="v2", effective_from="2026-03-01", effective_to=None)
    with pytest.raises(KnowledgeError):
        load_knowledge(tmp_path)


@pytest.mark.parametrize("source", [
    "ground_truth", "data/ground_truth/x.csv", "labels.jsonl",
    "synthetic/labels.jsonl", "../data/ground_truth/x.csv",
    "data\\ground_truth\\x.csv",
])
def test_reject_answer_sources(tmp_path, source):
    assert_error(write_doc(tmp_path, source=source), "source")


@pytest.mark.parametrize("source", [
    "synthetic/GROUND_TRUTH/a.md", "synthetic/Labels.JSONL",
    "foo/ground_truth", r"FOO\GROUND_TRUTH",
    r"synthetic\GROUND_TRUTH\a.md", r"synthetic\Labels.JSONL",
    "prefixground_truth/a.md", "synthetic/prefixlabels.jsonl.backup",
])
def test_reject_document_answer_source_boundaries(tmp_path, source):
    assert_error(write_doc(tmp_path, source=source), "source")


@pytest.mark.parametrize("source", [
    "hr/labels-guide", "synthetic/ground_truths.md",
])
def test_allow_non_answer_source_boundaries(tmp_path, source):
    doc = parse_knowledge_file(write_doc(tmp_path, source=source))
    assert doc.source == source


def test_reject_answer_paths_before_reading(tmp_path, monkeypatch):
    blocked = tmp_path / "data" / "ground_truth"
    file = blocked / "sample.md"
    def no_read(*args, **kwargs):
        pytest.fail("Blocked path must not be read")
    monkeypatch.setattr(Path, "read_text", no_read)
    for operation, path in [(load_knowledge, blocked), (parse_knowledge_file, file)]:
        with pytest.raises(KnowledgeError, match="ground_truth"):
            operation(path)


def test_symlink_or_skip_on_creation_error(tmp_path, monkeypatch, symlink_or_skip):
    def denied(*args, **kwargs):
        raise OSError("simulated Windows symlink privilege failure")

    monkeypatch.setattr(Path, "symlink_to", denied)
    with pytest.raises(pytest.skip.Exception, match="symlink 를 만들 권한이 없음"):
        symlink_or_skip(tmp_path / "link", tmp_path / "target")


def test_symlink_to_answer_directory_is_rejected(tmp_path, symlink_or_skip):
    blocked = tmp_path / "data" / "ground_truth"
    blocked.mkdir(parents=True)
    symlink_or_skip(tmp_path / "linked", blocked, target_is_directory=True)
    with pytest.raises(KnowledgeError):
        load_knowledge(tmp_path / "linked")


def test_nested_answer_file_is_rejected(tmp_path):
    write_doc(tmp_path, "data/ground_truth/synthetic.md")
    with pytest.raises(KnowledgeError):
        load_knowledge(tmp_path)


def test_deterministic_recursive_md_only_and_no_output(tmp_path, capsys, caplog):
    versions = {
        "a-new": ("a", "v2", "2026-02-01", None),
        "a-old": ("a", "v1", "2026-01-01", "2026-02-01"),
        "b": ("b", "v1", "2026-01-01", None),
    }
    for root, order in [
        (tmp_path / "one", ["b", "a-new", "a-old"]),
        (tmp_path / "two", ["a-old", "a-new", "b"]),
    ]:
        for name in order:
            id_, version, start, end = versions[name]
            write_doc(root, f"nested/{name}.md", id=id_, version=version,
                      effective_from=start, effective_to=end)
        (root / "ignored.txt").write_text("not knowledge")
        (root / "ignored.yaml").write_text("not knowledge")
    one, two = (load_knowledge(tmp_path / name) for name in ("one", "two"))
    for item in ("ON-01", "ON-56"):
        for base in (one, two):
            assert [(d.id, d.effective_from) for d in base.for_item(item)] == [
                ("a", date(2026, 1, 1)), ("a", date(2026, 2, 1)),
                ("b", date(2026, 1, 1)),
            ]
        assert [d.model_dump(exclude={"path"}) for d in one.for_item(item)] == [
            d.model_dump(exclude={"path"}) for d in two.for_item(item)
        ]
    assert capsys.readouterr() == ("", "")
    assert caplog.text == ""
    assert load_knowledge(tmp_path / "empty").for_item("ON-01") == ()


def test_module_has_only_local_parsing_dependencies():
    tree = ast.parse(Path(knowledge.__file__).read_text(encoding="utf-8"))
    imports = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imports.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.add(node.module)
    assert imports <= {
        "__future__", "re", "dataclasses", "datetime", "pathlib", "typing", "yaml", "pydantic",
        "recon.clock", "recon.snapshot", "recon.models", "recon.item_ids", "recon.answer_markers", "recon.access",
    }


@pytest.mark.parametrize(("day", "expected"), [
    ("2026-01-01", "v1"), ("2026-01-31", "v1"),
    ("2026-02-01", "v2"), ("2026-04-01", "v3"), ("2027-01-01", "v3"),
])
def test_effective_version_boundaries(tmp_path, day, expected):
    for version, start, end in [
        ("v1", "2026-01-01", "2026-02-01"),
        ("v2", "2026-02-01", "2026-03-01"), ("v3", "2026-04-01", None),
    ]:
        write_doc(tmp_path, f"{version}.md", version=version,
                  effective_from=start, effective_to=end)
    assert load_knowledge(tmp_path).effective("sample-policy", date.fromisoformat(day)).version == expected


@pytest.mark.parametrize(("doc_id", "day"), [
    ("sample-policy", "2025-12-31"), ("sample-policy", "2026-02-01"),
    ("missing", "2026-01-01"),
])
def test_effective_missing_is_safe_error(tmp_path, doc_id, day, capsys, caplog):
    write_doc(tmp_path)
    with pytest.raises(KnowledgeError) as caught:
        load_knowledge(tmp_path).effective(doc_id, date.fromisoformat(day))
    assert doc_id in str(caught.value) and day in str(caught.value)
    assert BODY.splitlines()[0] not in str(caught.value)
    assert capsys.readouterr() == ("", "") and caplog.text == ""


@pytest.fixture
def checklist_knowledge(tmp_path):
    for version, start, end, omitted in [
        ("v3", "2026-07-01", "2026-09-03", {"ON-15", "ON-30", "ON-32"}),
        ("v3.1", "2026-09-03", "2026-11-19", {"ON-30", "ON-32"}),
        ("v3.2", "2026-11-19", None, set()),
    ]:
        write_doc(tmp_path, f"{version}.md", id="onboarding-checklist", kind="template",
                  version=version, effective_from=start, effective_to=end,
                  item_ids=sorted(DATAPACK_ITEM_IDS - omitted))
    return load_knowledge(tmp_path)


def versioned_case(**fields):
    from recon.models import Case
    return Case(**({
        "case_id": "synthetic", "name": "가상 입사자", "confirmed_on": date(2026, 8, 10),
        "start_on": date(2026, 9, 1), "first_office_day": date(2026, 9, 3),
        "career": False, "laptop": True, "leader": "가상 리더", "template_version": "v3.2",
        "template_history": [{"from": "2026-08-25", "version": "v3"},
                             {"from": "2026-09-03", "version": "v3.1"},
                             {"from": "2026-11-19", "version": "v3.2"}],
    } | fields))


@pytest.mark.parametrize(("day", "count"), [
    ("2026-08-31", 53), ("2026-09-03", 54),
    ("2026-11-18", 54), ("2026-11-19", 56),
])
def test_active_checklist_versions(checklist_knowledge, day, count):
    items = knowledge.active_items(checklist_knowledge, versioned_case(), date.fromisoformat(day))
    assert isinstance(items, frozenset) and len(items) == count
    assert ("ON-15" in items) == (count >= 54)
    assert ("ON-30" in items) == (count == 56)
    assert ("ON-32" in items) == (count == 56)


@pytest.mark.parametrize(("version", "day", "valid"), [
    ("v3.2", "2026-11-18", False), ("v3.2", "2026-11-19", True),
    ("v3", "2026-11-19", True), ("unknown", "2026-11-19", False),
    ("v3", "2026-06-30", False),
])
def test_named_version_visibility(checklist_knowledge, version, day, valid):
    kb = checklist_knowledge
    if valid:
        assert kb.version("onboarding-checklist", version, date.fromisoformat(day)).version == version
    else:
        with pytest.raises(KnowledgeError) as caught:
            kb.version("onboarding-checklist", version, date.fromisoformat(day))
        assert all(value in str(caught.value) for value in ("onboarding-checklist", version, day))
        assert BODY.splitlines()[0] not in str(caught.value)


@pytest.mark.parametrize("version", ["unknown", "v3.2"])
def test_active_items_reject_unavailable_case_version(checklist_knowledge, version):
    with pytest.raises(KnowledgeError):
        knowledge.active_items(checklist_knowledge, versioned_case(
            template_history=[], template_version=version), date(2026, 11, 18))


def test_retroactive_uses_first_history_version(checklist_knowledge):
    case = versioned_case()
    case.template_history.reverse()
    day = date(2026, 11, 19)
    for item in ("ON-15", "ON-30", "ON-32"):
        assert knowledge.is_retroactive(checklist_knowledge, case, item, day)
    assert not knowledge.is_retroactive(checklist_knowledge, case, "ON-01", day)
    assert not knowledge.is_retroactive(checklist_knowledge, case, "ON-30", date(2026, 11, 18))
    new_case = versioned_case(template_version="v3.2", template_history=[])
    assert not knowledge.is_retroactive(checklist_knowledge, new_case, "ON-30", day)
    assert not knowledge.is_retroactive(checklist_knowledge, new_case, "ON-32", day)


@pytest.mark.parametrize(("version", "started", "day"), [
    ("v3", "2026-06-30", "2026-08-31"),
    ("v3.1", "2026-09-02", "2026-11-18"),
])
def test_active_items_reject_history_start_before_knowledge(
        checklist_knowledge, version, started, day, capsys, caplog):
    case = versioned_case(template_history=[
        {"from": "2026-11-19", "version": "v3.2"},
        {"from": started, "version": version},
    ])
    doc = checklist_knowledge.version("onboarding-checklist", version, date.fromisoformat(day))
    with pytest.raises(KnowledgeError) as caught:
        knowledge.active_items(checklist_knowledge, case, date.fromisoformat(day))
    assert str(caught.value) == (
        f"onboarding-checklist: {version}: {started}: {doc.effective_from.isoformat()}"
    )
    assert capsys.readouterr() == ("", "") and caplog.text == ""


@pytest.mark.parametrize("started", ["2026-09-03", "2026-09-04"])
def test_active_items_accept_history_start_on_or_after_knowledge(checklist_knowledge, started):
    case = versioned_case(template_history=[{"from": started, "version": "v3.1"}])
    assert len(knowledge.active_items(checklist_knowledge, case, date(2026, 11, 18))) == 54


def test_retroactive_rejects_future_first_version_directly(tmp_path):
    write_doc(tmp_path, "current.md", id="onboarding-checklist", version="v3.2",
              effective_from="2026-11-19", effective_to="2027-01-01", item_ids=["ON-30"])
    write_doc(tmp_path, "first.md", id="onboarding-checklist", version="v3",
              effective_from="2027-01-01", effective_to=None, item_ids=[])
    kb = load_knowledge(tmp_path)
    case = versioned_case()
    day = date(2026, 11, 19)
    assert knowledge.active_items(kb, case, day) == frozenset({"ON-30"})
    with pytest.raises(KnowledgeError) as caught:
        knowledge.is_retroactive(kb, case, "ON-30", day)
    assert str(caught.value) == "onboarding-checklist: 2026-11-19: version v3 unavailable"
    assert BODY.splitlines()[0] not in str(caught.value)


@pytest.fixture(scope="module")
def local_knowledge_metadata():
    return tuple(
        (doc.id, doc.version, doc.kind, len(doc.item_ids))
        for doc in load_knowledge(LOCAL_KNOWLEDGE).docs
    )


@pytest.mark.skipif(not LOCAL_KNOWLEDGE.is_dir(), reason="local data/knowledge unavailable")
@pytest.mark.parametrize(("version", "expected_count"), [
    ("v3", 53), ("v3.1", 54), ("v3.2", 56),
])
def test_local_checklist_version_item_counts(local_knowledge_metadata, version, expected_count):
    counts = [
        count for doc_id, doc_version, kind, count in local_knowledge_metadata
        if doc_id == "onboarding-checklist" and doc_version == version
    ]
    assert counts == [expected_count]


@pytest.mark.skipif(not LOCAL_KNOWLEDGE.is_dir(), reason="local data/knowledge unavailable")
def test_local_policy_and_procedure_have_no_items(local_knowledge_metadata):
    counts = [
        count for doc_id, version, kind, count in local_knowledge_metadata
        if kind in {"policy", "procedure"}
    ]
    assert all(count == 0 for count in counts)
