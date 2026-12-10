"""E8-25: offline source equivalence, using synthetic documents only."""
import json
import hashlib
import shutil
import tempfile
from datetime import date, datetime
from pathlib import Path

import pytest

from ui_helpers import APP_TEST_TIMEOUT
import yaml

from eval import equivalence as eq
from recon import notion_normalize
from recon.knowledge import KnowledgeBase, KnowledgeDoc
from recon.drafter import build_draft_context, DRAFT_MODEL, PROMPT_VERSION
from recon.judge import KST
from recon.output import FreshnessFile, FreshnessSummary


@pytest.fixture
def langchain_runtime():
    pytest.importorskip("langchain_core")
    pytest.importorskip("langsmith")


@pytest.mark.usefixtures("langchain_runtime")
def test_client_fixed_responses(inputs, monkeypatch):
    monkeypatch.setenv("LANGSMITH_TRACING", "true")
    monkeypatch.setenv("LANGCHAIN_TRACING_V2", "true")
    monkeypatch.setenv("LANGSMITH_API_KEY", "synthetic-key")
    mock, knowledge, rules, out = inputs
    before = {p.name: p.read_bytes() for p in (mock / "llm_cache").iterdir()}
    report = eq.compare_clients(mock_dir=mock, knowledge_dir=knowledge, rules_path=rules,
                                out_root=out / "client", schedule=[instant()])
    assert report.status == "equal"
    assert report.boundaries == {b: {"status": "equal"} for b in ("B4", "B5", "B7")}
    assert report.steps[0]["calls"] == [1, 1]
    assert report.steps[0]["outcomes"] == [1, 1]
    assert before == {p.name: p.read_bytes() for p in (mock / "llm_cache").iterdir()}
    assert "safer setup" not in json.dumps(report.to_dict())


@pytest.mark.usefixtures("langchain_runtime")
def test_client_first_boundary_kept(inputs, monkeypatch):
    from recon.llm_langchain import LangChainDraftClient
    mock, knowledge, rules, out = inputs
    monkeypatch.setattr(LangChainDraftClient, "complete", lambda *args: '{"drafts": []}')
    report = eq.compare_clients(mock_dir=mock, knowledge_dir=knowledge, rules_path=rules,
                                out_root=out / "client", schedule=[instant()])
    assert report.status == "different"
    assert report.first["boundary"] == "B4"
    assert report.boundaries["B5"]["status"] == "not_run"
    assert report.boundaries["B7"]["status"] == "not_run"


@pytest.mark.usefixtures("langchain_runtime")
def test_client_cli(inputs):
    mock, knowledge, rules, out = inputs
    assert eq.main(["--step", "client", "--mock", str(mock), "--knowledge", str(knowledge),
                    "--rules", str(rules), "--out", str(out / "client")]) == 0
    payload = json.loads((out / "client/report.json").read_text(encoding="utf-8"))
    assert payload["network_calls"] == 0
    assert payload["mode"] == "fixed"


def test_live_budget_and_semantics(inputs):
    mock, knowledge, rules, out = inputs
    calls = []
    class Client:
        model = DRAFT_MODEL
        def complete(self, system, user):
            calls.append((system, user))
            return '{"drafts": []}'
    pairs = [(document(id="sample-policy", kind="policy"), document())] * 2
    with pytest.raises(ValueError, match="call_budget"):
        eq.compare_live_clients(pairs, clients=[Client(), Client()], max_calls=3)
    assert calls == []
    report = eq.compare_live_clients(pairs, clients=[Client(), Client()], max_calls=4)
    assert report["status"] == "equal"
    assert report["calls"] == 4
    assert calls[0] == calls[1] == calls[2] == calls[3]
    assert "Synthetic section" not in json.dumps(report)


@pytest.mark.parametrize("response", ['{}', '{"drafts": [{"op": "invalid"}]}',
                                     RuntimeError("PRIVATE ERROR BODY")])
def test_live_errors_are_failures_and_do_not_leak(response):
    class Client:
        model = DRAFT_MODEL
        def complete(self, *args):
            if isinstance(response, Exception):
                raise response
            return response
    pairs = [(document(id="sample-policy", kind="policy"), document())] * 2
    report = eq.compare_live_clients(pairs, clients=[Client(), Client()])
    if isinstance(response, Exception):
        assert report["status"] == "incomplete" and report["first"] is None
        assert len(report["execution_errors"]) == 4
    else:
        assert report["status"] == "different"
        assert report["first"]["boundary"] == "B4"
    assert report["calls"] == 4
    assert "PRIVATE ERROR BODY" not in json.dumps(report)


def test_live_semantic_difference_and_same_context_per_pair(inputs):
    mock, knowledge, _, _ = inputs
    response = json.loads(sorted((mock / "llm_cache").glob("*.json"))[0].read_text(encoding="utf-8"))["response"]
    contexts = []
    class Client:
        model = DRAFT_MODEL
        def __init__(self, response):
            self.response = response
        def complete(self, *context):
            contexts.append(context)
            return self.response
    kb = eq.load_knowledge(knowledge)
    pairs = [(kb.get("sample-policy")[0], template) for template in kb.get("onboarding-checklist")]
    report = eq.compare_live_clients(pairs, clients=[Client(response), Client('{"drafts": []}')])
    assert contexts[0] == contexts[1]
    assert contexts[2] == contexts[3]
    assert contexts[0] != contexts[2]
    assert report["status"] == "different"
    assert report["first"] == {"boundary": "B4", "pair": 0, "path": "$.checks[0]"}
    assert "safer setup" not in json.dumps(report)


@pytest.mark.parametrize("boundary", ["B5", "B7"])
@pytest.mark.usefixtures("langchain_runtime")
def test_client_downstream_difference(inputs, monkeypatch, boundary):
    mock, knowledge, rules, out = inputs
    name = "business_view" if boundary == "B5" else "screen_view"
    original = getattr(eq, name)
    calls = []
    def changed(value):
        view = original(value)
        calls.append(1)
        if len(calls) % 2 == 0:
            view = dict(view or {}, synthetic_difference=True)
        return view
    monkeypatch.setattr(eq, name, changed)
    report = eq.compare_clients(mock_dir=mock, knowledge_dir=knowledge, rules_path=rules,
                                out_root=out / "client", schedule=[instant()])
    assert report.first["boundary"] == boundary
    assert report.boundaries["B4"]["status"] == "equal"
    assert report.boundaries["B7"]["status"] == ("equal" if boundary == "B5" else "different")


@pytest.mark.usefixtures("langchain_runtime")
def test_client_missing_cache_preserves_failure(inputs):
    mock, knowledge, rules, out = inputs
    for path in (mock / "llm_cache").glob("*.json"):
        path.unlink()
    report = eq.compare_clients(mock_dir=mock, knowledge_dir=knowledge, rules_path=rules,
                                out_root=out / "client", schedule=[instant()])
    assert report.status == "different"
    assert report.first["boundary"] == "B5"
    assert report.boundaries["B5"]["status"] == "not_run"
    assert list((mock / "llm_cache").iterdir()) == []


def test_live_report_only_contains_template_item_ids(inputs):
    mock, knowledge, _, _ = inputs
    raw = json.loads(sorted((mock / "llm_cache").glob("*.json"))[0].read_text(encoding="utf-8"))["response"]
    payload = json.loads(raw)
    valid = payload["drafts"][0]
    arbitrary = ["PRIVATE ITEM SENTINEL", "ON-99", "arbitrary/not-an-item"]
    payload["drafts"] += [valid | {"item_id": value} for value in arbitrary]
    # Null is legitimate for additions and must not count as an unknown ID.
    payload["drafts"].append(valid | {"item_id": None})
    class Client:
        model = DRAFT_MODEL
        def complete(self, *context):
            return json.dumps(payload)
    kb = eq.load_knowledge(knowledge)
    pairs = [(kb.get("sample-policy")[0], template) for template in kb.get("onboarding-checklist")]
    report = eq.compare_live_clients(pairs, clients=[Client(), Client()])
    for pair in report["pairs"]:
        for result in pair["results"]:
            assert result["items"] == ["ON-01"]
            assert result["unknown_item"] == 3
    assert all(value not in json.dumps(report) for value in arbitrary)


@pytest.fixture(autouse=True)
def offline(no_external_network):
    """Apply the shared network guard to equivalence tests."""


def instant(day=18, hour=18):
    return datetime(2026, 11, day, hour, tzinfo=KST)


def test_symlink_helper_skips_when_creation_unavailable(tmp_path, monkeypatch, symlink_or_skip):
    def unavailable(*args, **kwargs):
        raise OSError("synthetic privilege failure")
    monkeypatch.setattr(Path, "symlink_to", unavailable)
    with pytest.raises(pytest.skip.Exception, match="^symlink creation unavailable$"):
        symlink_or_skip(tmp_path / "link", tmp_path,
                        skip_message="symlink creation unavailable")


def test_normcase_case_sensitive_branch_on_case_folding_host(tmp_path, monkeypatch):
    monkeypatch.setattr(eq.os.path, "normcase", lambda value: str(value).lower())
    test_input_path_matches_listing_with_normcase(tmp_path, monkeypatch, False)


def document(**changes):
    values = dict(observed_at="2000-01-01T00:00:00+09:00", observed_precision="second",
                  observed_basis="declared synthetic capture", observed_kind="observed", id="onboarding-checklist", kind="template", title="Synthetic",
                  source="synthetic", version="v1", effective_from=date(2026, 1, 1),
                  item_ids=("ON-01",), access_scope="llm_allowed", path=Path("synthetic.md"),
                  body="## Synthetic section\n| ID | 항목 | 담당 |\n| --- | --- | --- |\n| ON-01 | Setup | HR |\n")
    return KnowledgeDoc(**(values | changes))


def freshness():
    return FreshnessFile(schema_version="1.0", as_of=instant(), runner="pipeline",
                         rules_version="synthetic", knowledge_version="synthetic v1",
                         signals=[], proposals=[], summary=FreshnessSummary(
                             signals=0, judgement={"확정": 0, "확인 필요": 0},
                             reflection={"반영됨": 0, "남음": 0, "확인 필요": 0, "반영하지 않음": 0},
                             retro={"반영됨": 0, "남음": 0, "확인 필요": 0}))


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    checkout_roots = eq._checkout_roots()
    monkeypatch.setattr(eq, "_checkout_roots", lambda: (*checkout_roots, tmp_path))
    out = tmp_path / "out"
    out.mkdir()
    monkeypatch.setattr(notion_normalize, "OUT_ROOT", out)
    mock = tmp_path / "data" / "mock"
    mock.mkdir(parents=True)
    (mock / "llm_cache").mkdir()
    for name, content in {"cases.json": "[]", "events.jsonl": "", "distractors.jsonl": "",
                          "checklist.jsonl": ""}.items():
        (mock / name).write_text(content, encoding="utf-8", newline="\n")
    knowledge = tmp_path / "knowledge"
    knowledge.mkdir()
    docs = [document(effective_to=date(2026, 11, 19)),
            document(version="v2", effective_from=date(2026, 11, 19)),
            document(id="sample-policy", kind="policy", version="p1", item_ids=(),
                     effective_from=date(2026, 11, 18), body="Synthetic policy.\n")]
    for i, doc in enumerate(docs):
        meta = doc.model_dump(mode="json", exclude={"body", "path"})
        (knowledge / f"doc-{i}.md").write_text(
            "---\n" + yaml.safe_dump(meta) + "---\n" + doc.body,
            encoding="utf-8", newline="\n")
    response = json.dumps({"drafts": [{"item_id": "ON-01", "section": None, "op": "modify",
        "proposed": "safer setup", "quote": "Synthetic policy.",
        "check": {"method": "field_contains", "item_id": "ON-01", "fields": {"항목": "safer setup"},
                  "expect_present": None, "keywords": [], "version": None, "text": None}}]})
    for template in docs[:2]:
        system, user = build_draft_context(docs[2], template, as_of=template.effective_from if template.version == "v2" else date(2026, 11, 18))
        key = hashlib.sha256(json.dumps([DRAFT_MODEL, PROMPT_VERSION, system, user], ensure_ascii=False).encode("utf-8")).hexdigest()
        (mock / "llm_cache" / f"{key}.json").write_text(json.dumps({
            "model": DRAFT_MODEL, "prompt_version": PROMPT_VERSION, "response": response}),
            encoding="utf-8", newline="\n")
    rules = tmp_path / "rules.yaml"
    rules.write_text("version: 1\ntemplate: v2\n", encoding="utf-8", newline="\n")
    return mock, knowledge, rules, out


@pytest.mark.parametrize("a,b,expected", [
    ({"z": 1, "a": [1, 2]}, {"a": [1, 3], "z": 2}, "$.a[1]"),
    ({"a": None}, {}, "$.a"), ([1], [1, 2], "$[1]"),
    ({"a": 1}, {"a": True}, "$.a"), ({"a": []}, {"a": []}, None),
])
def test_first_difference(a, b, expected):
    assert eq.first_difference(a, b) == expected


def test_kms_hashes_body_and_excludes_only_approved_metadata():
    doc = document(body="PRIVATE SYNTHETIC BODY\r\n")
    original = eq.kms_view(KnowledgeBase((doc,)))
    other = doc.model_copy(update={"path": Path("other.md"), "source": "other", "title": "Other",
                                   "body": "PRIVATE SYNTHETIC BODY\n"})
    assert original == eq.kms_view(KnowledgeBase((other,)))
    assert "PRIVATE SYNTHETIC BODY" not in json.dumps(original)
    for field, value in [("body", "Changed"), ("version", "v2"),
                         ("effective_to", date(2026, 12, 1)), ("item_ids", ())]:
        assert eq.first_difference(original, eq.kms_view(KnowledgeBase((doc.model_copy(update={field: value}),))))


def test_business_prefix_only():
    doc = freshness()
    assert eq.business_view(doc) == eq.business_view(doc.model_copy(
        update={"knowledge_version": "notion · synthetic v1"}))
    assert eq.first_difference(eq.business_view(doc), eq.business_view(doc.model_copy(
        update={"knowledge_version": "notion · synthetic v2"}))) == "$.knowledge_version"
    assert eq.first_difference(eq.business_view(doc), eq.business_view(doc.model_copy(
        update={"as_of": instant(hour=19)}))) == "$.as_of"


def test_recording_client_forwards_original_but_retains_only_hashes():
    class Client:
        model = "synthetic"
        def complete(self, system, user):
            assert (system, user) == ("SECRET\r\n", "PRIVATE")
            return "response"
    client = eq.RecordingClient(Client())
    assert client.complete("SECRET\r\n", "PRIVATE") == "response"
    assert client.model == "synthetic"
    assert client.calls == [{"system": eq.text_hash("SECRET\n"), "user": eq.text_hash("PRIVATE")}]
    assert "SECRET" not in repr(client.calls)


def test_fingerprints_include_fixed_inputs_and_normalize_newlines(inputs):
    mock, _, rules, _ = inputs
    before = eq.input_fingerprints(mock, rules, mock / "llm_cache", mock / "decisions.jsonl")
    (mock / "events.jsonl").write_text("{}\n", encoding="utf-8", newline="\n")
    after = eq.input_fingerprints(mock, rules, mock / "llm_cache", mock / "decisions.jsonl")
    assert eq.first_difference(before, after) == "$.events.jsonl"
    (mock / "events.jsonl").write_bytes(b"{}\r\n")
    assert eq.input_fingerprints(mock, rules, mock / "llm_cache", mock / "decisions.jsonl") == after


def test_input_mismatch_stops_before_knowledge_loading(inputs, monkeypatch):
    mock, knowledge, rules, out = inputs
    def blocked(*args):
        pytest.fail("comparison must not start")
    monkeypatch.setattr(eq, "load_knowledge", blocked)
    report = eq.compare_case("S2", mock_dir=mock, knowledge_dir=knowledge,
                             rules_path=rules, out_root=out / "case", other_inputs={})
    assert report.status == "input_mismatch"


def test_mcp_roundtrip_and_no_symlinks(inputs):
    _, knowledge, _, out = inputs
    folders = eq.build_synthetic_snapshots(knowledge, out / "snapshots", [instant(), instant(19)])
    assert len(folders) == 2
    assert not any(p.is_symlink() for p in out.rglob("*"))
    from recon.notion_live import load_observations, fold
    kb = fold(load_observations(out / "snapshots"))
    assert kb.get("onboarding-checklist")[0].effective_to == date(2026, 11, 19)
    assert all(":" not in p.name for p in out.rglob("*"))


def test_b2_only_difference_preserves_first_and_compares_business_and_screen(inputs):
    mock, knowledge, rules, out = inputs
    report = eq.compare_case("S2", mock_dir=mock, knowledge_dir=knowledge, rules_path=rules,
                             out_root=out / "case", schedule=[instant()])
    assert report.status == "different"
    assert report.first["boundary"] == "B2"
    assert report.first["path"].endswith("effective_to")
    assert report.boundaries["B2"]["status"] == "different"
    assert report.boundaries["B3"]["status"] == "equal"
    assert report.boundaries["B5"]["status"] == "equal"
    assert report.boundaries["B7"]["status"] == "equal"
    assert "Synthetic policy" not in json.dumps(report.to_dict())


def test_equal_inputs_with_fixed_response_are_equal(inputs):
    mock, knowledge, rules, out = inputs
    # Compare after observing both template versions; the cached draft is carried forward.
    report = eq.compare_case("S4", mock_dir=mock, knowledge_dir=knowledge, rules_path=rules,
                             out_root=out / "case", schedule=[instant(), instant(19)], compare_from=1)
    assert report.status == "equal"
    assert report.steps[-1]["boundaries"]["B7"]["status"] == "equal"


def test_invalid_fetch_is_not_success_and_does_not_leak(inputs):
    mock, knowledge, rules, out = inputs
    path = knowledge / "doc-0.md"
    path.write_text(path.read_text(encoding="utf-8") + "<!-- PRIVATE COMMENT -->\n",
                    encoding="utf-8", newline="\n")
    report = eq.compare_case("S2", mock_dir=mock, knowledge_dir=knowledge,
                             rules_path=rules, out_root=out / "case", schedule=[instant()])
    assert report.status == "different" and report.first["boundary"] == "B1"
    for boundary in ("B2", "B3", "B5", "B7"):
        assert report.boundaries[boundary] == {"status": "not_run", "reason": "B1:invalid_knowledge"}
    assert "PRIVATE COMMENT" not in json.dumps(report.to_dict())


def test_outside_and_symlink_output_rejected(inputs, tmp_path):
    _, _, _, out = inputs
    with pytest.raises(ValueError):
        eq.output_path(tmp_path / "elsewhere")
    link = out / "link"
    try:
        link.symlink_to(tmp_path, target_is_directory=True)
    except OSError:
        pytest.skip("symlink creation unavailable")
    with pytest.raises(ValueError):
        eq.output_path(link / "report")


def test_cli_invalid_path_preserves_previous_report(inputs, capsys):
    mock, knowledge, _, out = inputs
    report = out / "report.json"
    report.write_text("previous", encoding="utf-8", newline="\n")
    assert eq.main(["--mock", str(mock), "--knowledge", str(knowledge), "--out", str(out.parent)]) == 2
    assert report.read_text(encoding="utf-8") == "previous"
    assert capsys.readouterr().err.strip() == "invalid_path"


def test_s3_reobservation_preserves_proposals_and_calls_zero(inputs):
    mock, knowledge, rules, out = inputs
    report = eq.compare_case("S3", mock_dir=mock, knowledge_dir=knowledge, rules_path=rules,
                             out_root=out / "case", schedule=[instant(), instant(19), instant(23), instant(23, 19)])
    assert report.status == "equal", report.first
    assert report.steps[-1]["repeat"] == "PASS"
    assert report.steps[-1]["complete_calls"] == [0, 0]


def test_missing_draft_is_failure_and_existing_success_is_preserved(inputs):
    mock, knowledge, rules, out = inputs
    for path in (mock / "llm_cache").glob("*.json"):
        path.unlink()
    previous = out / "case" / "runs" / "previous.txt"
    previous.parent.mkdir(parents=True)
    previous.write_text("previous success", encoding="utf-8", newline="\n")
    report = eq.compare_case("S4", mock_dir=mock, knowledge_dir=knowledge, rules_path=rules,
                             out_root=out / "case", schedule=[instant(), instant(19)], compare_from=1)
    assert report.status == "different"
    assert report.first["code"] == "draft_incomplete"
    for boundary in ("B5", "B7"):
        assert report.boundaries[boundary]["status"] == "not_run"
        assert "draft_incomplete" in report.boundaries[boundary]["reason"]
    assert previous.read_text(encoding="utf-8") == "previous success"


def test_screen_uses_existing_functions_including_order_empty_and_timeline(inputs):
    _, _, _, out = inputs
    doc = freshness()
    path = out / "2026-11-18" / "freshness.json"
    from recon.output import write_json
    write_json(doc, path)
    view = eq.screen_view(path)
    assert view["days"]["2026-11-18"]["headline"] == eq.ui.day_headline(doc)
    assert view["days"]["2026-11-18"]["retro_units"] == "0명 · 0건"
    assert view["timeline"] == {}


def test_baseline_mismatch_before_b1(inputs, monkeypatch):
    mock, knowledge, rules, out = inputs
    baseline = out / "baseline"
    path = baseline / "2026-11-18" / "freshness.json"
    from recon.output import write_json
    write_json(freshness(), path)
    def blocked(*args, **kwargs):
        pytest.fail("baseline mismatch must stop before B1")
    monkeypatch.setattr(eq, "build_synthetic_snapshots", blocked)
    report = eq.compare_case("S1", mock_dir=mock, knowledge_dir=knowledge, rules_path=rules,
                             out_root=out / "case", schedule=[instant()], baseline=baseline)
    assert report.first["boundary"] == "B5"
    assert report.first["code"] == "baseline_mismatch"


def test_atomic_report_replaces_regular_file_with_lf(inputs):
    _, _, _, out = inputs
    path = out / "report.json"
    eq._atomic_text(path, "처음\n")
    eq._atomic_text(path, "다음\n")
    assert path.read_bytes() == "다음\n".encode("utf-8")


@pytest.mark.parametrize("case,exit_code", [("S4", 0), ("S2", 1)])
def test_cli_reports_safe_results_and_does_not_write_cache(inputs, case, exit_code):
    mock, knowledge, _, out = inputs
    before = {p.name: p.read_bytes() for p in (mock / "llm_cache").glob("*.json")}
    assert eq.main(["--case", case, "--mock", str(mock), "--knowledge", str(knowledge),
                    "--out", str(out / "reports")]) == exit_code
    report_text = (out / "reports" / "report.json").read_text(encoding="utf-8")
    report = json.loads(report_text)
    assert report["excluded"] == eq.EXCLUDED_FIELDS
    assert report["network_calls"] == 0
    assert "Synthetic policy." not in report_text and "safer setup" not in report_text
    assert {p.name: p.read_bytes() for p in (mock / "llm_cache").glob("*.json")} == before


def test_one_character_body_difference_keeps_b2_first_after_execution_failure(inputs, monkeypatch):
    mock, knowledge, rules, out = inputs
    (knowledge / "doc-0.md").unlink()
    original = eq.mcp_fixture
    def changed(doc, entry):
        if doc.id == "sample-policy":
            doc = doc.model_copy(update={"body": "Synthetic policz.\n"})
        return original(doc, entry)
    monkeypatch.setattr(eq, "mcp_fixture", changed)
    report = eq.compare_case("S2", mock_dir=mock, knowledge_dir=knowledge, rules_path=rules,
                             out_root=out / "case", schedule=[instant(19)])
    assert report.first["boundary"] == "B2"
    assert report.first["path"] == "$.sample-policy.p1.body"
    assert report.boundaries["B5"]["status"] == "not_run"
    assert report.boundaries["B7"]["status"] == "not_run"
    assert "draft_incomplete" in report.boundaries["B7"]["reason"]


def prepare_single_edition_request(mock, knowledge):
    (knowledge / "doc-0.md").unlink()
    edition = knowledge / "doc-1.md"
    edition.write_text(edition.read_text(encoding="utf-8").replace(
        "effective_from: '2026-11-19'", "effective_from: '2026-11-18'"),
        encoding="utf-8", newline="\n")
    # Re-record this synthetic request under its actual updated input key.
    from recon.knowledge import parse_knowledge_file
    template = parse_knowledge_file(edition)
    source = parse_knowledge_file(knowledge / "doc-2.md")
    system, user = build_draft_context(source, template, as_of=instant(19))
    key = hashlib.sha256(json.dumps([DRAFT_MODEL, PROMPT_VERSION, system, user], ensure_ascii=False).encode("utf-8")).hexdigest()
    response = json.loads(sorted((mock / "llm_cache").glob("*.json"))[0].read_text(encoding="utf-8"))["response"]
    (mock / "llm_cache" / f"{key}.json").write_text(json.dumps({"model": DRAFT_MODEL,
        "prompt_version": PROMPT_VERSION, "response": response}), encoding="utf-8", newline="\n")


def test_different_prompt_hash_is_reported_before_business_result(inputs, monkeypatch):
    mock, knowledge, rules, out = inputs
    prepare_single_edition_request(mock, knowledge)
    factory = eq._client
    clients = []
    class ChangedRecording(eq.RecordingClient):
        def complete(self, system, user):
            response = super().complete(system, user)
            self.calls[-1]["user"] = eq.text_hash("different synthetic prompt")
            return response
    def client(path):
        result = factory(path)
        if clients:
            result = ChangedRecording(result.inner)
        clients.append(result)
        return result
    monkeypatch.setattr(eq, "_client", client)
    report = eq.compare_case("S2", mock_dir=mock, knowledge_dir=knowledge, rules_path=rules,
                             out_root=out / "case", schedule=[instant(19)])
    assert report.first["boundary"] == "B3"
    assert report.boundaries["B3"]["status"] == "different"
    assert report.boundaries["B5"]["status"] == "equal"
    assert report.boundaries["B7"]["status"] == "equal"


def test_s5_rejection_survives_later_observation(inputs):
    mock, knowledge, rules, out = inputs
    from recon.knowledge import parse_knowledge_file
    from recon.output import read_freshness
    response = json.loads(sorted((mock / "llm_cache").glob("*.json"))[0].read_text(encoding="utf-8"))["response"]
    response = response.replace("ON-01", "ON-03")
    for path in knowledge.glob("*.md"):
        text = path.read_text(encoding="utf-8").replace("ON-01", "ON-03")
        if path.name == "doc-2.md":
            text = text.replace("sample-policy", "ai-security-guide").replace("version: p1", "version: '2026-11-18'")
        path.write_text(text, encoding="utf-8", newline="\n")
    policy = parse_knowledge_file(knowledge / "doc-2.md")
    for filename, at in (("doc-0.md", instant()), ("doc-1.md", instant(19))):
        system, user = build_draft_context(policy, parse_knowledge_file(knowledge / filename), as_of=at.date())
        key = hashlib.sha256(json.dumps([DRAFT_MODEL, PROMPT_VERSION, system, user], ensure_ascii=False).encode("utf-8")).hexdigest()
        (mock / "llm_cache" / f"{key}.json").write_text(json.dumps({"model": DRAFT_MODEL,
            "prompt_version": PROMPT_VERSION, "response": response}), encoding="utf-8", newline="\n")
    report = eq.compare_case("S5", mock_dir=mock, knowledge_dir=knowledge, rules_path=rules,
                             out_root=out / "case", schedule=[instant(), instant(19), instant(23)], compare_from=1)
    assert report.status == "equal", report.first
    assert report.steps[-1]["decision_preservation"] == "PASS"
    final = read_freshness(out / "case" / "data" / "2026-11-23" / "freshness.json")
    assert final.proposals[0].reflection.status == "반영하지 않음"


def test_synthetic_event_input_matches_through_screen_and_omits_event_body(inputs):
    mock, knowledge, rules, out = inputs
    from recon.models import Case, Event
    from recon.output import read_freshness
    case = Case(case_id="synthetic-case", name="Synthetic Person", confirmed_on=date(2026, 1, 1),
                start_on=date(2026, 11, 1), first_office_day=date(2026, 11, 2),
                leader="Synthetic Leader", career=False, laptop=False, template_version="v1")
    (mock / "cases.json").write_text(json.dumps([case.model_dump(mode="json")]), encoding="utf-8", newline="\n")
    event = Event(ts=instant(), channel="gmail", kind="received", ref="mail:synthetic-policy",
                  text="PRIVATE SYNTHETIC EVENT BODY")
    (mock / "events.jsonl").write_text(event.model_dump_json() + "\n", encoding="utf-8", newline="\n")
    report = eq.compare_case("S4", mock_dir=mock, knowledge_dir=knowledge, rules_path=rules,
                             out_root=out / "case", schedule=[instant(), instant(19)], compare_from=1)
    assert report.status == "equal", report.first
    final = read_freshness(out / "case" / "data" / "2026-11-19" / "freshness.json")
    assert len(final.signals) == 1 and final.proposals
    assert "PRIVATE SYNTHETIC EVENT BODY" not in json.dumps(report.to_dict())


def test_cli_input_mismatch_has_input_error_exit_code(inputs, monkeypatch):
    mock, knowledge, _, out = inputs
    def mismatch(*args, **kwargs):
        return eq.CaseReport("S2", status="input_mismatch", first={"boundary": "inputs", "path": "$.events.jsonl"})
    monkeypatch.setattr(eq, "compare_case", mismatch)
    assert eq.main(["--case", "S2", "--mock", str(mock), "--knowledge", str(knowledge),
                    "--out", str(out / "reports")]) == 2


def test_boundary_summary_preserves_first_paths_across_dates():
    report = eq.CaseReport("S1")
    report.compare("B2", instant(), {"field": 1}, {"field": 2})
    first = dict(report.first)
    report.compare("B3", instant(), [], [])
    report.compare("B5", instant(), {"business": 1}, {"business": 2})
    report.compare("B7", instant(), {"display": 1}, {"display": 2})
    report.compare("B2", instant(19), {}, {})
    report.compare("B5", instant(19), {"later": 1}, {"later": 2})
    report.compare("B7", instant(19), {}, {})
    assert report.first == first
    assert report.boundaries["B2"]["path"] == "$.field"
    assert report.boundaries["B5"]["path"] == "$.business"
    assert report.boundaries["B7"]["path"] == "$.display"
    assert report.status == "different"


def test_business_difference_does_not_prevent_screen_comparison(inputs, monkeypatch):
    mock, knowledge, rules, out = inputs
    (knowledge / "doc-0.md").unlink()
    # Isolate B5 with valid synthetic contract outputs and identical recorded calls.
    doc = freshness().model_copy(update={"as_of": instant(19)})
    monkeypatch.setattr(eq, "_data_run", lambda *args: doc)
    def changed_run(snapshots_root, runs_root, *args, **kwargs):
        from recon.output import write_json
        path = runs_root / "2026-11-19" / "freshness.json"
        write_json(doc.model_copy(update={"rules_version": "other synthetic rules"}), path)
        return path
    monkeypatch.setattr(eq, "run_live", changed_run)
    report = eq.compare_case("S2", mock_dir=mock, knowledge_dir=knowledge, rules_path=rules,
                             out_root=out / "case", schedule=[instant(19)])
    assert report.first["boundary"] == "B5"
    assert report.first["path"] == "$.rules_version"
    assert report.boundaries["B2"]["status"] == "equal"
    assert report.boundaries["B3"]["status"] == "equal"
    assert report.boundaries["B5"]["path"] == "$.rules_version"
    assert report.boundaries["B7"]["status"] == "different"
    assert report.boundaries["B7"]["path"] == "$.days.2026-11-19.rules"


def test_r1_continues_across_days_after_b2_difference(inputs):
    mock, knowledge, rules, out = inputs
    report = eq.compare_case("S2", mock_dir=mock, knowledge_dir=knowledge, rules_path=rules,
                             out_root=out / "case", schedule=[instant(), instant(19), instant(23)])
    assert report.first["boundary"] == "B2"
    assert report.first["date"] == instant().isoformat()
    assert report.steps[-1]["date"] == instant(23).isoformat()
    assert report.steps[-1]["boundaries"]["B2"]["status"] == "equal"
    assert report.boundaries["B2"]["status"] == "different"
    assert report.boundaries["B5"]["status"] == "equal"
    assert report.boundaries["B7"]["status"] == "equal"


@pytest.mark.parametrize("preparation,expected_first", [(False, "B3"), (True, "B5")])
def test_prompt_difference_and_draft_failure_obey_comparison_order(inputs, monkeypatch,
                                                                  preparation, expected_first):
    mock, knowledge, rules, out = inputs
    prepare_single_edition_request(mock, knowledge)
    factory = eq._client
    clients = []
    class MissingResponse(eq.RecordingClient):
        def complete(self, system, user):
            super().complete(system, user)
            self.calls[-1]["user"] = eq.text_hash("different synthetic prompt")
            raise LookupError("draft_cache_miss")
    def client(path):
        result = factory(path)
        if clients:
            result = MissingResponse(result.inner)
        clients.append(result)
        return result
    monkeypatch.setattr(eq, "_client", client)
    report = eq.compare_case("S4" if preparation else "S2", mock_dir=mock,
                             knowledge_dir=knowledge, rules_path=rules, out_root=out / "case",
                             schedule=[instant(19), instant(23)], compare_from=1 if preparation else 0)
    assert report.status == "different"
    assert report.first["boundary"] == expected_first
    assert report.boundaries["B2"]["status"] == ("not_run" if preparation else "equal")
    assert report.boundaries["B3"]["status"] == "different"
    if not preparation:
        assert report.first["path"] == "$[0].user"
    for boundary in ("B5", "B7"):
        assert report.boundaries[boundary] == {
            "status": "not_run", "reason": "execution_failed:notion:draft_incomplete"}


@pytest.mark.parametrize("device", ["CON", "PRN", "AUX", "NUL"] +
                         [f"{prefix}{n}" for prefix in ("COM", "LPT") for n in range(1, 10)])
@pytest.mark.parametrize("extension", ["", ".json"])
@pytest.mark.parametrize("lowercase", [False, True])
def test_windows_device_names_rejected_in_any_output_component(tmp_path, monkeypatch,
                                                               device, extension, lowercase):
    out = tmp_path / "out"
    monkeypatch.setattr(notion_normalize, "OUT_ROOT", out)
    name = (device.lower() if lowercase else device) + extension
    for path in (out / name, out / name / "report.json"):
        with pytest.raises(ValueError, match="^invalid_path$"):
            eq.output_path(path)
    assert not out.exists()


@pytest.mark.parametrize("name", ["folder.", "folder ", "folder..", "folder. ",
                                  "report.json.", "report.json "])
def test_output_trailing_dot_and_space_rejected_in_any_component(tmp_path, monkeypatch, name):
    out = tmp_path / "out"
    monkeypatch.setattr(notion_normalize, "OUT_ROOT", out)
    for path in (out / name, out / name / "report.json"):
        with pytest.raises(ValueError, match="^invalid_path$"):
            eq.output_path(path)
    assert not out.exists()


@pytest.mark.parametrize("name", ["console", "COM10", "LPT0", "auxiliary.json", "con-name"])
def test_non_device_output_names_remain_allowed(tmp_path, monkeypatch, name):
    out = tmp_path / "out"
    monkeypatch.setattr(notion_normalize, "OUT_ROOT", out)
    path = out / name / "report.json"
    assert eq.output_path(path) == path.resolve()


@pytest.mark.parametrize("relative", [False, True])
def test_input_path_allows_checkout_files(tmp_path, monkeypatch, relative):
    monkeypatch.setattr(eq, "ROOT", tmp_path)
    path = tmp_path / "data" / "sample.txt"
    path.parent.mkdir()
    path.write_text("synthetic", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    assert eq.input_path(path.relative_to(tmp_path) if relative else path) == path.resolve()


@pytest.mark.parametrize("kind", ["outside", "prefix", "parent", "link", "nested_link"])
def test_input_path_rejects_unsafe_paths(tmp_path, monkeypatch, kind, symlink_or_skip):
    root = tmp_path / "checkout"
    root.mkdir()
    monkeypatch.setattr(eq, "ROOT", root)
    outside = tmp_path / "checkout-other"
    outside.mkdir()
    paths = {"outside": tmp_path / "secret", "prefix": outside,
             "parent": root / "data" / ".." / "file"}
    if kind in {"link", "nested_link"}:
        link = root / "link"
        symlink_or_skip(link, outside, target_is_directory=True)
        paths[kind] = link / "file" if kind == "link" else root
    with pytest.raises(ValueError, match="^invalid_path$"):
        eq.input_path(paths[kind])


@pytest.mark.parametrize("current", ["main", "worktree"])
def test_input_path_parses_git_checkout_roots(tmp_path, monkeypatch, current):
    main, work, sibling = [tmp_path / name for name in ("main", "work", "sibling")]
    common = main / ".git"
    for name, checkout in (("work", work), ("sibling", sibling)):
        checkout.mkdir()
        admin = common / "worktrees" / name
        admin.mkdir(parents=True)
        (checkout / ".git").write_text(
            f"gitdir: ../main/.git/worktrees/{name}\n", encoding="utf-8")
        (admin / "commondir").write_text("../..\n", encoding="utf-8")
        (admin / "gitdir").write_text(str(checkout / ".git") + "\n", encoding="utf-8")
    monkeypatch.setattr(eq, "ROOT", main if current == "main" else work)
    for checkout in (main, work, sibling):
        (checkout / "data").mkdir()
        (checkout / "data" / "sample").write_text("synthetic", encoding="utf-8")
        assert eq.input_path(checkout / "data" / "sample") == checkout / "data" / "sample"
    with pytest.raises(ValueError, match="^invalid_path$"):
        eq.input_path(tmp_path / "unregistered" / "data")


def test_file_hash_rejects_outside_before_reading(tmp_path, monkeypatch):
    monkeypatch.setattr(eq, "ROOT", tmp_path / "checkout")
    outside = tmp_path / "secret"
    with pytest.raises(ValueError, match="^invalid_path$"):
        eq._file_hash(outside)


@pytest.mark.parametrize("argument", ["mock_dir", "knowledge_dir", "rules_path", "snapshots",
                                      "baseline", "decisions"])
def test_compare_case_rejects_each_input_before_reading(inputs, tmp_path, argument):
    mock, knowledge, rules, out = inputs
    kwargs = dict(mock_dir=mock, knowledge_dir=knowledge, rules_path=rules,
                  out_root=out / "case")
    kwargs[argument] = tmp_path.parent / "outside-checkout"
    with pytest.raises(ValueError, match="^invalid_path$"):
        eq.compare_case("S2", **kwargs)


@pytest.mark.parametrize("flag", ["--mock", "--knowledge", "--snapshots"])
def test_cli_rejects_outside_input_before_comparison(inputs, tmp_path, monkeypatch, capsys, flag):
    mock, knowledge, _, out = inputs
    monkeypatch.setattr(eq, "compare_case", lambda *a, **k: pytest.fail("must validate first"))
    argv = ["--case", "S6" if flag == "--snapshots" else "S2", "--mock", str(mock),
            "--knowledge", str(knowledge), "--out", str(out / "reports"),
            flag, str(tmp_path.parent / "outside-checkout")]
    assert eq.main(argv) == 2
    assert capsys.readouterr().err.strip() == "invalid_path"


def unsafe_client_path(tmp_path, kind, symlink_or_skip):
    if kind == "outside":
        return tmp_path.parent / "outside-client-checkout"
    if kind == "parent":
        return tmp_path / "data" / ".." / "mock"
    link = tmp_path / "client-input-link"
    symlink_or_skip(link, tmp_path / "data", target_is_directory=True)
    return link


@pytest.mark.parametrize("argument", ["mock_dir", "knowledge_dir", "rules_path"])
@pytest.mark.parametrize("kind", ["outside", "parent", "link"])
def test_compare_clients_rejects_inputs_before_reading(inputs, tmp_path, monkeypatch,
                                                       argument, kind, symlink_or_skip):
    mock, knowledge, rules, out = inputs
    kwargs = dict(mock_dir=mock, knowledge_dir=knowledge, rules_path=rules,
                  out_root=out / "client", schedule=[instant()])
    kwargs[argument] = unsafe_client_path(tmp_path, kind, symlink_or_skip)
    monkeypatch.setattr(eq, "input_fingerprints",
                        lambda *a: pytest.fail("must reject before any input reads"))
    with pytest.raises(ValueError, match="^invalid_path$"):
        eq.compare_clients(**kwargs)


@pytest.mark.parametrize("flag", ["--mock", "--knowledge", "--rules"])
@pytest.mark.parametrize("kind", ["outside", "parent", "link"])
def test_client_cli_rejects_inputs_before_comparison(inputs, tmp_path, monkeypatch,
                                                     capsys, flag, kind, symlink_or_skip):
    mock, knowledge, rules, out = inputs
    monkeypatch.setattr(eq, "compare_clients",
                        lambda **kwargs: pytest.fail("must reject before comparison"))
    destination = out / "client-reports"
    destination.mkdir()
    report = destination / "report.json"
    report.write_text("previous", encoding="utf-8", newline="\n")
    argv = ["--step", "client", "--mock", str(mock), "--knowledge", str(knowledge),
            "--rules", str(rules), "--out", str(destination),
            flag, str(unsafe_client_path(tmp_path, kind, symlink_or_skip))]
    assert eq.main(argv) == 2
    assert report.read_text(encoding="utf-8") == "previous"
    assert capsys.readouterr().out.strip() == "equivalence: comparison_failed"


@pytest.mark.parametrize("kind", ["outside", "parent", "link"])
def test_live_client_cli_rejects_knowledge_before_reading(inputs, tmp_path, monkeypatch,
                                                        capsys, kind, symlink_or_skip):
    _, _, _, out = inputs
    monkeypatch.setattr(eq, "load_knowledge",
                        lambda *a: pytest.fail("must reject before knowledge reads"))
    monkeypatch.setattr(eq, "compare_live_clients",
                        lambda *a, **k: pytest.fail("must reject before model calls"))
    assert eq.main(["--step", "client", "--live", "--knowledge",
                    str(unsafe_client_path(tmp_path, kind, symlink_or_skip)), "--out", str(out / "live")]) == 2
    assert capsys.readouterr().out.strip() == "equivalence: comparison_failed"


@pytest.mark.parametrize("missing_ok", [False, True])
@pytest.mark.parametrize("suffix", ["absent", "absent/file"])
def test_input_path_missing_only_final_component(tmp_path, monkeypatch, missing_ok, suffix):
    monkeypatch.setattr(eq, "_checkout_roots", lambda: (tmp_path,))
    if missing_ok and suffix == "absent":
        assert eq.input_path(tmp_path / suffix, missing_ok=True) is None
    else:
        with pytest.raises(ValueError, match="^invalid_path$"):
            eq.input_path(tmp_path / suffix, missing_ok=missing_ok)


@pytest.mark.parametrize("fold_case", [False, True])
def test_input_path_matches_listing_with_normcase(tmp_path, monkeypatch, fold_case):
    root = tmp_path / "Checkout"
    folder = root / "Data"
    folder.mkdir(parents=True)
    actual = folder / "Sample.txt"
    actual.write_text("synthetic", encoding="utf-8")
    monkeypatch.setattr(eq, "_checkout_roots", lambda: (root,))
    if fold_case:
        monkeypatch.setattr(eq.os.path, "normcase", lambda value: str(value).lower())
    else:
        monkeypatch.setattr(eq.os.path, "normcase", str)
    requested = tmp_path / "CHECKOUT" / "DATA" / "SAMPLE.TXT"
    if fold_case:
        assert eq.input_path(requested) == actual
    else:
        with pytest.raises(ValueError, match="^invalid_path$"):
            eq.input_path(requested)


def test_input_path_does_not_resolve_argument(tmp_path, monkeypatch):
    path = tmp_path / "sample"
    path.write_text("synthetic", encoding="utf-8")
    monkeypatch.setattr(eq, "_checkout_roots", lambda: (tmp_path,))
    monkeypatch.setattr(eq.os.path, "realpath", lambda *a, **k: pytest.fail("argument resolved"))
    assert eq.input_path(path) == path


@pytest.mark.parametrize("missing_ok", [False, True])
@pytest.mark.parametrize("target_exists", [False, True])
def test_input_path_rejects_middle_symlink(tmp_path, monkeypatch, missing_ok, target_exists,
                                         symlink_or_skip):
    root = tmp_path / "checkout"
    root.mkdir()
    target = root / "target"
    if target_exists:
        target.mkdir()
        (target / "file").write_text("synthetic", encoding="utf-8")
    symlink_or_skip(root / "link", target, target_is_directory=True)
    monkeypatch.setattr(eq, "_checkout_roots", lambda: (root,))
    with pytest.raises(ValueError, match="^invalid_path$"):
        eq.input_path(root / "link" / "file", missing_ok=missing_ok)


def test_missing_decisions_keep_empty_fingerprint_and_comparison(inputs):
    mock, knowledge, rules, out = inputs
    fingerprints = eq.input_fingerprints(mock, rules, mock / "llm_cache", mock / "decisions.jsonl")
    assert fingerprints["decisions"] == eq.text_hash("")[:12]
    report = eq.compare_case("S2", mock_dir=mock, knowledge_dir=knowledge,
                             rules_path=rules, out_root=out / "missing-decisions")
    assert report.boundaries["B5"]["status"] == "equal"
    assert report.boundaries["B7"]["status"] == "equal"


def test_file_hash_reads_only_selected_path(tmp_path, monkeypatch):
    selected = tmp_path / "selected"
    selected.write_text("synthetic\r\n", encoding="utf-8", newline="")
    monkeypatch.setattr(eq, "input_path", lambda path: selected)
    assert eq._file_hash(tmp_path / "unselected") == eq.text_hash("synthetic\n")[:12]


def test_fingerprints_and_compare_use_selected_inputs(inputs, tmp_path, monkeypatch):
    mock, knowledge, rules, out = inputs
    select = eq.input_path
    requested = tmp_path / "unselected"
    redirects = {requested / "mock": mock, requested / "knowledge": knowledge,
                 requested / "rules": rules, requested / "cache": mock / "llm_cache",
                 requested / "decisions": mock / "decisions.jsonl"}

    def selected(path, *, missing_ok=False):
        return select(redirects.get(path, path), missing_ok=missing_ok)

    monkeypatch.setattr(eq, "input_path", selected)
    fingerprints = eq.input_fingerprints(requested / "mock", requested / "rules",
                                        requested / "cache", requested / "decisions")
    assert fingerprints == eq.input_fingerprints(mock, rules, mock / "llm_cache", None)
    report = eq.compare_case("S2", mock_dir=requested / "mock",
                             knowledge_dir=requested / "knowledge", rules_path=requested / "rules",
                             decisions=requested / "decisions", out_root=out / "selected")
    assert report.boundaries["B5"]["status"] == "equal"
    assert report.boundaries["B7"]["status"] == "equal"


def test_synthetic_snapshots_load_only_selected_knowledge(inputs, tmp_path, monkeypatch):
    _, knowledge, _, out = inputs
    select = eq.input_path
    requested = tmp_path / "unselected"
    monkeypatch.setattr(eq, "input_path", lambda path: select(knowledge if path == requested else path))
    folders = eq.build_synthetic_snapshots(requested, out / "selected", [instant()])
    assert len(folders) == 1
    assert (folders[0] / "manifest.json").is_file()


def test_main_passes_only_selected_inputs(inputs, tmp_path, monkeypatch):
    mock, knowledge, _, out = inputs
    snapshots = tmp_path / "snapshots"
    (snapshots / "observation").mkdir(parents=True)
    (snapshots / "observation" / "manifest.json").write_text("{}", encoding="utf-8")
    requested = tmp_path / "unselected"
    redirects = {requested / "mock": mock, requested / "knowledge": knowledge,
                 requested / "snapshots": snapshots}
    select = eq.input_path
    monkeypatch.setattr(eq, "input_path", lambda path: select(redirects.get(path, path)))
    calls = []

    def compare(case, **kwargs):
        calls.append(kwargs)
        assert kwargs["mock_dir"] == mock
        assert kwargs["knowledge_dir"] == knowledge
        assert kwargs["snapshots"] == snapshots
        return eq.CaseReport(case)

    monkeypatch.setattr(eq, "compare_case", compare)
    assert eq.main(["--case", "S6", "--mock", str(requested / "mock"),
                    "--knowledge", str(requested / "knowledge"),
                    "--snapshots", str(requested / "snapshots"),
                    "--out", str(out / "selected")]) == 0
    assert len(calls) == 1


@pytest.mark.usefixtures("langchain_runtime")
@pytest.mark.parametrize("has_decisions", [False, True])
def test_compare_clients_reads_selected_paths(inputs, tmp_path, monkeypatch, has_decisions):
    mock, knowledge, rules, out = inputs
    requested = tmp_path / "unselected-client"
    decision_path = mock / "selected-decisions.jsonl"
    if has_decisions:
        decision_path.write_text("", encoding="utf-8", newline="\n")
    redirects = {requested / "mock": mock, requested / "knowledge": knowledge,
                 requested / "rules": rules, mock / "decisions.jsonl": decision_path}
    select, load = eq.input_path, eq.load_decisions

    def selected(path, *, missing_ok=False):
        return select(redirects.get(path, path), missing_ok=missing_ok)

    reads = []
    def load_selected(path, at):
        assert has_decisions and path == decision_path
        reads.append(path)
        return load(path, at)

    monkeypatch.setattr(eq, "input_path", selected)
    monkeypatch.setattr(eq, "load_decisions", load_selected)
    report = eq.compare_clients(mock_dir=requested / "mock", knowledge_dir=requested / "knowledge",
                                rules_path=requested / "rules", out_root=out / "selected-client",
                                schedule=[instant()])
    assert report.status == "equal"
    assert len(reads) == (2 if has_decisions else 0)


def test_client_main_passes_selected_paths(inputs, tmp_path, monkeypatch):
    mock, knowledge, rules, out = inputs
    requested = tmp_path / "unselected-client"
    redirects = {requested / "mock": mock, requested / "knowledge": knowledge,
                 requested / "rules": rules}
    select = eq.input_path
    monkeypatch.setattr(eq, "input_path", lambda path: select(redirects.get(path, path)))
    calls = []
    def compare(**kwargs):
        assert kwargs["mock_dir"] == mock
        assert kwargs["knowledge_dir"] == knowledge
        assert kwargs["rules_path"] == rules
        calls.append(kwargs)
        return eq.CaseReport("S1-client")
    monkeypatch.setattr(eq, "compare_clients", compare)
    assert eq.main(["--step", "client", "--mock", str(requested / "mock"),
                    "--knowledge", str(requested / "knowledge"),
                    "--rules", str(requested / "rules"), "--out", str(out / "selected-client")]) == 0
    assert len(calls) == 1


def test_live_client_main_loads_selected_knowledge(inputs, tmp_path, monkeypatch):
    _, knowledge, _, out = inputs
    requested = tmp_path / "unselected-client-knowledge"
    select = eq.input_path
    monkeypatch.setattr(eq, "input_path", lambda path: select(knowledge if path == requested else path))
    reads = []
    def load_selected(path, *, allow_replay):
        assert path == knowledge
        assert allow_replay is False
        reads.append(path)
        return KnowledgeBase((document(id="ga-procedure", kind="policy"),
                              document(id="ai-security-guide", kind="policy"),
                              document(version="v3"), document(version="v3.1")))
    monkeypatch.setattr(eq, "load_knowledge", load_selected)
    monkeypatch.setattr(eq, "compare_live_clients",
                        lambda pairs, **kwargs: {"status": "equal", "calls": 4})
    assert eq.main(["--step", "client", "--live", "--knowledge", str(requested),
                    "--out", str(out / "selected-live")]) == 0
    assert reads == [knowledge]


@pytest.mark.parametrize("different,expected_status,expected_exit", [
    (False, "incomplete", 3), (True, "different", 1)])
@pytest.mark.parametrize("empty_folder", [False, True])
def test_all_preserves_synthetic_reports_without_live_snapshots(inputs, monkeypatch, capsys,
                                                              different, expected_status, expected_exit,
                                                              empty_folder):
    mock, knowledge, _, out = inputs
    calls = []
    def compare(case, **kwargs):
        calls.append(case)
        report = eq.CaseReport(case)
        if different and case == "S2":
            report.difference("B2", instant(), "$.synthetic")
        return report
    monkeypatch.setattr(eq, "compare_case", compare)
    missing = out / "absent-parent" / "snapshots"
    if empty_folder:
        missing.mkdir(parents=True)
    assert eq.main(["--case", "all", "--mock", str(mock), "--knowledge", str(knowledge),
                    "--snapshots", str(missing), "--out", str(out / "reports")]) == expected_exit
    payload = json.loads((out / "reports/report.json").read_text(encoding="utf-8"))
    assert calls == ["S1", "S2", "S3", "S4", "S5"]
    assert [case["case_id"] for case in payload["cases"]] == calls + ["S6"]
    assert payload["cases"][-1]["status"] == "not_run"
    expected_reason = "no_observations" if empty_folder else "missing_snapshots_path"
    assert payload["cases"][-1]["reason"] == expected_reason
    assert all(value["reason"] == expected_reason
               for value in payload["cases"][-1]["boundaries"].values())
    assert payload["status"] == expected_status
    assert f"equivalence: {expected_status}" in capsys.readouterr().out
    assert (out / "reports/report.md").exists()


@pytest.mark.parametrize("empty_folder", [False, True])
def test_explicit_s6_missing_is_input_error_and_preserves_report(inputs, capsys, empty_folder):
    mock, knowledge, _, out = inputs
    destination = out / "reports"
    destination.mkdir()
    report = destination / "report.json"
    report.write_text("previous", encoding="utf-8")
    snapshots = out / "missing"
    if empty_folder:
        snapshots.mkdir()
    assert eq.main(["--case", "S6", "--mock", str(mock), "--knowledge", str(knowledge),
                    "--snapshots", str(snapshots), "--out", str(destination)]) == 2
    assert capsys.readouterr().err.strip() == ("no_observations" if empty_folder else "missing_snapshots_path")
    assert report.read_text(encoding="utf-8") == "previous"


def test_rendering_is_distinct_from_screen_function_comparison(inputs, monkeypatch):
    mock, knowledge, rules, out = inputs
    report = eq.compare_case("S4", mock_dir=mock, knowledge_dir=knowledge, rules_path=rules,
                             out_root=out / "comparison", schedule=[instant(), instant(19)], compare_from=1)
    assert report.boundaries["B7"]["status"] == "equal"
    payload = report.to_dict()
    assert payload["rendering"]["status"] == "not_run"
    assert payload["rendering"]["reason"] in {"streamlit_unavailable", "rendering_not_executed"}
    assert payload["rendering"]["refs"] == ["#110", "#120"]
    # Module constants can expose the actual comparison runs to the source picker.
    monkeypatch.setattr(eq.ui, "REPLAY_ROOT", out / "replay")
    for side in ("data", "notion"):
        selected = out / "comparison" / side
        monkeypatch.setattr(eq.ui, "SAMPLE_DIR", selected)
        assert eq.ui.available_sources() == [selected]
        source = eq.ui.load_source(selected, allowed=(out,))
        assert source.path == selected
        assert source.dates == [instant().date(), instant(19).date()]
        assert source.runner == "pipeline"
        assert eq.business_view(source.days[instant(19).date()]) == eq.business_view(
            eq.read_freshness(selected / "2026-11-19/freshness.json"))


@pytest.mark.parametrize("failure", ["normalization", "draft_incomplete"])
def test_source_failures_stay_different_and_reference_121(inputs, failure):
    mock, knowledge, rules, out = inputs
    if failure == "normalization":
        path = knowledge / "doc-0.md"
        path.write_text(path.read_text(encoding="utf-8") + "<!-- PRIVATE COMMENT -->\n", encoding="utf-8")
    else:
        for path in (mock / "llm_cache").glob("*.json"):
            path.unlink()
    report = eq.compare_case("S2", mock_dir=mock, knowledge_dir=knowledge, rules_path=rules,
                             out_root=out / "failure", schedule=[instant()])
    assert report.status == "different"
    if failure == "normalization":
        assert report.first["code"] == "invalid_knowledge"
    else:
        # The fixture's earlier B2 difference must remain first.
        assert report.first["boundary"] == "B2"
        assert report.steps[0]["execution_errors"] == [
            {"side": "data", "code": "draft_incomplete"},
            {"side": "notion", "code": "draft_incomplete"}]
    assert report.to_dict()["refs"] == ["#121"]
    assert "PRIVATE COMMENT" not in json.dumps(report.to_dict())


def test_snapshot_equal_is_auxiliary_diagnostic_not_passing_evidence(inputs, monkeypatch, capsys):
    mock, knowledge, rules, out = inputs
    report = eq.compare_case("S4", mock_dir=mock, knowledge_dir=knowledge, rules_path=rules,
                             out_root=out / "auxiliary", schedule=[instant(), instant(19)],
                             compare_from=1, via="snapshot")
    assert report.status == "equal"
    assert report.to_dict()["evidence_role"] == "auxiliary_diagnostic"
    monkeypatch.setattr(eq, "compare_case", lambda *a, **k: report)
    assert eq.main(["--case", "S4", "--via", "snapshot", "--mock", str(mock),
                    "--knowledge", str(knowledge), "--out", str(out / "reports")]) == 3
    payload = json.loads((out / "reports/report.json").read_text(encoding="utf-8"))
    assert payload["status"] == "incomplete"
    assert payload["evidence_role"] == "auxiliary_diagnostic"
    assert payload["acceptance"]["rendering"] == "not_verified"
    assert capsys.readouterr().out.strip() == "equivalence: incomplete"


@pytest.mark.parametrize("installed,reason", [(False, "streamlit_unavailable"),
                                             (True, "rendering_not_executed")])
def test_rendering_reason_tracks_optional_dependency(monkeypatch, installed, reason):
    monkeypatch.setattr(eq, "find_spec", lambda name: object() if installed else None, raising=False)
    assert eq.CaseReport("S4").to_dict()["rendering"]["reason"] == reason


def test_apptest_compares_actual_source_runs(inputs, monkeypatch, record_property):
    mock, knowledge, rules, out = inputs
    report = eq.compare_case("S4", mock_dir=mock, knowledge_dir=knowledge, rules_path=rules,
                             out_root=out / "render-inputs", schedule=[instant(), instant(19)], compare_from=1)
    assert report.status == "equal"
    # Existing UI default allowed roots are real checkout/out, so use temporary
    # copies there instead of changing loader functions or their bound defaults.
    base = eq.ROOT / "out"
    base.mkdir(exist_ok=True)
    monkeypatch.setattr(notion_normalize, "OUT_ROOT", base)
    with tempfile.TemporaryDirectory(prefix="rv123-apptest-", dir=base) as folder:
        root = eq.output_path(Path(folder))
        from recon.output import RetroTarget, write_json
        for side in ("data", "notion"):
            selected = root / side
            shutil.copytree(out / "render-inputs" / side, selected)
            path = selected / "2026-11-19/freshness.json"
            doc = eq.read_freshness(path)
            original = doc.proposals[0]
            second = original.model_copy(deep=True)
            second.proposal_id = second.proposal_id.replace("/ON-01/", "/ON-02/")
            second.target.item_id = second.check.item_id = "ON-02"
            second.reflection.status = "확인 필요"
            second.reflection.reason = "synthetic_review"
            second.retro = [RetroTarget(case_id="synthetic-case", name="Synthetic Person",
                item_id="ON-02", due=None, status="확인 필요", reason="synthetic_due",
                evidence_refs=["synthetic:reference"])]
            doc.proposals = sorted([original, second], key=lambda value: value.proposal_id)
            doc.summary = FreshnessFile.summarize(doc.signals, doc.proposals)
            write_json(doc, path)
            loaded = eq.ui.load_source(selected)
            assert loaded.path == selected and len(loaded.days[instant(19).date()].proposals) == 2
        monkeypatch.setattr(eq.ui, "REPLAY_ROOT", root / "no-replay")
        monkeypatch.setattr(eq.ui, "SAMPLE_DIR", root / "data")
        assert eq.ui.available_sources() == [root / "data"]
        try:
            from streamlit.testing.v1 import AppTest
        except ModuleNotFoundError as error:
            if error.name != "streamlit":
                raise
            record_property("rendering_attempt", "AppTest import: streamlit unavailable")
            assert eq._rendering_status()["reason"] == "streamlit_unavailable"
            pytest.skip("AppTest import failed: streamlit is unavailable in the specified Python")

        rendered = []
        for side in ("data", "notion"):
            monkeypatch.setattr(eq.ui, "SAMPLE_DIR", root / side)
            app = AppTest.from_file(str(eq.ROOT / "ui/freshness_page.py"))
            app.session_state["data_source"] = "파일"
            app.run(timeout=APP_TEST_TIMEOUT)
            assert not app.exception and not app.error
            doc = eq.ui.load_source(root / side).days[instant(19).date()]
            tables = [frame.value.to_dict(orient="records") for frame in app.dataframe]
            assert tables[0] == eq.ui.proposal_rows(eq.ui.sort_proposals(doc.proposals))
            assert [row["반영 확인"] for row in tables[0]] == ["확인 필요", "남음"]
            assert tables[0][1]["소급"] == ""
            retro = next(table for table in tables if table and "기한" in table[0])
            assert retro[0]["기한"] == "미정" and retro[0]["진행 (온보딩 상태)"] == ""
            assert eq.ui.day_headline(doc) in [value.value for value in app.subheader]
            metrics = [(value.label, value.value) for value in app.metric]
            assert ("확인 필요", "1") in metrics and ("남음", "1") in metrics
            captions = [value.value.replace("지식: notion · ", "지식: ") for value in app.caption]
            rendered.append({"tables": tables, "metrics": metrics, "captions": captions,
                             "headlines": [value.value for value in app.subheader]})
        assert rendered[0] == rendered[1]
        record_property("rendering_attempt", "AppTest two sources: equal")


@pytest.mark.parametrize("field", ["proposed", "check.fields", "quote", "section"])
def test_live_compares_validated_content_without_disclosing_it(inputs, field):
    mock, knowledge, _, _ = inputs
    raw = json.loads(sorted((mock / "llm_cache").glob("*.json"))[0].read_text(encoding="utf-8"))["response"]
    changed = json.loads(raw)
    item = changed["drafts"][0]
    if field == "proposed":
        item["proposed"] += " PRIVATE DIFFERENT PHRASE"
    elif field == "check.fields":
        item["check"]["fields"]["항목"] = "setup"
    elif field == "quote":
        item["quote"] = "policy."
    else:
        item["section"] = "Synthetic section"
    class Client:
        model = DRAFT_MODEL
        def __init__(self, value):
            self.value = value
        def complete(self, *args):
            return self.value
    kb = eq.load_knowledge(knowledge)
    pairs = [(kb.get("sample-policy")[0], template) for template in kb.get("onboarding-checklist")]
    report = eq.compare_live_clients(pairs, clients=[Client(raw), Client(json.dumps(changed))])
    assert report["status"] == "different"
    assert report["first"]["path"].endswith(field)
    assert report["calls"] == 4
    assert report["adapter_transition"] == "not_justified_by_current_live_samples"
    encoded = json.dumps(report)
    assert "PRIVATE DIFFERENT PHRASE" not in encoded and "safer setup" not in encoded
    assert "Synthetic section" not in encoded and "Synthetic policy." not in encoded


def test_live_uses_drafter_business_validation_and_rejection_codes(inputs):
    mock, knowledge, _, _ = inputs
    raw = json.loads(sorted((mock / "llm_cache").glob("*.json"))[0].read_text(encoding="utf-8"))["response"]
    value = json.loads(raw)
    value["drafts"].append(value["drafts"][0] | {"quote": "PRIVATE UNSUPPORTED QUOTE"})
    class Client:
        model = DRAFT_MODEL
        def complete(self, *args):
            return json.dumps(value)
    kb = eq.load_knowledge(knowledge)
    pairs = [(kb.get("sample-policy")[0], template) for template in kb.get("onboarding-checklist")]
    report = eq.compare_live_clients(pairs, clients=[Client(), Client()])
    assert report["status"] == "different"
    from recon.drafter import Drafter
    for pair, context in zip(report["pairs"], pairs):
        outcome = Drafter(Client(), max_attempts=1).draft(
            *context, as_of=max(doc.effective_from for doc in context))
        for result in pair["results"]:
            assert result["count"] == len(outcome.drafts) == 1
            assert result["rejected"] == [list(reason) for reason in outcome.rejected] == [[2, "quote_not_in_source"]]
    assert "PRIVATE UNSUPPORTED QUOTE" not in json.dumps(report)


@pytest.mark.usefixtures("langchain_runtime")
@pytest.mark.parametrize("side", [0, 1])
@pytest.mark.parametrize("unexpected", [False, True])
def test_fixed_client_failures_keep_side_and_safe_code(inputs, monkeypatch, side, unexpected):
    mock, knowledge, rules, out = inputs
    calls = []
    def build(*args, **kwargs):
        index = len(calls)
        calls.append(index)
        if index == side:
            if unexpected:
                raise RuntimeError("PRIVATE UNEXPECTED MESSAGE")
            raise eq.LiveRunError("invalid_snapshot")
        return None
    monkeypatch.setattr(eq, "build_freshness", build)
    monkeypatch.setattr(eq, "_unlinked_attempts", lambda *args: set())
    report = eq.compare_clients(mock_dir=mock, knowledge_dir=knowledge, rules_path=rules,
                                out_root=out / "errors", schedule=[instant()])
    code = "unexpected_error" if unexpected else "invalid_snapshot"
    label = "baseline" if side == 0 else "adapter"
    assert report.status == "different" and report.first["code"] == code
    assert report.steps[0]["execution_errors"] == [{"side": label, "code": code}]
    assert report.boundaries["B5"]["reason"] == f"execution_failed:{label}:{code}"
    assert "PRIVATE UNEXPECTED MESSAGE" not in json.dumps(report.to_dict())


def test_live_compares_business_rejection_reasons(inputs):
    mock, knowledge, _, _ = inputs
    raw = json.loads(sorted((mock / "llm_cache").glob("*.json"))[0].read_text(encoding="utf-8"))["response"]
    quote = json.loads(raw)
    quote["drafts"][0]["quote"] = "PRIVATE UNKNOWN QUOTE"
    check = json.loads(raw)
    check["drafts"][0]["check"]["fields"]["항목"] = "PRIVATE UNMATCHED CHECK"
    class Client:
        model = DRAFT_MODEL
        def __init__(self, value):
            self.value = value
        def complete(self, *args):
            return json.dumps(self.value)
    kb = eq.load_knowledge(knowledge)
    pairs = [(kb.get("sample-policy")[0], template) for template in kb.get("onboarding-checklist")]
    report = eq.compare_live_clients(pairs, clients=[Client(quote), Client(check)])
    assert report["status"] == "different"
    assert report["first"]["path"].startswith("$.rejected")
    assert [result["rejected"] for result in report["pairs"][0]["results"]] == [
        [[1, "quote_not_in_source"]], [[1, "check_not_in_proposed"]]]
    assert "PRIVATE UNKNOWN QUOTE" not in json.dumps(report)
    assert "PRIVATE UNMATCHED CHECK" not in json.dumps(report)


@pytest.mark.parametrize('failed_sides', [{0}, {1}, {0, 1}])
def test_live_call_failures_are_incomplete_with_safe_execution_errors(failed_sides):
    class Client:
        model = DRAFT_MODEL
        def __init__(self, side):
            self.side = side
        def complete(self, *args):
            if self.side in failed_sides:
                raise RuntimeError('PRIVATE LIVE FAILURE')
            return '{"drafts": []}'
    pairs = [(document(id='sample-policy', kind='policy'), document())] * 2
    report = eq.compare_live_clients(pairs, clients=[Client(0), Client(1)])
    assert report['status'] == 'incomplete' and report['first'] is None
    assert report['calls'] == 4
    assert report['execution_errors'] == [
        {'pair': pair, 'side': 'baseline' if side == 0 else 'adapter', 'code': 'client_failed'}
        for pair in range(2) for side in sorted(failed_sides)]
    assert all(pair['status'] == 'not_run' and pair['path'] is None for pair in report['pairs'])
    assert 'PRIVATE LIVE FAILURE' not in json.dumps(report)


@pytest.mark.parametrize('failure', [None, ImportError, RuntimeError])
def test_fixed_cli_cleans_temporary_work_and_handles_unexpected_errors(inputs, monkeypatch, capsys, failure):
    mock, knowledge, rules, out = inputs
    destination = out / 'cleanup'
    destination.mkdir()
    previous = destination / 'report.json'
    previous.write_text('previous', encoding='utf-8')
    work_dirs = []
    def compare(**kwargs):
        work = kwargs['out_root']
        assert work.is_dir()
        work_dirs.append(work)
        (work / 'synthetic.txt').write_text('synthetic', encoding='utf-8')
        if failure:
            raise failure('PRIVATE COMPARISON FAILURE')
        return eq.CaseReport('S1-client')
    monkeypatch.setattr(eq, 'compare_clients', compare)
    result = eq.main(['--step', 'client', '--mock', str(mock), '--knowledge', str(knowledge),
                      '--rules', str(rules), '--out', str(destination)])
    assert result == (2 if failure else 0)
    assert work_dirs and all(not work.exists() for work in work_dirs)
    assert list(destination.glob('execution-*')) == []
    output = capsys.readouterr()
    assert not output.err and 'PRIVATE' not in output.out
    if failure:
        assert output.out.strip() == 'equivalence: comparison_failed'
        assert previous.read_text(encoding='utf-8') == 'previous'


def test_live_cli_maps_incomplete_to_exit_three(inputs, monkeypatch, capsys):
    _, knowledge, _, out = inputs
    monkeypatch.setattr(eq, 'load_knowledge', lambda *args, **kwargs: KnowledgeBase((
        document(id='ga-procedure', kind='policy'), document(id='ai-security-guide', kind='policy'),
        document(version='v3'), document(version='v3.1'))))
    monkeypatch.setattr(eq, 'compare_live_clients', lambda *a, **k: {
        'status': 'incomplete', 'calls': 4, 'execution_errors': [
            {'pair': 0, 'side': 'adapter', 'code': 'client_failed'}]})
    assert eq.main(['--step', 'client', '--live', '--knowledge', str(knowledge),
                    '--out', str(out / 'incomplete')]) == 3
    assert capsys.readouterr().out.strip() == 'equivalence: incomplete'
    payload = json.loads((out / 'incomplete/report.json').read_text(encoding='utf-8'))
    assert payload['cases'][0]['status'] == 'incomplete'


def test_unknown_item_is_nonexclusive_with_rejected_candidate(inputs):
    mock, knowledge, _, _ = inputs
    raw = json.loads(next((mock / 'llm_cache').glob('*.json')).read_text(encoding='utf-8'))['response']
    value = json.loads(raw)
    value['drafts'][0]['item_id'] = 'PRIVATE UNKNOWN ID'
    kb = eq.load_knowledge(knowledge)
    result = eq._validated_response(json.dumps(value), kb.get('sample-policy')[0],
                                    kb.get('onboarding-checklist')[0])
    assert result['count'] == 0 and result['unknown_item'] == 1
    assert result['rejected'] == [[1, 'item_not_in_template']]
    assert 'PRIVATE UNKNOWN ID' not in json.dumps(result)


@pytest.mark.parametrize('failed_pair', [0, 1])
def test_live_execution_failure_takes_precedence_over_other_pair_difference(inputs, failed_pair):
    mock, knowledge, _, _ = inputs
    raw = json.loads(next((mock / 'llm_cache').glob('*.json')).read_text(encoding='utf-8'))['response']
    changed = json.loads(raw)
    changed['drafts'][0]['proposed'] += ' synthetic difference'
    class Client:
        model = DRAFT_MODEL
        def __init__(self, adapter):
            self.adapter, self.calls = adapter, 0
        def complete(self, *args):
            pair = self.calls
            self.calls += 1
            if self.adapter and pair == failed_pair:
                raise RuntimeError('PRIVATE FAILURE')
            return json.dumps(changed) if self.adapter else raw
    kb = eq.load_knowledge(knowledge)
    pairs = [(kb.get('sample-policy')[0], template) for template in kb.get('onboarding-checklist')]
    report = eq.compare_live_clients(pairs, clients=[Client(False), Client(True)])
    assert report['status'] == 'incomplete' and report['calls'] == 4
    assert report['first']['pair'] == 1 - failed_pair
    assert report['first']['path'].endswith('proposed')
    assert report['execution_errors'] == [
        {'pair': failed_pair, 'side': 'adapter', 'code': 'client_failed'}]
    assert report['pairs'][failed_pair]['status'] == 'not_run'


def test_live_cli_import_error_is_safe_and_preserves_previous_report(inputs, monkeypatch, capsys):
    _, knowledge, _, out = inputs
    monkeypatch.setattr(eq, 'load_knowledge', lambda *args, **kwargs: KnowledgeBase((
        document(id='ga-procedure', kind='policy'), document(id='ai-security-guide', kind='policy'),
        document(version='v3'), document(version='v3.1'))))
    def fail(*args, **kwargs):
        raise ImportError('PRIVATE IMPORT DETAILS')
    monkeypatch.setattr(eq, 'compare_live_clients', fail)
    destination = out / 'import-error'
    destination.mkdir()
    report = destination / 'report.json'
    report.write_text('previous', encoding='utf-8')
    assert eq.main(['--step', 'client', '--live', '--knowledge', str(knowledge),
                    '--out', str(destination)]) == 2
    output = capsys.readouterr()
    assert output.out.strip() == 'equivalence: comparison_failed' and not output.err
    assert report.read_text(encoding='utf-8') == 'previous'


def _e1509_write_knowledge(directory, docs):
    for path in directory.glob('*.md'):
        path.unlink()
    for index, doc in enumerate(docs):
        meta = doc.model_dump(mode='json', exclude={'body', 'path'})
        (directory / f'edition-{index}.md').write_text(
            '---\n' + yaml.safe_dump(meta, allow_unicode=True) + '---\n' + doc.body,
            encoding='utf-8', newline='\n')


def test_e1509_daily_snapshots_match_runtime_history(inputs):
    from recon.notion_live import fold, load_observations
    from recon.knowledge import load_knowledge
    _, knowledge, _, out = inputs
    first = document(effective_from=date(2026, 8, 10), effective_to=date(2026, 9, 3),
                     observed_at='2026-08-10T18:00:00+09:00', body='## FIRST_SYNTHETIC\n')
    second = document(version='v2', effective_from=date(2026, 9, 3),
                      observed_at='2026-09-03T18:00:00+09:00', body='## SECOND_SYNTHETIC\n')
    retro = document(id='retro-policy', kind='policy', version='p1',
                     effective_from=date(2026, 8, 27),
                     observed_at='2026-09-03T18:00:00+09:00', body='## RETRO_SYNTHETIC\n')
    _e1509_write_knowledge(knowledge, [first, second, retro])
    kb = load_knowledge(knowledge)
    root = out / 'daily'
    for at in eq._schedule('S1'):
        folders = eq.build_synthetic_snapshots(knowledge, root, [at], via='snapshot')
        content = (folders[0] / 'onboarding-checklist.md').read_text(encoding='utf-8')
        if at.date() < date(2026, 9, 3):
            assert 'SECOND_SYNTHETIC' not in content
            assert not (folders[0] / 'retro-policy.md').exists()
        else:
            assert 'RETRO_SYNTHETIC' in (folders[0] / 'retro-policy.md').read_text(encoding='utf-8')
        folded = fold(load_observations(root)).observable(at)
        assert {(d.id, d.version, d.effective_to) for d in folded.docs} == {
            (d.id, d.version, d.effective_to) for d in kb.observable(at).docs}
    assert {d.version for d in folded.docs} == {'v1', 'v2', 'p1'}


def test_e1509_empty_equivalence_capture_keeps_writer_failure(inputs):
    from recon.notion_normalize import NotionReadError
    _, knowledge, _, out = inputs
    _e1509_write_knowledge(knowledge, [document(observed_at='2026-11-19T00:00:00+09:00')])
    root = out / 'empty'
    with pytest.raises(NotionReadError):
        eq.build_synthetic_snapshots(knowledge, root, [instant()], via='snapshot')
    assert not root.exists() or not list(root.rglob('*.md'))


@pytest.mark.parametrize('kind', ['policy', 'ambiguous'])
@pytest.mark.parametrize('prior', [False, True])
def test_e1509_source_cli_fail_closed_preserves_reports(inputs, monkeypatch, capsys, kind, prior):
    from recon.access import KnowledgePolicyError
    from recon.snapshot import ObservationAmbiguous
    mock, knowledge, rules, out = inputs
    destination = out / 'fail-closed'
    destination.mkdir()
    saved = {'report.json': b'{"status":"equal"}\n', 'report.md': b'previous\n'}
    if prior:
        for name, content in saved.items():
            (destination / name).write_bytes(content)
    error = KnowledgePolicyError('replay_assumption_not_allowed') if kind == 'policy' else ObservationAmbiguous()
    def fail(*args, **kwargs):
        raise error
    monkeypatch.setattr(eq, 'compare_case', fail)
    assert eq.main(['--mock', str(mock), '--knowledge', str(knowledge), '--rules', str(rules),
                    '--case', 'S2', '--out', str(destination)]) == 2
    capture = capsys.readouterr()
    assert capture.out == '' and capture.err == error.code + '\n'
    for name, content in saved.items():
        if prior:
            assert (destination / name).read_bytes() == content
        else:
            assert not (destination / name).exists()


def test_e1509_b2_matches_runtime_observable_and_restored_end(inputs, monkeypatch):
    from recon.knowledge import load_knowledge
    mock, knowledge, rules, out = inputs
    old = document(effective_to=date(2026, 11, 19))
    future = document(version='v2', effective_from=date(2026, 11, 19),
                      observed_at='2026-11-20T00:00:00+09:00')
    retro = document(id='sample-policy', kind='policy', version='p1', item_ids=(),
                     effective_from=date(2026, 11, 17), observed_at='2026-11-20T00:00:00+09:00')
    _e1509_write_knowledge(knowledge, [old, future, retro])
    at = instant(19)
    visible = load_knowledge(knowledge).observable(at)
    expected = {(d.id, d.version, d.effective_to) for d in visible.docs
                if d.effective_from <= at.date()}
    assert expected == {('onboarding-checklist', 'v1', None)}
    actual = []
    original = eq.kms_view
    def capture(kb):
        actual.append({(d.id, d.version, d.effective_to) for d in kb.docs})
        return original(kb)
    monkeypatch.setattr(eq, 'kms_view', capture)
    eq.compare_case('S2', mock_dir=mock, knowledge_dir=knowledge, rules_path=rules,
                    out_root=out / 'b2', schedule=[at], via='snapshot')
    assert actual[0] == expected
    from eval import kms_rag_baseline as baseline
    from recon.notion_live import fold, load_observations
    from recon.retriever import RetrievalQuery, retrieve
    source = load_knowledge(knowledge)
    notion = fold(load_observations(out / 'b2' / 'snapshots'))
    query = RetrievalQuery(item_ids=('ON-01',))
    runtime = retrieve(source, query, as_of=at.date(), purpose='llm', top_k=5, observed_as_of=at)
    scenario = baseline.Scenario('synthetic', at.date(), query)
    evaluated = baseline.run_scenario(source, scenario)
    captured = baseline.run_scenario(notion, scenario)
    keys = lambda rows: {(d.doc_id, d.version) for d in rows}
    assert keys(runtime) == keys(evaluated.documents) == keys(captured.documents) == {('onboarding-checklist', 'v1')}
