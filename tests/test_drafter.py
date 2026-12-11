"""E8-05: 합성 지식과 가짜 클라이언트만 사용하는 초안 검증."""
from collection_helpers import synthetic_cutoff
import json
import socket
from datetime import date

import pytest
import yaml
from pydantic import ValidationError

from recon.context import ContextError
from recon.drafter import (
    CachedClient, DraftItem, DraftResult, Drafter, build_draft_context, validate_drafts,
)
from recon.knowledge import load_knowledge


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("network is forbidden")
    monkeypatch.setattr(socket, "socket", forbidden)


@pytest.fixture
def kb(tmp_path):
    entries = [
        ("onboarding-checklist", "template", "v1", "2026-01-01", "2026-02-11",
         ["ON-01"], "llm_allowed", "## Synthetic section\n| ID | 제목 | 담당 |\n| --- | --- | --- |\n| ON-01 | Old | HR |\n"),
        ("onboarding-checklist", "template", "v2", "2026-02-11", None,
         ["ON-01"], "llm_allowed", "## Synthetic section\n| ID | 제목 | 담당 |\n| --- | --- | --- |\n| ON-01 | Future | HR |\n"),
        ("sample-policy", "policy", "v1", "2026-02-10", None,
         [], "llm_allowed", "Synthetic policy requires safer setup and training.\n"),
        ("private-rule", "rule", "v1", "2026-01-01", None,
         [], "code_only", "PRIVATE RULE"),
    ]
    for i, (doc_id, kind, version, start, end, items, scope, body) in enumerate(entries):
        meta = dict(observed_at="2000-01-01T00:00:00+09:00", id=doc_id, kind=kind, title="Synthetic", source=f"synthetic/{i}",
                    version=version, effective_from=start, effective_to=end,
                    item_ids=items, access_scope=scope, observed_basis='manifest', observed_precision='second', observed_kind='observed')
        (tmp_path / f"{i}.md").write_text("---\n" + yaml.safe_dump(meta) + "---\n" + body, encoding="utf-8")
    return load_knowledge(tmp_path)


class FakeClient:
    model = "synthetic-model"

    def __init__(self, response=None):
        self.response = response if response is not None else json.dumps({"drafts": [draft()]})
        self.calls = []

    def complete(self, system, user):
        self.calls.append((system, user))
        if isinstance(self.response, Exception):
            raise self.response
        return self.response


def check(**fields):
    return dict(method="field_contains", item_id="ON-01", expect_present=None,
                keywords=[], fields={"제목": "safer setup"}, version=None, text=None) | fields


def draft(**fields):
    return dict(item_id="ON-01", section=None, op="modify", proposed="safer setup",
                check=check(), quote="safer setup") | fields


def test_context_slots_redaction_and_permissions(kb):
    source = kb.get("sample-policy")[0]
    template = kb.effective("onboarding-checklist", date(2026, 2, 10))
    email = "synthetic" + "@" + "example.invalid"
    source = source.model_copy(update={"body": source.body + email})
    system, user = build_draft_context(source, template, as_of=date(2026, 2, 10))
    assert all(f"[S{i}" in system + user for i in range(1, 7))
    assert "safer setup" in user and "| ON-01 | Old | HR |" in user
    assert email not in user and "[가림]" in user and "Future" not in user
    with pytest.raises(ContextError):
        build_draft_context(kb.get("private-rule")[0], template, as_of=synthetic_cutoff(date(2026,2,10)))
    with pytest.raises(ContextError):
        build_draft_context(source, kb.get("onboarding-checklist")[1], as_of=date(2026, 2, 10))
    with pytest.raises(ContextError):
        build_draft_context(source.model_copy(update={"body": "labels.jsonl"}), template, as_of=synthetic_cutoff(date(2026,2,10)))


@pytest.mark.parametrize("fields,code", [
    ({"item_id": "ON-55"}, "item_not_in_template"),
    ({"op": "add"}, "add_item_id"),
    ({"quote": "invented"}, "quote_not_in_source"),
    ({"quote": "x" * 61}, "quote_too_long"),
    ({"check": check(method="field_values", fields={"UNKNOWN": "safer setup"})}, "unknown_field"),
    ({"check": check(fields={"제목": "future phrase"})}, "check_not_in_proposed"),
    ({"check": check(item_id="ON-02")}, "check_item_mismatch"),
    ({"op": "remove", "proposed": None}, "check_operation"),
    ({"op": "remove", "proposed": "erase", "check": check(
        method="item_presence", fields={}, expect_present=False)}, "proposed_operation"),
])
def test_rejected_candidates_have_reason_codes(kb, fields, code):
    source = kb.get("sample-policy")[0]
    template = kb.get("onboarding-checklist")[0]
    valid, rejected = validate_drafts(DraftResult(drafts=[DraftItem(**draft(**fields))]), source, template)
    assert valid == () and rejected == ((1, code),)


def test_valid_operations_and_frozen_schema(kb):
    add = draft(op="add", item_id=None, section="Synthetic section", proposed="training", check=check(
        method="new_item", item_id=None, fields={}, keywords=["training"]))
    remove = draft(op="remove", proposed=None, check=check(
        method="item_presence", fields={}, expect_present=False))
    result = DraftResult(drafts=[draft(), add, remove])
    valid, rejected = validate_drafts(result, kb.get("sample-policy")[0], kb.get("onboarding-checklist")[0])
    assert len(valid) == 3 and rejected == ()
    with pytest.raises(ValidationError):
        valid[0].op = "add"
    with pytest.raises(ValidationError):
        DraftResult(drafts=[], unexpected=True)


@pytest.mark.parametrize("response", ["not JSON", RuntimeError("PRIVATE ERROR"), '{"drafts": []}'])
def test_drafter_failure_is_bounded_and_logs_no_payload(kb, caplog, response):
    client = FakeClient(response)
    outcome = Drafter(client, max_attempts=2).draft(
        kb.get("sample-policy")[0], kb.get("onboarding-checklist")[0], as_of=synthetic_cutoff(date(2026,2,10)))
    assert not outcome.drafts and 1 <= outcome.attempts <= 2
    assert len(client.calls) <= 2 and "PRIVATE ERROR" not in caplog.text


def test_drafter_success_metadata(kb):
    client = FakeClient()
    outcome = Drafter(client, max_attempts=2).draft(
        kb.get("sample-policy")[0], kb.get("onboarding-checklist")[0], as_of=synthetic_cutoff(date(2026,2,10)))
    assert len(outcome.drafts) == 1 and outcome.attempts == 1
    assert outcome.model == client.model and outcome.prompt_version == "draft_change.v5"


def test_cache_roundtrip_miss_and_model_isolation(tmp_path):
    directory = tmp_path / "data/mock/llm_cache"
    client = FakeClient()
    cached = CachedClient(client, directory)
    assert cached.complete("system", "user") == client.response
    assert cached.complete("system", "user") == client.response and len(client.calls) == 1
    offline = CachedClient(None, directory, model=client.model)
    assert offline.complete("system", "user") == client.response
    with pytest.raises(LookupError):
        offline.complete("system", "changed")
    with pytest.raises(LookupError):
        CachedClient(None, directory, model="other").complete("system", "user")
    metadata = json.loads(next(directory.glob("*.json")).read_text(encoding="utf-8"))
    assert metadata["model"] == client.model and metadata["prompt_version"] == "draft_change.v5"
    assert "user" not in metadata and "system" not in metadata


def test_context_default_date_and_private_columns_are_blocked(kb):
    source = kb.get("sample-policy")[0]
    with pytest.raises(ContextError):
        build_draft_context(source, kb.get("onboarding-checklist")[1], as_of=synthetic_cutoff(date(2026,2,10)))
    template = kb.get("onboarding-checklist")[0].model_copy(update={
        "body": "| ID | 연락처 |\n| ON-01 | private |"})
    with pytest.raises(ContextError):
        build_draft_context(source, template, as_of=synthetic_cutoff(date(2026,2,10)))
    with pytest.raises(ContextError):
        build_draft_context(source, kb.get("onboarding-checklist")[0], as_of=date(2026, 2, 9))


def test_mixed_candidates_keep_valid_and_check_add_leakage(kb):
    invalid = draft(op="add", item_id=None, section="Synthetic section", proposed="training", check=check(
        method="new_item", item_id=None, fields={}, keywords=["unseen word"]))
    result = DraftResult(drafts=[invalid, draft()])
    valid, rejected = validate_drafts(result, kb.get("sample-policy")[0], kb.get("onboarding-checklist")[0])
    assert valid == (result.drafts[1],) and rejected == ((1, "check_not_in_proposed"),)


def test_invalid_reflection_schema_rejects_item_without_exception(kb):
    client = FakeClient(json.dumps({"drafts": [draft(check=check(method="new_item"))]}))
    outcome = Drafter(client, max_attempts=2).draft(
        kb.get("sample-policy")[0], kb.get("onboarding-checklist")[0], as_of=synthetic_cutoff(date(2026,2,10)))
    assert outcome.drafts == () and outcome.attempts == 1 and len(client.calls) == 1
    assert outcome.rejected == ((1, "item_schema"),)


def test_corrupt_cache_is_a_miss_and_can_be_replaced(tmp_path):
    directory = tmp_path / "data/mock/llm_cache"
    client = FakeClient()
    cached = CachedClient(client, directory)
    cached.complete("system", "user")
    path, = directory.glob("*.json")
    path.write_text("bad JSON", encoding="utf-8")
    with pytest.raises(LookupError):
        CachedClient(None, directory, model=client.model).complete("system", "user")
    assert cached.complete("system", "user") == client.response and len(client.calls) == 2
    with pytest.raises(ValueError):
        CachedClient(client, tmp_path / "wrong-directory")


@pytest.mark.parametrize("response", ['{"drafts": [', '{"drafts": {}}'])
def test_r1_invalid_response_is_not_cached(tmp_path, response):
    directory = tmp_path / "data/mock/llm_cache"
    client = FakeClient(response)
    cached = CachedClient(client, directory)
    with pytest.raises(ValidationError):
        cached.complete("system", "user")
    assert not list(directory.glob("*.json"))
    client.response = json.dumps({"drafts": [draft()]})
    assert cached.complete("system", "user") == client.response
    assert len(client.calls) == 2 and len(list(directory.glob("*.json"))) == 1


def test_r1_legacy_invalid_cached_response_is_not_reused(tmp_path):
    directory = tmp_path / "data/mock/llm_cache"
    cached = CachedClient(FakeClient(), directory)
    cached.complete("system", "user")
    path, = directory.glob("*.json")
    metadata = json.loads(path.read_text(encoding="utf-8"))
    metadata["response"] = '{"drafts": ['
    path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(LookupError):
        CachedClient(None, directory, model=cached.model).complete("system", "user")


def test_r1_cache_miss_does_not_retry_and_reports_code(kb, caplog):
    client = FakeClient(LookupError("PRIVATE CACHE ERROR"))
    outcome = Drafter(client, max_attempts=3).draft(
        kb.get("sample-policy")[0], kb.get("onboarding-checklist")[0], as_of=synthetic_cutoff(date(2026,2,10)))
    assert not outcome.drafts and outcome.attempts == 1 and len(client.calls) == 1
    assert "draft_cache_miss" in caplog.text and "LookupError" in caplog.text
    assert "PRIVATE CACHE ERROR" not in caplog.text


def test_cache_misses_are_counted_for_run_summary(kb):
    # E5-07: 리플레이가 run.json limits 에 draft_cache_miss 를 남기도록 건너뛴 횟수를 센다
    miss, hit = Drafter(FakeClient(LookupError("x"))), Drafter(FakeClient())
    for _ in range(2):
        miss.draft(kb.get("sample-policy")[0], kb.get("onboarding-checklist")[0], as_of=synthetic_cutoff(date(2026,2,10)))
    hit.draft(kb.get("sample-policy")[0], kb.get("onboarding-checklist")[0], as_of=synthetic_cutoff(date(2026,2,10)))
    assert (miss.cache_misses, hit.cache_misses) == (2, 0)


@pytest.mark.parametrize("responses,failures", [
    ([RuntimeError("auth"), RuntimeError("auth")], 1),          # 클라이언트 실패로 끝남
    ([RuntimeError("timeout"), '{"drafts": ['], 1),             # 클라이언트 실패가 섞임
    (['{"drafts": [', '{"drafts": ['], 0),                      # 형식 오류만 = 모델 결과
    ([RuntimeError("timeout"), None], 0),                       # 재시도에서 성공
])
def test_e508_client_failures_are_counted(kb, responses, failures):
    # E5-08: 클라이언트 실패로 초안을 못 받으면 run.json limits 에 draft_failed 를 남기도록 센다
    class Scripted(FakeClient):
        def complete(self, system, user):
            self.calls.append((system, user))
            response = responses[len(self.calls) - 1]
            if isinstance(response, Exception):
                raise response
            return json.dumps({"drafts": [draft()]}) if response is None else response

    drafter = Drafter(Scripted(), max_attempts=2)
    drafter.draft(kb.get("sample-policy")[0], kb.get("onboarding-checklist")[0], as_of=synthetic_cutoff(date(2026,2,10)))
    assert (drafter.failures, drafter.cache_misses) == (failures, 0)


def test_e508_prompt_read_failure_is_counted(kb, monkeypatch):
    import recon.drafter as module
    monkeypatch.setattr(module, "PROMPT_VERSION", "draft_change.missing")
    client = FakeClient()
    drafter = Drafter(client)
    outcome = drafter.draft(kb.get("sample-policy")[0], kb.get("onboarding-checklist")[0], as_of=synthetic_cutoff(date(2026,2,10)))
    assert not outcome.drafts and not client.calls and drafter.failures == 1


def test_e508_context_guard_is_not_a_failure(kb):
    # 정답 표지 같은 의도된 차단은 실행 실패가 아니다
    source = kb.get("sample-policy")[0].model_copy(update={"body": "labels.jsonl"})
    drafter = Drafter(FakeClient())
    drafter.draft(source, kb.get("onboarding-checklist")[0], as_of=synthetic_cutoff(date(2026,2,10)))
    assert (drafter.failures, drafter.cache_misses) == (0, 0)


@pytest.mark.parametrize("response,code,exception", [
    (RuntimeError("PRIVATE CLIENT ERROR"), "draft_client_failed", "RuntimeError"),
    ('{"drafts": [', "draft_schema_failed", "ValidationError"),
])
def test_r1_failure_logs_distinguish_client_and_schema(kb, caplog, response, code, exception):
    client = FakeClient(response)
    outcome = Drafter(client, max_attempts=2).draft(
        kb.get("sample-policy")[0], kb.get("onboarding-checklist")[0], as_of=synthetic_cutoff(date(2026,2,10)))
    assert not outcome.drafts and outcome.attempts == 2 and len(client.calls) == 2
    assert code in caplog.text and exception in caplog.text
    assert "PRIVATE CLIENT ERROR" not in caplog.text and '{"drafts": [' not in caplog.text


@pytest.mark.parametrize("body", ["Synthetic labels describe equipment.", "A ground_truth concept is discussed."])
def test_r1_ordinary_words_do_not_trigger_answer_marker_guard(kb, body):
    source = kb.get("sample-policy")[0].model_copy(update={"body": body})
    _, user = build_draft_context(source, kb.get("onboarding-checklist")[0], as_of=synthetic_cutoff(date(2026,2,10)))
    assert body in user


@pytest.mark.parametrize("body", ["labels.jsonl", "folder/ground_truth/answers.csv", "folder\\ground_truth\\answers.csv"])
def test_r1_answer_paths_are_blocked_with_context_reason(kb, caplog, body):
    source = kb.get("sample-policy")[0].model_copy(update={"body": body})
    client = FakeClient()
    outcome = Drafter(client).draft(source, kb.get("onboarding-checklist")[0], as_of=synthetic_cutoff(date(2026,2,10)))
    assert not outcome.drafts and not client.calls
    assert "draft_context_rejected" in caplog.text and "answer_markers" in caplog.text
    assert body not in caplog.text


def test_r1_permission_rejection_logs_code_without_body(kb, caplog):
    client = FakeClient()
    outcome = Drafter(client).draft(kb.get("private-rule")[0], kb.get("onboarding-checklist")[0], as_of=synthetic_cutoff(date(2026,2,10)))
    assert not outcome.drafts and not client.calls
    assert "knowledge_access_denied" in caplog.text and "PRIVATE RULE" not in caplog.text


def test_r1_draft_adapter_budget_and_safe_stop_reason(monkeypatch, caplog):
    import sys
    from types import SimpleNamespace
    import recon.drafter as module
    monkeypatch.setenv("ANTHROPIC_API_KEY", "synthetic-key")
    requests, clients = [], []
    response = SimpleNamespace(stop_reason="max_tokens", content=[
        SimpleNamespace(type="text", text='{"drafts": ['),
        SimpleNamespace(type="other", text="PRIVATE BLOCK")])
    class FakeSdk:
        def __init__(self, **kwargs):
            clients.append(kwargs)
            self.messages = self
        def __enter__(self):
            return self
        def __exit__(self, *args):
            return False
        def create(self, **kwargs):
            requests.append(kwargs)
            return response
    monkeypatch.setitem(sys.modules, "anthropic", SimpleNamespace(Anthropic=FakeSdk))
    client = module.AnthropicDraftClient(model="synthetic-model")
    with caplog.at_level("INFO"):
        assert client.complete("synthetic system", "synthetic user") == '{"drafts": ['
    assert requests[0]["max_tokens"] == 4096 and requests[0]["model"] == "synthetic-model"
    assert clients[0]["max_retries"] == 0
    assert "draft_stop_max_tokens" in caplog.text and "PRIVATE BLOCK" not in caplog.text
    response.stop_reason = "PRIVATE UNTRUSTED REASON"
    with caplog.at_level("INFO"):
        client.complete("synthetic system", "synthetic user")
    assert "draft_stop_other" in caplog.text and "PRIVATE UNTRUSTED REASON" not in caplog.text


def test_r1_cache_schema_failure_is_reported_as_schema(kb, tmp_path, caplog):
    inner = FakeClient('{"drafts": [')
    cached = CachedClient(inner, tmp_path / "data/mock/llm_cache")
    outcome = Drafter(cached).draft(kb.get("sample-policy")[0], kb.get("onboarding-checklist")[0], as_of=synthetic_cutoff(date(2026,2,10)))
    assert not outcome.drafts and len(inner.calls) == 2
    assert "draft_schema_failed" in caplog.text and "draft_client_failed" not in caplog.text
    assert not list(cached.cache_dir.glob("*.json"))


@pytest.mark.parametrize("fence", ["```json", "```"])
def test_r2_outer_fence_passes_direct_and_cached_paths(kb, tmp_path, fence):
    response = fence + "\n" + json.dumps({"drafts": [draft()]}) + "\n```"
    inner = FakeClient(response)
    directory = tmp_path / "data/mock/llm_cache"
    for client in (inner, CachedClient(inner, directory)):
        outcome = Drafter(client).draft(kb.get("sample-policy")[0], kb.get("onboarding-checklist")[0], as_of=synthetic_cutoff(date(2026,2,10)))
        assert len(outcome.drafts) == 1 and outcome.attempts == 1
    offline = CachedClient(None, directory, model=inner.model)
    outcome = Drafter(offline).draft(kb.get("sample-policy")[0], kb.get("onboarding-checklist")[0], as_of=synthetic_cutoff(date(2026,2,10)))
    assert len(outcome.drafts) == 1 and len(inner.calls) == 2


@pytest.mark.parametrize("wrapper", [
    "preface\n```json\n{}\n```", "```json\n{}\n```\nafterword",
    "```\n```json\n{}\n```\n```", "```python\n{}\n```",
])
def test_r2_external_prose_and_nested_fences_fail_schema(kb, tmp_path, wrapper, caplog):
    response = wrapper.format(json.dumps({"drafts": [draft()]}))
    client = CachedClient(FakeClient(response), tmp_path / "data/mock/llm_cache")
    outcome = Drafter(client).draft(kb.get("sample-policy")[0], kb.get("onboarding-checklist")[0], as_of=synthetic_cutoff(date(2026,2,10)))
    assert not outcome.drafts and outcome.attempts == 2
    assert "draft_schema_failed" in caplog.text and not list(client.cache_dir.glob("*.json"))


def test_r2_item_schema_and_semantic_rejections_keep_original_indices(kb, caplog):
    items = [draft(check=check(method="text", keywords=["PRIVATE INVALID ITEM"])),
             draft(), draft(quote="not a source quote"), None, "PRIVATE INVALID VALUE"]
    client = FakeClient(json.dumps({"drafts": items}))
    outcome = Drafter(client).draft(kb.get("sample-policy")[0], kb.get("onboarding-checklist")[0], as_of=synthetic_cutoff(date(2026,2,10)))
    assert len(outcome.drafts) == 1 and outcome.drafts[0] == DraftItem(**draft())
    assert outcome.rejected == ((1, "item_schema"), (3, "quote_not_in_source"),
                                (4, "item_schema"), (5, "item_schema"))
    assert outcome.attempts == 1 and len(client.calls) == 1
    assert "PRIVATE INVALID" not in caplog.text


def test_r2_partial_item_failures_are_cached_and_replayed_identically(kb, tmp_path):
    response = json.dumps({"drafts": [{"op": "invalid"}, draft()]})
    inner = FakeClient(response)
    cached = CachedClient(inner, tmp_path / "data/mock/llm_cache")
    first = Drafter(cached).draft(kb.get("sample-policy")[0], kb.get("onboarding-checklist")[0], as_of=synthetic_cutoff(date(2026,2,10)))
    offline = CachedClient(None, cached.cache_dir, model=inner.model)
    second = Drafter(offline).draft(kb.get("sample-policy")[0], kb.get("onboarding-checklist")[0], as_of=synthetic_cutoff(date(2026,2,10)))
    assert len(first.drafts) == 1 and first.rejected == ((1, "item_schema"),)
    assert first == second and len(inner.calls) == 1
    assert len(list(cached.cache_dir.glob("*.json"))) == 1


@pytest.mark.parametrize("response", ['[]', '{}', '{"drafts": {}}', '{"drafts": null}',
                                       '{"drafts": [], "extra": true}'])
def test_r2_invalid_envelope_never_enters_cache(tmp_path, response):
    cached = CachedClient(FakeClient(response), tmp_path / "data/mock/llm_cache")
    with pytest.raises(ValidationError):
        cached.complete("system", "user")
    assert not list(cached.cache_dir.glob("*.json"))


def test_r3_prompt_v4_few_shots_are_in_s2_and_validate(kb):
    import recon.drafter as module
    from pathlib import Path
    source, template = kb.get("sample-policy")[0], kb.get("onboarding-checklist")[0]
    system, user = build_draft_context(source, template, as_of=synthetic_cutoff(date(2026,2,10)))
    assert module.PROMPT_VERSION == "draft_change.v5"
    assert "코드 펜스 없이 JSON 객체 하나만" in system
    examples = json.loads(user.split("[S2: Few-shot Examples]\n", 1)[1].split("\n\n[S4:", 1)[0])
    assert len(examples) == 2
    assert [entry["output"]["drafts"][0]["op"] for entry in examples] == ["modify", "add"]
    for entry in examples:
        example_source = source.model_copy(update=entry["source"])
        example_template = template.model_copy(update=entry["template"])
        result = DraftResult.model_validate(entry["output"])
        valid, rejected = validate_drafts(result, example_source, example_template)
        assert len(valid) == 1 and not rejected
    prompt_dir = Path(module.__file__).resolve().parents[2] / "prompts"
    assert (prompt_dir / "draft_change.v1.md").is_file()
    assert (prompt_dir / "draft_change.v2.md").is_file()
    assert "```" not in (prompt_dir / "draft_change.v3.md").read_text(encoding="utf-8")
    assert [entry["source"]["body"] for entry in examples] == [
        "샘플 점검표 확인을 기존 단계에 추가한다.",
        "연습 문서에 샘플 안내표 확인 단계를 새로 넣는다."]


def test_r2_draft_model_defaults_and_environment_are_separate(tmp_path, monkeypatch):
    import recon.drafter as module
    from recon.mapper import AnthropicClient
    directory = tmp_path / "data/mock/llm_cache"
    monkeypatch.delenv("RECON_DRAFT_MODEL", raising=False)
    monkeypatch.setenv("RECON_LLM_MODEL", "synthetic-mapper")
    assert module.DRAFT_MODEL == "claude-sonnet-5-5"
    assert module.AnthropicDraftClient().model == "claude-sonnet-5-5"
    assert CachedClient(None, directory).model == module.AnthropicDraftClient().model
    monkeypatch.setenv("RECON_DRAFT_MODEL", "synthetic-drafter")
    assert module.AnthropicDraftClient().model == "synthetic-drafter"
    assert CachedClient(None, directory).model == "synthetic-drafter"
    assert AnthropicClient().model == "synthetic-mapper"
    assert CachedClient(None, directory, model="explicit-model").model == "explicit-model"


def test_r2_all_invalid_items_are_recorded_without_retries(kb, tmp_path):
    client = FakeClient(json.dumps({"drafts": [None, {"op": "invalid"}]}))
    cached = CachedClient(client, tmp_path / "data/mock/llm_cache")
    outcome = Drafter(cached).draft(kb.get("sample-policy")[0], kb.get("onboarding-checklist")[0], as_of=synthetic_cutoff(date(2026,2,10)))
    assert not outcome.drafts and outcome.rejected == ((1, "item_schema"), (2, "item_schema"))
    assert outcome.attempts == 1 and len(client.calls) == 1
    assert len(list(cached.cache_dir.glob("*.json"))) == 1


def test_r2_cache_uses_draft_model_and_prompt_identity(tmp_path, monkeypatch):
    import recon.drafter as module
    monkeypatch.setenv("RECON_DRAFT_MODEL", "synthetic-draft-model")
    monkeypatch.setenv("RECON_LLM_MODEL", "synthetic-mapper-model")
    client = FakeClient()
    client.model = module.AnthropicDraftClient().model
    directory = tmp_path / "data/mock/llm_cache"
    cached = CachedClient(client, directory)
    assert cached.complete("system", "user") == client.response
    assert CachedClient(None, directory).complete("system", "user") == client.response
    monkeypatch.setattr(module, "PROMPT_VERSION", "draft_change.v1")
    with pytest.raises(LookupError):
        CachedClient(None, directory).complete("system", "user")
    assert len(client.calls) == 1


@pytest.fixture
def section_template(kb):
    return kb.get("onboarding-checklist")[0].model_copy(update={
        "item_ids": ("ON-01", "ON-02"),
        "body": "| ON-01 | Outside |\n## Later Z\n| ON-02 | Two |\n"
                "### Nested\n| ON-01 | One |\n## Earlier A\n"
                "| ON-55 | Excluded |\n## Empty\n"})


def test_r3_sections_follow_body_order_and_restrict_item_ids(kb, section_template):
    from recon.drafter import template_sections
    expected = (("Later Z", ("ON-02", "ON-01")), ("Earlier A", ()), ("Empty", ()))
    assert template_sections(section_template) == expected
    _, user = build_draft_context(kb.get("sample-policy")[0], section_template, as_of=synthetic_cutoff(date(2026,2,10)))
    selected = json.loads(user.split("[S6: Redacted Input]\n", 1)[1])
    assert selected["sections"] == [dict(section=name, item_ids=list(items)) for name, items in expected]
    assert template_sections(section_template.model_copy(update={"body": "# Only title\n"})) == ()


def r3_add(keywords=None, **fields):
    words = ["training"] if keywords is None else keywords
    return draft(op="add", item_id=None, section="Synthetic section",
                 proposed="training " + " ".join(words), check=check(
                     method="new_item", item_id=None, fields={}, keywords=words), **fields)


@pytest.mark.parametrize("op", ["add", "modify", "remove"])
def test_r3_unknown_sections_rejected_for_all_operations(kb, op):
    value = r3_add() if op == "add" else draft()
    if op == "remove":
        value.update(op="remove", proposed=None, check=check(
            method="item_presence", fields={}, expect_present=False))
    value["section"] = "Unknown section"
    valid, rejected = validate_drafts(DraftResult(drafts=[value]), kb.get("sample-policy")[0],
                                      kb.get("onboarding-checklist")[0])
    assert valid == () and rejected == ((1, "section_unknown"),)


def test_r3_normalized_section_name_matches(kb):
    value = r3_add()
    value["section"] = "  Synthetic   section (v3.2).  "
    valid, rejected = validate_drafts(DraftResult(drafts=[value]), kb.get("sample-policy")[0],
                                      kb.get("onboarding-checklist")[0])
    assert len(valid) == 1 and rejected == ()


@pytest.mark.parametrize("words", [["a", "b", "c", "d"], ["x" * 13], [" "],
                                    ["a:b"], ["a·b"], ["a,b"]])
def test_r3_keyword_format_violations_rejected(kb, words):
    valid, rejected = validate_drafts(DraftResult(drafts=[r3_add(words)]),
                                      kb.get("sample-policy")[0], kb.get("onboarding-checklist")[0])
    assert valid == () and rejected == ((1, "keywords_format"),)


@pytest.mark.parametrize("words", [["a"], ["a", "b"], ["a", "b", "x" * 12]])
def test_r3_keyword_boundaries_pass(kb, words):
    from recon.drafter import KEYWORD_MAX_CHARS
    assert KEYWORD_MAX_CHARS == 12
    valid, rejected = validate_drafts(DraftResult(drafts=[r3_add(words)]),
                                      kb.get("sample-policy")[0], kb.get("onboarding-checklist")[0])
    assert len(valid) == 1 and rejected == ()


def test_r3_empty_keywords_remain_schema_rejection(kb):
    client = FakeClient(json.dumps({"drafts": [r3_add([])]}))
    outcome = Drafter(client).draft(kb.get("sample-policy")[0], kb.get("onboarding-checklist")[0], as_of=synthetic_cutoff(date(2026,2,10)))
    assert outcome.rejected == ((1, "item_schema"),)


def test_r3_prompt_rules_examples_and_v2_cache_isolation(kb, tmp_path, monkeypatch):
    import recon.drafter as module
    system, user = build_draft_context(kb.get("sample-policy")[0], kb.get("onboarding-checklist")[0], as_of=synthetic_cutoff(date(2026,2,10)))
    assert "S6 sections" in system and "글자 그대로 복사" in system
    assert "1 ~ 3개" in system and "각 12자 이하" in system
    assert "S6 headers 값 그대로" in system and "proposed에 그대로" in system
    examples = json.loads(user.split("[S2: Few-shot Examples]\n", 1)[1].split("\n\n[S4:", 1)[0])
    for entry in examples:
        template = kb.get("onboarding-checklist")[0].model_copy(update=entry["template"])
        sections = [dict(section=name, item_ids=list(items)) for name, items in module.template_sections(template)]
        assert entry["template"]["sections"] == sections
    directory = tmp_path / "data/mock/llm_cache"
    inner = FakeClient()
    cached = CachedClient(inner, directory)
    with monkeypatch.context() as patch:
        patch.setattr(module, "PROMPT_VERSION", "draft_change.v2")
        cached.complete("system", "user")
    with pytest.raises(LookupError):
        CachedClient(None, directory, model=inner.model).complete("system", "user")


@pytest.mark.parametrize("op", ["modify", "remove"])
@pytest.mark.parametrize("section", ["", " \t\n"])
def test_r4_blank_section_allows_existing_item_operations(kb, op, section):
    value = draft(section=section)
    if op == "remove":
        value.update(op=op, proposed=None, check=check(
            method="item_presence", fields={}, expect_present=False))
    result = DraftResult(drafts=[value])
    valid, rejected = validate_drafts(result, kb.get("sample-policy")[0],
                                      kb.get("onboarding-checklist")[0])
    assert valid == tuple(result.drafts) and rejected == ()


@pytest.mark.parametrize("op", ["modify", "remove", "add"])
def test_r4_sectionless_template_skips_only_existing_item_section_check(kb, op):
    template = kb.get("onboarding-checklist")[0]
    template = template.model_copy(update={
        "body": template.body.replace("## Synthetic section\n", "")})
    value = r3_add() if op == "add" else draft(section="Unknown section")
    if op == "remove":
        value.update(op=op, proposed=None, check=check(
            method="item_presence", fields={}, expect_present=False))
    result = DraftResult(drafts=[value])
    valid, rejected = validate_drafts(result, kb.get("sample-policy")[0], template)
    if op == "add":
        assert valid == () and rejected == ((1, "section_unknown"),)
    else:
        assert valid == tuple(result.drafts) and rejected == ()


@pytest.mark.parametrize("words", [["  a  "], ["a  b"], ["a\tb"], ["a."],
                                    ["a (v3.2)"], ["a", "a"], ["a", "b", "a"]])
def test_r4_noncanonical_and_duplicate_keywords_are_rejected(kb, words):
    valid, rejected = validate_drafts(DraftResult(drafts=[r3_add(words)]),
                                      kb.get("sample-policy")[0], kb.get("onboarding-checklist")[0])
    assert valid == () and rejected == ((1, "keywords_format"),)


_V4_REPLACEMENTS = (
    ("목적: 허용된 근거 지식과 현재 양식 행을 비교해 수정 초안 후보만 제시한다.",
     "목적: S5는 새로 시행되는 회사 규칙이다. 규칙 문서가 양식을 고치라고 직접 말하지 않아도, "
     "온보딩 양식이 이 규칙을 따르려면 바뀌어야 하는 곳(빠진 안내 · 확인 단계, "
     "규칙과 어긋나거나 보강이 필요한 기존 행)을 찾아 수정 초안 후보로 제시한다."),
    ("근거가 없으면 drafts를 비운다.",
     "후보마다 S5의 근거 문장이 있어야 한다. 양식과 관련된 규칙이 없을 때만 drafts를 비운다."),
)


_V4_C1_INSTRUCTIONS = (
    "modify의 fields에는 proposed가 들어갈 칸 하나만 쓴다. 기존 행에 지킬 점 · 주의 사항을 "
    "덧붙이는 보강이면 완료 기준을 바꾸지 않고 메모 성격의 칸에 덧붙인다.",
    "판마다 바뀌는 변경 요약 칸은 fields에 쓰지 않는다.",
    "new_item의 keywords는 담당자가 제목을 다르게 적어도 남을 주제어 1 ~ 2개만 고른다. "
    "수단 · 절차 · 담당자 이름은 쓰지 않는다.",
)


def test_v4_prompt_changes_only_approved_sentences():
    from pathlib import Path
    import recon.drafter as module
    prompt_dir = Path(module.__file__).resolve().parents[2] / "prompts"
    assert module.PROMPT_VERSION == "draft_change.v5"
    for version in (1, 2, 3, 4):
        assert (prompt_dir / f"draft_change.v{version}.md").is_file()
    previous = (prompt_dir / "draft_change.v3.md").read_text(encoding="utf-8")
    current = (prompt_dir / "draft_change.v4.md").read_text(encoding="utf-8")
    expected = previous
    for old, new in _V4_REPLACEMENTS:
        assert previous.count(old) == 1
        expected = expected.replace(old, new)
        assert new in current and old not in current
    anchor = "fields 열 이름은 S6 headers 값 그대로 쓴다.\n"
    expected = expected.replace(anchor, anchor + "\n".join(_V4_C1_INSTRUCTIONS) + "\n")
    assert current == expected
    marker = "[S2: Few-shot Examples]"
    assert current.count(marker) == 1
    instructions, examples = current.split(marker)
    assert examples == previous.split(marker)[1]
    for forbidden in ("v3.1", "v3.2", "AI", "보안", "ON-"):
        assert forbidden not in instructions


def test_v4_context_uses_approved_instructions(kb):
    system, user = build_draft_context(
        kb.get("sample-policy")[0], kb.get("onboarding-checklist")[0], as_of=synthetic_cutoff(date(2026,2,10)))
    for old, new in _V4_REPLACEMENTS:
        assert new in system and old not in system
    for instruction in _V4_C1_INSTRUCTIONS:
        assert instruction in system
    slots = [part.split("]", 1)[0] for part in user.split("[") if part.startswith("S")]
    assert slots == ["S2: Few-shot Examples", "S4: Authorized History",
                     "S5: Retrieved Knowledge", "S6: Redacted Input"]
    assert system.index("[S1:") < system.index("[S3:")


def test_v4_cache_misses_v3_key_and_metadata(tmp_path, monkeypatch):
    import recon.drafter as module
    directory = tmp_path / "data/mock/llm_cache"
    inner = FakeClient()
    cached = CachedClient(inner, directory)
    with monkeypatch.context() as patch:
        patch.setattr(module, "PROMPT_VERSION", "draft_change.v3")
        cached.complete("system", "user")
    legacy_path, = directory.glob("*.json")
    offline = CachedClient(None, directory, model=inner.model)
    with pytest.raises(LookupError):
        offline.complete("system", "user")
    cached.complete("system", "user")
    current_path, = set(directory.glob("*.json")) - {legacy_path}
    metadata = json.loads(current_path.read_text(encoding="utf-8"))
    assert metadata["prompt_version"] == "draft_change.v5"
    assert offline.complete("system", "user") == inner.response
    metadata["prompt_version"] = "draft_change.v3"
    current_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(LookupError):
        offline.complete("system", "user")
    assert len(inner.calls) == 2



def test_c1_version_summary_constant_matches_builder():
    from recon.drafter import VERSION_SUMMARY_FIELD
    from scripts.build_knowledge import SUMMARY
    assert VERSION_SUMMARY_FIELD == SUMMARY == "이 판 내용(변경기록 요약)"


@pytest.mark.parametrize("method", ["field_contains", "field_values"])
@pytest.mark.parametrize("has_summary_header", [True, False])
def test_c1_summary_field_is_rejected_with_specific_reason(kb, method, has_summary_header):
    template = kb.get("onboarding-checklist")[0]
    if has_summary_header:
        template = template.model_copy(update={"body": template.body.replace(
            "| 담당 |", "| 담당 | 이 판 내용(변경기록 요약) |")})
    value = draft(check=check(method=method, fields={
        "이 판 내용(변경기록 요약)": "safer setup", "제목": "safer setup"}))
    valid, rejected = validate_drafts(
        DraftResult(drafts=[value, draft()]), kb.get("sample-policy")[0], template)
    assert valid == (DraftItem(**draft()),)
    assert rejected == ((1, "version_summary_field"),)


def test_c1_summary_rejection_uses_existing_drafter_log_flow(kb, caplog):
    value = draft(check=check(fields={"이 판 내용(변경기록 요약)": "safer setup"}))
    client = FakeClient(json.dumps({"drafts": [value, draft()]}))
    outcome = Drafter(client).draft(
        kb.get("sample-policy")[0], kb.get("onboarding-checklist")[0], as_of=synthetic_cutoff(date(2026,2,10)))
    assert outcome.drafts == (DraftItem(**draft()),)
    assert outcome.rejected == ((1, "version_summary_field"),)
    assert outcome.attempts == 1 and len(client.calls) == 1
    assert "draft_rejected index=1 code=version_summary_field" in caplog.text
    assert "safer setup" not in caplog.text


def test_template_field_constants_match_knowledge_builder():
    from recon.drafter import TITLE_FIELD, VERSION_SUMMARY_FIELD
    from scripts.build_knowledge import FIELDS, SUMMARY

    assert TITLE_FIELD == "항목" and TITLE_FIELD in FIELDS
    assert VERSION_SUMMARY_FIELD == SUMMARY


def test_row_cells_preserves_columns_and_reflection_import(kb):
    from recon.drafter import row_cells
    from recon.reflection import row_cells as reflection_row_cells

    template = kb.get("onboarding-checklist")[0].model_copy(update={
        "body": "| ID | 이 판 내용(변경기록 요약) | 항목 | 담당 |\n"
                r"| ON-01 | 합성 요약 \| 설명 | 합성 종이별 \| 종이배 | HR |"})
    assert row_cells(template, "ON-01") == {
        "ID": "ON-01", "이 판 내용(변경기록 요약)": r"합성 요약 \| 설명",
        "항목": r"합성 종이별 \| 종이배", "담당": "HR"}
    assert row_cells(template, "ON-56") is None
    assert reflection_row_cells is row_cells
    hidden = template.model_copy(update={"item_ids": ()})
    assert row_cells(hidden, "ON-01") is None


@pytest.mark.parametrize('response,status', [
    ('{"drafts": []}', 'empty'),
    ('{"drafts": [{"op": "invalid"}]}', 'rejected_only'),
    (None, 'valid'),
    ('invalid', 'schema_failed'),
    (LookupError('missing'), 'cache_miss'),
    (RuntimeError('failure'), 'client_failed'),
])
def test_attempt_status_and_marks(kb, response, status):
    source = kb.get('sample-policy')[0]
    template = kb.get('onboarding-checklist')[0]
    drafter = Drafter(FakeClient(response))
    mark = drafter.attempt_mark()
    drafter.draft(source, template, as_of=synthetic_cutoff(date(2026,2,10)))
    assert drafter.attempt_status(source.id, source.version, mark) == status
    assert drafter.attempt_status(source.id, source.version, drafter.attempt_mark()) is None
    assert drafter.attempt_status('missing', source.version, mark) is None
    assert drafter.rejected_only == (1 if status == 'rejected_only' else 0)


@pytest.mark.parametrize('failure,status', [('prompt', 'prompt_read_failed'), ('context', 'context_error')])
def test_attempt_status_context_failures(kb, monkeypatch, failure, status):
    import recon.drafter as module
    source = kb.get('sample-policy')[0]
    if failure == 'prompt':
        monkeypatch.setattr(module, 'PROMPT_VERSION', 'draft_change.missing')
    else:
        source = source.model_copy(update={'access_scope': 'restricted'})
    drafter = Drafter(FakeClient())
    mark = drafter.attempt_mark()
    drafter.draft(source, kb.get('onboarding-checklist')[0], as_of=synthetic_cutoff(date(2026,2,10)))
    assert drafter.attempt_status(source.id, source.version, mark) == status


def test_schema_failure_then_empty_records_empty(kb):
    class Scripted(FakeClient):
        def complete(self, system, user):
            self.calls.append((system, user))
            return 'invalid' if len(self.calls) == 1 else '{"drafts": []}'
    drafter = Drafter(Scripted())
    source = kb.get('sample-policy')[0]
    mark = drafter.attempt_mark()
    drafter.draft(source, kb.get('onboarding-checklist')[0], as_of=synthetic_cutoff(date(2026,2,10)))
    assert drafter.attempt_status(source.id, source.version, mark) == 'empty'
    assert drafter.rejected_only == 0


def test_v5_prompt_and_cache_key_match_previous_contract(kb):
    import hashlib
    source = kb.get('sample-policy')[0]
    template = kb.get('onboarding-checklist')[0]
    system, user = build_draft_context(source, template, as_of=date(2026, 2, 10))
    schema_text = system.split('[S3: Output Schema]\n', 1)[1]
    assert len(schema_text) == 1808
    assert hashlib.sha256(schema_text.encode('utf-8')).hexdigest() == 'f2965d55c78959b576becf4c0111c64212f79413d05fca3f323d408c7f6689b3'
    assert hashlib.sha256(system.encode('utf-8')).hexdigest() == '490ccc9e4aee05db0f661528950262d794f7b1513adbcc64dd7538a0f080d5e4'
    payload = json.dumps(['synthetic-model', 'draft_change.v5', system, user], ensure_ascii=False)
    assert hashlib.sha256(payload.encode('utf-8')).hexdigest() == 'b7caf60429c38273f657f1e138d868857528a26c091afe8800abc3be668c116f'


@pytest.mark.parametrize('where', ['row', 'section', 'source'])
def test_v5_unsupported_item_defers_without_call(kb, caplog, where):
    source = kb.get('sample-policy')[0]
    template = kb.get('onboarding-checklist')[0]
    if where == 'row':
        template = template.model_copy(update={'item_ids': ('ON-01', 'ON-100'),
                                                'body': template.body + '| ON-100 | Synthetic | HR |\n'})
    elif where == 'section':
        template = template.model_copy(update={'body': template.body.replace('Synthetic section', 'Synthetic ON-100 section')})
    else:
        source = source.model_copy(update={'body': source.body + ' Candidate ON-100'})
    client = FakeClient()
    drafter = Drafter(client)
    mark = drafter.attempt_mark()
    result = drafter.draft(source, template, as_of=date(2026, 2, 10))
    assert result.drafts == () and result.attempts == 0
    assert client.calls == [] and drafter.failures == 1
    assert drafter.attempt_status(source.id, source.version, mark) == 'unsupported_prompt_item_id'
    assert 'unsupported_prompt_item_id' in caplog.text
    from eval.replay import _run_summary
    summary = _run_summary(date(2026, 8, 10), date(2026, 11, 23), '18:00',
                           'pipeline', None, drafter, 'cached', [])
    assert 'draft_failed' in summary.limits


def test_v5_on57_draft_still_works(kb):
    source = kb.get('sample-policy')[0]
    template = kb.get('onboarding-checklist')[0]
    template = template.model_copy(update={'item_ids': ('ON-57',), 'body': template.body.replace('ON-01', 'ON-57')})
    client = FakeClient(json.dumps({'drafts': [draft(item_id='ON-57', check=check(item_id='ON-57'))]}))
    outcome = Drafter(client).draft(source, template, as_of=date(2026, 2, 10))
    assert len(client.calls) == 1 and outcome.drafts[0].item_id == 'ON-57'


def test_v5_prompt_does_not_narrow_runtime_response_schema():
    result = DraftResult(drafts=[draft(item_id='ON-100', check=check(item_id='ON-100'))])
    assert result.drafts[0].check.item_id == 'ON-100'
