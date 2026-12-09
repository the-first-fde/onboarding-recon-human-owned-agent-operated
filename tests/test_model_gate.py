"""E10-01 AC-04..12. Every credential and personal value is synthetic."""
from datetime import date, datetime
from pathlib import Path
from unittest.mock import Mock

import pytest

import recon.access as access
from recon.access import GuardedClient, ModelGateError, ModelInputBlocked, check_model_input
from recon.context import CandidateItem
from recon.knowledge import KnowledgeBase, KnowledgeDoc
from recon.mapper import Mapper
from recon.models import Case, Event
from recon.retriever import RetrievalQuery
from test_api_engine import inputs

PHONE = "-".join(("010", "0000", "0000"))
RRN = "000000" + "-" + "1000000"
EMAIL = "fake@example.com"
SECRET = "sk-ant-" + "fake" * 10


@pytest.mark.parametrize("value,code", [
    (PHONE, "pii_pattern"), (RRN, "pii_pattern"), (EMAIL, "pii_pattern"),
    ("ground_truth/fake.json", "answer_markers"),
    ("LABELS.JSONL", "answer_markers"),
    (SECRET, "credential"), ("Bearer " + "f" * 32, "credential"),
    ("ghp_" + "f" * 36, "credential"),
    ("-----BEGIN PRIVATE KEY-----", "credential"),
    ("비밀번호: Fak3Val9e!x", "credential"), ("password=Fak3Val9e!x", "credential"),
    ('{"token": "Fak3Val9e!x"}', "credential"),
    ("가상인 연봉 5000만원", "compensation_value"),
    ("가상인 salary: $50,000", "compensation_value"),
    ("가상인 급여 300만 원", "compensation_value"),
])
@pytest.mark.parametrize("slot", ["system", "user"])
def test_final_inputs_block_without_call_or_leak(value, code, slot, caplog):
    inner = Mock(model="fake")
    args = {"system": "합성 안내", "user": "합성 자료", slot: value}
    assert check_model_input(**args) == code
    with pytest.raises(ModelInputBlocked, match=f"^{code}$"):
        GuardedClient(inner).complete(**args)
    inner.complete.assert_not_called()
    assert value not in caplog.text


@pytest.mark.parametrize("text", ["연봉 협상 절차는 인사팀에 문의", "처우 급여 월급 기본급 성과급 인센티브 salary", "정상 합성 문서", "복지 포인트 100만원"])
def test_words_without_compensation_values_pass(text):
    inner = Mock(model="fake")
    assert check_model_input(text, text) is None
    GuardedClient(inner).complete(text, text)
    inner.complete.assert_called_once_with(text, text)


def test_gate_error_is_sanitized_and_never_calls(monkeypatch):
    inner = Mock(model="fake")
    def broken(*args):
        raise ValueError(SECRET)
    monkeypatch.setattr(access, "check_model_input", broken)
    with pytest.raises(ModelGateError, match="^model_gate_error$") as error:
        GuardedClient(inner).complete("", "")
    inner.complete.assert_not_called()
    assert SECRET not in str(error.value)
    assert error.value.__suppress_context__


def test_marker_loader_failure_is_gate_error(monkeypatch):
    import recon.answer_markers as markers
    monkeypatch.setattr(markers, "has_doc_answer_marker", Mock(side_effect=OSError(SECRET)))
    with pytest.raises(ModelGateError, match="^model_gate_error$"):
        GuardedClient(Mock()).complete("safe", "safe")


def test_guard_is_idempotent_and_delegates_model():
    inner = Mock(model="fake")
    guarded = GuardedClient(inner)
    assert GuardedClient(guarded) is guarded
    assert guarded.model == "fake"


@pytest.mark.parametrize("kind", ["map", "draft", "api"])
def test_caches_block_before_any_io(tmp_path, monkeypatch, kind):
    from eval.replay import CachedMapClient
    from recon.drafter import CachedClient
    from recon.api_engine import _ResponseCache
    folder = tmp_path / "data" / "mock" / "llm_cache"
    inner = Mock(model="fake")
    client = (CachedMapClient(inner, folder, "fake") if kind == "map" else
              CachedClient(inner, folder) if kind == "draft" else _ResponseCache(folder))
    read = Mock(side_effect=AssertionError("cache read"))
    write = Mock(side_effect=AssertionError("cache write"))
    monkeypatch.setattr(Path, "read_text", read)
    monkeypatch.setattr(Path, "write_text", write)
    with pytest.raises(ModelInputBlocked):
        client.complete("", SECRET)
    inner.complete.assert_not_called()
    read.assert_not_called()
    write.assert_not_called()
    assert not folder.exists()


@pytest.mark.parametrize("kind", ["map", "draft", "langchain"])
def test_direct_adapters_block_before_sdk(kind):
    from recon.mapper import AnthropicClient
    from recon.drafter import AnthropicDraftClient
    from recon.llm_langchain import LangChainDraftClient
    client = {"map": AnthropicClient, "draft": AnthropicDraftClient, "langchain": LangChainDraftClient}[kind]()
    with pytest.raises(ModelInputBlocked):
        client.complete("", SECRET)


def mapping_inputs():
    case = Case(case_id="fake", name="가상인", confirmed_on=date(2026, 1, 1),
                start_on=date(2026, 9, 1), career=False, laptop=True,
                first_office_day=date(2026, 9, 1), leader="가상리더")
    event = Event(ts=datetime(2026, 9, 1, 12), channel="chat", kind="space_post",
                  actor=case.name, text=SECRET, ref="synthetic-event")
    kwargs = dict(cases=[case], candidates=[CandidateItem(item_id="ON-01", name="합성", owner="인사")],
                  history=[], query=RetrievalQuery(item_ids=("ON-01",)), as_of=date(2026, 9, 1))
    return event, kwargs


def test_mapper_block_counts_no_retry_or_payload(caplog):
    inner = Mock(model="fake")
    mapper = Mapper(inner, KnowledgeBase(()), ())
    event, kwargs = mapping_inputs()
    outcome = mapper.map(event, **kwargs)
    assert (outcome.status, outcome.reason_code, outcome.attempts, mapper.gate_blocked) == (
        "rejected", "model_input_blocked:credential", 0, 1)
    inner.complete.assert_not_called()
    assert SECRET not in caplog.text + outcome.model_dump_json()


def test_mapper_gate_error_escapes_retry(monkeypatch):
    monkeypatch.setattr(access, "check_model_input", Mock(side_effect=OSError(SECRET)))
    inner = Mock(model="fake")
    event, kwargs = mapping_inputs()
    with pytest.raises(ModelGateError):
        Mapper(inner, KnowledgeBase(()), ()).map(event, **kwargs)
    inner.complete.assert_not_called()


def documents():
    common = dict(kind="policy", title="합성", source="synthetic", version="v1",
                  effective_from=date(2026, 1, 1), item_ids=(), access_scope="llm_allowed", path=Path("synthetic.md"))
    return (KnowledgeDoc(id="fake-policy", body=SECRET, **common),
            KnowledgeDoc(id="onboarding-checklist", body="| ON-01 | 합성 |", **(common | {"kind": "template", "item_ids": ("ON-01",)})))


def test_drafter_block_is_existing_failure_no_retry(caplog):
    from recon.drafter import Drafter
    inner = Mock(model="fake")
    drafter = Drafter(inner)
    source, template = documents()
    outcome = drafter.draft(source, template)
    assert outcome.attempts == 0
    assert (drafter.failures, drafter.gate_blocked, drafter.cache_misses) == (1, 1, 0)
    inner.complete.assert_not_called()
    assert SECRET not in caplog.text


def test_drafter_gate_error_escapes_retry(monkeypatch):
    from recon.drafter import Drafter
    monkeypatch.setattr(access, "check_model_input", Mock(side_effect=OSError(SECRET)))
    inner = Mock(model="fake")
    with pytest.raises(ModelGateError):
        Drafter(inner).draft(*documents())
    inner.complete.assert_not_called()


def test_replay_mapper_block_preserves_published_output(tmp_path):
    from eval.replay import replay
    from recon import pipeline
    from test_pipeline import SyntheticCollector, make_case, make_event, make_rules, mapping_rule, stamp
    from recon.mapper import MappingOutcome
    # Custom/injected mapper must also escalate a blocked outcome.
    mapper = Mock(general_affairs=(), client=Mock(model="fake"))
    mapper.map.return_value = MappingOutcome(status="rejected", reason_code="model_input_blocked:credential",
                                             event_ref="synthetic", model="fake", attempts=0)
    collector = SyntheticCollector(cases=[make_case(template_history=[], template_version="v1")], events=[make_event(channel="chat", kind="space_post", actor="가온", text="합성 인용")])
    output = tmp_path / "published"
    output.mkdir()
    marker = output / "existing.txt"
    marker.write_text("unchanged", encoding="utf-8", newline="\n")
    with pytest.raises(ModelInputBlocked):
        replay(collector, make_rules(mapping_rule()), date(2026, 9, 3), date(2026, 9, 3),
               runner=pipeline.run, runner_name="pipeline", run_dir=output, mapper=mapper,
               knowledge=KnowledgeBase((documents()[1],)), mapper_name="fake")
    assert marker.read_text(encoding="utf-8") == "unchanged"
    assert list(output.iterdir()) == [marker]
    assert not list(tmp_path.glob("*.partial*"))


@pytest.mark.parametrize("guard", ["dm", "future", "answer"])
def test_existing_mapper_guards_run_before_gate(monkeypatch, guard):
    gate = Mock(side_effect=AssertionError("gate must not be reached"))
    monkeypatch.setattr(access, "check_model_input", gate)
    event, kwargs = mapping_inputs()
    if guard == "dm":
        event = event.model_copy(update={"kind": "dm"})
    elif guard == "future":
        kwargs["as_of"] = date(2026, 8, 31)
    else:
        event = event.model_copy(update={"ref": "labels.jsonl"})
    result = Mapper(Mock(model="fake"), KnowledgeBase(()), ()).map(event, **kwargs)
    assert result.status in {"filtered", "rejected"}
    gate.assert_not_called()


@pytest.mark.parametrize("guard", ["code_only", "future", "answer"])
def test_existing_draft_guards_run_before_gate(monkeypatch, guard):
    from recon.drafter import Drafter
    gate = Mock(side_effect=AssertionError("gate must not be reached"))
    monkeypatch.setattr(access, "check_model_input", gate)
    source, template = documents()
    changes = {"access_scope": "code_only"} if guard == "code_only" else (
        {"effective_from": date(2027, 1, 1)} if guard == "future" else {"body": "labels.jsonl"})
    assert Drafter(Mock(model="fake")).draft(source.model_copy(update=changes), template,
                                           as_of=date(2026, 9, 1)).attempts == 0
    gate.assert_not_called()


def test_api_mapper_block_returns_failure_without_result_cache(inputs, monkeypatch):
    import yaml
    from test_api_engine import populate_case
    from test_pipeline import mapping_rule, make_rules, make_event
    from recon.api_engine import ApiEngine, ApiError
    root, data = inputs
    populate_case(root, data)
    (root / "rules" / "evidence_rules.yaml").write_text(yaml.safe_dump(make_rules(mapping_rule())),
                                                      encoding="utf-8", newline="\n")
    event = make_event(channel="chat", kind="space_post", actor="가온", text=SECRET)
    (data / "mock_notion" / "events.jsonl").write_text(event.model_dump_json(), encoding="utf-8", newline="\n")
    engine = ApiEngine(root=root, data_root=data)
    with pytest.raises(ApiError) as error:
        engine.status("pipeline", date(2026, 9, 3))
    assert error.value.status_code == 500
    assert not engine._members and not engine._status
    mapper, _ = engine.clients("pipeline", "mock_notion")
    assert mapper.gate_blocked == 1
    assert mapper.client.hits == mapper.client.misses == mapper.client.writes == 0
    assert not (data / "mock" / "llm_cache").exists()


def test_retry_rechecks_final_input_and_stops_on_gate_error(monkeypatch):
    # First invalid response causes one normal retry; its gate failure must escape.
    checks = Mock(side_effect=[None, OSError(SECRET)])
    monkeypatch.setattr(access, "check_model_input", checks)
    inner = Mock(model="fake")
    inner.complete.return_value = "invalid json"
    event, kwargs = mapping_inputs()
    with pytest.raises(ModelGateError):
        Mapper(inner, KnowledgeBase(()), ()).map(event, **kwargs)
    assert inner.complete.call_count == 1
    assert checks.call_count == 2


@pytest.mark.parametrize("text", [
    "가상인 연봉: 50000000", '가상인 salary: 50000', "5000만원 (가상인 연봉)",
    "eyJ" + "f" * 20 + "." + "f" * 24 + "." + "f" * 24,
])
def test_numeric_compensation_and_token_formats(text):
    assert check_model_input("", text) in {"compensation_value", "credential"}


@pytest.mark.parametrize("text", ["비밀번호 변경 절차를 확인하세요", "비밀번호 일반 단어", "password reset procedure"])
def test_password_instructions_without_separator_pass(text):
    assert check_model_input("", text) is None


@pytest.mark.parametrize("text", ["비밀번호: Fak3Val9e!x", "password=Fak3Val9e!x"])
def test_password_values_with_separator_remain_blocked(text):
    assert check_model_input("", text) == "credential"


def test_equivalence_injected_clients_block_without_inner_calls():
    from eval.equivalence import compare_live_clients
    clients = [Mock(model="fake"), Mock(model="fake")]
    for client in clients:
        client.complete.side_effect = RuntimeError("synthetic client failure")
    result = compare_live_clients([documents(), documents()], clients=clients)
    for client in clients:
        client.complete.assert_not_called()
    assert result["status"] == "incomplete"
    assert len(result["execution_errors"]) == 4
    assert {error["code"] for error in result["execution_errors"]} == {"model_input_blocked:credential"}
    assert SECRET not in str(result)


def test_equivalence_gate_error_stops_entire_comparison(monkeypatch):
    from eval.equivalence import compare_live_clients
    gate = Mock(side_effect=OSError(SECRET))
    monkeypatch.setattr(access, "check_model_input", gate)
    clients = [Mock(model="fake"), Mock(model="fake")]
    for client in clients:
        client.complete.side_effect = RuntimeError("synthetic client failure")
    with pytest.raises(ModelGateError, match="^model_gate_error$"):
        compare_live_clients([documents(), documents()], clients=clients)
    assert gate.call_count == 1
    for client in clients:
        client.complete.assert_not_called()


@pytest.mark.parametrize("text,expected", [
    ("연봉 5천만원", "compensation_value"), ("연봉은 6000만 입니다", "compensation_value"),
    ("연봉 오천만원", "compensation_value"), ("1원칙 급여", None),
    ("식비 12,000원 지원. 급여 명세서를 확인하세요", None),
    ("식비 12,000원 지원。급여 명세서를 확인하세요", None),
    ("식비 12,000원 지원\n급여 명세서를 확인하세요", None),
])
def test_r2_compensation_boundaries(text, expected):
    """「연봉 5천만원」 · 「연봉은 6000만 입니다」 · 「연봉 오천만원」 차단, 「1원칙 급여」 · 「식비 12,000원 지원. 급여 명세서를 확인하세요」 통과."""
    assert check_model_input("", text) == expected


@pytest.mark.parametrize("chunk", ["9", "9,"])
def test_r2_long_numeric_input_finishes_within_one_second(chunk):
    """성능 회귀 테스트: 수만 자 숫자 · 쉼표 입력 1초 안."""
    import subprocess
    import sys
    code = f"from recon.access import check_model_input; check_model_input('', '연봉 ' + {chunk!r} * 40000 + ' 지원')"
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True,
                   encoding="utf-8", timeout=1)


@pytest.mark.parametrize("text,expected", [
    ("password: 변경 방법", None), ("token: 발급 절차", None),
    ("비밀번호: 8자 이상으로 설정", None), ("password=Fak3Val9e!x", "credential"),
])
def test_r3_credentials_require_token_shaped_value(text, expected):
    """「password: 변경 방법」 · 「token: 발급 절차」 · 「비밀번호: 8자 이상으로 설정」 통과, password=Fak3Val9e!x 류 차단."""
    assert check_model_input("", text) == expected


@pytest.mark.parametrize("value,expected", [
    ("".join(chr(ord(c) + 0xFEE0) if c.isascii() and c != " " else c for c in PHONE), "pii_pattern"),
    ("".join(chr(ord(c) + 0xFEE0) for c in EMAIL), "pii_pattern"),
    ("ground_\u200btruth/fake", "answer_markers"),
    (RRN.replace("-", " - "), "pii_pattern"),
])
def test_r4_normalization_blocks_evasion_without_changing_input(value, expected):
    """원문은 그대로 보내되, 검사는 NFKC 정규화 · 제로폭 문자 제거 사본에도 한다 (전각 전화 · 이메일, 제로폭이 낀 정답 표식 차단)."""
    assert check_model_input("", value) == expected
    inner = Mock(model="fake")
    with pytest.raises(ModelInputBlocked):
        GuardedClient(inner).complete("", value)
    inner.complete.assert_not_called()


def test_r4_safe_normalized_input_is_sent_unchanged():
    inner = Mock(model="fake")
    GuardedClient(inner).complete("ｓａｆｅ", "합성\u200b 안내")
    inner.complete.assert_called_once_with("ｓａｆｅ", "합성\u200b 안내")


@pytest.mark.parametrize("kind", ["gate", "policy", "blocked"])
def test_r5_synth_fail_closed_errors_stop_run(tmp_path, monkeypatch, kind):
    """ModelGateError · AccessPolicyError 의 공통 베이스를 두고, scripts/run_synth_replay.py 등 broad except 에서 케이스 실패로 삼키지 않고 전체를 멈춘다. ModelInputBlocked 는 케이스 · 호출 실패로 둔다."""
    from scripts import run_synth_replay as synth
    error = {"gate": ModelGateError(), "policy": access.AccessPolicyError("access_policy_unavailable"),
             "blocked": ModelInputBlocked("credential")}[kind]
    folders = [tmp_path / "A01", tmp_path / "B02"]
    rules = tmp_path / "rules.yaml"
    rules.write_text("{}", encoding="utf-8", newline="\n")
    monkeypatch.setattr(synth.rp, "RULES_PATH", rules)
    monkeypatch.setattr(synth, "_folders", lambda *a: folders)
    monkeypatch.setattr(synth, "_inside", lambda p, *a: p)
    monkeypatch.setattr(synth, "safe_path", lambda p, *a: p)
    monkeypatch.setattr(synth, "_protect_outputs", lambda *a: None)
    monkeypatch.setattr(synth, "validate_output", lambda *a: None)
    monkeypatch.setattr(synth, "_read_runs", lambda *a: {})
    monkeypatch.setattr(synth, "load_knowledge", lambda *a: KnowledgeBase(()))
    monkeypatch.setattr(synth, "write_json", Mock())
    monkeypatch.setattr(synth, "_remove_result", Mock())
    publish = Mock(side_effect=error)
    monkeypatch.setattr(synth, "_publish_case", publish)
    kwargs = dict(data_root=tmp_path / "data", knowledge=tmp_path / "knowledge", mock_root=tmp_path, out=tmp_path / "out")
    if kind == "blocked":
        report = synth.run_synth_replay(**kwargs)
        assert report["completed"] == 0 and publish.call_count == 2
    else:
        with pytest.raises(type(error)):
            synth.run_synth_replay(**kwargs)
        assert publish.call_count == 1
        assert isinstance(error, access.FailClosedError)


@pytest.mark.parametrize("kind", ["map", "draft"])
def test_r8_cache_checks_input_once_before_lookup(tmp_path, monkeypatch, kind):
    """캐시 클라이언트의 같은 입력 3중 검사는 조회 전 1회로."""
    from eval.replay import CachedMapClient
    from recon.drafter import CachedClient
    inner = Mock(model="fake")
    inner.complete.return_value = '{"drafts": []}'
    folder = tmp_path / "data" / "mock" / "llm_cache"
    client = CachedMapClient(inner, folder, "fake") if kind == "map" else CachedClient(inner, folder)
    gate = Mock(wraps=access.check_model_input)
    monkeypatch.setattr(access, "check_model_input", gate)
    client.complete("safe", "safe")
    assert gate.call_count == 1
    client.complete("safe", "safe")
    assert gate.call_count == 2


def test_r8_guarded_client_missing_attribute_is_not_recursive():
    """__getattr__ 재귀 방지."""
    uninitialized = object.__new__(GuardedClient)
    with pytest.raises(AttributeError):
        getattr(uninitialized, "missing")


@pytest.mark.parametrize("kind", ["map", "draft"])
def test_r8_guard_is_created_once_before_retry_loop(monkeypatch, kind):
    """GuardedClient 는 재시도 루프 밖에서 한 번 감싼다."""
    from recon import mapper as mapper_module, drafter as drafter_module
    module = mapper_module if kind == "map" else drafter_module
    wrapper = Mock(wraps=GuardedClient)
    monkeypatch.setattr(module, "GuardedClient", wrapper)
    inner = Mock(model="fake")
    inner.complete.return_value = "invalid json"
    if kind == "map":
        event, kwargs = mapping_inputs()
        Mapper(inner, KnowledgeBase(()), ()).map(event.model_copy(update={"text": "safe"}), **kwargs)
    else:
        source, template = documents()
        module.Drafter(inner).draft(source.model_copy(update={"body": "safe"}), template)
    assert inner.complete.call_count == 2
    assert wrapper.call_count == 1


def test_r5_api_logs_only_fixed_failure_code(capsys):
    """API 응답 계약(500)은 그대로, 로그에 코드만."""
    from recon.api_engine import log_failure
    log_failure(ModelGateError(), "pipeline", "status")
    assert capsys.readouterr().err == "api_failure code=model_gate_error runner=pipeline stage=status\n"


def test_r8_probe_docstring_is_preserved():
    """probe_live docstring 앞의 호출을 뒤로."""
    from eval.kms_security_page import probe_live
    assert probe_live.__doc__ == "Use #118 only at runtime; retain names and validation codes, never rows."


@pytest.mark.parametrize("text", [
    "password=abc12345xyz", "api_key=0123456789abcdef0123456789abcdef",
    "api_key=AbCdEfGhIjKlMnOp", '{"password":"hunter2hunter2"}',
    "password=12345678901", "passwd=fakepass8", 'pwd="fake value"',
    "secret='fake value'", 'client_secret="abcdefgh"', "access_token=abc12345",
])
def test_r9_secret_assignment_forms_are_blocked(text):
    """위 10개 형태 차단, password: 변경 방법 · token: 발급 절차 · 비밀번호: 8자 이상으로 설정 통과 유지."""
    assert check_model_input("", text) == "credential"
    inner = Mock(model="fake")
    with pytest.raises(ModelInputBlocked, match="^credential$"):
        GuardedClient(inner).complete("", text)
    inner.complete.assert_not_called()


@pytest.mark.parametrize("text", ["password: 변경 방법", "token: 발급 절차", "비밀번호: 8자 이상으로 설정"])
def test_r9_instructions_remain_allowed(text):
    """password: 변경 방법 · token: 발급 절차 · 비밀번호: 8자 이상으로 설정 통과 유지."""
    assert check_model_input("", text) is None


def test_r10_adjacent_emails_match_original_redaction():
    """원래 패턴과 같은 가림 결과(붙은 이메일 2개 모두 가림) + 긴 입력 성능."""
    import re
    from recon.mapper import redact
    original = re.compile(r"[\w.!#$%&'*+/=?^`{|}~-]+@[\w-]+\.[\w.-]+")
    for prefix in ("", "합성 ", "("):
        text = prefix + "x.+__b+_1" + "@" + "a.x+111-" + "@" + "_x1.ba"
        expected = original.sub("[가림]", text)
        assert expected == prefix + "[가림][가림]"
        assert redact(text) == expected


@pytest.mark.parametrize("suffix", ["", "@", "@fake", "@fake."])
def test_r10_long_email_input_finishes_within_one_second(suffix):
    """원래 패턴과 같은 가림 결과(붙은 이메일 2개 모두 가림) + 긴 입력 성능."""
    import subprocess
    import sys
    code = f"from recon.mapper import redact; redact('a' * 80000 + {suffix!r})"
    subprocess.run([sys.executable, "-c", code], check=True, capture_output=True,
                   encoding="utf-8", timeout=1)


@pytest.mark.parametrize("text,expected", [
    ("연봉 5000", "compensation_value"), ("기본급이 월 3,000,000입니다", "compensation_value"),
    ("월급 5000000", "compensation_value"), ("2026년 급여 지급 일정", None), ("급여일 25일", None),
    ("급여 2026년", None), ("급여 2026월", None), ("급여 2026일", None),
    ("급여 2026회", None), ("급여 2026차", None), ("급여 2026%", None),
    ("식비 5000 지원. 급여 명세서", None), ("연봉: 2026년", None),
])
def test_r11_unitless_compensation(text, expected):
    """연봉 5000 · 기본급이 월 3,000,000입니다 · 월급 5000000 차단, 2026년 급여 지급 일정 · 급여일 25일 통과."""
    assert check_model_input("", text) == expected
