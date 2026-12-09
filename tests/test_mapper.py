"""E4-02 사전 필터와 마스킹 검증. 모든 인물과 번호는 합성 값이다."""
from collection_helpers import synthetic_cutoff
from datetime import date, datetime
import hashlib
import json
import logging
from pathlib import Path
import sys

import pytest
from pydantic import ValidationError

import recon.context as context
from recon.context import CandidateItem, ContextBudget, build_context
from recon.knowledge import KnowledgeBase
from recon.mapper import Mapper, PROMPT_VERSION, load_prompt, redact, should_map
from recon.models import Case, Event, MappingResult
from recon.retriever import RetrievalQuery


@pytest.fixture
def case():
    return Case(
        case_id="synthetic-case", name="가상새봄",
        confirmed_on=date(2026, 9, 1), start_on=date(2026, 9, 14),
        career=False, laptop=True, first_office_day=date(2026, 9, 14),
        leader="가상리더", buddy="가상버디",
    )


@pytest.fixture
def event():
    return Event(
        ts=datetime(2026, 9, 1, 12), channel="chat", kind="dm",
        actor="가상총무", target="인사 담당자", text="가상새봄 신고 완료",
        ref="synthetic-chat",
    )


@pytest.mark.parametrize("text", [None, "", " \t\n", "\u3000"])
def test_empty_text_is_rejected(case, event, text):
    event.text = text
    assert should_map(event, case, ["가상총무"]) is False


@pytest.mark.parametrize("name", ["", " ", "\t\n", "\u3000"])
@pytest.mark.parametrize("kind", ["dm", "space_post", "space_reply"])
@pytest.mark.parametrize("case_author", [True, False])
def test_blank_case_name_is_always_rejected(case, event, name, kind, case_author):
    case.name = name
    event.kind = kind
    event.actor = name if case_author else "가상총무"
    event.target = "가상총무"
    event.text = f"신고 {name} 완료"
    assert should_map(event, case, ["가상총무"]) is False


@pytest.mark.parametrize("kind", ["dm", "space_post", "space_reply"])
def test_general_affairs_rejects_bare_string(case, event, kind, caplog, capsys):
    event.kind = kind
    event.actor = "가"
    with pytest.raises(TypeError) as error:
        should_map(event, case, "가상총무")
    assert event.text not in str(error.value)
    assert "가상총무" not in str(error.value)
    assert caplog.text == ""
    captured = capsys.readouterr()
    assert captured.out == captured.err == ""


def test_general_affairs_accepts_single_element_list_without_splitting(case, event):
    assert should_map(event, case, ["가상총무"]) is False
    event.actor = "가"
    assert should_map(event, case, ["가상총무"]) is False


@pytest.mark.parametrize("channel", ["gmail", "chat", "calendar", "notion", "form", "drive"])
def test_only_chat_is_allowed(case, event, channel):
    event.kind = "space_post"
    event.channel = channel
    assert should_map(event, case, ["가상총무"]) is (channel == "chat")


@pytest.mark.parametrize(("timestamp", "expected"), [
    ("2026-08-31T23:59:59", False),
    ("2026-09-01T00:00:00", True),
    ("2026-08-31T14:59:59+00:00", False),
    ("2026-08-31T15:00:00+00:00", True),
    ("2026-09-01T00:00:00+09:00", True),
    ("2026-09-01T00:00:00+10:00", False),
])
def test_confirmed_date_uses_kst(case, event, timestamp, expected):
    event.kind = "space_post"
    event.ts = datetime.fromisoformat(timestamp)
    assert should_map(event, case, ["가상총무"]) is expected


@pytest.mark.parametrize("counterpart", ["가상총무", "가상리더", "가상버디", "가상타인", "인사 담당자", "가상새봄", None])
@pytest.mark.parametrize("direction", ["actor", "target"])
@pytest.mark.parametrize("named", [True, False])
def test_dm_is_rejected_regardless_of_counterpart_and_case_name(case, event, counterpart, direction, named):
    event.actor, event.target = "인사 담당자", "인사 담당자"
    setattr(event, direction, counterpart)
    event.text = "가상새봄 신고 완료" if named else "신고 완료"
    assert should_map(event, case, ["가상총무"]) is False


@pytest.mark.parametrize("kind", ["space_post", "space_reply"])
@pytest.mark.parametrize(("actor", "text", "expected"), [
    ("가상새봄", "초대 메일을 못 받았습니다", True),
    ("가상타인", "가상새봄 초대 메일 확인", True),
    ("가상타인", "초대 메일 확인", False),
    (None, "가상새봄 초대 메일 확인", True),
    (None, "초대 메일 확인", False),
])
def test_space_requires_case_author_or_name(case, event, kind, actor, text, expected):
    event.kind, event.actor, event.text = kind, actor, text
    assert should_map(event, case, []) is expected


@pytest.mark.parametrize("kind", ["space_member_added", "reply", "", "unknown"])
def test_other_kinds_are_rejected(case, event, kind):
    event.kind = kind
    assert should_map(event, case, ["가상총무"]) is False


@pytest.mark.parametrize(("actor", "target", "expected"), [
    (None, None, False), (None, "가상타인", False),
    ("가상타인", None, False), (None, "가상리더", False),
    ("가상총무", None, False),
])
def test_absent_buddy_does_not_authorize_none(case, event, actor, target, expected):
    case.buddy = None
    event.actor, event.target = actor, target
    assert should_map(event, case, ["가상총무"]) is expected


@pytest.mark.parametrize("affairs_type", [list, tuple, set, frozenset])
@pytest.mark.parametrize("named", [True, False])
@pytest.mark.parametrize("kind", ["dm", "space_post", "space_reply"])
def test_filter_is_pure_and_silent(case, event, affairs_type, named, kind, caplog, capsys):
    general_affairs = affairs_type(["가상총무"])
    event.kind = kind
    event.text = "가상새봄 합성본문표식" if named else "합성본문표식"
    before = (event.model_dump(), case.model_dump(), general_affairs.copy()
              if hasattr(general_affairs, "copy") else general_affairs)
    expected = named and kind != "dm"
    assert should_map(event, case, general_affairs) is expected
    assert should_map(event, case, general_affairs) is expected
    assert (event.model_dump(), case.model_dump(), general_affairs) == before
    assert caplog.text == ""
    captured = capsys.readouterr()
    assert captured.out == captured.err == ""


# 소스에 연락처 패턴을 남기지 않도록 가짜 숫자를 조합한다.
PHONE_NUMBERS = [
    separator.join(parts)
    for parts in [("010", "0000", "0000"), ("011", "000", "0000"),
                  ("02", "000", "0000"), ("031", "0000", "0000"),
                  ("070", "0000", "0000"),
                  ("1500", "0000"), ("1600", "0000"), ("1800", "0000"),
                  ("1599", "0000"), ("1699", "0000"), ("1899", "0000")]
    for separator in ["-", "", " ", "."]
]
RESIDENT_NUMBERS = [
    "000000" + separator + first + "000000"
    for separator in ["-", ""] for first in "1234"
]
EMAIL_ADDRESSES = ["synthetic@example.com", "fake.test+tag" + "@" + "sub.example.org"] + [
    f"fake{special}test@example.com" for special in "!#$%&'*+/=?^_`{|}~-"
]
PRIVATE_VALUES = PHONE_NUMBERS + RESIDENT_NUMBERS + EMAIL_ADDRESSES


@pytest.mark.parametrize("value", PRIVATE_VALUES)
def test_redact_masks_whole_value(value):
    assert redact(f"앞 ({value}) 뒤") == "앞 ([가림]) 뒤"


@pytest.mark.parametrize("value", PHONE_NUMBERS + RESIDENT_NUMBERS)
@pytest.mark.parametrize("side", ["before", "after", "both"])
def test_numeric_boundaries_prevent_partial_masking(value, side):
    text = ("9" if side in {"before", "both"} else "") + value
    # 짧은 국번에 한 자리만 붙이면 유효한 긴 번호가 되므로 두 자리를 붙인다.
    text += "99" if side in {"after", "both"} else ""
    assert redact(text) == text


def test_redact_preserves_business_context():
    text = "가상새봄 2026-09-01 9/1 09:30 ON-38 3주 차 7명"
    assert redact(text) == text


def test_redact_conservatively_masks_unseparated_thirteen_digit_amount():
    amount = "100000" + "1" + "000000"
    assert redact(f"금액 {amount}원") == "금액 [가림]원"


@pytest.mark.parametrize("value", PRIVATE_VALUES + ["[가림]", "", "ON-38 3주 차"])
def test_redact_is_deterministic_and_idempotent(value):
    first = redact(value)
    assert redact(value) == first
    assert redact(first) == first


def test_redact_masks_multiple_types_together():
    text = " / ".join(PRIVATE_VALUES)
    assert redact(text) == " / ".join(["[가림]"] * len(PRIVATE_VALUES))


# E4-01: 모든 응답과 업무 문장은 합성이며 외부 SDK를 호출하지 않는다.
class FakeClient:
    model = "synthetic-model"

    def __init__(self, *responses):
        self.responses = iter(responses)
        self.calls = []

    def complete(self, system, user):
        self.calls.append((system, user))
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return response


def response(**changes):
    return json.dumps(dict(case="가상새봄", item_id="ON-01", signal="done",
                           confidence=0.9, quote="합성 준비 완료", reason="합성 이유") | changes,
                      ensure_ascii=False)


@pytest.fixture
def mapping_inputs(case, event):
    event.kind, event.actor, event.text = "space_post", case.name, "합성 준비 완료 / 긴 본문 표식"
    return dict(event=event, cases=[case],
                candidates=[CandidateItem(item_id="ON-01", name="합성 준비", owner="인사")],
                history=[], query=RetrievalQuery(item_ids=("ON-01",)),
                as_of=date(2026, 9, 1), observed_as_of=synthetic_cutoff(date(2026, 9, 1)))


def mapper_for(client, **changes):
    return Mapper(client=client, kb=KnowledgeBase(()), general_affairs=(), **changes)


def test_v2_prompt_is_synthetic_and_v1_unchanged():
    prompt = load_prompt()
    assert PROMPT_VERSION == "map_message.v2"
    assert "dm" not in prompt.lower() and "개인 메시지" not in prompt
    assert "채다온" not in prompt
    for sentence in ("신고 완료했습니다", "팀 업무 페이지가 열리지 않습니다",
                     "PC 보안 프로그램 초대 메일을 받지 못했습니다"):
        assert sentence not in prompt
    for signal in ("done", "blocker", "question", "unrelated"):
        assert f'"signal": "{signal}"' in prompt
    original = Path("prompts/map_message.v1.md").read_bytes()
    assert hashlib.sha256(original).hexdigest() == (
        "3acaf6362c274112955c805d184c5e57ef097f6786129eb1f249d56d01ecdbbc")


@pytest.mark.parametrize("change", [{"kind": "dm"}, {"actor": "다른가상인", "text": "합성"},
                                    {"channel": "gmail", "kind": "received"}])
def test_mapper_filters_without_call(mapping_inputs, change):
    client = FakeClient()
    event = mapping_inputs["event"].model_copy(update=change)
    outcome = mapper_for(client).map(**(mapping_inputs | {"event": event}))
    assert outcome.status == "filtered" and outcome.result is None
    assert outcome.attempts == 0 and client.calls == []
    assert outcome.event_ref == event.ref and outcome.model == client.model
    assert outcome.prompt_version == PROMPT_VERSION


@pytest.mark.parametrize("change", [{"candidates": []}, {"as_of": date(2026, 8, 31)},
                                    {"event": "answer"}])
def test_context_failure_does_not_call(mapping_inputs, change):
    if change.get("event") == "answer":
        change = {"event": mapping_inputs["event"].model_copy(update={"ref": "labels/current"})}
    client = FakeClient()
    outcome = mapper_for(client).map(**(mapping_inputs | change))
    assert outcome.status == "rejected" and outcome.reason_code == "context_error"
    assert outcome.result is None and outcome.attempts == 0 and not client.calls


def test_context_budget_failure(mapping_inputs):
    client = FakeClient()
    outcome = mapper_for(client, budget=ContextBudget(total=1)).map(**mapping_inputs)
    assert outcome.reason_code == "context_error" and not client.calls


@pytest.mark.parametrize("bad", ["not json", "```json\n{}\n```", "[]", "{}",
                                response(confidence=1.1), response(quote="가" * 61),
                                TimeoutError("RAW_FAILURE_BODY")])
@pytest.mark.parametrize("recover", [True, False])
def test_retry_budget(mapping_inputs, bad, recover, caplog):
    client = FakeClient(bad, response() if recover else bad)
    with caplog.at_level(logging.INFO, logger="recon.mapper"):
        outcome = mapper_for(client).map(**mapping_inputs)
    assert outcome.status == ("accepted" if recover else "rejected")
    assert outcome.attempts == len(client.calls) == 2
    assert client.calls[0] == client.calls[1]
    assert "RAW_FAILURE_BODY" not in caplog.text


@pytest.mark.parametrize(("changes", "reason"), [
    ({"item_id": "ON-02"}, "item_not_allowed"),
    ({"case": "다른가상인"}, "case_not_allowed"),
    ({"signal": "start"}, "signal_not_allowed"),
    ({"quote": "없는 합성 인용"}, "quote_not_in_input"),
    ({"quote": "합성  준비 완료"}, "quote_not_in_input"),
])
def test_semantic_rejection_never_retries(mapping_inputs, changes, reason):
    client = FakeClient(response(**changes))
    outcome = mapper_for(client).map(**mapping_inputs)
    assert outcome.status == "rejected" and outcome.reason_code == reason
    assert outcome.result is None and outcome.attempts == len(client.calls) == 1


@pytest.mark.parametrize("signal", ["done", "blocker", "question"])
@pytest.mark.parametrize(("confidence", "status"), [(0.0, "needs_review"), (0.69, "needs_review"),
                                                  (0.7, "accepted"), (1.0, "accepted")])
def test_confidence_boundary_and_no_state_mutation(mapping_inputs, signal, confidence, status):
    before = (mapping_inputs["event"].model_dump(), mapping_inputs["cases"][0].model_dump())
    client = FakeClient(response(signal=signal, confidence=confidence))
    outcome = mapper_for(client).map(**mapping_inputs)
    assert outcome.status == status and isinstance(outcome.result, MappingResult)
    assert outcome.result.signal == signal and outcome.result.confidence == confidence
    assert (mapping_inputs["event"].model_dump(), mapping_inputs["cases"][0].model_dump()) == before
    assert outcome.attempts == 1


@pytest.mark.parametrize("changes", [{"case": None}, {"item_id": None}, {"signal": "unrelated"}])
def test_null_and_unrelated_produce_no_candidate(mapping_inputs, changes):
    outcome = mapper_for(FakeClient(response(**changes))).map(**mapping_inputs)
    assert outcome.status == "rejected" and outcome.result is None
    assert outcome.reason_code == "no_candidate" and outcome.attempts == 1


def test_builder_is_only_input_and_filters_cases(mapping_inputs, monkeypatch):
    other = mapping_inputs["cases"][0].model_copy(update={"name": "다른가상인"})
    inputs = mapping_inputs | {"cases": mapping_inputs["cases"] + [other]}
    client = FakeClient(response())
    calls = []
    original = context.build_context

    def spy(**kwargs):
        calls.append(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(context, "build_context", spy)
    mapper = mapper_for(client)
    assert mapper.map(**inputs).status == "accepted"
    assert len(calls) == 1 and calls[0]["cases"] == mapping_inputs["cases"]
    assert calls[0]["output_model"] is MappingResult
    assert client.calls == [build_context(**calls[0]).render()]
    assert "다른가상인" not in client.calls[0][1]


def test_quote_and_result_privacy_and_metadata(mapping_inputs, caplog, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.delenv("RECON_LLM_MODEL", raising=False)
    sdk_before = sys.modules.get("anthropic")
    private = "synthetic@example.com"
    event = mapping_inputs["event"].model_copy(update={"text": "합성 준비 완료 " + private})
    raw = response(quote="합성 준비 완료 [가림]", reason=event.text, extra="RAW_RESPONSE_SENTINEL")
    client = FakeClient(raw)
    with caplog.at_level(logging.INFO, logger="recon.mapper"):
        outcome = mapper_for(client).map(**(mapping_inputs | {"event": event}))
    assert outcome.status == "accepted"
    assert outcome.result.quote == "합성 준비 완료 [가림]"
    assert outcome.event_ref == event.ref and outcome.model == "synthetic-model"
    assert outcome.prompt_version == "map_message.v2" and outcome.attempts == 1
    assert sys.modules.get("anthropic") is sdk_before
    for value in (event.text, private, raw, "RAW_RESPONSE_SENTINEL"):
        assert value not in outcome.model_dump_json() and value not in caplog.text
    assert private not in "".join(client.calls[0])
    assert outcome.result.quote not in caplog.text
    with pytest.raises(ValidationError):
        outcome.status = "filtered"


def test_raw_private_quote_is_rejected(mapping_inputs):
    event = mapping_inputs["event"].model_copy(update={"text": "synthetic@example.com"})
    client = FakeClient(response(quote=event.text))
    outcome = mapper_for(client).map(**(mapping_inputs | {"event": event}))
    assert outcome.reason_code == "quote_not_in_input" and outcome.result is None


def test_response_cannot_select_a_filtered_case(mapping_inputs):
    other = mapping_inputs["cases"][0].model_copy(update={"name": "다른가상인"})
    client = FakeClient(response(case=other.name))
    outcome = mapper_for(client).map(**(mapping_inputs | {
        "cases": mapping_inputs["cases"] + [other],
    }))
    assert outcome.reason_code == "case_not_allowed"
    assert outcome.result is None and outcome.attempts == 1


@pytest.mark.parametrize("bad", ["RAW_BAD_RESPONSE_SENTINEL", RuntimeError("RAW_EXCEPTION_SENTINEL")])
def test_failed_response_and_exception_are_not_logged(mapping_inputs, bad, caplog):
    client = FakeClient(bad, bad)
    with caplog.at_level(logging.INFO, logger="recon.mapper"):
        outcome = mapper_for(client).map(**mapping_inputs)
    assert outcome.status == "rejected" and outcome.attempts == 2
    for value in ("RAW_BAD_RESPONSE_SENTINEL", "RAW_EXCEPTION_SENTINEL",
                  mapping_inputs["event"].text):
        assert value not in caplog.text and value not in outcome.model_dump_json()
    assert "prompt_version=map_message.v2" in caplog.text
    assert "attempts=2" in caplog.text


@pytest.mark.parametrize("quote", ["", " ", "\t\n", "\u3000"])
@pytest.mark.parametrize("confidence", [0.69, 0.7])
def test_blank_quote_is_rejected_without_retry(mapping_inputs, quote, confidence):
    event = mapping_inputs["event"].model_copy(update={
        "text": mapping_inputs["event"].text + " \t\n\u3000",
    })
    client = FakeClient(response(quote=quote, confidence=confidence))
    outcome = mapper_for(client).map(**(mapping_inputs | {"event": event}))
    assert outcome.status == "rejected" and outcome.result is None
    assert outcome.reason_code == "quote_not_in_input"
    assert outcome.attempts == len(client.calls) == 1


@pytest.mark.parametrize("changes", [{"case": None}, {"item_id": None}, {"signal": "unrelated"}])
@pytest.mark.parametrize("quote", ["", " ", "없는 합성 인용"])
def test_no_candidate_reason_precedes_quote_validation(mapping_inputs, changes, quote):
    client = FakeClient(response(**(changes | {"quote": quote})))
    outcome = mapper_for(client).map(**mapping_inputs)
    assert outcome.status == "rejected" and outcome.result is None
    assert outcome.reason_code == "no_candidate"
    assert outcome.attempts == len(client.calls) == 1


@pytest.mark.parametrize(("changes", "reason"), [
    ({"case": None, "item_id": "ON-02"}, "item_not_allowed"),
    ({"item_id": None, "case": "다른가상인"}, "case_not_allowed"),
    ({"case": None, "signal": "start"}, "signal_not_allowed"),
])
def test_invalid_candidate_fields_precede_no_candidate(mapping_inputs, changes, reason):
    client = FakeClient(response(**(changes | {"quote": ""})))
    outcome = mapper_for(client).map(**mapping_inputs)
    assert outcome.status == "rejected" and outcome.result is None
    assert outcome.reason_code == reason
    assert outcome.attempts == len(client.calls) == 1


@pytest.mark.parametrize(("quote", "status"), [
    ("합성 제목 완료", "accepted"),
    ("합성 준비 완료", "accepted"),
    ("없는 합성 인용", "rejected"),
    ("완료합성 준비", "rejected"),
    ("완료 합성 준비", "rejected"),
    ("완료\n합성 준비", "rejected"),
    ("", "rejected"),
    (" \t\n", "rejected"),
])
def test_r2_quote_matches_each_s5_field_separately(mapping_inputs, quote, status):
    event = mapping_inputs["event"].model_copy(update={"title": "합성 제목 완료"})
    client = FakeClient(response(quote=quote))
    outcome = mapper_for(client).map(**(mapping_inputs | {"event": event}))
    assert outcome.status == status
    assert outcome.attempts == len(client.calls) == 1
    if status == "accepted":
        assert outcome.result.quote == quote
    else:
        assert outcome.reason_code == "quote_not_in_input" and outcome.result is None


@pytest.mark.parametrize("text", [None, ""])
@pytest.mark.parametrize(("quote", "status"), [
    ("S5 합성 제목 완료", "accepted"),
    ("합성 준비 완료", "rejected"),
])
def test_r2_title_only_s5_is_quote_source(mapping_inputs, monkeypatch, text, quote, status):
    original = context.build_context

    def title_only_context(**kwargs):
        event = kwargs["event"].model_copy(update={"title": "S5 합성 제목 완료", "text": text})
        return original(**(kwargs | {"event": event}))

    monkeypatch.setattr(context, "build_context", title_only_context)
    client = FakeClient(response(quote=quote))
    outcome = mapper_for(client).map(**mapping_inputs)
    assert outcome.status == status
    assert outcome.attempts == len(client.calls) == 1
    assert "S5 합성 제목 완료" in client.calls[0][1]
    if status == "accepted":
        assert outcome.result.quote == quote
    else:
        assert outcome.reason_code == "quote_not_in_input" and outcome.result is None


@pytest.mark.parametrize("field", ["title", "text"])
@pytest.mark.parametrize("use_redacted", [True, False])
def test_r2_quote_uses_redacted_s5_values(mapping_inputs, field, use_redacted):
    private = "synthetic@example.com"
    value = "합성 연락 " + private
    event = mapping_inputs["event"].model_copy(update={field: value})
    quote = redact(value) if use_redacted else value
    client = FakeClient(response(quote=quote))
    outcome = mapper_for(client).map(**(mapping_inputs | {"event": event}))
    assert outcome.attempts == len(client.calls) == 1
    assert private not in "".join(client.calls[0])
    assert private not in outcome.model_dump_json()
    if use_redacted:
        assert outcome.status == "accepted" and outcome.result.quote == quote
    else:
        assert outcome.status == "rejected" and outcome.result is None
        assert outcome.reason_code == "quote_not_in_input"


def test_anthropic_adapter_request_budget_without_network(monkeypatch):
    from types import ModuleType, SimpleNamespace

    from recon.mapper import AnthropicClient

    initialized, requests = [], []
    exited = []

    def create(**kwargs):
        requests.append(kwargs)
        return SimpleNamespace(content=[
            SimpleNamespace(type="thinking"),
            SimpleNamespace(type="text", text='{"synthetic":'),
            SimpleNamespace(type="text", text='true}'),
        ])

    class FakeAnthropic:
        def __init__(self, **kwargs):
            initialized.append(kwargs)
            self.messages = SimpleNamespace(create=create)

        def __enter__(self):
            return self

        def __exit__(self, *args):
            exited.append(True)

    module = ModuleType("anthropic")
    module.Anthropic = FakeAnthropic
    monkeypatch.setitem(sys.modules, "anthropic", module)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "synthetic-test-key")
    client = AnthropicClient(model="synthetic-test-model")
    assert client.complete("synthetic-system", "synthetic-user") == '{"synthetic":true}'
    assert initialized == [{"api_key": "synthetic-test-key", "max_retries": 0}]
    assert requests == [{
        "model": "synthetic-test-model", "max_tokens": 2048,
        "output_config": {"effort": "low"}, "system": "synthetic-system",
        "messages": [{"role": "user", "content": "synthetic-user"}],
    }]
    assert exited == [True]


@pytest.mark.parametrize("case_null,item_null,signal,cause", [
    (True, True, "done", "case_and_item_null"),
    (True, True, "unrelated", "case_and_item_null"),
    (False, True, "done", "item_null"),
    (False, True, "unrelated", "item_null"),
    (True, False, "done", "case_null"),
    (True, False, "unrelated", "case_null"),
    (False, False, "unrelated", "unrelated"),
])
@pytest.mark.parametrize("retry", [False, True])
def test_no_candidate_cause_priority_and_privacy(
        mapping_inputs, caplog, case_null, item_null, signal, cause, retry):
    raw = response(case=None if case_null else "가상새봄",
                   item_id=None if item_null else "ON-01", signal=signal,
                   quote="PRIVATE_QUOTE_SENTINEL", reason="PRIVATE_REASON_SENTINEL")
    client = FakeClient(*(["invalid json"] if retry else []), raw)
    with caplog.at_level(logging.INFO, logger="recon.mapper"):
        outcome = mapper_for(client).map(**mapping_inputs)
    assert (outcome.status, outcome.reason_code, outcome.result) == ("rejected", "no_candidate", None)
    assert outcome.no_candidate_cause == cause
    assert outcome.attempts == len(client.calls) == 1 + int(retry)
    assert f"no_candidate_cause={cause}" in caplog.text
    for marker in ("PRIVATE_QUOTE_SENTINEL", "PRIVATE_REASON_SENTINEL"):
        assert marker not in caplog.text + outcome.model_dump_json()


@pytest.mark.parametrize("path,changes,status,reason,attempts", [
    ("normal", {}, "accepted", None, 1),
    ("normal", {"confidence": 0.1}, "needs_review", None, 1),
    ("normal", {"item_id": "ON-02", "case": None}, "rejected", "item_not_allowed", 1),
    ("normal", {"case": "다른가상인", "item_id": None}, "rejected", "case_not_allowed", 1),
    ("normal", {"signal": "invalid"}, "rejected", "signal_not_allowed", 1),
    ("normal", {"quote": "없는 합성 인용"}, "rejected", "quote_not_in_input", 1),
    ("filtered", {}, "filtered", "source_not_allowed", 0),
    ("context", {}, "rejected", "context_error", 0),
    ("client", {}, "rejected", "client_error", 2),
    ("invalid", {}, "rejected", "invalid_response", 2),
])
def test_other_outcomes_have_no_candidate_cause(
        mapping_inputs, path, changes, status, reason, attempts):
    options = dict(mapping_inputs)
    if path == "filtered":
        options["event"] = options["event"].model_copy(update={"kind": "dm"})
    elif path == "context":
        options["candidates"] = []
    raw = (RuntimeError("PRIVATE_FAILURE") if path == "client" else
           "invalid json" if path == "invalid" else response(**changes))
    client = FakeClient(raw, raw)
    outcome = mapper_for(client).map(**options)
    assert (outcome.status, outcome.reason_code, outcome.attempts) == (status, reason, attempts)
    assert outcome.no_candidate_cause is None
    assert len(client.calls) == attempts
    assert (outcome.result is not None) == (status in {"accepted", "needs_review"})


def test_no_candidate_cause_rejects_free_text():
    from recon.mapper import MappingOutcome

    with pytest.raises(ValidationError):
        MappingOutcome(status="rejected", reason_code="no_candidate", event_ref="synthetic",
                       model="fake", attempts=1, no_candidate_cause="PRIVATE_FREE_TEXT")
