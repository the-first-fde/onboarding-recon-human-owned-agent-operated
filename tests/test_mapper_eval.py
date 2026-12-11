"""E4-03/04: 합성 fixture와 가짜 클라이언트로만 평가한다."""
from collection_helpers import synthetic_cutoff

from collection_helpers import SuccessfulCollection
import inspect
import json
import logging
from datetime import datetime, timedelta
from pathlib import Path

import pytest
import yaml

from eval import mapper_eval as ev
from recon import context
from eval.item_ids import DATAPACK_ITEM_IDS
from recon.knowledge import CHECKLIST_DOC_ID, KnowledgeBase, KnowledgeDoc
from recon.mapper import Mapper, should_map
from recon.models import Event


class Client:
    model = "synthetic-test"

    def __init__(self, **changes):
        self.changes = changes
        self.calls = []

    def complete(self, system, user):
        self.calls.append((system, user))
        return json.dumps(dict(case="가상새봄", item_id="ON-24", signal="blocker",
                               confidence=0.9, quote="합성 인용", reason="RAW_SENTINEL",
                               extra="RAW_SENTINEL") | self.changes, ensure_ascii=False)


def template_kb():
    """기존 검증용 합성 양식: 모든 테스트 항목이 활성인 첫 판."""
    return KnowledgeBase((KnowledgeDoc(observed_at="2000-01-01T00:00:00+09:00",
        id=CHECKLIST_DOC_ID, kind="template", title="합성 양식", source="synthetic:template",
        version="v3", effective_from="2026-08-01", item_ids=tuple(sorted(DATAPACK_ITEM_IDS)),
        access_scope="code_only", body="합성 양식 항목 목록", path=Path("synthetic-template.md"), observed_basis='manifest', observed_precision='second', observed_kind='observed'),))


@pytest.fixture
def inputs():
    case = ev.SYNTHETIC_CASES[0]
    event = Event(ts="2026-09-02T12:00:00+09:00", channel="chat", kind="space_post",
                  actor=case.name, text="합성 인용 BODY_SENTINEL", title="TITLE_SENTINEL",
                  ref="synthetic:current")
    rules = dict(version=1, template="v3.2", roles={}, items=[
        dict(id="ON-24", title="합성 항목", owner="인사", evidence=[
            dict(role="blocker", channel="chat", kind="space_post", llm_signal="blocker")]),
        dict(id="ON-38", title="합성 코드 항목", owner="인사", evidence=[
            dict(role="done", channel="gmail", kind="received")]),
    ])
    return case, event, rules, template_kb()


@pytest.fixture
def cli_root(tmp_path, monkeypatch):
    monkeypatch.setattr(ev, "ROOT", tmp_path)
    (tmp_path / "data").mkdir()
    (tmp_path / "out").mkdir()
    return tmp_path


def evaluate(inputs, client=None, events=None):
    case, event, rules, kb = inputs
    client = client or Client()
    mapper = Mapper(client, kb, ())
    return ev.evaluate_event(mapper, event, case=case, rules=rules,
                             events=events or [event]), client


def test_rule_candidates_and_no_call(inputs):
    case, event, rules, kb = inputs
    candidates = ev.candidates_for(event, case, rules, [event], event.ts, kb=kb)
    assert [c.item_id for c in candidates] == ["ON-24"]
    row, client = evaluate(inputs)
    assert row.status == "accepted" and len(client.calls) == 1
    assert row.candidate_ids == ("ON-24",)
    rules["items"] = rules["items"][1:]
    row, client = evaluate(inputs)
    assert row.status == "no_rule_candidate" and row.attempts == 0 and not client.calls


def test_dm_full_candidates_and_no_call(inputs):
    case, event, rules, kb = inputs
    dm = event.model_copy(update={"kind": "dm"})
    client = Client()
    row = ev.evaluate_dm(Mapper(client, kb, ()), dm, case=case, rules=rules)
    assert row.status == "filtered" and set(row.candidate_ids) == {"ON-24", "ON-38"}
    summary = ev.score([row], {})
    assert summary.dm_llm_calls == 0 and summary.on38_seen == 0
    assert summary.false_positives == 0 and not client.calls


@pytest.mark.parametrize("change", [{"item_id": "ON-38"}, {"item_id": "ON-56"},
                                    {"case": "가상여름"}])
def test_invalid_outputs_never_adopted(inputs, change):
    row, _ = evaluate(inputs, Client(**change))
    summary = ev.score([row], {})
    assert row.status == "rejected" and row.item_id is None
    assert summary.false_positives == summary.on38_seen == 0


def test_score_matches_misses_and_review_false_positives(inputs):
    row, _ = evaluate(inputs)
    extra = row.model_copy(update={"event_ref": "synthetic:extra", "status": "needs_review"})
    wrong = row.model_copy(update={"event_ref": "synthetic:wrong", "signal": "done"})
    summary = ev.score([row, extra, wrong], {
        row.event_ref: ("ON-24", "blocker"), "synthetic:missing": ("ON-31", "blocker"),
        wrong.event_ref: ("ON-24", "blocker")})
    assert (summary.matched, summary.missed, summary.false_positives) == (1, 2, 2)
    assert summary.total_llm_calls == 3
    assert ev.score([row.model_copy(update={"candidate_ids": ("ON-38",)})], {}).on38_seen == 1


def test_context_temporal_case_and_answer_isolation(inputs, monkeypatch):
    case, event, rules, kb = inputs
    seen = []
    original = context.build_context

    def spy(**kwargs):
        seen.append(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(context, "build_context", spy)
    prior = event.model_copy(update={"ts": event.ts - timedelta(hours=1), "ref": "prior"})
    future = event.model_copy(update={"ts": event.ts + timedelta(minutes=1), "ref": "future"})
    other = prior.model_copy(update={"actor": "가상여름", "ref": "other", "text": "다른 합성"})
    answer = prior.model_copy(update={"ref": "labels/answer", "source": "ground_truth"})
    dm = prior.model_copy(update={"kind": "dm", "ref": "dm"})
    row, _ = evaluate(inputs, events=[event, prior, future, other, answer, dm])
    assert row.status == "accepted"
    assert seen[0]["history"] == [prior]
    assert seen[0]["as_of"] == event.ts.date()
    assert seen[0]["query"].item_ids == ("ON-24",)
    assert seen[0]["cases"] == [case]
    assert "ground_truth" not in repr(seen) and "labels/answer" not in repr(seen)


def test_live_gate(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(ValueError):
        ev.make_client("live", allow_live=False)
    with pytest.raises(ValueError):
        ev.make_client("live", allow_live=True)
    assert ev.make_client("fake", allow_live=False).model
    # 가짜 키로 생성만 검증한다. complete는 절대 부르지 않는다.
    monkeypatch.setenv("ANTHROPIC_API_KEY", "synthetic-key")
    with pytest.raises(ValueError):
        ev.make_client("live", allow_live=False)
    assert ev.make_client("live", allow_live=True).model


class Collector(SuccessfulCollection):
    def __init__(self, case, event):
        self.case, self.event = case, event

    def cases(self, as_of):
        return [self.case]

    def events(self, case, since, until):
        return [self.event]


def test_run_and_cli_output_privacy_metadata_and_scoring_order(inputs, cli_root, monkeypatch, caplog):
    case, event, rules, kb = inputs
    client = Client()
    expected = cli_root / "data/expected.json"
    expected.write_text("NOT_JSON_UNTIL_MAPPING_FINISHES", encoding="utf-8")
    monkeypatch.setattr(ev, "load_inputs", lambda **kwargs: (Collector(case, event), rules, kb, []))
    monkeypatch.setattr(ev, "make_client", lambda *a, **k: client)
    original = ev.run_eval

    def run(*args, **kwargs):
        # 기대값 경로조차 실행기에 전달되지 않는다.
        assert not any("expect" in name for name in inspect.signature(original).parameters)
        result = original(*args, **kwargs)
        expected.write_text(json.dumps({event.ref: {"item_id": "ON-24", "signal": "blocker"}}), encoding="utf-8")
        return result

    monkeypatch.setattr(ev, "run_eval", run)
    with caplog.at_level(logging.INFO):
        assert ev.main(["--expect", str(expected), "--out", str(cli_root / "out")]) == 0
        assert ev.main(["--expect", str(expected), "--out", str(cli_root / "out")]) == 0
        assert ev.main(["--live", "--expect", str(expected), "--out", str(cli_root / "out")]) == 0
    fake_dirs = list((cli_root / "out/fake").iterdir())
    assert len(fake_dirs) == 2 and len(list((cli_root / "out/live").iterdir())) == 1
    summary = json.loads((fake_dirs[0] / "summary.json").read_text(encoding="utf-8"))
    assert summary["matched"] == 1 and summary["mode"] == "fake"
    for key in ("model", "prompt_version", "rules_version", "knowledge_version", "generated_at"):
        assert summary[key]
    assert "기능 검증" in (fake_dirs[0] / "summary.md").read_text(encoding="utf-8")
    files = "".join(p.read_text(encoding="utf-8") for p in (cli_root / "out").glob("*/*/*"))
    for marker in ("BODY_SENTINEL", "TITLE_SENTINEL", "RAW_SENTINEL"):
        assert marker not in files and marker not in caplog.text
    assert "합성 인용" in files


def test_cli_missing_key_and_inputs(monkeypatch, capsys):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    monkeypatch.setattr(ev, "load_inputs", lambda **kwargs: pytest.fail("live gate must run first"))
    assert ev.main(["--live"]) == 1
    monkeypatch.setattr(ev, "load_inputs", lambda **kwargs: (_ for _ in ()).throw(FileNotFoundError()))
    assert ev.main([]) == 1
    assert "input_unavailable" in capsys.readouterr().err


def test_synthetic_set_and_fake_client(inputs, repository_rules):
    assert 0 < len(ev.SYNTHETIC_EVENTS) <= 6
    assert any("가상여름" in (e.text or "") for e in ev.SYNTHETIC_EVENTS)
    assert any("ON-56" in (e.text or "") for e in ev.SYNTHETIC_EVENTS)
    case, event, rules, kb = inputs
    registry = ev.CandidateRegistry()
    client = ev.make_client("fake", allow_live=False, signal_lookup=registry.lookup)
    rows = ev.run_eval(Mapper(client, kb, ()), Collector(case, event), repository_rules, [], True, candidate_registry=registry)
    summary = ev.score(rows, {})
    synthetic = [r for r in rows if r.dataset == "synthetic"]
    assert len(synthetic) == len(ev.SYNTHETIC_EVENTS)
    assert all(row.candidate_ids and row.attempts == 1 for row in synthetic)
    assert ev.score(synthetic, {}).false_positives == 0
    assert summary.on38_seen == 0


def test_fake_uses_rule_signal_and_ambiguous_candidates_are_not_guessed(inputs):
    case, event, rules, kb = inputs
    rules["items"][0]["evidence"][0]["llm_signal"] = "done"
    registry = ev.CandidateRegistry()
    client = ev.make_client("fake", allow_live=False, signal_lookup=registry.lookup)
    rows = ev.run_eval(Mapper(client, kb, ()), Collector(case, event), rules, [], False, candidate_registry=registry)
    assert rows[0].status == "accepted" and rows[0].signal == "done", rows[0]
    rules["items"].append(dict(id="ON-31", title="다른 합성 후보", owner="인사",
                               evidence=rules["items"][0]["evidence"]))
    rows = ev.run_eval(Mapper(client, kb, ()), Collector(case, event), rules, [], False, candidate_registry=registry)
    assert rows[0].status == "rejected" and rows[0].reason_code == "no_candidate"


def test_code_only_and_future_knowledge_stay_out_of_context(inputs, monkeypatch, tmp_path):
    from recon.knowledge import KnowledgeDoc

    case, event, rules, _ = inputs
    base = dict(observed_at="2000-01-01T00:00:00+09:00", id="synthetic-policy", kind="policy", title="합성 지식", source="synthetic:policy",
                version="v1", effective_from="2026-08-01", item_ids=("ON-24",),
                access_scope="code_only", body="CODE_ONLY_SENTINEL", path=tmp_path / "policy.md", observed_basis='manifest', observed_precision='second', observed_kind='observed')
    code = KnowledgeDoc(**base)
    future = KnowledgeDoc(**(base | {"id": "synthetic-future", "access_scope": "llm_allowed",
                                    "effective_from": "2026-09-03", "body": "FUTURE_SENTINEL"}))
    kb = KnowledgeBase((*template_kb().docs, code, future))
    client = Client()
    row, _ = evaluate((case, event, rules, kb), client)
    assert row.status == "accepted"
    for marker in (code.body, future.body):
        assert marker not in repr(client.calls)


@pytest.fixture
def repository_rules():
    path = Path(__file__).resolve().parents[1] / "rules/evidence_rules.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize("event", ev.SYNTHETIC_EVENTS, ids=lambda e: e.ref)
def test_synthetic_events_reach_mapper_with_repository_rules(repository_rules, event):
    case = ev.SYNTHETIC_CASES[0]
    assert event.actor == case.name
    assert event.kind == "space_post" and "온보딩" in (event.target or "")
    assert should_map(event, case, ())
    candidates = ev.candidates_for(event, case, repository_rules, ev.SYNTHETIC_EVENTS, event.ts, kb=template_kb())
    assert len(candidates) >= 1
    assert not {"ON-38", "ON-56"}.intersection(c.item_id for c in candidates)


def test_synthetic_no_adoption_is_scored_after_client_calls(repository_rules):
    case = ev.SYNTHETIC_CASES[0]
    kb = template_kb()
    client = Client(case=None, item_id=None, signal="unrelated", quote="")
    mapper = Mapper(client, kb, ())
    rows = [ev.evaluate_event(mapper, event, case=case, rules=repository_rules,
                              events=ev.SYNTHETIC_EVENTS)
            for event in ev.SYNTHETIC_EVENTS]
    assert len(client.calls) == len(ev.SYNTHETIC_EVENTS)
    assert all(row.status == "rejected" and row.reason_code == "no_candidate" for row in rows)
    assert ev.score(rows, {}).false_positives == 0
    # 모든 합성 이벤트의 기대값은 채택 없음이다. 채택·확인 필요는 전부 오탐으로 센다.
    for status in ("accepted", "needs_review"):
        adopted = [row.model_copy(update={"status": status, "item_id": "ON-24", "signal": "blocker"})
                   for row in rows]
        assert ev.score(adopted, {}).false_positives == len(rows)


@pytest.mark.parametrize("failure", ["invalid", "removed", "score", "score_runtime"])
def test_rows_survive_scoring_failure(inputs, cli_root, monkeypatch, failure, capsys):
    case, event, rules, kb = inputs
    expected = cli_root / "data/expected.json"
    expected.write_text("invalid", encoding="utf-8")
    client = Client()
    monkeypatch.setattr(ev, "make_client", lambda *a, **k: client)
    monkeypatch.setattr(ev, "load_inputs", lambda **kwargs: (Collector(case, event), rules, kb, []))
    original = ev.run_eval

    def run(*args, **kwargs):
        rows = original(*args, **kwargs)
        if failure == "removed":
            expected.unlink()
        elif failure.startswith("score"):
            expected.write_text("{}", encoding="utf-8")
        return rows

    def bad_score(*args, **kwargs):
        assert list((cli_root / "out").glob("live/*/rows.jsonl"))
        error = RuntimeError if failure == "score_runtime" else ValueError
        raise error("SCORING_PRIVATE_SENTINEL")

    monkeypatch.setattr(ev, "run_eval", run)
    if failure.startswith("score"):
        monkeypatch.setattr(ev, "score", bad_score)
    assert ev.main(["--live", "--expect", str(expected), "--out", str(cli_root / "out")]) == 1
    paths = list((cli_root / "out").glob("live/*/rows.jsonl"))
    assert len(client.calls) == 1 and len(paths) == 1
    row = json.loads(paths[0].read_text(encoding="utf-8"))
    assert row["event_ref"] == event.ref and row["status"] == "accepted"
    assert not list((cli_root / "out").glob("live/*/summary.json"))
    captured = capsys.readouterr()
    assert "scoring_failed" in captured.err
    assert "SCORING_PRIVATE_SENTINEL" not in captured.out + captured.err


def test_missing_expect_and_bad_metadata_prevent_calls(inputs, cli_root, monkeypatch):
    case, event, rules, kb = inputs
    client = Client()
    monkeypatch.setattr(ev, "make_client", lambda *a, **k: client)
    monkeypatch.setattr(ev, "load_inputs", lambda **kwargs: (Collector(case, event), rules, kb, []))
    assert ev.main(["--live", "--expect", str(cli_root / "data/missing"), "--out", str(cli_root / "out")]) == 1
    assert not client.calls
    for version_function in ("_rules_version", "_knowledge_version"):
        with monkeypatch.context() as patch:
            patch.setattr(ev, version_function, lambda *a: (_ for _ in ()).throw(ValueError("PRIVATE_METADATA")))
            assert ev.main(["--live", "--out", str(cli_root / "out")]) == 1
            assert not client.calls


@pytest.mark.parametrize("limit", [0, 1, 2])
def test_budget_limits_actual_calls_including_retries(inputs, limit):
    case, event, rules, kb = inputs

    class Broken(Client):
        def complete(self, system, user):
            self.calls.append((system, user))
            raise RuntimeError("PRIVATE_CLIENT_ERROR")

    client = Broken()
    meter = ev.MeteredClient(client, max_calls=limit)
    mapper = Mapper(meter, kb, ())
    first = ev.evaluate_event(mapper, event, case=case, rules=rules, events=[event])
    second = ev.evaluate_event(mapper, event, case=case, rules=rules, events=[event])
    dm = ev.evaluate_dm(mapper, event.model_copy(update={"kind": "dm"}), case=case, rules=rules)
    assert len(client.calls) == meter.total_calls == limit
    assert second.status == "rejected" and second.reason_code == "call_budget_exceeded"
    assert first.reason_code == ("client_error" if limit == 2 else "call_budget_exceeded")
    assert dm.status == "filtered" and dm.llm_calls == 0
    summary = ev.score([first, second, dm], {})
    assert summary.total_llm_calls == limit and summary.dm_llm_calls == 0
    assert summary.dataset_llm_calls.get("datapack", 0) == limit
    # Mapper attempts는 차단된 래퍼 호출도 포함하지만 실제 호출 수에는 더하지 않는다.
    assert sum(r.attempts for r in (first, second, dm)) > limit


def test_cli_max_calls_applies_across_datasets(inputs, cli_root, monkeypatch):
    case, event, rules, kb = inputs
    client = Client()
    monkeypatch.setattr(ev, "make_client", lambda *a, **k: client)
    monkeypatch.setattr(ev, "load_inputs", lambda **kwargs: (Collector(case, event), rules, kb, []))
    assert ev.main(["--live", "--synthetic", "--max-calls", "1", "--out", str(cli_root / "out")]) == 0
    summary = json.loads(next((cli_root / "out").glob("live/*/summary.json")).read_text(encoding="utf-8"))
    rows = [json.loads(line) for line in next((cli_root / "out").glob("live/*/rows.jsonl")).read_text(encoding="utf-8").splitlines()]
    assert len(client.calls) == summary["total_llm_calls"] == 1
    assert summary["dataset_llm_calls"] == {"datapack": 1}
    assert all(r["reason_code"] == "call_budget_exceeded" for r in rows if r["dataset"] == "synthetic")


def test_case_hint_filters_candidate_signals_and_history(inputs, monkeypatch):
    case, event, rules, kb = inputs
    wrong = event.model_copy(update={"case_hint": "가상여름"})
    selection = ev.candidates_for(wrong, case, rules, [wrong], wrong.ts, kb=kb)
    assert not selection and not selection.signals
    row, client = evaluate((case, wrong, rules, kb))
    assert row.status == "no_rule_candidate" and not client.calls
    same = event.model_copy(update={"case_hint": case.name})
    selection = ev.candidates_for(same, case, rules, [same, wrong], same.ts, kb=kb)
    assert [c.item_id for c in selection] == ["ON-24"]
    assert selection.signals == {"ON-24": frozenset({"blocker"})}
    prior = wrong.model_copy(update={"ts": event.ts - timedelta(hours=1), "ref": "wrong-case"})
    seen = []
    original = context.build_context

    def spy(**kwargs):
        seen.append(kwargs)
        return original(**kwargs)

    monkeypatch.setattr(context, "build_context", spy)
    row, _ = evaluate((case, same, rules, kb), events=[same, prior])
    assert row.status == "accepted" and seen[0]["history"] == []


def test_measured_calls_do_not_trust_reported_attempts(inputs, monkeypatch):
    from recon.mapper import MappingOutcome

    case, event, rules, kb = inputs
    client = Client()

    def inaccurate_map(self, event, **kwargs):
        self.client.complete("synthetic", "synthetic")
        return MappingOutcome(status="filtered", event_ref=event.ref, model=self.client.model,
                              attempts=0, reason_code="not_mappable")

    monkeypatch.setattr(Mapper, "map", inaccurate_map)
    dm = ev.evaluate_dm(Mapper(client, kb, ()), event.model_copy(update={"kind": "dm"}),
                        case=case, rules=rules)
    summary = ev.score([dm], {})
    assert dm.attempts == 0 and dm.llm_calls == len(client.calls) == 1
    assert summary.total_llm_calls == summary.dm_llm_calls == 1
    assert summary.dataset_llm_calls == {"blocked_dm": 1}


def test_default_live_budget_and_negative_option(inputs, cli_root, monkeypatch):
    case, event, rules, kb = inputs
    client = Client()

    class ManyEvents(Collector):
        def events(self, case, since, until):
            return [event.model_copy(update={"ref": f"synthetic:batch-{i}"}) for i in range(25)]

    monkeypatch.setattr(ev, "make_client", lambda *a, **k: client)
    monkeypatch.setattr(ev, "load_inputs", lambda **kwargs: (ManyEvents(case, event), rules, kb, []))
    assert ev.main(["--live", "--max-calls", "-1", "--out", str(cli_root / "out")]) == 1
    assert not client.calls
    assert ev.main(["--live", "--out", str(cli_root / "out")]) == 0
    rows = [json.loads(line) for line in next((cli_root / "out").glob("live/*/rows.jsonl")).read_text(encoding="utf-8").splitlines()]
    assert len(client.calls) == 20
    assert sum(r["reason_code"] == "call_budget_exceeded" for r in rows) == 5
    summary = json.loads(next((cli_root / "out").glob("live/*/summary.json")).read_text(encoding="utf-8"))
    assert summary["total_llm_calls"] == summary["dataset_llm_calls"]["datapack"] == 20


def test_fake_signal_lookup_uses_single_filtered_evaluation(inputs, monkeypatch):
    case, event, rules, kb = inputs
    event = event.model_copy(update={"text": "합성 인용 허용"})
    poison = event.model_copy(update={"text": "다른 케이스", "case_hint": "가상여름"})
    rules["items"][0]["evidence"] = [
        dict(role="blocker", channel="chat", kind="space_post", text_contains=["허용"], llm_signal="blocker"),
        dict(role="done", channel="chat", kind="space_post", text_contains=["다른"], llm_signal="done")]
    seen = []
    from recon import pipeline
    original = pipeline.evaluate_rule

    def spy(rule, roles, selected_case, events, as_of):
        seen.append(tuple(events))
        return original(rule, roles, selected_case, events, as_of)

    monkeypatch.setattr(pipeline, "evaluate_rule", spy)
    registry = ev.CandidateRegistry()
    client = ev.make_client("fake", allow_live=False, signal_lookup=registry.lookup)
    row = ev.evaluate_event(Mapper(client, kb, ()), event, case=case, rules=rules,
                            events=[event, poison], candidate_registry=registry)
    assert row.status == "accepted" and row.signal == "blocker" and row.llm_calls == 1
    assert len(seen) == len(rules["items"]) and all(pool == (event,) for pool in seen)
    assert registry.lookup(event.ref, case.name, "ON-24") == frozenset({"blocker"})


def versioned_template_kb():
    from recon.knowledge import CHECKLIST_DOC_ID, KnowledgeDoc

    base = dict(observed_at="2000-01-01T00:00:00+09:00", id=CHECKLIST_DOC_ID, kind="template", title="합성 양식", source="synthetic:template",
                access_scope="code_only", body="합성 양식 항목 목록", path=Path("synthetic-template.md"), observed_basis='manifest', observed_precision='second', observed_kind='observed')
    return KnowledgeBase((
        KnowledgeDoc(**base, version="v3", effective_from="2026-08-01", effective_to="2026-09-03",
                     item_ids=("ON-24",)),
        KnowledgeDoc(**base, version="v3.1", effective_from="2026-09-03",
                     item_ids=("ON-24", "ON-31")),
    ))


@pytest.mark.parametrize(("timestamp", "active"), [
    ("2026-09-02T23:59:59+09:00", False),
    ("2026-09-02T14:59:59+00:00", False),
    ("2026-09-02T15:00:00+00:00", True),
    ("2026-09-03T00:00:00+09:00", True),
])
def test_candidates_follow_event_kst_template_version(inputs, timestamp, active):
    case, event, rules, _ = inputs
    case = case.model_copy(update={"template_history": [
        {"from": "2026-08-01", "version": "v3"},
        {"from": "2026-09-03", "version": "v3.1"}]})
    event = event.model_copy(update={"ts": datetime.fromisoformat(timestamp)})
    rules["items"] = [dict(rules["items"][0], id="ON-31")]
    kb = versioned_template_kb()
    candidates = ev.candidates_for(event, case, rules, [event], event.ts, kb=kb)
    assert [c.item_id for c in candidates] == (["ON-31"] if active else [])
    assert dict(candidates.signals) == ({"ON-31": frozenset({"blocker"})} if active else {})
    client = Client(item_id="ON-31")
    row = ev.evaluate_event(Mapper(client, kb, ()), event, case=case, rules=rules, events=[event])
    assert row.candidate_ids == (("ON-31",) if active else ())
    assert row.status == ("accepted" if active else "no_rule_candidate")
    assert row.llm_calls == len(client.calls) == int(active)
    if active:
        assert "ON-31" in client.calls[0][1]


def test_future_item_never_reaches_context_or_fake_lookup(inputs):
    case, event, rules, _ = inputs
    case = case.model_copy(update={"template_history": [
        {"from": "2026-08-01", "version": "v3"},
        {"from": "2026-09-03", "version": "v3.1"}]})
    rules["items"].append(dict(rules["items"][0], id="ON-31"))
    registry = ev.CandidateRegistry()
    client = ev.make_client("fake", allow_live=False, signal_lookup=registry.lookup)
    kb = versioned_template_kb()
    row = ev.evaluate_event(Mapper(client, kb, ()), event, case=case, rules=rules,
                            events=[event], candidate_registry=registry)
    assert row.candidate_ids == ("ON-24",) and row.status == "accepted"
    assert registry.lookup(event.ref, case.name, "ON-31") == frozenset()


@pytest.mark.parametrize("option", ["--out", "--expect"])
@pytest.mark.parametrize("escape", ["absolute", "prefix", "parent", "symlink", "root_symlink", "loop"])
def test_cli_rejects_paths_outside_root_before_side_effects(
        cli_root, monkeypatch, capsys, option, escape, symlink_or_skip):
    boundary = cli_root / ("out" if option == "--out" else "data")
    outside = cli_root / "PRIVATE_PATH_SENTINEL"
    outside.mkdir()
    if escape == "absolute":
        target = outside / "result"
    elif escape == "prefix":
        target = cli_root / (boundary.name + "-other") / "result"
    elif escape == "parent":
        target = boundary / ".." / outside.name / "result"
    elif escape == "symlink":
        symlink_or_skip(boundary / "link", outside, target_is_directory=True)
        target = boundary / "link/result"
    elif escape == "root_symlink":
        boundary.rmdir()
        symlink_or_skip(boundary, outside, target_is_directory=True)
        target = boundary / "result"
    else:
        target = boundary / "loop"
        symlink_or_skip(target, target)

    def forbidden(*args, **kwargs):
        pytest.fail("invalid path must stop before clients, input reads, or writes")

    monkeypatch.setattr(ev, "make_client", forbidden)
    monkeypatch.setattr(ev, "load_inputs", forbidden)
    monkeypatch.setattr(ev, "_run_folder", forbidden)
    monkeypatch.setattr(Path, "mkdir", forbidden)
    monkeypatch.setattr(Path, "write_text", forbidden)
    monkeypatch.setattr(Path, "read_text", forbidden)
    assert ev.main(["--live", option, str(target)]) == 1
    captured = capsys.readouterr()
    assert captured.err == "invalid_path\n" and captured.out == ""


@pytest.mark.parametrize("location", ["out", "expect", "fake", "live"])
def test_cli_rejects_unresolved_loop_on_python313(
        cli_root, monkeypatch, capsys, location, symlink_or_skip):
    if location == "expect":
        loop = cli_root / "data/loop"
        args = ["--expect", str(loop)]
    elif location == "out":
        loop = cli_root / "out/loop"
        args = ["--out", str(loop)]
    else:
        loop = cli_root / "out" / location
        args = ["--out", str(cli_root / "out")]
        if location == "live":
            args.append("--live")
    symlink_or_skip(loop, loop)
    original_resolve = Path.resolve
    original_is_symlink = Path.is_symlink
    checked = []

    def resolve(path, *args, **kwargs):
        # Python 3.13 non-strict resolve returns the unresolved loop instead of raising.
        if path == loop or loop in path.parents:
            return path
        return original_resolve(path, *args, **kwargs)

    def is_symlink(path):
        checked.append(path)
        return original_is_symlink(path)

    def forbidden(*args, **kwargs):
        pytest.fail("loop must stop before clients, input reads, or writes")

    monkeypatch.setattr(Path, "resolve", resolve)
    monkeypatch.setattr(Path, "is_symlink", is_symlink)
    monkeypatch.setattr(ev, "make_client", forbidden)
    monkeypatch.setattr(ev, "load_inputs", forbidden)
    monkeypatch.setattr(ev, "_run_folder", forbidden)
    monkeypatch.setattr(Path, "mkdir", forbidden)
    monkeypatch.setattr(Path, "write_text", forbidden)
    monkeypatch.setattr(Path, "read_text", forbidden)
    assert ev.main(args) == 1
    captured = capsys.readouterr()
    assert captured.err == "invalid_path\n" and captured.out == ""
    assert loop in checked


def test_cli_rejects_expect_file_symlink(cli_root, monkeypatch, capsys, symlink_or_skip):
    outside = cli_root / "PRIVATE_EXPECT_SENTINEL.json"
    outside.write_text("{}", encoding="utf-8")
    expected = cli_root / "data/expected.json"
    symlink_or_skip(expected, outside)
    monkeypatch.setattr(ev, "make_client", lambda *a, **k: pytest.fail("client must not be created"))
    assert ev.main(["--expect", str(expected)]) == 1
    assert capsys.readouterr().err == "invalid_path\n"
    assert not list((cli_root / "out").iterdir())


@pytest.mark.parametrize("mode", ["fake", "live"])
def test_cli_rejects_output_mode_symlink(cli_root, monkeypatch, capsys, mode, symlink_or_skip):
    outside = cli_root / "PRIVATE_OUTPUT_SENTINEL"
    outside.mkdir()
    symlink_or_skip(cli_root / "out" / mode, outside, target_is_directory=True)
    monkeypatch.setattr(ev, "make_client", lambda *a, **k: pytest.fail("client must not be created"))
    args = ["--out", str(cli_root / "out")]
    assert ev.main(args + (["--live"] if mode == "live" else [])) == 1
    assert capsys.readouterr().err == "invalid_path\n"
    assert not list(outside.iterdir())


@pytest.mark.parametrize("path_kind", ["default", "absolute", "relative", "parent_inside", "symlink_inside"])
def test_cli_accepts_and_uses_resolved_paths(
        inputs, cli_root, monkeypatch, path_kind, symlink_or_skip):
    case, event, rules, kb = inputs
    expected = cli_root / "data/expected.json"
    expected.write_text("{}", encoding="utf-8")
    output = cli_root / "out/mapper_eval"
    monkeypatch.chdir(cli_root)
    if path_kind == "default":
        args = ["--expect", str(expected)]
    elif path_kind == "relative":
        args = ["--out", "out/mapper_eval", "--expect", "data/expected.json"]
    elif path_kind == "parent_inside":
        (cli_root / "out/nested").mkdir()
        (cli_root / "data/nested").mkdir()
        args = ["--out", "out/nested/../mapper_eval", "--expect", "data/nested/../expected.json"]
    elif path_kind == "symlink_inside":
        symlink_or_skip(cli_root / "output_alias", cli_root / "out", target_is_directory=True)
        symlink_or_skip(cli_root / "expected_alias.json", expected)
        args = ["--out", "output_alias/mapper_eval", "--expect", "expected_alias.json"]
    else:
        args = ["--out", str(output), "--expect", str(expected)]
    client = Client()
    monkeypatch.setattr(ev, "make_client", lambda *a, **k: client)
    monkeypatch.setattr(ev, "load_inputs", lambda **kwargs: (Collector(case, event), rules, kb, []))
    original_folder = ev._run_folder
    original_read = Path.read_text
    reads = []

    def folder(root, *args):
        assert root == output and root.is_absolute()
        return original_folder(root, *args)

    def read(path, *args, **kwargs):
        reads.append(path)
        return original_read(path, *args, **kwargs)

    monkeypatch.setattr(ev, "_run_folder", folder)
    monkeypatch.setattr(Path, "read_text", read)
    assert ev.main(args) == 0
    assert expected in reads and len(client.calls) == 1
    assert len(list(output.glob("fake/*/summary.json"))) == 1


def test_meter_reports_blocking_per_map_without_stale_state(inputs):
    from recon.retriever import RetrievalQuery
    case, event, rules, kb = inputs
    client = Client()
    meter = ev.MeteredClient(client, max_calls=1)
    mapper = Mapper(meter, kb, ())
    options = dict(cases=[case], candidates=ev.candidates_for(
        event, case, rules, [event], event.ts, kb=kb).items,
        history=[], query=RetrievalQuery(item_ids=("ON-24",)), as_of=event.ts.date(), observed_as_of=synthetic_cutoff(event.ts.date()))
    first, blocked = meter.map_with_budget_status(mapper, event, **options)
    assert first.status == "accepted" and blocked is False
    second, blocked = meter.map_with_budget_status(mapper, event, **options)
    assert second.status == "rejected" and blocked is True
    dm, blocked = meter.map_with_budget_status(mapper, event.model_copy(update={"kind": "dm"}), **options)
    assert dm.status == "filtered" and blocked is False
    assert len(client.calls) == meter.total_calls == 1
    assert meter.denials == 2


@pytest.mark.parametrize("limit,blocked", [(1, True), (2, False)])
def test_meter_distinguishes_retry_denial_from_client_failure(inputs, limit, blocked):
    from recon.retriever import RetrievalQuery
    case, event, rules, kb = inputs
    client = Client(signal="invalid")
    # 일반 응답 파싱 실패는 재시도하므로 첫 호출과 재시도 사이 상한도 검증한다.
    client.complete = lambda system, user: "invalid synthetic response"
    meter = ev.MeteredClient(client, max_calls=limit)
    mapper = Mapper(meter, kb, ())
    outcome, was_blocked = meter.map_with_budget_status(
        mapper, event, cases=[case], candidates=ev.candidates_for(
            event, case, rules, [event], event.ts, kb=kb).items,
        history=[], query=RetrievalQuery(item_ids=("ON-24",)), as_of=event.ts.date(), observed_as_of=synthetic_cutoff(event.ts.date()))
    assert outcome.status == "rejected"
    assert was_blocked is blocked
    assert meter.total_calls == limit


@pytest.mark.parametrize("changes,cause", [
    ({"case": None, "item_id": None}, "case_and_item_null"),
    ({"item_id": None}, "item_null"),
    ({"case": None}, "case_null"),
    ({"signal": "unrelated"}, "unrelated"),
])
def test_eval_copies_no_candidate_cause_without_response_text(inputs, changes, cause):
    row, client = evaluate(inputs, Client(quote="PRIVATE_QUOTE", **changes))
    assert (row.status, row.reason_code, row.item_id, row.quote) == ("rejected", "no_candidate", None, None)
    assert row.no_candidate_cause == cause
    assert row.attempts == row.llm_calls == len(client.calls) == 1
    assert "RAW_SENTINEL" not in row.model_dump_json()
    assert "PRIVATE_QUOTE" not in row.model_dump_json()
    assert ev.score([row, row], {}).no_candidate_causes == {cause: 2}


def test_eval_non_candidate_and_budget_rows_have_no_cause(inputs):
    case, event, rules, kb = inputs
    accepted, _ = evaluate(inputs)
    other, _ = evaluate(inputs, Client(item_id="ON-56"))
    dm = ev.evaluate_dm(Mapper(Client(), kb, ()), event.model_copy(update={"kind": "dm"}),
                        case=case, rules=rules)
    blocked, _ = evaluate(inputs, ev.MeteredClient(Client(item_id=None), max_calls=0))
    rules["items"] = []
    no_rule, _ = evaluate(inputs)
    rows = [accepted, other, dm, blocked, no_rule]
    assert blocked.reason_code == "call_budget_exceeded" and blocked.llm_calls == 0
    assert all(row.no_candidate_cause is None for row in rows)
    assert ev.score(rows, {}).no_candidate_causes == {}


def test_fake_run_and_cli_persist_no_candidate_counts(inputs, cli_root, monkeypatch):
    case, event, rules, kb = inputs
    causes = ["case_and_item_null", "item_null", "case_null", "unrelated", "item_null"]
    changes = [dict(case=None, item_id=None), dict(item_id=None), dict(case=None),
               dict(signal="unrelated"), dict(item_id=None)]

    class BatchCollector(Collector):
        def events(self, case, since, until):
            return [event.model_copy(update={"ref": f"synthetic:cause-{i}"}) for i in range(5)]

    class BatchClient(Client):
        def __init__(self):
            super().__init__()
            self.responses = iter(changes)

        def complete(self, system, user):
            self.changes = next(self.responses)
            return super().complete(system, user)

    collector = BatchCollector(case, event)
    dm = event.model_copy(update={"kind": "dm"})
    rows = ev.run_eval(Mapper(BatchClient(), kb, ()), collector, rules, [dm], False)
    assert [row.no_candidate_cause for row in rows] == causes + [None]
    counts = {"case_and_item_null": 1, "item_null": 2, "case_null": 1, "unrelated": 1}
    summary = ev.score(rows, {})
    assert summary.no_candidate_causes == counts
    assert (summary.matched, summary.missed, summary.false_positives, summary.dm_llm_calls) == (0, 0, 0, 0)
    assert summary.total_llm_calls == 5
    monkeypatch.setattr(ev, "load_inputs", lambda **kwargs: (collector, rules, kb, [dm]))
    monkeypatch.setattr(ev, "make_client", lambda *a, **k: BatchClient())
    assert ev.main(["--out", str(cli_root / "out")]) == 0
    folder = next((cli_root / "out/fake").iterdir())
    assert json.loads((folder / "summary.json").read_text(encoding="utf-8"))["no_candidate_causes"] == counts
    markdown = (folder / "summary.md").read_text(encoding="utf-8")
    assert "no_candidate 원인별 건수:" in markdown
    for cause, count in counts.items():
        assert f"{cause}={count}" in markdown
    saved = [json.loads(line) for line in (folder / "rows.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [row["no_candidate_cause"] for row in saved] == causes + [None]


def test_r20_evaluation_loads_one_policy_and_passes_same_object(inputs, monkeypatch):
    import recon.access as access
    case, event, rules, kb = inputs
    loads, passed = [], []
    original = access.load_access_policy
    def load():
        policy = original()
        loads.append(policy)
        return policy
    monkeypatch.setattr(access, 'load_access_policy', load)
    mapper = Mapper(Client(), kb, ())
    candidate_fn, collect_fn = ev.candidates_for, ev.is_collectable
    def candidates(*args, **kwargs):
        passed.append(kwargs.get('policy'))
        return candidate_fn(*args, **kwargs)
    def collect(event, policy=None):
        passed.append(policy)
        return collect_fn(event, policy)
    monkeypatch.setattr(ev, 'candidates_for', candidates)
    monkeypatch.setattr(ev, 'is_collectable', collect)
    class Collector(SuccessfulCollection):
        def cases(self, at): return [case]
        def events(self, *args): return [event, event.model_copy(update={'ref': 'synthetic:prior', 'ts': event.ts - timedelta(hours=1)})]
    ev.run_eval(mapper, Collector(), rules, [], False)
    assert len(loads) == 1
    assert passed and all(policy is loads[0] for policy in passed)


def test_r23_2_run_eval_preserves_injected_narrow_policy(inputs, monkeypatch):
    from recon.access import AccessPolicy
    case, event, rules, kb = inputs
    policy = AccessPolicy(frozenset({('gmail', 'received')}))
    client = Client()
    mapper = Mapper(client, kb, (), policy=policy)
    def unexpected_load():
        pytest.fail('injected policy must not be reloaded or widened')
    monkeypatch.setattr(ev, 'default_access_policy', unexpected_load)
    seen = []
    original = ev.candidates_for
    def candidates(*args, **kwargs):
        seen.append(kwargs['policy'])
        return original(*args, **kwargs)
    monkeypatch.setattr(ev, 'candidates_for', candidates)
    rows = ev.run_eval(mapper, Collector(case, event), rules, [], False)
    assert seen == [policy] and seen[0] is policy
    assert mapper.policy is policy
    assert rows[0].status == 'no_rule_candidate'
    assert not client.calls


def _r25_protected_rows(mapper, event, case, rules, monkeypatch):
    candidates = [ev.CandidateItem(item_id='ON-24', name='합성 항목', owner='인사')]
    mapped = ev._map_row(mapper, event, case, candidates, [], 'datapack')
    original = ev.MeteredClient.map_with_budget_status
    def budget_outcome(self, *args, **kwargs):
        outcome, _ = original(self, *args, **kwargs)
        return outcome, True  # Exercise the budget-result branch with a protected outcome.
    with monkeypatch.context() as patch:
        patch.setattr(ev.MeteredClient, 'map_with_budget_status', budget_outcome)
        budget = ev._map_row(mapper, event, case, candidates, [], 'datapack')
    no_candidate = ev.evaluate_event(mapper, event, case=case, rules=rules, events=[event])
    dm = ev.evaluate_dm(mapper, event.model_copy(update={'kind': 'dm'}), case=case, rules=rules)
    assert budget.reason_code == 'call_budget_exceeded'
    assert no_candidate.status == 'no_rule_candidate'
    assert dm.dataset == 'blocked_dm'
    return [mapped, budget, no_candidate, dm]


@pytest.mark.parametrize('ref', ['fake@example.com', 'password:abc'])
def test_r25_all_eval_branches_and_cli_outputs_protect_ref(inputs, cli_root, monkeypatch, caplog, ref):
    case, event, rules, kb = inputs
    event = event.model_copy(update={'ref': ref})
    client = Client()
    mapper = Mapper(client, kb, ())
    with caplog.at_level(logging.INFO):
        rows = _r25_protected_rows(mapper, event, case, rules, monkeypatch)
    expected_ref = mapper.map(event, cases=[case], candidates=[], history=[],
                              query=ev.RetrievalQuery(item_ids=('ON-24',)), as_of=event.ts.date(), observed_as_of=synthetic_cutoff(event.ts.date())).event_ref
    assert all(row.event_ref == expected_ref for row in rows)
    assert expected_ref.startswith('ref-unsafe:')
    assert ref not in ''.join(row.model_dump_json() for row in rows) + caplog.text
    assert not client.calls
    monkeypatch.setattr(ev, 'load_inputs', lambda **kwargs: (Collector(case, event), rules, kb, []))
    monkeypatch.setattr(ev, 'make_client', lambda *args, **kwargs: client)
    def run(mapper, *args, **kwargs):
        return _r25_protected_rows(mapper, event, case, rules, monkeypatch)
    monkeypatch.setattr(ev, 'run_eval', run)
    assert ev.main(['--out', str(cli_root / 'out')]) == 0
    folder = next((cli_root / 'out/fake').iterdir())
    saved = [json.loads(line) for line in (folder / 'rows.jsonl').read_text(encoding='utf-8').splitlines()]
    assert len(saved) == 4 and all(row['event_ref'] == expected_ref for row in saved)
    for path in folder.rglob('*'):
        if path.is_file():
            assert ref not in path.read_text(encoding='utf-8')
    assert ref not in caplog.text and not client.calls
