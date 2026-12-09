"""리플레이 실행기 (eval/replay.py) · 기준선 판정기 (eval/baseline.py). 백로그: E5-01.

앞쪽 테스트는 가짜 수집기로 돌아 데이터팩이 없어도 된다. 마지막 테스트만 data/mock 이 필요하다.
"""
from collection_helpers import synthetic_cutoff

from collection_helpers import SuccessfulCollection
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

from eval import baseline
from eval.replay import replay
from recon.models import Case, CheckState
from recon.output import read_status, replay_dir, status_path

KST = timezone(timedelta(hours=9))
ROOT = Path(__file__).resolve().parents[1]
RULES = yaml.safe_load((ROOT / "rules" / "evidence_rules.yaml").read_text(encoding="utf-8"))


class FakeCollector(SuccessfulCollection):
    """입사자 1명, ON-38 만 09-14 에 체크되는 수집기."""

    case = Case(case_id="T-1", name="가상 입사자", confirmed_on=date(2026, 8, 10), start_on=date(2026, 9, 1),
                career=False, laptop=True, first_office_day=date(2026, 9, 3), leader="리더",
                template_history=[{"from": "2026-08-10", "version": "v3"}, {"from": "2026-09-03", "version": "v3.1"}])

    def cases(self, as_of):
        return [self.case]

    def events(self, case, since, until):
        return []

    def checklist_state(self, case, as_of):
        if as_of.date() >= date(2026, 9, 14):
            return {"ON-38": CheckState(item_id="ON-38", checked=True, checked_on=date(2026, 9, 14))}
        return {}


def test_baseline_trusts_checkbox_only():
    before = baseline.run(FakeCollector(), RULES, datetime(2026, 9, 13, 18, tzinfo=KST))
    after = baseline.run(FakeCollector(), RULES, datetime(2026, 9, 14, 18, tzinfo=KST), prev=before)
    item = lambda s, i: next(x for x in s.cases[0].items if x.item_id == i)  # noqa: E731
    assert item(before, "ON-38").status == "예정"
    assert item(after, "ON-38").status == "완료"
    assert item(after, "ON-38").completed_on == date(2026, 9, 14)
    assert [h.status for h in item(after, "ON-38").history] == ["예정", "완료"]
    assert all(not i.mismatch and i.days_wrong == 0 for i in after.cases[0].items)   # 대사는 엔진의 몫
    assert len(after.cases[0].items) == 56
    assert after.cases[0].template_version == "v3.1"
    assert after.runner == "baseline" and not item(after, "ON-38").suggestions


def test_replay_writes_days_manifest_bundle(tmp_path):
    run_dir = replay_dir("baseline", tmp_path)
    bundle = replay(FakeCollector(), RULES, date(2026, 9, 12), date(2026, 9, 15), runner=baseline.run,
                    runner_name="baseline", run_dir=run_dir)
    assert list(bundle.days) == [date(2026, 9, d) for d in (12, 13, 14, 15)]
    assert run_dir == tmp_path / "replay" / "baseline"                     # 판정기별 폴더 (#6 리뷰)
    assert (run_dir / "manifest.json").exists() and (run_dir / "bundle.json").exists()
    assert (bundle.manifest.runner, bundle.manifest.mapper) == ("baseline", None)
    day = read_status(status_path(date(2026, 9, 15), run_dir))
    assert day.runner == "baseline"
    assert day.as_of == datetime(2026, 9, 15, 18, tzinfo=KST)
    on38 = next(i for i in day.cases[0].items if i.item_id == "ON-38")
    assert [h.date for h in on38.history] == [date(2026, 9, 12), date(2026, 9, 14)]   # 바뀐 날만 쌓인다
    assert [h.checked for h in on38.history] == [False, True]


@pytest.mark.skipif(not (ROOT / "data" / "mock" / "cases.json").exists(),
                    reason="data/mock 없음: python scripts/build_mock_events.py")
def test_full_replay_with_mock_data(tmp_path):
    from recon.collectors import MockCollector
    bundle = replay(MockCollector(ROOT / "data" / "mock"), RULES, date(2026, 8, 10), date(2026, 11, 23),
                    runner=baseline.run, runner_name="baseline", run_dir=tmp_path)
    assert len(bundle.days) == 106
    last = bundle.days[date(2026, 11, 23)].cases[0]
    assert last.name == "채다온"
    assert last.summary.status["완료"] == 47            # checklist.jsonl 47건 = 체크박스만 믿으면 완료
    on38 = next(i for i in bundle.days[date(2026, 9, 13)].cases[0].items if i.item_id == "ON-38")
    assert on38.status == "예정"                         # 체크박스만 보면 09-14 전까지 안 끝난 것처럼 보인다


def test_mapper_is_passed_to_runner(tmp_path):
    # #6 리뷰: replay 도 mapper 를 받아 판정기에 넘긴다 (등급 B 평가용)
    seen = []

    def spy(collector, rules, as_of, *, prev=None, mapper=None):
        seen.append(mapper)
        return baseline.run(collector, rules, as_of, prev=prev)

    marker = object()
    bundle = replay(FakeCollector(), RULES, date(2026, 9, 1), date(2026, 9, 2), runner=spy, runner_name="pipeline",
                    run_dir=tmp_path, mapper=marker, mapper_name="fake-mapper")
    assert seen == [marker, marker] and bundle.manifest.mapper == "fake-mapper"


def test_unimplemented_pipeline_stops_instead_of_falling_back(monkeypatch, capsys, cli_inputs):
    # #6 리뷰: 엔진이 없을 때 조용히 기준선으로 바꾸지 않는다
    from eval import replay as replay_mod
    def unimplemented_runner(*args, **kwargs):
        raise NotImplementedError("E3-06")

    monkeypatch.setitem(replay_mod.RUNNERS, "pipeline", unimplemented_runner)
    assert replay_mod.main(["--from", "2026-09-01", "--to", "2026-09-01"]) == 2
    assert "--runner baseline" in capsys.readouterr().err


def test_missing_required_mock_file_fails(tmp_path):
    from recon.collectors import MockCollector
    (tmp_path / "cases.json").write_text("[]", encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="events.jsonl"):
        MockCollector(tmp_path)


@pytest.fixture
def cli_inputs(tmp_path, monkeypatch):
    import json
    from eval import replay as mod
    from recon.knowledge import KnowledgeBase, KnowledgeDoc
    mock = tmp_path / "data/mock"
    mock.mkdir(parents=True)
    (mock / "cases.json").write_text(json.dumps([json.loads(FakeCollector.case.model_dump_json())]), encoding="utf-8", newline="\n")
    for filename in ("events.jsonl", "distractors.jsonl", "checklist.jsonl"):
        (mock / filename).write_text("", encoding="utf-8", newline="\n")
    kb_dir = tmp_path / "data/knowledge"
    kb_dir.mkdir()
    kb = KnowledgeBase((KnowledgeDoc(observed_at="2000-01-01T00:00:00+09:00",
        id="onboarding-checklist", kind="template", title="합성 양식", source="synthetic",
        version="v3", effective_from="2026-07-01", item_ids=("ON-01",),
        access_scope="code_only", body="합성 양식", path=kb_dir / "template.md", observed_basis='manifest', observed_precision='second', observed_kind='observed'),))
    meta = kb.docs[0].model_dump(mode="json", exclude={"body", "path"})
    (kb_dir / "template.md").write_text("---\n" + yaml.safe_dump(meta) + "---\n합성 양식", encoding="utf-8", newline="\n")
    rules = dict(version=1, template="v3", roles={}, items=[dict(
        id="ON-01", title="합성 항목", phase="첫 주", owner="인사", tier="auto",
        condition=None, due="D+3", evidence=[dict(role="blocker", channel="chat",
                                                   kind="space_post", llm_signal="blocker")])])
    rule_path = tmp_path / "rules.yaml"
    rule_path.write_text(yaml.safe_dump(rules), encoding="utf-8", newline="\n")
    monkeypatch.setattr(mod, "ROOT", tmp_path)
    monkeypatch.setattr(mod, "RULES_PATH", rule_path)
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    return mod, tmp_path, kb, rules


@pytest.mark.parametrize("mode", ["none", "fake"])
def test_cli_modes_knowledge_and_safe_output(cli_inputs, mode, capsys, caplog):
    import json
    import logging
    caplog.set_level(logging.INFO)
    mod, root, kb, rules = cli_inputs
    marker = "BODY_SENTINEL_" * 10
    event = dict(ts="2026-09-01T12:00:00+09:00", channel="chat", kind="space_post",
                 actor=FakeCollector.case.name, text="합성 인용 " + marker, ref="synthetic:space")
    (root / "data/mock/events.jsonl").write_text(json.dumps(event, ensure_ascii=False), encoding="utf-8", newline="\n")
    assert mod.main(["--from", "2026-09-01", "--to", "2026-09-02", "--mapper", mode]) == 0
    output = capsys.readouterr()
    manifest = json.loads((root / "out/replay/pipeline/manifest.json").read_text(encoding="utf-8"))
    assert manifest["mapper"] == (None if mode == "none" else "fake-deterministic · map_message.v2 · fake")
    text = "".join(p.read_text(encoding="utf-8") for p in (root / "out").rglob("*.json"))
    assert marker not in text + output.out + output.err + caplog.text
    day = json.loads((root / "out/replay/pipeline/2026-09-01/status.json").read_text(encoding="utf-8"))
    item = day["cases"][0]["items"][0]
    assert bool(item["evidence"]) == (mode == "fake")
    if mode == "fake":
        assert item["mismatch"] == ["막힘 신호"]
        assert "기능 검증" in output.out
        assert "calls=1" in output.out


@pytest.mark.parametrize("failure", ["missing", "corrupt", "empty"])
def test_cli_knowledge_failure_stops_without_output(cli_inputs, failure, capsys):
    mod, root, kb, rules = cli_inputs
    doc = root / "data/knowledge/template.md"
    if failure in {"missing", "empty"}:
        doc.unlink()
        if failure == "missing":
            doc.parent.rmdir()
    else:
        doc.write_text("SENSITIVE_SENTINEL", encoding="utf-8", newline="\n")
    assert mod.main(["--from", "2026-09-01", "--to", "2026-09-01"]) != 0
    assert not (root / "out").exists()
    assert "SENSITIVE_SENTINEL" not in capsys.readouterr().err


def test_cli_live_missing_key_never_constructs_client(cli_inputs, monkeypatch):
    from eval import mapper_eval
    mod, root, kb, rules = cli_inputs
    def forbidden():
        pytest.fail("must check key before creating live client")
    monkeypatch.setattr(mapper_eval, "AnthropicClient", forbidden)
    assert mod.main(["--mapper", "anthropic"]) != 0
    assert not (root / "out").exists()


def test_live_budget_including_retry_uses_fake_client(cli_inputs, monkeypatch, capsys):
    import json
    from eval import mapper_eval
    mod, root, kb, rules = cli_inputs
    class Client:
        model = "synthetic-live"
        calls = 0
        def complete(self, system, user):
            self.calls += 1
            return "INVALID_RAW_SENTINEL"
    client = Client()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "synthetic-only")
    monkeypatch.setattr(mapper_eval, "AnthropicClient", lambda: client)
    events = [dict(ts=f"2026-09-01T{hour}:00:00+09:00", channel="chat", kind="space_post",
                   actor=FakeCollector.case.name, text="합성 인용", ref=f"synthetic:{hour}")
              for hour in (10, 11)]
    (root / "data/mock/events.jsonl").write_text("\n".join(json.dumps(e) for e in events), encoding="utf-8", newline="\n")
    assert mod.main(["--from", "2026-09-01", "--to", "2026-09-02",
                     "--mapper", "anthropic", "--max-calls", "1"]) == 0
    assert client.calls == 1
    assert "blocked_events=2" in capsys.readouterr().out
    assert "INVALID_RAW_SENTINEL" not in (root / "out/replay/pipeline/bundle.json").read_text(encoding="utf-8")


@pytest.mark.parametrize("limit,expected_calls,blocked", [(None, 20, 5), ("0", 0, 25)])
def test_replay_default_and_zero_budget(cli_inputs, monkeypatch, capsys, limit, expected_calls, blocked):
    import json
    from eval import mapper_eval
    mod, root, kb, rules = cli_inputs
    class Client:
        model = "synthetic-budget"
        calls = 0
        def complete(self, system, user):
            self.calls += 1
            return json.dumps(dict(case=FakeCollector.case.name, item_id="ON-01", signal="blocker",
                                   confidence=0.9, quote="합성 인용", reason="합성 검증"))
    client = Client()
    monkeypatch.setenv("ANTHROPIC_API_KEY", "synthetic-only")
    monkeypatch.setattr(mapper_eval, "AnthropicClient", lambda: client)
    events = [dict(ts=f"2026-09-01T12:{minute:02d}:00+09:00", channel="chat", kind="space_post",
                   actor=FakeCollector.case.name, text="합성 인용", ref=f"synthetic:{minute}")
              for minute in range(25)]
    (root / "data/mock/events.jsonl").write_text("\n".join(json.dumps(e) for e in events), encoding="utf-8", newline="\n")
    args = ["--from", "2026-09-01", "--to", "2026-09-02", "--mapper", "anthropic"]
    if limit is not None:
        args += ["--max-calls", limit]
    assert mod.main(args) == 0
    assert client.calls == expected_calls
    assert f"blocked_events={blocked}" in capsys.readouterr().out
    manifest = json.loads((root / "out/replay/pipeline/manifest.json").read_text(encoding="utf-8"))
    assert manifest["mapper"] == "synthetic-budget · map_message.v2 · anthropic"


def test_custom_knowledge_is_passed_to_runner(cli_inputs, monkeypatch):
    mod, root, kb, rules = cli_inputs
    custom = root / "custom-knowledge"
    (root / "data/knowledge").rename(custom)
    seen = []
    def spy(collector, rules, as_of, **kwargs):
        seen.append(kwargs["knowledge"])
        return mod.pipeline.run(collector, rules, as_of, **kwargs)
    monkeypatch.setitem(mod.RUNNERS, "pipeline", spy)
    assert mod.main(["--from", "2026-09-01", "--to", "2026-09-01", "--knowledge", str(custom)]) == 0
    assert len(seen) == 1 and seen[0].docs[0].path == custom / "template.md"


def test_invalid_cap_exits_before_loading(cli_inputs, monkeypatch):
    mod, root, kb, rules = cli_inputs
    monkeypatch.setattr(mod, "MockCollector", lambda *a: pytest.fail("must not load input"))
    assert mod.main(["--max-calls", "-1"]) != 0


@pytest.mark.parametrize("signals", [("blocker",), ("done",), ("blocker", "done")])
@pytest.mark.parametrize("nested", [False, True])
def test_fake_signal_uses_rules_without_recomputing_candidates(cli_inputs, monkeypatch, signals, nested):
    from recon.context import CandidateItem
    from recon.models import Event
    from recon.retriever import RetrievalQuery
    mod, root, kb, rules = cli_inputs
    nodes = [dict(role=signal, channel="chat", kind="space_post", after="start", llm_signal=signal)
             for signal in signals]
    rules["items"][0]["evidence"] = [
        dict(role="start", channel="gmail", kind="received"),
        *([dict(role="blocker", any_of=nodes)] if nested else nodes)]
    mapper = mod._make_mapper("fake", kb, 20, rules=rules)
    def forbidden(*args, **kwargs):
        pytest.fail("mapper wrapper must not recompute pipeline candidates")
    monkeypatch.setattr(mod.pipeline, "candidates_for", forbidden)
    event = Event(ts="2026-09-01T12:00:00+09:00", channel="chat", kind="space_post",
                  actor=FakeCollector.case.name, text="합성 인용", ref="synthetic:current")
    # start 메일은 파이프라인의 후보 평가에만 쓰이고 매퍼의 chat 이력에는 없다.
    outcome = mapper.map(event, cases=[FakeCollector.case],
                         candidates=[CandidateItem(item_id="ON-01", name="합성 항목", owner="인사")],
                         history=[], query=RetrievalQuery(item_ids=("ON-01",)),
                         as_of=event.ts.date(), observed_as_of=synthetic_cutoff(event.ts.date()))
    if len(signals) == 1:
        assert outcome.status == "accepted"
        assert outcome.result.signal == signals[0]
    else:
        assert outcome.status == "rejected" and outcome.reason_code == "no_candidate"
    assert mapper.meter.total_calls == 1


def test_mapper_eval_uses_shared_event_helpers():
    from eval import mapper_eval
    from recon import pipeline
    assert mapper_eval._timestamp is pipeline._timestamp
    assert mapper_eval._answer_marker is pipeline._answer_marker


@pytest.mark.parametrize("error_type", [ValueError, TypeError, KeyError, OSError])
def test_replay_execution_errors_propagate_with_traceback(cli_inputs, monkeypatch, capsys, error_type):
    mod, root, kb, rules = cli_inputs
    def broken_runner(*args, **kwargs):
        raise error_type("synthetic_execution_failure")
    monkeypatch.setitem(mod.RUNNERS, "pipeline", broken_runner)
    with pytest.raises(error_type) as caught:
        mod.main(["--from", "2026-09-01", "--to", "2026-09-01"])
    import traceback
    assert "broken_runner" in [frame.name for frame in traceback.extract_tb(caught.value.__traceback__)]
    output = capsys.readouterr()
    assert "synthetic_execution_failure" not in output.out + output.err


def test_replay_mapper_preserves_budget_outcome_and_event_count(cli_inputs):
    from recon.context import CandidateItem
    from recon.models import Event
    from recon.retriever import RetrievalQuery
    mod, root, kb, rules = cli_inputs
    mapper = mod._make_mapper("fake", kb, 20, rules=rules)
    mapper.meter.max_calls = 1
    event = Event(ts="2026-09-01T12:00:00+09:00", channel="chat", kind="space_post",
                  actor=FakeCollector.case.name, text="합성 인용", ref="synthetic:budget")
    options = dict(cases=[FakeCollector.case], candidates=[CandidateItem(
        item_id="ON-01", name="합성 항목", owner="인사")], history=[],
        query=RetrievalQuery(item_ids=("ON-01",)), as_of=event.ts.date(), observed_as_of=synthetic_cutoff(event.ts.date()))
    first = mapper.map(event, **options)
    assert first.status == "accepted" and mapper.blocked_events == 0
    blocked = mapper.map(event.model_copy(update={"ref": "synthetic:blocked"}), **options)
    assert (blocked.status, blocked.result, blocked.reason_code) == (
        "rejected", None, "call_budget_exceeded")
    assert mapper.blocked_events == 1
    filtered = mapper.map(event.model_copy(update={"kind": "dm"}), **options)
    assert filtered.status == "filtered" and filtered.reason_code == "source_not_allowed"
    assert mapper.blocked_events == 1
    assert mapper.meter.total_calls == 1 and mapper.meter.denials == 2


# ── E5-04: --mapper cached · anthropic (E8-05 --drafter 와 같은 이름) ─────────────

def _space_events(root, n=2):
    import json
    events = [dict(ts=f"2026-09-01T12:{m:02d}:00+09:00", channel="chat", kind="space_post",
                   actor=FakeCollector.case.name, text="합성 인용", ref=f"synthetic:{m}") for m in range(n)]
    (root / "data/mock/events.jsonl").write_text("\n".join(json.dumps(e) for e in events), encoding="utf-8", newline="\n")


def _scripted_client(monkeypatch, responses, model="synthetic-anthropic"):
    """응답을 차례로 내는 합성 클라이언트. 실제 API 는 부르지 않는다."""
    from eval import mapper_eval

    class Client:
        calls = 0

        def __init__(self):
            self.model = model

        def complete(self, system, user):
            Client.calls += 1
            return responses[min(Client.calls, len(responses)) - 1]
    monkeypatch.setattr(mapper_eval, "AnthropicClient", Client)
    return Client


_OK = '{"case": "%s", "item_id": "ON-01", "signal": "blocker", "confidence": 0.9, "quote": "합성 인용", ' \
      '"reason": "합성 검증"}' % FakeCollector.case.name


def test_anthropic_fills_cache_and_cached_replays_without_calls(cli_inputs, monkeypatch, capsys):
    import json
    mod, root, kb, rules = cli_inputs
    _space_events(root)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "synthetic-only")
    client = _scripted_client(monkeypatch, [_OK])
    args = ["--from", "2026-09-01", "--to", "2026-09-02"]
    assert mod.main([*args, "--mapper", "anthropic", "--out", str(root / "out/a")]) == 0
    assert client.calls == 2 and "cache_writes=2" in capsys.readouterr().out
    assert len(list((root / "data/mock/llm_cache").glob("map-*.json"))) >= 1

    monkeypatch.delenv("ANTHROPIC_API_KEY")
    client.calls = 0
    assert mod.main([*args, "--mapper", "cached", "--out", str(root / "out/c")]) == 0
    out = capsys.readouterr().out
    assert client.calls == 0 and "calls=0" in out and "cache_hits=2" in out
    for day in ("2026-09-01", "2026-09-02"):
        a, c = (json.loads((root / f"out/{x}/{day}/status.json").read_text(encoding="utf-8")) for x in ("a", "c"))
        assert a["cases"] == c["cases"]   # 같은 응답이면 같은 판정
    # 이슈 #31: 같은 모델 · 프롬프트라도 실호출과 저장 응답을 manifest 로 구분한다
    modes = {x: json.loads((root / f"out/{x}/manifest.json").read_text(encoding="utf-8"))["mapper"] for x in ("a", "c")}
    assert modes == {"a": "synthetic-anthropic · map_message.v2 · anthropic",
                     "c": "synthetic-anthropic · map_message.v2 · cached"}


def test_cached_miss_stops_instead_of_silent_rejection(cli_inputs, monkeypatch, capsys):
    mod, root, kb, rules = cli_inputs
    _space_events(root, 1)
    _scripted_client(monkeypatch, ["UNUSED"])
    assert mod.main(["--from", "2026-09-01", "--to", "2026-09-01", "--mapper", "cached"]) == 1
    err = capsys.readouterr().err
    assert "mapper_cache_miss" in err and "합성 인용" not in err


def test_cache_replays_retries_in_order(cli_inputs, monkeypatch, capsys):
    # 첫 응답이 잘못돼 Mapper 가 다시 부르면, cached 도 같은 순서(잘못 → 정상)로 돌려준다
    import json
    mod, root, kb, rules = cli_inputs
    _space_events(root, 1)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "synthetic-only")
    client = _scripted_client(monkeypatch, ["INVALID_RAW_SENTINEL", _OK])
    args = ["--from", "2026-09-01", "--to", "2026-09-01"]
    assert mod.main([*args, "--mapper", "anthropic", "--out", str(root / "out/a")]) == 0
    assert client.calls == 2
    stored = [json.loads(p.read_text(encoding="utf-8")) for p in (root / "data/mock/llm_cache").glob("map-*.json")]
    assert [s["responses"] for s in stored] == [["INVALID_RAW_SENTINEL", _OK]]
    client.calls = 0
    assert mod.main([*args, "--mapper", "cached", "--out", str(root / "out/c")]) == 0
    assert client.calls == 0
    day = json.loads((root / "out/c/2026-09-01/status.json").read_text(encoding="utf-8"))
    assert day["cases"][0]["items"][0]["mismatch"] == ["막힘 신호"]
    assert "INVALID_RAW_SENTINEL" not in "".join(p.read_text(encoding="utf-8") for p in (root / "out").rglob("*.json"))


def test_budget_counts_only_real_calls_not_cache_hits(cli_inputs, monkeypatch, capsys):
    mod, root, kb, rules = cli_inputs
    _space_events(root, 1)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "synthetic-only")
    client = _scripted_client(monkeypatch, [_OK])
    args = ["--from", "2026-09-01", "--to", "2026-09-01", "--mapper", "anthropic"]
    assert mod.main([*args, "--max-calls", "1"]) == 0 and client.calls == 1
    capsys.readouterr()
    assert mod.main([*args, "--max-calls", "0"]) == 0   # 저장된 응답이면 상한 0 에서도 막히지 않는다
    out = capsys.readouterr().out
    assert client.calls == 1 and "blocked_events=0" in out and "cache_hits=1" in out


def test_cache_dir_must_be_local_mock(tmp_path):
    from eval.replay import CachedMapClient
    with pytest.raises(ValueError, match="data/mock/llm_cache"):
        CachedMapClient(None, tmp_path / "out", "m")


@pytest.mark.parametrize("runner_name", ["baseline", "pipeline"])
def test_replay_writes_daily_reports_with_missing_templates(tmp_path, monkeypatch, runner_name):
    from recon import report
    from recon import pipeline

    def missing():
        raise FileNotFoundError("synthetic missing template")

    monkeypatch.setattr(report, "load_templates", missing)
    runner = baseline.run if runner_name == "baseline" else pipeline.run
    replay(FakeCollector(), RULES, date(2026, 9, 12), date(2026, 9, 13), runner=runner,
           runner_name=runner_name, run_dir=tmp_path)
    for day in (date(2026, 9, 12), date(2026, 9, 13)):
        assert status_path(day, tmp_path).exists()
        text = (tmp_path / day.isoformat() / "report.md").read_text(encoding="utf-8")
        assert "템플릿을 읽지 못함" in text
        assert f"runner: {runner_name}" in text


# ── #79 리뷰: 결과 격리 · 실행 조건(run.json) · 클라이언트 예외 ─────────────────────

def test_failed_run_leaves_previous_output_untouched(cli_inputs, monkeypatch, capsys):
    # cached 응답이 없어 중간에 멈추면, 출력 폴더는 이전 실행 그대로다 (일부 날짜만 덮어쓰지 않는다)
    mod, root, kb, rules = cli_inputs
    out = root / "out/run"
    (out / "2026-08-01").mkdir(parents=True)
    (out / "2026-08-01/status.json").write_text("OLD", encoding="utf-8")
    (out / "manifest.json").write_text("OLD", encoding="utf-8")
    _space_events(root, 1)
    _scripted_client(monkeypatch, ["UNUSED"])
    args = ["--from", "2026-08-31", "--to", "2026-09-01", "--out", str(out)]
    assert mod.main([*args, "--mapper", "cached"]) == 1
    assert "출력 폴더는 바꾸지 않았습니다" in capsys.readouterr().err
    assert sorted(p.name for p in out.iterdir()) == ["2026-08-01", "manifest.json"]
    assert (out / "manifest.json").read_text(encoding="utf-8") == "OLD"
    assert not (out / "2026-08-31").exists()                     # 실패 전 날짜도 옮기지 않는다
    assert not list(out.parent.glob(".*.partial"))               # 작업 폴더는 지운다


def test_successful_run_replaces_only_replay_outputs(cli_inputs):
    # 성공하면 지난 실행의 날짜 폴더 · manifest 는 지우고, 리플레이가 만들지 않은 파일은 남긴다
    mod, root, kb, rules = cli_inputs
    out = root / "out/run"
    (out / "2026-08-01").mkdir(parents=True)
    (out / "2026-08-01/status.json").write_text("OLD", encoding="utf-8")
    (out / "notes.txt").write_text("keep", encoding="utf-8")
    assert mod.main(["--from", "2026-09-01", "--to", "2026-09-02", "--out", str(out)]) == 0
    names = sorted(p.name for p in out.iterdir())
    assert names == ["2026-09-01", "2026-09-02", "bundle.json", "manifest.json", "notes.txt", "run.json"]


def test_run_summary_marks_budget_blocked_run_as_not_a_measurement(cli_inputs, monkeypatch, capsys):
    from recon.output import RunSummary
    mod, root, kb, rules = cli_inputs
    _space_events(root, 2)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "synthetic-only")
    _scripted_client(monkeypatch, [_OK])
    assert mod.main(["--from", "2026-09-01", "--to", "2026-09-01", "--mapper", "anthropic", "--max-calls", "1"]) == 0
    assert "기능 검증용 실행" in capsys.readouterr().out
    run = RunSummary.model_validate_json((root / "out/replay/pipeline/run.json").read_text(encoding="utf-8"))
    assert (run.mapper_mode, run.drafter_mode, run.api_calls, run.blocked_events) == ("anthropic", "none", 1, 1)
    assert run.limits == ["partial_range", "call_budget_exceeded", "draft_disabled"]
    assert run.full_range is False


def test_run_summary_of_direct_call_names_custom_parts(tmp_path):
    from recon.output import RunSummary, run_summary_path
    run_dir = tmp_path / "replay/baseline"
    replay(FakeCollector(), RULES, date(2026, 8, 10), date(2026, 11, 23), runner=baseline.run,
           runner_name="baseline", run_dir=run_dir, mapper=object(), mapper_name="m")
    run = RunSummary.model_validate_json(run_summary_path(run_dir).read_text(encoding="utf-8"))
    assert run.full_range and run.mapper_mode == "custom"
    assert run.limits == ["draft_disabled", "custom_component"]


@pytest.mark.parametrize("misses,limits", [(0, []), (3, ["draft_cache_miss"])])
def test_run_summary_marks_draft_cache_miss(misses, limits):
    # E5-07: 저장된 초안이 없어 건너뛴 지식 개정이 있으면 제안이 빠진 실행이다 → 측정으로 쓰지 않는다
    from types import SimpleNamespace
    from eval.replay import _run_summary
    drafter = SimpleNamespace(cache_misses=misses)
    run = _run_summary(date(2026, 8, 10), date(2026, 11, 23), "18:00", "pipeline", None, drafter, "cached", [])
    assert run.limits == limits


@pytest.mark.parametrize("failures,misses,limits", [
    (0, 0, []), (2, 0, ["draft_failed"]), (1, 1, ["draft_cache_miss", "draft_failed"])])
def test_run_summary_marks_draft_failed(failures, misses, limits):
    # E5-08: 프롬프트 읽기 · 클라이언트 실패로 빠진 제안이 있으면 측정으로 쓰지 않는다
    from types import SimpleNamespace
    from eval.replay import _run_summary
    drafter = SimpleNamespace(cache_misses=misses, failures=failures)
    run = _run_summary(date(2026, 8, 10), date(2026, 11, 23), "18:00", "pipeline", None, drafter, "anthropic", [])
    assert run.limits == limits


def test_run_summary_counts_only_this_run(tmp_path):
    # #95 리뷰 P3: 같은 매퍼 · 초안 인스턴스로 다시 돌려도 이전 실행의 누적값으로 limits · 호출 수가 잡히지 않는다
    from types import SimpleNamespace
    from eval.replay import _run_summary
    from recon.output import RunSummary, run_summary_path
    drafter = SimpleNamespace(cache_misses=3, failures=2, client=SimpleNamespace(model="m"))
    mapper = SimpleNamespace(mode="cached", meter=SimpleNamespace(total_calls=5), blocked_events=1,
                             cache=SimpleNamespace(hits=4, writes=1))
    run_dir = tmp_path / "pipeline"
    replay(FakeCollector(), RULES, date(2026, 8, 10), date(2026, 11, 23), runner=baseline.run,
           runner_name="pipeline", run_dir=run_dir, mapper=mapper, mapper_name="m", drafter=drafter,
           drafter_mode="cached")
    run = RunSummary.model_validate_json(run_summary_path(run_dir).read_text(encoding="utf-8"))
    assert run.limits == []
    assert (run.api_calls, run.blocked_events, run.cache_hits, run.cache_writes) == (0, 0, 0, 0)

    since = {"draft_failures": 2, "draft_cache_misses": 3}
    drafter.failures, drafter.cache_misses = 3, 3          # 이번 실행에서 실패 1건만 늘었다
    run = _run_summary(date(2026, 8, 10), date(2026, 11, 23), "18:00", "pipeline", None, drafter, "cached", [], since)
    assert run.limits == ["draft_failed"]


def test_client_exception_is_not_cached_and_keeps_response_order(tmp_path):
    # 타임아웃 같은 클라이언트 예외는 저장하지 않고 순번도 쓰지 않는다. 다음 성공 응답이 첫 자리에 저장되고,
    # cached 는 예외를 재현하지 않는다 (그 호출이 저장 응답을 받는다) — 재현 범위 밖이라는 경계
    from eval.replay import CachedMapClient

    class Flaky:
        model = "synthetic"
        calls = 0

        def complete(self, system, user):
            self.calls += 1
            if self.calls == 1:
                raise TimeoutError("synthetic timeout")
            return f"R{self.calls}"
    cache_dir = tmp_path / "data/mock/llm_cache"
    live = CachedMapClient(Flaky(), cache_dir, "synthetic")
    with pytest.raises(TimeoutError):
        live.complete("s", "u")
    assert live.complete("s", "u") == "R2" and live.complete("s", "u") == "R3"
    import json
    stored = [json.loads(p.read_text(encoding="utf-8")) for p in cache_dir.glob("map-*.json")]
    assert [s["responses"] for s in stored] == [["R2", "R3"]] and live.writes == 2

    cached = CachedMapClient(None, cache_dir, "synthetic")
    assert [cached.complete("s", "u"), cached.complete("s", "u")] == ["R2", "R3"]
    with pytest.raises(LookupError):
        cached.complete("s", "u")


@pytest.mark.parametrize("where", ["outside", "out", "data/x"])
def test_cli_out_must_be_inside_repo_out(cli_inputs, tmp_path_factory, capsys, where):
    # 성공하면 출력 폴더의 날짜 폴더 · manifest 를 지우고 바꾸므로 out/ 아래만 받는다 (Sonar S8707)
    mod, root, kb, rules = cli_inputs
    target = tmp_path_factory.mktemp("elsewhere") if where == "outside" else root / where
    target.mkdir(parents=True, exist_ok=True)
    (target / "manifest.json").write_text("KEEP", encoding="utf-8")
    assert mod.main(["--from", "2026-09-01", "--to", "2026-09-01", "--out", str(target)]) == 1
    assert "invalid_path" in capsys.readouterr().err
    assert (target / "manifest.json").read_text(encoding="utf-8") == "KEEP"


def test_publish_failure_restores_previous_output(cli_inputs, monkeypatch):
    # 결과를 옮기는 도중 실패하면 새 결과는 지우고 이전 결과를 그대로 되돌린다 (#79 리뷰)
    from pathlib import Path as P
    mod, root, kb, rules = cli_inputs
    out = root / "out/run"
    (out / "2026-08-01").mkdir(parents=True)
    (out / "2026-08-01/status.json").write_text("OLD", encoding="utf-8")
    (out / "manifest.json").write_text("OLD", encoding="utf-8")
    (out / "notes.txt").write_text("keep", encoding="utf-8")
    real_rename = P.rename

    def flaky(self, target):
        if P(target).name == "run.json" and P(target).parent == out:      # 마지막 파일에서 실패
            raise PermissionError("synthetic lock")
        return real_rename(self, target)
    monkeypatch.setattr(P, "rename", flaky)
    with pytest.raises(PermissionError):
        mod.main(["--from", "2026-09-01", "--to", "2026-09-02", "--out", str(out)])
    assert sorted(p.name for p in out.iterdir()) == ["2026-08-01", "manifest.json", "notes.txt"]
    assert (out / "manifest.json").read_text(encoding="utf-8") == "OLD"
    assert (out / "2026-08-01/status.json").read_text(encoding="utf-8") == "OLD"
    assert not list(out.parent.glob(".run.*"))                          # 작업 · 백업 폴더도 남기지 않는다
