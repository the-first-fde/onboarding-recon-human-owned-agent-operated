"""E3-06: 합성 입력 기반 일일 파이프라인 및 조건부 로컬 통합 검증."""
from collection_helpers import synthetic_cutoff

from collection_helpers import SuccessfulCollection
from copy import deepcopy
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

from recon import pipeline
from recon.collectors import MockCollector
from recon.models import Case, CheckState, Event
from recon.output import SCHEMA_VERSION, CaseStatus, StatusFile

KST = timezone(timedelta(hours=9))
ROOT = Path(__file__).resolve().parents[1]


def stamp(day=3, hour=18):
    return datetime(2026, 9, day, hour, tzinfo=KST)


def make_case(case_id="synthetic-1", **fields):
    return Case(**(dict(case_id=case_id, name="가온", confirmed_on=date(2026, 8, 10),
                       start_on=date(2026, 9, 1), first_office_day=date(2026, 9, 3),
                       career=False, laptop=True, leader="가상 리더", template_version="v3",
                       template_history=[{"from": "2026-09-03", "version": "v3.1"}]) | fields))


def make_rule(item_id="ON-01", **fields):
    return dict(id=item_id, title="합성 업무", phase="첫 주", owner="인사", tier="auto",
                condition=None, due="D+3", evidence=[
                    {"role": "done", "channel": "gmail", "kind": "received",
                     "title_contains": ["완료"]}]) | fields


def make_rules(*items):
    return dict(version=1, template="v3.2", roles={}, items=list(items or [make_rule()]))


def make_event(ref="mail:done", **fields):
    return Event(**(dict(ts=stamp(3, 12), channel="gmail", kind="received",
                        ref=ref, title="합성 완료") | fields))


class SyntheticCollector(SuccessfulCollection):
    """시간/DM 필터를 일부러 적용하지 않아 파이프라인의 이중 차단을 검증한다."""

    def __init__(self, cases=None, events=(), checks=None):
        self._cases = [make_case()] if cases is None else cases
        self._events = list(events)
        self._checks = checks or {}
        self.queries = []

    def cases(self, as_of):
        return self._cases

    def events(self, case, since, until):
        self.queries.append((case.case_id, since, until))
        return self._events

    def checklist_state(self, case, as_of):
        return self._checks.get(case.case_id, {})


def test_status_contract_order_summary_and_no_file_writes(monkeypatch):
    rules = make_rules(make_rule("ON-03", tier="manual", evidence=[]),
                       make_rule(), make_rule("ON-02", condition="career"))
    collector = SyntheticCollector(events=[make_event()])

    def forbidden_write(*args, **kwargs):
        pytest.fail("pipeline must not write files")

    with monkeypatch.context() as patch:
        patch.setattr(Path, "write_text", forbidden_write)
        patch.setattr(Path, "write_bytes", forbidden_write)
        result = pipeline.run(collector, rules, stamp())
    assert isinstance(result, StatusFile)
    assert (result.runner, result.schema_version, result.as_of) == ("pipeline", SCHEMA_VERSION, stamp())
    assert result.rules_version == "evidence_rules v1 · template v3.2"
    case = result.cases[0]
    assert (case.case_id, case.name, case.start_on, case.template_version) == (
        "synthetic-1", "가온", date(2026, 9, 1), "v3.1")
    assert [i.item_id for i in case.items] == ["ON-01", "ON-02", "ON-03"]
    assert [i.status for i in case.items] == ["완료", "해당 없음", "예정"]
    assert case.summary == CaseStatus.summarize(case.items)
    assert case.summary.status == {"완료": 1, "늦게 완료": 0, "진행 중": 0,
                                   "지연": 0, "예정": 1, "해당 없음": 1}
    assert case.summary.mismatch["체크 제안"] == 1
    _, since, until = collector.queries[0]
    assert since.utcoffset() == timedelta(hours=9)
    assert since < datetime(2026, 8, 10, tzinfo=KST) < until == stamp()


@pytest.mark.parametrize("retro", [date(2026, 11, 25), "2026-11-25"])
def test_retro_due_overrides_regular_due(retro):
    result = pipeline.run(SyntheticCollector(), make_rules(make_rule(retro_due=retro, due="invalid")), stamp())
    assert result.cases[0].items[0].due == date(2026, 11, 25)


def test_weekend_due_is_moved_to_previous_weekday():
    result = pipeline.run(SyntheticCollector(), make_rules(make_rule(due="D-3")), stamp())
    assert result.cases[0].items[0].due == date(2026, 8, 28)


def test_nonapplicable_skips_due_and_evidence_interpretation():
    rule = make_rule(condition="career", due="invalid", retro_due="invalid",
                     evidence=[{"role": "invalid"}])
    item = pipeline.run(SyntheticCollector(events=[make_event()]), make_rules(rule), stamp()).cases[0].items[0]
    assert (item.applies, item.status, item.due) == (False, "해당 없음", None)
    assert item.evidence == []


def test_previous_items_are_joined_by_case_and_item_without_mutation():
    cases = [make_case(), make_case("synthetic-2")]
    rules = make_rules(make_rule("ON-02", tier="manual", evidence=[]), make_rule())
    collector = SyntheticCollector(cases=cases, events=[make_event()])
    prev = pipeline.run(collector, rules, stamp())
    prev.cases.reverse()
    for case in prev.cases:
        case.items.reverse()
    snapshot = deepcopy((rules, prev))
    collector._checks = {"synthetic-1": {"ON-01": CheckState(
        item_id="ON-01", checked=True, checked_on=date(2026, 9, 4))}}
    result = pipeline.run(collector, rules, stamp(4), prev=prev)
    first, second = result.cases
    assert first.items[0].days_wrong == 1
    assert second.items[0].days_wrong == 2
    assert [h.checked for h in first.items[0].history] == [False, True]
    assert len(second.items[0].history) == 1
    assert all(c.items[1].days_wrong == 0 for c in result.cases)
    assert (rules, prev) == snapshot
    assert result == pipeline.run(collector, rules, stamp(4), prev=prev)
    assert (rules, prev) == snapshot


def test_manual_checked_item_uses_human_evidence():
    collector = SyntheticCollector(checks={"synthetic-1": {"ON-01": CheckState(
        item_id="ON-01", checked=True, checked_on=date(2026, 9, 3))}})
    item = pipeline.run(collector, make_rules(make_rule(tier="manual", evidence=[])), stamp()).cases[0].items[0]
    assert (item.status, item.evidence[0].grade) == ("완료", "H")


def test_future_and_dm_are_removed_before_evaluation(monkeypatch):
    at_boundary = make_event(ts=stamp(), ref="mail:boundary")
    past = make_event(ref="mail:past")
    events = [make_event(ts=stamp() + timedelta(seconds=1), ref="mail:future"),
              make_event(channel="chat", kind="dm", ref="chat:dm"), at_boundary, past]
    original = pipeline.evaluate_rule
    seen = []

    def inspect(rule, roles, case, inputs, as_of):
        seen.extend(e.ref for e in inputs)
        return original(rule, roles, case, inputs, as_of)

    monkeypatch.setattr(pipeline, "evaluate_rule", inspect)
    item = pipeline.run(SyntheticCollector(events=events), make_rules(), stamp()).cases[0].items[0]
    assert set(seen) == {past.ref, at_boundary.ref}
    assert {e.ref for e in item.evidence} <= {past.ref, at_boundary.ref}


@pytest.mark.parametrize("missing", ["items", "roles"])
def test_missing_required_rule_keys_is_value_error(missing):
    rules = make_rules()
    del rules[missing]
    with pytest.raises(ValueError):
        pipeline.run(SyntheticCollector(), rules, stamp())


def test_naive_as_of_is_value_error():
    with pytest.raises(ValueError):
        pipeline.run(SyntheticCollector(), make_rules(), stamp().replace(tzinfo=None))


def test_mapper_without_candidates_preserves_result(version_knowledge):
    collector, rules = SyntheticCollector(), make_rules()
    plain = pipeline.run(collector, rules, stamp(), knowledge=version_knowledge)
    mapper = SyntheticMapper(version_knowledge)
    assert pipeline.run(collector, rules, stamp(), mapper=mapper,
                        knowledge=version_knowledge) == plain
    assert mapper.calls == []


def test_rule_interpretation_error_is_not_hidden():
    rule = make_rule(evidence=[{"role": "done", "unknown_key": "value"}])
    with pytest.raises(ValueError):
        pipeline.run(SyntheticCollector(), make_rules(rule), stamp())


def test_empty_cases_produce_empty_status():
    assert pipeline.run(SyntheticCollector(cases=[]), make_rules(), stamp()).cases == []


@pytest.mark.skipif(not (ROOT / "data/mock").is_dir(), reason="local data/mock unavailable")
def test_local_on01_integration():
    # MockCollector는 엔진 입력 네 파일만 읽으며 labels/ground_truth를 읽지 않는다.
    collector = MockCollector(ROOT / "data/mock")
    rules = yaml.safe_load((ROOT / "rules/evidence_rules.yaml").read_text(encoding="utf-8"))
    result = pipeline.run(collector, rules, datetime(2026, 8, 12, 18, tzinfo=KST))
    assert result.cases
    for case in result.cases:
        assert len(case.items) == 56
        item = next(i for i in case.items if i.item_id == "ON-01")
        assert (item.status, item.completed_on) == ("완료", date(2026, 8, 12))
        assert item.evidence and {e.grade for e in item.evidence} == {"A"}


@pytest.fixture
def version_knowledge(tmp_path):
    from recon.knowledge import load_knowledge
    for version, start, end, omitted in [
        ("v3", "2026-07-01", "2026-09-03", {"ON-15", "ON-30", "ON-32"}),
        ("v3.1", "2026-09-03", "2026-11-19", {"ON-30", "ON-32"}),
        ("v3.2", "2026-11-19", None, set()),
    ]:
        meta = {"observed_at": "2000-01-01T00:00:00+09:00", "id": "onboarding-checklist", "kind": "template", "title": "Synthetic checklist",
                "source": "synthetic/checklist", "version": version, "effective_from": start,
                "effective_to": end, "item_ids": [f"ON-{n:02d}" for n in range(1, 57)
                                                if f"ON-{n:02d}" not in omitted],
                "access_scope": "code_only", 'observed_basis': 'manifest', 'observed_precision': 'second', 'observed_kind': 'observed'}
        (tmp_path / f"{version}.md").write_text(
            "---\n" + yaml.safe_dump(meta) + "---\nSYNTHETIC_PRIVATE_BODY", encoding="utf-8")
    return load_knowledge(tmp_path)


def evolving_case(**fields):
    return make_case(template_history=[
        {"from": "2026-08-25", "version": "v3"},
        {"from": "2026-09-03", "version": "v3.1"},
        {"from": "2026-11-19", "version": "v3.2"}], **fields)


def version_rules():
    return make_rules(*(make_rule(f"ON-{n:02d}", due="D+0", **(
        {"retro_due": "2026-11-25"} if n in (30, 32) else {})) for n in range(1, 57)))


@pytest.mark.parametrize("with_knowledge", [True, False])
def test_version_transition_uses_kst_day_for_utc_as_of(version_knowledge, with_knowledge):
    collector = SyntheticCollector(cases=[evolving_case()])
    rules = version_rules()
    knowledge = version_knowledge if with_knowledge else None
    utc_as_of = datetime(2026, 11, 18, 23, 30, tzinfo=timezone.utc)
    kst_as_of = utc_as_of.astimezone(KST)

    kst_result = pipeline.run(collector, rules, kst_as_of, knowledge=knowledge)
    kst_case = kst_result.cases[0]
    assert kst_case.template_version == "v3.2"
    assert [item.item_id for item in kst_case.items] == [f"ON-{n:02d}" for n in range(1, 57)]
    assert all(item.due == date(2026, 11, 25) for item in kst_case.items
               if item.item_id in ("ON-30", "ON-32"))

    utc_result = pipeline.run(collector, rules, utc_as_of, knowledge=knowledge)
    assert utc_result.cases == kst_result.cases


@pytest.mark.parametrize(("day", "count"), [
    (date(2026, 8, 31), 53), (date(2026, 9, 3), 54),
    (date(2026, 11, 18), 54), (date(2026, 11, 19), 56),
])
def test_knowledge_filters_before_matching_and_judging(version_knowledge, monkeypatch, day, count):
    seen_match, seen_judge = [], []
    original_match, original_judge = pipeline.evaluate_rule, pipeline.judge_item

    def match(rule, *args, **kwargs):
        seen_match.append(rule["id"])
        return original_match(rule, *args, **kwargs)

    def judge(rule, **kwargs):
        seen_judge.append(rule["id"])
        return original_judge(rule, **kwargs)

    monkeypatch.setattr(pipeline, "evaluate_rule", match)
    monkeypatch.setattr(pipeline, "judge_item", judge)
    collector = SyntheticCollector(cases=[evolving_case()], events=[make_event()])
    result = pipeline.run(collector, version_rules(), datetime.combine(day, stamp().timetz()),
                          knowledge=version_knowledge).cases[0]
    ids = [item.item_id for item in result.items]
    assert len(ids) == count
    assert ids == seen_match == seen_judge
    assert result.summary == CaseStatus.summarize(result.items)
    assert sum(result.summary.status.values()) == count
    assert ("ON-30" in ids) == (count == 56)
    assert ("ON-32" in ids) == (count == 56)


def test_retro_due_only_for_added_items_of_existing_case(version_knowledge):
    old = evolving_case()
    new = make_case("synthetic-new", start_on=date(2026, 11, 19),
                    template_version="v3.2", template_history=[])
    rules = version_rules()
    collector = SyntheticCollector(cases=[old, new])
    before = deepcopy((rules, old, new, version_knowledge))
    result = pipeline.run(collector, rules, datetime(2026, 11, 19, 18, tzinfo=KST),
                          knowledge=version_knowledge)
    for case, due in zip(result.cases, (date(2026, 11, 25), date(2026, 11, 19))):
        items = {item.item_id: item for item in case.items}
        assert items["ON-30"].due == items["ON-32"].due == due
        assert items["ON-15"].due == case.start_on  # 추가 항목도 retro_due 없으면 평소 기한
        assert items["ON-01"].due == case.start_on
    assert (rules, old, new, version_knowledge) == before


def test_retro_due_on_original_item_is_ignored(version_knowledge):
    rules = make_rules(make_rule("ON-01", due="D+0", retro_due="2026-11-25"))
    item = pipeline.run(SyntheticCollector(cases=[evolving_case()]), rules,
                        datetime(2026, 11, 19, 18, tzinfo=KST),
                        knowledge=version_knowledge).cases[0].items[0]
    assert item.due == date(2026, 9, 1)


def test_explicit_none_preserves_legacy_56_items_and_retro_due():
    collector, rules = SyntheticCollector(cases=[evolving_case()]), version_rules()
    implicit = pipeline.run(collector, rules, stamp())
    explicit = pipeline.run(collector, rules, stamp(), knowledge=None)
    assert implicit == explicit
    assert len(explicit.cases[0].items) == 56
    assert all(item.due == date(2026, 11, 25) for item in explicit.cases[0].items
               if item.item_id in ("ON-30", "ON-32"))


def test_unavailable_knowledge_stops_pipeline(version_knowledge, capsys, caplog):
    from recon.knowledge import KnowledgeError
    collector = SyntheticCollector(cases=[make_case(template_history=[], template_version="unknown")])
    with pytest.raises(KnowledgeError) as caught:
        pipeline.run(collector, version_rules(), stamp(), knowledge=version_knowledge)
    message = str(caught.value)
    assert all(value in message for value in ("onboarding-checklist", "unknown", "2026-09-03"))
    assert "SYNTHETIC_PRIVATE_BODY" not in message
    assert capsys.readouterr() == ("", "") and caplog.text == ""


def test_on15_retro_due_depends_on_first_case_version(version_knowledge):
    old = evolving_case()
    new = make_case("synthetic-v3.1", template_version="v3.1", template_history=[],
                    start_on=date(2026, 9, 3))
    rules = make_rules(make_rule("ON-15", due="D+0", retro_due="2026-11-25"))
    result = pipeline.run(SyntheticCollector(cases=[old, new]), rules,
                          datetime(2026, 9, 3, 18, tzinfo=KST), knowledge=version_knowledge)
    assert [case.items[0].item_id for case in result.cases] == ["ON-15", "ON-15"]
    assert [case.items[0].due for case in result.cases] == [date(2026, 11, 25), date(2026, 9, 3)]


class SyntheticMapper:
    general_affairs = ()

    def __init__(self, kb, status="accepted", **changes):
        self.kb, self.status, self.changes, self.calls = kb, status, changes, []

    def map(self, event, **kwargs):
        from recon.mapper import MappingOutcome
        from recon.models import MappingResult
        self.calls.append((event, kwargs))
        result = MappingResult(**(dict(case=kwargs["cases"][0].name, item_id="ON-01",
                                      signal="blocker", confidence=0.9, quote="합성 인용",
                                      reason="RAW_SENTINEL") | self.changes))
        return MappingOutcome(status=self.status, result=result, event_ref=event.ref,
                              model="synthetic", attempts=1)


def mapping_rule(item_id="ON-01", signal="blocker"):
    return make_rule(item_id, evidence=[dict(role=signal, channel="chat", kind="space_post",
                                            llm_signal=signal)])


def mapping_event(**fields):
    return make_event(**(dict(channel="chat", kind="space_post", actor="가온", title=None,
                             text="합성 인용 BODY_SENTINEL") | fields))


@pytest.mark.parametrize("status,changes,adopt", [
    ("accepted", {}, True), ("needs_review", {}, False), ("rejected", {}, False),
    ("filtered", {}, False), ("accepted", {"signal": "done"}, False),
    ("accepted", {"item_id": "ON-56"}, False),
    ("accepted", {"case": "다른 가상인"}, False),
    ("accepted", {"confidence": 0.6}, False),
])
def test_mapped_evidence_adoption(version_knowledge, status, changes, adopt, caplog):
    mapper = SyntheticMapper(version_knowledge, status, **changes)
    collector, rules = SyntheticCollector(events=[mapping_event()]), make_rules(mapping_rule())
    plain = pipeline.run(collector, rules, stamp(), knowledge=version_knowledge).cases[0].items[0]
    result = pipeline.run(collector, rules, stamp(), mapper=mapper,
                          knowledge=version_knowledge)
    item = result.cases[0].items[0]
    assert len(mapper.calls) == 1
    assert bool(item.evidence) == adopt
    assert item.mismatch == (["막힘 신호"] if adopt else [])
    assert (item.status, item.completed_on, item.days_wrong) == (
        plain.status, plain.completed_on, plain.days_wrong)
    if adopt:
        evidence = item.evidence[0]
        assert (evidence.grade, evidence.role, evidence.ref, evidence.quote,
                evidence.confidence) == ("B", "blocker", "mail:done", "합성 인용", 0.9)
    assert "BODY_SENTINEL" not in result.model_dump_json() + caplog.text
    assert "RAW_SENTINEL" not in result.model_dump_json() + caplog.text


def test_mapping_event_time_history_memo_and_dm(version_knowledge):
    event = mapping_event()
    prior = mapping_event(ref="prior", ts=stamp(2, 10))
    others = [mapping_event(ref="dm", kind="dm"),
              mapping_event(ref="foreign", ts=stamp(2), case_hint="다른 가상인"),
              mapping_event(ref="future", ts=stamp(5)),
              mapping_event(ref="labels/answer", ts=stamp(2))]
    mapper, memo = SyntheticMapper(version_knowledge), {}
    collector = SyntheticCollector(cases=[evolving_case()], events=[event, prior, *others, event])
    rules = make_rules(mapping_rule())
    first = pipeline.run(collector, rules, stamp(), mapper=mapper,
                         knowledge=version_knowledge, memo=memo)
    second = pipeline.run(collector, rules, stamp(4), mapper=mapper,
                          knowledge=version_knowledge, memo=memo)
    assert len(mapper.calls) == 2
    current = next(kwargs for e, kwargs in mapper.calls if e.ref == event.ref)
    assert current["as_of"] == event.ts.date()
    assert [e.ref for e in current["history"]] == ["prior"]
    assert first.cases[0].items[0].evidence == second.cases[0].items[0].evidence
    assert len(first.cases[0].items[0].evidence) == 2


def test_no_candidates_or_dm_never_calls_mapper(version_knowledge):
    mapper = SyntheticMapper(version_knowledge)
    events = [mapping_event(kind="dm"), make_event(),
              mapping_event(ref="inactive", ts=stamp(2))]
    result = pipeline.run(SyntheticCollector(cases=[evolving_case()], events=events),
                          make_rules(mapping_rule("ON-15")), stamp(4), mapper=mapper,
                          knowledge=version_knowledge)
    assert not mapper.calls
    assert all(not item.evidence for item in result.cases[0].items)


def test_mapper_requires_explicit_knowledge(version_knowledge):
    mapper = SyntheticMapper(version_knowledge)
    collector = SyntheticCollector(events=[mapping_event()])
    with pytest.raises(ValueError, match="knowledge"):
        pipeline.run(collector, make_rules(mapping_rule()), stamp(), mapper=mapper)
    assert collector.queries == []
    assert mapper.calls == []


@pytest.mark.parametrize("invalid", [None, "case", "item"])
def test_concurrent_cases_keep_b_evidence_isolated(version_knowledge, invalid):
    from recon.mapper import MappingOutcome
    from recon.models import MappingResult
    first = evolving_case()
    second = evolving_case(case_id="synthetic-2", name="가상여름")
    events = [mapping_event(ref="shared-ref", actor=case.name, case_hint=case.name,
                            text=f"합성 인용 업무 {number}")
              for case, number in ((first, "하나"), (second, "둘"))]
    rules = make_rules(mapping_rule("ON-01"), mapping_rule("ON-02"))
    for rule, number in zip(rules["items"], ("하나", "둘")):
        rule["evidence"][0]["text_contains"] = [f"업무 {number}"]

    class CaseMapper(SyntheticMapper):
        def map(self, event, **kwargs):
            self.calls.append((event, kwargs))
            case = kwargs["cases"][0]
            expected = "ON-01" if case.case_id == first.case_id else "ON-02"
            assert [item.item_id for item in kwargs["candidates"]] == [expected]
            assert all(e.case_hint == case.name for e in kwargs["history"])
            result = MappingResult(
                case=second.name if invalid == "case" and case == first else case.name,
                item_id="ON-02" if invalid == "item" and case == first else expected,
                signal="blocker", confidence=0.9, quote="합성 인용", reason="합성 검증")
            return MappingOutcome(status="accepted", result=result, event_ref=event.ref,
                                  model="synthetic", attempts=1)

    mapper, memo = CaseMapper(version_knowledge), {}
    collector = SyntheticCollector(cases=[first, second], events=events)
    result = pipeline.run(collector, rules, stamp(), mapper=mapper,
                          knowledge=version_knowledge, memo=memo)
    again = pipeline.run(collector, rules, stamp(4), mapper=mapper,
                         knowledge=version_knowledge, memo=memo)
    assert len(mapper.calls) == len(memo) == 2
    for case_index, own_item in ((0, "ON-01"), (1, "ON-02")):
        for item, repeated in zip(result.cases[case_index].items, again.cases[case_index].items):
            expected = item.item_id == own_item and (case_index == 1 or invalid is None)
            assert bool(item.evidence) == expected
            assert item.evidence == repeated.evidence
            assert item.mismatch == (["막힘 신호"] if expected else [])
            assert item.completed_on is None


@pytest.mark.parametrize("holiday_type", [set, frozenset])
@pytest.mark.parametrize(("due_expr", "holidays", "expected"), [
    ("D+3", {date(2026, 9, 4)}, date(2026, 9, 3)),
    ("D+6", {date(2026, 9, 4), date(2026, 9, 7)}, date(2026, 9, 3)),
    ("D-3", {date(2026, 8, 28)}, date(2026, 8, 27)),
])
def test_holidays_adjust_regular_due_for_every_case_and_item(
        holiday_type, due_expr, holidays, expected):
    collector = SyntheticCollector(cases=[make_case(), make_case("synthetic-2")])
    rules = make_rules(make_rule(due=due_expr), make_rule("ON-02", due=due_expr))
    holidays = holiday_type(holidays)
    before = deepcopy((rules, collector._cases, holidays))

    result = pipeline.run(collector, rules, stamp(7), holidays=holidays)

    assert len(result.cases) == 2
    for case in result.cases:
        assert [item.item_id for item in case.items] == ["ON-01", "ON-02"]
        assert [item.due for item in case.items] == [expected, expected]
        assert [item.status for item in case.items] == ["지연", "지연"]
    assert (rules, collector._cases, holidays) == before


@pytest.mark.parametrize("holidays", [None, set(), frozenset()])
def test_no_holidays_preserves_default_result(holidays):
    collector = SyntheticCollector(cases=[evolving_case()])
    rules = version_rules()
    default = pipeline.run(collector, rules, stamp())

    assert pipeline.run(collector, rules, stamp(), holidays=holidays) == default


@pytest.mark.parametrize("with_knowledge", [False, True])
@pytest.mark.parametrize("retro_due", [date(2026, 11, 25), "2026-11-25"])
def test_holidays_preserve_retro_due(version_knowledge, with_knowledge, retro_due):
    rules = make_rules(make_rule("ON-30", due="D+0", retro_due=retro_due))
    result = pipeline.run(
        SyntheticCollector(cases=[evolving_case()]), rules,
        datetime(2026, 11, 25, 18, tzinfo=KST),
        knowledge=version_knowledge if with_knowledge else None,
        holidays={date(2026, 11, 25), date(2026, 9, 1)})

    assert result.cases[0].items[0].due == date(2026, 11, 25)


def test_holidays_adjust_regular_due_of_new_case_with_retro_rule(version_knowledge):
    case = make_case(start_on=date(2026, 11, 19), template_version="v3.2",
                     template_history=[])
    rules = make_rules(make_rule("ON-30", due="D+0", retro_due="2026-11-25"))
    result = pipeline.run(
        SyntheticCollector(cases=[case]), rules,
        datetime(2026, 11, 19, 18, tzinfo=KST), knowledge=version_knowledge,
        holidays=frozenset({date(2026, 11, 19)}))

    assert result.cases[0].items[0].due == date(2026, 11, 18)


@pytest.mark.parametrize("condition", ["career", "laptop"])
def test_holidays_leave_nonapplicable_due_none(condition):
    rule = make_rule(condition=condition, due="invalid", retro_due="invalid",
                     evidence=[{"role": "invalid"}])
    collector = SyntheticCollector(cases=[make_case(career=False, laptop=False)],
                                   events=[make_event()])
    item = pipeline.run(collector, make_rules(rule), stamp(),
                        holidays={date(2026, 9, 3)}).cases[0].items[0]

    assert (item.applies, item.status, item.due) == (False, "해당 없음", None)
    assert item.evidence == []


@pytest.fixture
def candidate_name_knowledge():
    """E4-08: 실제 지식과 무관한 연습 과제 표."""
    from recon.knowledge import CHECKLIST_DOC_ID, KnowledgeBase, KnowledgeDoc

    bodies = (
        "| 항목ID | 기준일 | 항목 | 담당 | 이 판 내용(변경기록 요약) |\n"
        "| --- | --- | --- | --- | --- |\n"
        "| ON-01 | D+0 | 합성 종이별 접기 | 가상 담당 | 합성 옛 요약 |\n"
        "| ON-02 | | | | 합성 리본 색 고르기 |\n"
        "| ON-03 | | | | |\n"
        "| ON-31 | | | | 합성 실습: PC 보안 프로그램 초대 메일 카드 분류 |\n",
        "| 항목ID | 이 판 내용(변경기록 요약) | 담당 | 항목 |\n"
        "| --- | --- | --- | --- |\n"
        "| ON-01 | 합성 새 요약 | 가상 담당 | 합성 미래 종이배 접기 |\n"
        "| ON-31 | | 가상 담당 | 합성 미래 색연필 정리 |\n",
    )
    return KnowledgeBase(tuple(KnowledgeDoc(observed_at="2000-01-01T00:00:00+09:00",
        id=CHECKLIST_DOC_ID, kind="template", title="합성 연습 양식",
        source="synthetic:craft", version=version, effective_from=start,
        effective_to=end, item_ids=("ON-01", "ON-02", "ON-03", "ON-04", "ON-31"),
        access_scope="llm_allowed", body=body, path=Path(f"synthetic-{version}.md"),
    observed_basis='manifest', observed_precision='second', observed_kind='observed') for version, start, end, body in (
        ("v3", "2026-08-01", "2026-09-03", bodies[0]),
        ("v3.1", "2026-09-03", None, bodies[1]),
    )))


def candidate_name_case(**fields):
    return make_case(template_history=[
        {"from": "2026-08-01", "version": "v3"},
        {"from": "2026-09-03", "version": "v3.1"},
    ], **fields)


@pytest.mark.parametrize("item_id,expected", [
    ("ON-01", "합성 종이별 접기"),
    ("ON-02", "합성 리본 색 고르기"),
    ("ON-03", "합성 규칙 제목"),
    ("ON-04", "합성 규칙 제목"),
])
def test_item_name_uses_version_row_or_fallback(candidate_name_knowledge, item_id, expected):
    assert pipeline.item_name(candidate_name_knowledge, candidate_name_case(), item_id,
                              date(2026, 9, 2), fallback="합성 규칙 제목") == expected


def test_item_name_tracks_case_version_and_column_headers(candidate_name_knowledge):
    case = candidate_name_case()
    assert pipeline.item_name(candidate_name_knowledge, case, "ON-01", date(2026, 9, 3),
                              fallback="합성 규칙 제목") == "합성 미래 종이배 접기"
    retained = make_case(template_history=[], template_version="v3")
    assert pipeline.item_name(candidate_name_knowledge, retained, "ON-01", date(2026, 9, 4),
                              fallback="합성 규칙 제목") == "합성 종이별 접기"


def test_item_name_does_not_read_unavailable_future_version(candidate_name_knowledge):
    from recon.knowledge import KnowledgeError

    case = make_case(template_history=[], template_version="v3.1")
    with pytest.raises(KnowledgeError):
        pipeline.item_name(candidate_name_knowledge, case, "ON-01", date(2026, 9, 2),
                           fallback="합성 규칙 제목")


def test_candidate_names_preserve_selection_signals_and_context(candidate_name_knowledge):
    from recon.context import build_context
    from recon.models import MappingResult
    from recon.retriever import RetrievalQuery

    case = candidate_name_case()
    event = mapping_event(ts=stamp(2, 12))
    rules = make_rules(mapping_rule("ON-31"), mapping_rule("ON-01", "done"),
                       mapping_rule("ON-56"), make_rule("ON-02"))
    before = deepcopy((case, event, rules, candidate_name_knowledge))
    # 실행일이 뒤여도 후보 이름은 이벤트 당일 판을 사용한다.
    selection = pipeline.candidates_for(event, case, rules, [event], stamp(4),
                                         kb=candidate_name_knowledge)
    assert [(item.item_id, item.owner) for item in selection] == [
        ("ON-01", "인사"), ("ON-31", "인사")]
    assert dict(selection.signals) == {"ON-01": frozenset({"done"}),
                                       "ON-31": frozenset({"blocker"})}
    assert selection.items[0].name == "합성 종이별 접기"
    assert selection.items[1].name == (
        "합성 실습: PC 보안 프로그램 초대 메일 카드 분류")
    bundle = build_context(instructions="합성 매핑 연습", event=event, cases=[case],
                           candidates=selection.items, kb=candidate_name_knowledge,
                           query=RetrievalQuery(item_ids=("ON-31",)), history=[],
                           output_model=MappingResult, as_of=event.ts.date(), observed_as_of=synthetic_cutoff(event.ts.date()))
    rendered = "\n".join(bundle.render())
    assert "PC 보안 프로그램 초대 메일" in rendered
    assert "합성 미래" not in rendered
    assert (case, event, rules, candidate_name_knowledge) == before


def test_candidate_name_change_preserves_judgment(candidate_name_knowledge):
    from recon.knowledge import KnowledgeBase

    case, event = candidate_name_case(), mapping_event(ts=stamp(2, 12))
    rules = make_rules(mapping_rule())
    collector = SyntheticCollector(cases=[case], events=[event])
    fallback_kb = KnowledgeBase(tuple(doc.model_copy(update={"body": ""})
                                     for doc in candidate_name_knowledge.docs))
    named_mapper, fallback_mapper = (SyntheticMapper(kb) for kb in
                                     (candidate_name_knowledge, fallback_kb))
    named = pipeline.run(collector, rules, stamp(2), mapper=named_mapper,
                         knowledge=candidate_name_knowledge)
    fallback = pipeline.run(collector, rules, stamp(2), mapper=fallback_mapper,
                            knowledge=fallback_kb)
    assert named == fallback
    assert named.cases[0].items[0].mismatch == ["막힘 신호"]
    assert named_mapper.calls[0][1]["candidates"][0].name == "합성 종이별 접기"
    assert fallback_mapper.calls[0][1]["candidates"][0].name == "합성 업무"


def test_item_name_summary_excludes_latest_rule_title(candidate_name_knowledge):
    latest_title = "합성 미래 규칙 제목"
    name = pipeline.item_name(candidate_name_knowledge, candidate_name_case(), "ON-02",
                              date(2026, 9, 2), fallback=latest_title)
    assert name == "합성 리본 색 고르기"
    assert latest_title not in name


@pytest.mark.parametrize("title,summary,expected", [
    (r"합성 종이별 \| 종이배", "합성 요약", r"합성 종이별 \| 종이배"),
    ("", r"합성 리본 \| 색 고르기", r"합성 리본 \| 색 고르기"),
])
def test_item_name_preserves_escaped_pipe_cells(candidate_name_knowledge, title, summary, expected):
    from recon.knowledge import KnowledgeBase

    template = candidate_name_knowledge.docs[0].model_copy(update={
        "body": "| 항목ID | 기준일 | 항목 | 담당 | 이 판 내용(변경기록 요약) |\n"
                f"| ON-01 | 합성 기준 \\| 날짜 | {title} | 합성 담당 | {summary} |\n"})
    assert pipeline.item_name(KnowledgeBase((template,)), candidate_name_case(), "ON-01",
                              date(2026, 9, 2), fallback="합성 미래 제목") == expected
