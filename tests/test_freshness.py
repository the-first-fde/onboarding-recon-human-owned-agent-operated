"""E8-03: 합성 지식·이벤트·케이스만으로 최신화 판정을 검증한다."""
from dataclasses import FrozenInstanceError, replace
from datetime import date, datetime, timezone

import pytest
import yaml

from recon.freshness import (
    ImpactCandidate, detect_signals, judge_impacts, onboarding_started,
    retro_targets, template_changes,
)
from recon.judge import KST
from recon.knowledge import KnowledgeBase, load_knowledge
from recon.models import Case, Event


def instant(day=10, hour=18):
    return datetime(2026, 2, day, hour, tzinfo=KST)


@pytest.fixture
def kb(tmp_path):
    documents = [
        ("onboarding-checklist", "template", "v1", "2026-01-01", "2026-02-10",
         ["ON-01", "ON-02"], "| ON-01 | Old |\n| ON-02 | Delete |\n"),
        ("onboarding-checklist", "template", "v2", "2026-02-10", "2026-02-20",
         ["ON-01", "ON-03"], "| ON-01 | New |\n| ON-03 | Add |\n"),
        ("onboarding-checklist", "template", "v3", "2026-02-20", None,
         ["ON-01", "ON-03"], "Changed prose\n| ON-01 | New |\n| ON-03 | Add |\n"),
        ("sample-policy", "policy", "v1", "2026-02-10", None, ["ON-03"], "Synthetic policy\n"),
        ("sample-procedure", "procedure", "v1", "2026-02-11", None, [], "Synthetic procedure\n"),
    ]
    for index, (doc_id, kind, version, start, end, items, body) in enumerate(documents):
        meta = dict(observed_at="2000-01-01T00:00:00+09:00", id=doc_id, kind=kind, version=version, effective_from=start,
                    effective_to=end, item_ids=items, title="Synthetic knowledge",
                    source=f"synthetic/{index}", access_scope="code_only", observed_basis='manifest', observed_precision='second', observed_kind='observed')
        (tmp_path / f"{index}.md").write_text(
            "---\n" + yaml.safe_dump(meta) + "---\n" + body, encoding="utf-8")
    return load_knowledge(tmp_path)


def event(ref="mail:1", day=10, hour=9, **fields):
    return Event(**(dict(ts=instant(day, hour), channel="gmail", kind="received", ref=ref) | fields))


def candidate(**fields):
    return ImpactCandidate(**(dict(
        source_doc_id="sample-policy", source_version="v1",
        target_doc_id="onboarding-checklist", item_id="ON-03", section=None,
        op="add", origin="candidate", evidence_refs=(),
    ) | fields))


def case(case_id="fake-1", **fields):
    return Case(**(dict(
        case_id=case_id, name="Synthetic Person", confirmed_on=date(2026, 1, 1),
        start_on=date(2026, 1, 15), first_office_day=date(2026, 1, 15),
        leader="Synthetic Leader", career=True, laptop=True, template_version="v1",
        template_history=[{"from": "2026-01-01", "version": "v1"}],
    ) | fields))


def test_signals_filter_and_link_kst_dates(kb):
    events = [event(day=11), event(ref="mail:later", hour=19),
              event(ref="dm:1", channel="chat", kind="dm"),
              event(ref="sent:1", kind="sent"), event(ref="unrelated", day=9),
              event(ts=datetime(2026, 2, 10, 0, tzinfo=timezone.utc))]
    links = detect_signals(events, kb, instant())
    assert len(links) == 1
    assert links[0].knowledge.id == "sample-policy"
    assert links[0].judgement == "확정"
    assert set(links[0].evidence_refs) == {"mail:1", "kms:sample-policy@v1"}
    assert detect_signals([event(day=11, channel="chat", kind="space_post")], kb, instant(11))[0].knowledge.id == "sample-procedure"


def test_signal_ambiguity_in_both_directions(kb):
    events = [event(ref="b"), event(ref="a")]
    links = detect_signals(events, kb, instant())
    assert [link.event.ref for link in links] == ["a", "b"]
    assert all(link.knowledge is None and link.judgement == "확인 필요"
               and link.reason and link.evidence_refs for link in links)
    policy = kb.get("sample-policy")[0]
    extra = policy.model_copy(update={"id": "other-policy"})
    links = detect_signals([event()], KnowledgeBase(kb.docs + (extra,)), instant())
    assert len(links) == 1 and links[0].knowledge is None
    assert "kms:other-policy@v1" in links[0].evidence_refs


def test_template_diff_persists_until_next_version(kb):
    assert template_changes(kb, instant(9)) == ()
    changes = template_changes(kb, instant())
    assert [(c.item_id, c.op) for c in changes] == [
        ("ON-01", "modify"), ("ON-02", "remove"), ("ON-03", "add")]
    assert all(c.old_version == "v1" and c.new_version == "v2" and c.evidence_refs for c in changes)
    assert changes == template_changes(kb, instant(19))
    assert template_changes(kb, instant(20)) == ()  # 표 밖 문장은 무시한다.
    assert template_changes(KnowledgeBase(()), instant()) == ()


def test_diff_requires_both_rows_and_compares_exact_bytes(kb):
    old = kb.get("onboarding-checklist")[0]
    new = kb.get("onboarding-checklist")[1]
    old = old.model_copy(update={"body": "| ON-01 | Same |\n"})
    new = new.model_copy(update={"body": "| ON-01 | Same  |\nON-03 outside table"})
    changes = template_changes(KnowledgeBase((old, new)), instant())
    assert [(c.item_id, c.op) for c in changes] == [
        ("ON-01", "modify"), ("ON-02", "remove"), ("ON-03", "add")]


@pytest.mark.parametrize("fields, judgement", [
    ({}, "확정"), ({"item_id": "ON-01"}, "확인 필요"),
    ({"item_id": None, "section": "Synthetic paragraph"}, "확인 필요"),
    ({"source_doc_id": "onboarding-checklist", "source_version": "v2",
      "item_id": "ON-02", "origin": "template_diff", "op": "remove"}, "확정"),
])
def test_impact_metadata_and_candidate_origin(kb, fields, judgement):
    result, = judge_impacts([candidate(**fields)], kb, instant())
    assert result.judgement == judgement and result.evidence_refs
    if judgement == "확인 필요":
        assert result.reason


def test_unavailable_and_expired_impact_sources_are_discarded(kb):
    candidates = [candidate(source_doc_id="missing"), candidate(source_version="missing"),
                  candidate(source_doc_id="sample-procedure"),
                  candidate(source_doc_id="onboarding-checklist", source_version="v1")]
    assert judge_impacts(candidates, kb, instant()) == ()


def test_impact_conflict_priority_and_target_groups(kb):
    policy = kb.get("sample-policy")[0]
    other = policy.model_copy(update={"id": "other-policy"})
    base = KnowledgeBase(kb.docs + (other,))
    inputs = [candidate(), candidate(source_doc_id="other-policy")]
    impacts = judge_impacts(inputs, base, instant())
    assert len(impacts) == 1
    assert impacts[0].judgement == "확인 필요" and "같은 kind 충돌" in impacts[0].reason
    assert "kms:other-policy@v1" in impacts[0].evidence_refs
    inputs = [candidate(source_doc_id="sample-procedure"), candidate()]
    impacts = judge_impacts(inputs, kb, instant(11))
    assert len(impacts) == 1 and impacts[0].knowledge.id == "sample-policy"
    assert impacts[0].judgement == "확정"
    assert len(judge_impacts([candidate(), candidate(item_id="ON-01")], kb, instant())) == 2
    assert judge_impacts(inputs, kb, instant(11)) == judge_impacts(inputs[::-1], kb, instant(11))


def test_template_diff_confirmation_survives_duplicate_candidate(kb):
    raw = candidate(source_doc_id="onboarding-checklist", source_version="v2",
                    item_id="ON-02", op="remove")
    diff = replace(raw, origin="template_diff")
    result, = judge_impacts([raw, diff, diff], kb, instant())
    assert result.judgement == "확정"
    assert result.candidate.origin == "template_diff"


def test_kst_boundary_and_historical_signal(kb):
    utc_cutoff = datetime(2026, 2, 9, 15, tzinfo=timezone.utc)
    links = detect_signals([event(ts=utc_cutoff)], kb, utc_cutoff)
    assert links[0].knowledge.id == "sample-policy"
    assert template_changes(kb, utc_cutoff) == template_changes(kb, instant())
    assert judge_impacts([candidate()], kb, utc_cutoff)[0].judgement == "확정"
    policy = kb.get("sample-policy")[0].model_copy(update={"effective_to": date(2026, 2, 11)})
    base = KnowledgeBase((policy,))
    assert detect_signals([event()], base, instant(12))[0].knowledge == policy
    assert judge_impacts([candidate()], base, instant(11)) == ()


def test_missing_rows_do_not_imply_modification(kb):
    old, new, _ = kb.get("onboarding-checklist")
    new = new.model_copy(update={"body": "| ON-03 | Added |\n"})
    changes = template_changes(KnowledgeBase((old, new)), instant())
    assert [(c.item_id, c.op) for c in changes] == [("ON-02", "remove"), ("ON-03", "add")]


def test_retro_before_after_activation_and_onboarding_boundary(kb):
    impact, = judge_impacts([candidate()], kb, instant())
    earlier = case()
    same = case("same", template_history=[{"from": "2026-02-10", "version": "v2"}])
    later = case("later", template_history=[], start_on=date(2026, 2, 11))
    rules = {"items": [{"id": "ON-03", "condition": None, "retro_due": "2026-02-17"}]}
    before, = retro_targets(impact, [later, earlier, same], rules, kb, instant())
    assert (before.case_id, before.item_id, before.due, before.status) == (
        "fake-1", "ON-03", date(2026, 2, 17), "남음")
    assert before.reason is None and before.evidence_refs
    updated = earlier.model_copy(update={"template_history": earlier.template_history + [
        {"from": "2026-02-10", "version": "v2"}]})
    after, = retro_targets(impact, [updated], rules, kb, instant())
    assert (after.item_id, after.due, after.status) == ("ON-03", date(2026, 2, 17), "반영됨")
    assert "rules/evidence_rules.yaml#ON-03" in after.evidence_refs
    assert onboarding_started(earlier) == date(2026, 1, 1)
    assert onboarding_started(later) == later.start_on


@pytest.mark.parametrize("rule, fields, expected_status, expected_reason", [
    pytest.param({"condition": "career"}, {"career": False}, None, None, id="career-excluded"),
    pytest.param({"condition": "laptop"}, {"laptop": False}, None, None, id="laptop-excluded"),
    pytest.param({"condition": "career"}, {}, "반영됨", None, id="rule-without-due"),
    pytest.param(None, {}, "확인 필요", "규칙 없음: 적용 범위와 소급 기한 확인 필요", id="missing-rule"),
])
def test_retro_missing_rules_due_and_conditions(kb, rule, fields, expected_status, expected_reason):
    impact, = judge_impacts([candidate()], kb, instant())
    person = case(template_history=[{"from": "2026-01-01", "version": "v1"},
                                 {"from": "2026-02-10", "version": "v2"}], **fields)
    rules = {"items": [] if rule is None else [dict(id="ON-03", **rule)]}
    results = retro_targets(impact, [person], rules, kb, instant())
    if expected_status is None:
        assert results == ()
    else:
        result, = results
        assert (result.status, result.due, result.reason) == (expected_status, None, expected_reason)
        assert result.evidence_refs


def test_retro_active_without_due_is_reflected(kb):
    impact, = judge_impacts([candidate()], kb, instant())
    person = case(template_history=[{"from": "2026-01-01", "version": "v1"},
                                    {"from": "2026-02-10", "version": "v2"}])
    result, = retro_targets(impact, [person], {"items": [{"id": "ON-03"}]}, kb, instant())
    assert (result.item_id, result.due, result.status, result.reason) == (
        "ON-03", None, "반영됨", None)
    assert "rules/evidence_rules.yaml#ON-03" in result.evidence_refs


@pytest.mark.parametrize("missing_first", [False, True])
@pytest.mark.parametrize("due", [None, "2026-02-17"])
def test_retro_non_retroactive_or_missing_first_preserves_result(kb, missing_first, due):
    item = "ON-03" if missing_first else "ON-01"
    impact, = judge_impacts([candidate(item_id=item)], kb, instant())
    history = ([{"from": "2026-01-01", "version": "missing"},
                {"from": "2026-02-10", "version": "v2"}] if missing_first
               else case().template_history)
    result, = retro_targets(impact, [case(template_history=history)],
                            {"items": [{"id": item, "retro_due": due}]}, kb, instant())
    reason = ("소급 기한 retro_due 없음" if due is None else
              "첫 양식 지식 판 없음: 소급 여부 확인 필요" if missing_first else
              "첫 양식부터 존재한 항목: 소급 여부 확인 필요")
    assert (result.item_id, result.due, result.status, result.reason) == (
        item, None, "확인 필요", reason)


def test_retro_unknown_item_missing_knowledge_and_non_add(kb):
    impact, = judge_impacts([candidate()], kb, instant())
    unknown = replace(impact, candidate=candidate(item_id=None, section="New synthetic item"))
    result, = retro_targets(unknown, [case()], {}, kb, instant())
    assert result.item_id is None and result.status == "확인 필요"
    result, = retro_targets(impact, [case(template_version="absent", template_history=[])], {}, kb, instant())
    assert result.item_id is None and result.reason
    modified = replace(impact, candidate=candidate(op="modify"))
    assert retro_targets(modified, [case()], {}, kb, instant()) == ()


def test_retro_due_requires_actual_retroactive_item(kb):
    impact, = judge_impacts([candidate(item_id="ON-01")], kb, instant())
    rules = {"items": [{"id": "ON-01", "retro_due": date(2026, 2, 17)}]}
    result, = retro_targets(impact, [case()], rules, kb, instant())
    assert result.status == "확인 필요" and result.due is None


def test_repeatability_order_evidence_and_frozen_results(kb, monkeypatch):
    import builtins
    import socket
    from pathlib import Path
    def forbidden(*args, **kwargs):
        pytest.fail("freshness functions must not read files")
    monkeypatch.setattr(Path, "open", forbidden)
    monkeypatch.setattr(builtins, "open", forbidden)
    monkeypatch.setattr(Path, "read_text", forbidden)
    monkeypatch.setattr(socket, "socket", forbidden)
    inputs = [candidate(), candidate(item_id="ON-01")]
    impacts = judge_impacts(inputs, kb, instant())
    assert impacts == judge_impacts(inputs[::-1], kb, instant())
    signals_first = detect_signals([event()], kb, instant())
    signals_second = detect_signals([event()], kb, instant())
    assert signals_first == signals_second
    changes_first = template_changes(kb, instant())
    changes_second = template_changes(kb, instant())
    assert changes_first == changes_second
    people = [case("z"), case("a")]
    results = retro_targets(impacts[-1], people, {}, kb, instant())
    assert [r.case_id for r in results] == ["a", "z"]
    assert results == retro_targets(impacts[-1], people[::-1], {}, kb, instant())
    assert all(r.evidence_refs for r in results)
    with pytest.raises(FrozenInstanceError):
        impacts[0].reason = "changed"


def test_naive_as_of_is_rejected(kb):
    naive = datetime(2026, 2, 10)
    impact, = judge_impacts([candidate()], kb, instant())
    for call in [lambda: detect_signals([], kb, naive),
                 lambda: template_changes(kb, naive),
                 lambda: judge_impacts([], kb, naive),
                 lambda: retro_targets(impact, [], {}, kb, naive)]:
        with pytest.raises(ValueError, match="timezone-aware"):
            call()


def test_r1_reason_only_for_uncertain_results(kb):
    link, = detect_signals([event()], kb, instant())
    impact, = judge_impacts([candidate()], kb, instant())
    person = case(template_history=[{"from": "2026-01-01", "version": "v1"},
                                  {"from": "2026-02-10", "version": "v2"}])
    rules = {"items": [{"id": "ON-03", "retro_due": "2026-02-17"}]}
    retro, = retro_targets(impact, [person], rules, kb, instant())
    assert link.reason is None and impact.reason is None and retro.reason is None
    ambiguous = detect_signals([event(ref="one"), event(ref="two")], kb, instant())
    uncertain, = judge_impacts([candidate(item_id=None)], kb, instant())
    pending, = retro_targets(impact, [case()], {}, kb, instant())
    assert all(isinstance(result.reason, str) and result.reason
               for result in (*ambiguous, uncertain, pending))


@pytest.mark.parametrize("fields", [
    {"source_doc_id": "sample-policy", "source_version": "v1", "item_id": "ON-03", "op": "add"},
    {"source_doc_id": "onboarding-checklist", "source_version": "v2", "item_id": "ON-01", "op": "add"},
    {"source_doc_id": "onboarding-checklist", "source_version": "v2", "item_id": "ON-04", "op": "add"},
    {"source_doc_id": "onboarding-checklist", "source_version": "v3", "item_id": "ON-03", "op": "add"},
])
def test_r1_template_diff_claim_requires_actual_item_op_and_source(kb, fields):
    day = 20 if fields["source_version"] == "v3" else 10
    impact, = judge_impacts([candidate(origin="template_diff", **fields)], kb, instant(day))
    assert impact.judgement == "확인 필요" and impact.reason


@pytest.mark.parametrize("item, op", [("ON-01", "modify"), ("ON-02", "remove"), ("ON-03", "add")])
def test_r1_actual_template_diffs_are_confirmed(kb, item, op):
    impact, = judge_impacts([candidate(source_doc_id="onboarding-checklist", source_version="v2",
                                      item_id=item, op=op, origin="template_diff")], kb, instant())
    assert impact.judgement == "확정" and impact.reason is None


@pytest.mark.parametrize("active", [False, True])
def test_r1_unknown_condition_keeps_case_for_review(kb, active):
    impact, = judge_impacts([candidate()], kb, instant())
    history = case().template_history + ([{"from": "2026-02-10", "version": "v2"}] if active else [])
    rules = {"items": [{"id": "ON-03", "condition": "unknown", "retro_due": "2026-02-17"}]}
    result, = retro_targets(impact, [case(template_history=history)], rules, kb, instant())
    assert result.status == "확인 필요" and result.due is None
    assert "알 수 없는 condition" in result.reason and result.evidence_refs
    assert result.item_id == ("ON-03" if active else None)


@pytest.mark.parametrize("old_end,new_end", [("\n", ""), ("\r\n", "\n"), ("", "\r\n")])
def test_r1_template_row_line_endings_are_ignored(kb, old_end, new_end):
    old, new, _ = kb.get("onboarding-checklist")
    old = old.model_copy(update={"body": "| ON-01 | Same |" + old_end})
    new = new.model_copy(update={"body": "| ON-01 | Same |" + new_end})
    changes = template_changes(KnowledgeBase((old, new)), instant())
    assert [(c.item_id, c.op) for c in changes] == [("ON-02", "remove"), ("ON-03", "add")]


def test_r1_duplicate_signal_refs_keep_first_event_and_metadata(kb):
    first = event(hour=12, title="Synthetic first", actor="Synthetic sender")
    duplicate = event(hour=9, title="Synthetic duplicate", actor="Other synthetic sender")
    link, = detect_signals([first, duplicate, first], kb, instant())
    assert link.judgement == "확정"
    assert link.event == first
    assert link.event.title == "Synthetic first" and link.event.actor == "Synthetic sender"
    assert link.evidence_refs == ("kms:sample-policy@v1", "mail:1")


@pytest.mark.parametrize("conflict", [False, True])
def test_r1_evidence_only_tracks_selected_kind(kb, conflict):
    policy = kb.get("sample-policy")[0]
    other = policy.model_copy(update={"id": "other-policy"})
    base = KnowledgeBase(kb.docs + (other,))
    inputs = [candidate(evidence_refs=("chosen",)),
              candidate(source_doc_id="sample-procedure", evidence_refs=("lower",))]
    if conflict:
        inputs.append(candidate(source_doc_id="other-policy", evidence_refs=("conflict",)))
    result, = judge_impacts(inputs, base, instant(11))
    expected = {"chosen", "kms:sample-policy@v1"}
    if conflict:
        expected |= {"conflict", "kms:other-policy@v1"}
    assert set(result.evidence_refs) == expected
    assert result.judgement == ("확인 필요" if conflict else "확정")


@pytest.mark.parametrize("origin", ["candidate", "template_diff"])
@pytest.mark.parametrize("due", ["2026-02-17", date(2026, 2, 17)])
def test_r1_template_diff_add_retro_due(kb, origin, due):
    fields = {} if origin == "candidate" else dict(source_doc_id="onboarding-checklist", source_version="v2")
    impact, = judge_impacts([candidate(origin=origin, **fields)], kb, instant())
    person = case(template_history=[{"from": "2026-01-01", "version": "v1"},
                                  {"from": "2026-02-10", "version": "v2"}])
    rules = {"items": [{"id": "ON-03", "condition": None, "retro_due": due}]}
    result, = retro_targets(impact, [person], rules, kb, instant())
    assert (result.item_id, result.due, result.status, result.reason) == (
        "ON-03", date(2026, 2, 17), "반영됨", None)


def test_r1_retro_state_status_annotation_matches_result():
    from typing import get_args, get_type_hints
    from recon.freshness import RetroJudgement, _retro_state
    status_type = get_args(get_type_hints(_retro_state)["return"])[2]
    assert status_type == get_type_hints(RetroJudgement)["status"]
    assert set(get_args(status_type)) == {"반영됨", "남음", "확인 필요"}


@pytest.mark.parametrize("origin", ["candidate", "template_diff"])
@pytest.mark.parametrize("due", ["2026-02-17", date(2026, 2, 17)])
def test_r66_inactive_item_with_retro_due_remains_pending(kb, origin, due):
    fields = {} if origin == "candidate" else dict(source_doc_id="onboarding-checklist", source_version="v2")
    impact, = judge_impacts([candidate(origin=origin, **fields)], kb, instant())
    rules = {"items": [{"id": "ON-03", "retro_due": due}]}
    result, = retro_targets(impact, [case()], rules, kb, instant())
    assert (result.item_id, result.due, result.status, result.reason) == (
        "ON-03", date(2026, 2, 17), "남음", None)
    assert {"rules/evidence_rules.yaml#ON-03", "cases:fake-1#template_history"} <= set(result.evidence_refs)


@pytest.mark.parametrize("rule", [None, {"id": "ON-03"}, {"id": "ON-03", "retro_due": None}])
def test_r66_inactive_item_without_rule_or_due_needs_review(kb, rule):
    impact, = judge_impacts([candidate()], kb, instant())
    rules = {"items": [] if rule is None else [rule]}
    result, = retro_targets(impact, [case()], rules, kb, instant())
    assert (result.item_id, result.due, result.status) == (None, None, "확인 필요")
    assert result.reason and result.evidence_refs


@pytest.mark.parametrize('since,expected', [
    (None, ('sample-procedure',)),
    (date(2026, 2, 10), ('sample-policy', 'sample-procedure')),
    (date(2026, 2, 11), ('sample-procedure',)),
])
def test_e813_r2_unlinked_knowledge_inclusive_window(kb, since, expected):
    from recon.freshness import unlinked_knowledge

    knowledge = KnowledgeBase(tuple(doc.model_copy(update={'access_scope': 'llm_allowed'})
                                    for doc in kb.docs))
    selected = unlinked_knowledge(knowledge, (), instant(11), since=since)
    assert tuple(doc.id for doc in selected) == expected
    # An event candidate still excludes the source even when it is in the catch-up window.
    links = detect_signals([event()], knowledge, instant(11))
    assert tuple(doc.id for doc in unlinked_knowledge(
        knowledge, links, instant(11), since=date(2026, 2, 10))) == ('sample-procedure',)


def test_e813_r2_answer_markers_shared():
    import recon.drafter as drafter
    import recon.freshness as freshness

    assert freshness.ANSWER_MARKERS is drafter.ANSWER_MARKERS
