"""E8-05: 신호부터 계약 출력까지 합성 입력으로 검증한다."""

from collection_helpers import SuccessfulCollection
import json
from datetime import date, datetime

import pytest

from test_drafter import FakeClient, check, draft, kb, no_network
from recon.context import ContextError
from recon.drafter import Drafter
from recon.judge import KST
from recon.knowledge import KnowledgeBase, KnowledgeError
from recon.models import Case, Event
from recon.output import FreshnessFile
from recon.proposals import build_freshness


def instant(day=10):
    return datetime(2026, 2, day, 18, tzinfo=KST)


class SyntheticCollector(SuccessfulCollection):
    def cases(self, as_of):
        return [Case(case_id=str(i), name=f"Synthetic Person {i}",
                     confirmed_on=date(2026, 1, 1), start_on=date(2026, 2, 1),
                     first_office_day=date(2026, 2, 2), leader="Synthetic Leader",
                     career=False, laptop=False, template_version="v1") for i in range(2)]

    def events(self, case, since, until):
        return [Event(ts=instant(), channel="gmail", kind="received", ref="mail:synthetic",
                      text="EVENT BODY MUST NOT REACH LLM"),
                Event(ts=instant(), channel="chat", kind="dm", ref="dm:synthetic", text="PRIVATE DM"),
                Event(ts=instant(12), channel="gmail", kind="received", ref="mail:future")]

    def checklist_state(self, case, as_of):
        return {}


def build(kb, client=None, prev=None, day=10, collector=None):
    return build_freshness(collector or SyntheticCollector(), {}, kb, instant(day), prev=prev,
                           drafter=Drafter(client) if client else None,
                           runner="pipeline", rules_version="synthetic")


def assert_daily_proposals(before, after, day):
    assert len(before) == len(after)
    for old, new in zip(before, after):
        assert new.model_dump(exclude={'reflection', 'judgement', 'reason'}) == old.model_dump(
            exclude={'reflection', 'judgement', 'reason'})
        assert old.reflection.status == '남음'
        assert new.reflection.status == '반영됨' and new.reflection.reason is None
        assert new.judgement == '확정' and new.reason is None
        assert new.reflection.checked_on == day and new.reflection.observed_version == 'v2'


def test_proposals_contract_evidence_and_carry_forward(kb):
    client = FakeClient()
    first = build(kb, client)
    proposal, = first.proposals
    assert proposal.proposal_id == "onboarding-checklist@sample-policy@v1/ON-01/modify"
    assert proposal.target.version == "v1" and proposal.target.owner == "인사 담당자"
    assert proposal.current == "| ON-01 | Old | HR |" and proposal.proposed == "safer setup"
    assert proposal.judgement == "확인 필요" and proposal.reason
    assert set(proposal.evidence_refs) >= {"mail:synthetic", "kms:sample-policy@v1"}
    assert proposal.reflection.status == "남음" and proposal.reflection.checked_on == instant().date()
    assert first.summary == FreshnessFile.summarize(first.signals, first.proposals)
    second = build(kb, client, first, 11)
    assert_daily_proposals(first.proposals, second.proposals, instant(11).date())
    assert len(client.calls) == 1
    prompt = " ".join(client.calls[0])
    assert all(value not in prompt for value in ("PRIVATE DM", "EVENT BODY", "Synthetic Person", "Future"))


def test_add_numbering_and_unassigned_retro_only(kb):
    adds = [draft(op="add", item_id=None, section="Synthetic section", proposed=word,
                  check=check(method="new_item", item_id=None, fields={}, keywords=[word]))
            for word in ("training", "safer setup")]
    result = build(kb, FakeClient(json.dumps({"drafts": adds})))
    assert [p.proposed for p in result.proposals] == ["safer setup", "training"]
    assert [p.proposal_id.rsplit("/", 2)[1] for p in result.proposals] == ["new-1", "new-2"]
    assert all(len(p.retro) == 2 and all(r.item_id is None for r in p.retro) for p in result.proposals)


@pytest.mark.parametrize("reverse_response", [False, True])
def test_r67_add_ids_survive_wording_and_keyword_order_changes(kb, reverse_response):
    def run(entries):
        adds = [draft(op="add", item_id=None, section="Synthetic section", proposed=text,
                      check=check(method="new_item", item_id=None, fields={}, keywords=words))
                for text, words in entries]
        result = build(kb, FakeClient(json.dumps({"drafts": adds})))
        assert len(result.proposals) == 2
        return {tuple(sorted(p.check.keywords)): p.proposal_id for p in result.proposals}

    first = run([("A training setup", ["training", "setup"]), ("Z safer", ["safer"])])
    entries = [("Z setup training", ["setup", "training"]), ("A safer", ["safer"])]
    second = run(entries[::-1] if reverse_response else entries)
    assert first == second
    assert len(set(first.values())) == 2


@pytest.mark.parametrize("response", [None, "broken", '{"drafts": []}', RuntimeError("failure")])
def test_failed_signal_is_not_retried_next_day(kb, response, caplog):
    client = None if response is None else FakeClient(response)
    first = build(kb, client)
    assert first.signals and not first.proposals and caplog.text
    next_client = FakeClient()
    second = build(kb, next_client, first, 11)
    assert not second.proposals and not next_client.calls


def test_ambiguous_private_and_empty_knowledge_do_not_call_drafter(kb):
    policy = kb.get("sample-policy")[0]
    other = policy.model_copy(update={"id": "other-policy"})
    client = FakeClient()
    result = build(KnowledgeBase(kb.docs + (other,)), client)
    assert result.signals[0].knowledge is None and not client.calls
    private = policy.model_copy(update={"access_scope": "code_only"})
    result = build(KnowledgeBase(tuple(private if d.id == policy.id else d for d in kb.docs)), client)
    assert result.signals and not result.proposals and not client.calls
    assert build(KnowledgeBase(()), client) is None


def test_naive_as_of_rejected(kb):
    with pytest.raises(ValueError, match="timezone-aware"):
        build_freshness(SyntheticCollector(), {}, kb, datetime(2026, 2, 10),
                        prev=None, drafter=None, runner="pipeline", rules_version="synthetic")


def test_remove_and_duplicate_candidates_and_contract_rejection(kb, caplog):
    from recon.drafter import DraftItem
    from recon.freshness import detect_signals
    from recon.proposals import to_proposals
    remove = draft(op="remove", proposed=None, check=check(
        method="item_presence", fields={}, expect_present=False))
    result = build(kb, FakeClient(json.dumps({"drafts": [remove, remove]})))
    proposal, = result.proposals
    assert proposal.current == "| ON-01 | Old | HR |" and proposal.proposed is None
    assert not proposal.retro and proposal.op == "remove"
    signal, = detect_signals(SyntheticCollector().events(None, None, None), kb, instant())
    invalid = DraftItem(**draft(proposed=None))
    assert to_proposals(signal, [invalid], kb, [], {}, instant()) == ()
    assert "proposal_contract_rejected" in caplog.text


def test_signal_metadata_and_knowledge_version_are_temporal(kb):
    from recon.proposals import knowledge_version
    result = build(kb, FakeClient())
    assert len(result.signals) == 1 and result.signals[0].signal_id == "mail:synthetic"
    assert result.signals[0].knowledge.doc_id == "sample-policy"
    assert knowledge_version(kb, date(2026, 2, 10)).startswith("onboarding-checklist v1")
    assert "sample-policy v1" in result.knowledge_version
    assert "onboarding-checklist v2" not in result.knowledge_version


def test_late_signal_ambiguity_preserves_previous_proposal_source(kb):
    class LateCollector(SyntheticCollector):
        def events(self, case, since, until):
            events = super().events(case, since, until)
            if until >= instant(11):
                events.append(Event(ts=instant().replace(hour=19), channel="gmail",
                                    kind="received", ref="mail:late"))
            return events
    client = FakeClient()
    first = build(kb, client, collector=LateCollector())
    second = build(kb, client, first, 11, collector=LateCollector())
    assert_daily_proposals(first.proposals, second.proposals, instant(11).date())
    assert len(client.calls) == 1
    assert len(second.signals) == 2
    assert next(s for s in second.signals if s.signal_id == "mail:late").judgement == "확인 필요"


def test_r1_internal_proposal_bug_propagates(kb, monkeypatch):
    import recon.proposals as module
    def broken(*args, **kwargs):
        raise RuntimeError("synthetic internal bug")
    monkeypatch.setattr(module, "to_proposals", broken)
    with pytest.raises(RuntimeError, match="synthetic internal bug"):
        build(kb, FakeClient())


@pytest.mark.parametrize("operation", ["modify", "remove", "add"])
def test_r1_only_add_calls_retro_targets(kb, monkeypatch, operation):
    import recon.proposals as module
    original, calls = module.retro_targets, []
    def spy(*args, **kwargs):
        calls.append(args[0].candidate.op)
        return original(*args, **kwargs)
    monkeypatch.setattr(module, "retro_targets", spy)
    fields = {}
    if operation == "remove":
        fields = dict(op="remove", proposed=None, check=check(
            method="item_presence", fields={}, expect_present=False))
    elif operation == "add":
        fields = dict(op="add", item_id=None, section="Synthetic section", proposed="training", check=check(
            method="new_item", item_id=None, fields={}, keywords=["training"]))
    result = build(kb, FakeClient(json.dumps({"drafts": [draft(**fields)]})))
    assert len(result.proposals) == 1
    assert calls == (["add"] if operation == "add" else [])


@pytest.mark.parametrize("exception", [ContextError, KnowledgeError])
def test_r1_expected_draft_boundary_errors_remain_nonfatal(kb, monkeypatch, caplog, exception):
    import recon.proposals as module
    def blocked(*args, **kwargs):
        raise exception("PRIVATE BOUNDARY ERROR")
    monkeypatch.setattr(module, "to_proposals", blocked)
    result = build(kb, FakeClient())
    assert result.signals and not result.proposals
    assert "draft_boundary_failed" in caplog.text and exception.__name__ in caplog.text
    assert "PRIVATE BOUNDARY ERROR" not in caplog.text


def test_r2_fenced_partial_response_builds_only_valid_proposals_and_carries_forward(kb):
    invalid = draft(check=check(method="text", keywords=["invalid sample"]))
    response = "```json\n" + json.dumps({"drafts": [invalid, draft()]}) + "\n```"
    client = FakeClient(response)
    first = build(kb, client)
    proposal, = first.proposals
    assert proposal.target.item_id == "ON-01" and proposal.check.method == "field_contains"
    assert proposal.proposed == "safer setup"
    second = build(kb, client, first, 11)
    assert_daily_proposals(first.proposals, second.proposals, instant(11).date())
    assert len(client.calls) == 1


def test_e806_daily_reflection_and_decision(kb):
    from recon.output import Decision
    first = build(kb, FakeClient())
    proposal, = first.proposals
    assert proposal.reflection.checked_on == instant().date()
    declined = Decision(proposal_id=proposal.proposal_id, decision='반영하지 않음',
                        by='Synthetic owner', at=instant(11), note=None, ref='synthetic:decision')
    second = build_freshness(SyntheticCollector(), {}, kb, instant(11), prev=first,
                             drafter=None, runner='pipeline', rules_version='synthetic',
                             decisions={proposal.proposal_id: declined})
    assert second.proposals[0].reflection.status == '반영하지 않음'
    assert second.summary.reflection['반영하지 않음'] == 1
    assert second.proposals[0].current == proposal.current


def test_e806_unknown_decision_logged_by_line(kb, tmp_path, caplog):
    from recon.reflection import load_decisions
    from recon.output import Decision
    path = tmp_path / 'decisions.jsonl'
    unknown = Decision(proposal_id='synthetic@policy@v1/new-1/add', decision='반영하지 않음',
                       by='Synthetic owner', at=instant(), note='PRIVATE NOTE', ref='PRIVATE REF')
    path.write_text(unknown.model_dump_json(), encoding='utf-8')
    build_freshness(SyntheticCollector(), {}, kb, instant(), prev=None, drafter=Drafter(FakeClient()),
                    runner='pipeline', rules_version='synthetic', decisions=load_decisions(path, instant()))
    assert 'line=1 code=unknown_proposal' in caplog.text
    assert 'PRIVATE' not in caplog.text and unknown.proposal_id not in caplog.text


class KnowledgeOnlyCollector(SyntheticCollector):
    def events(self, case, since, until):
        return []


@pytest.mark.parametrize('kind', ['policy', 'procedure'])
@pytest.mark.parametrize('confirmed', [False, True])
def test_e813_knowledge_only_contract_and_daily_carry(kb, kind, confirmed):
    source = kb.get('sample-policy')[0].model_copy(update={
        'kind': kind, 'item_ids': ('ON-01',) if confirmed else ()})
    knowledge = KnowledgeBase(tuple(source if d.id == source.id else d for d in kb.docs))
    client = FakeClient()
    first = build(knowledge, client, collector=KnowledgeOnlyCollector())
    assert first is not None
    proposal, = first.proposals
    assert not first.signals and proposal.signal_id is None
    assert proposal.source.doc_id == source.id and proposal.source.version == source.version
    assert proposal.evidence_refs == ['kms:sample-policy@v1']
    assert proposal.judgement == ('확정' if confirmed else '확인 필요')
    assert FreshnessFile.model_validate_json(first.model_dump_json()) == first
    second = build(knowledge, client, first, 11, KnowledgeOnlyCollector())
    assert_daily_proposals(first.proposals, second.proposals, instant(11).date())
    assert len(client.calls) == 1


def test_e813_knowledge_only_add_has_retro_evidence(kb):
    addition = draft(op='add', item_id=None, section='Synthetic section', proposed='training',
                     check=check(method='new_item', item_id=None, fields={}, keywords=['training']))
    result = build(kb, FakeClient(json.dumps({'drafts': [addition]})),
                   collector=KnowledgeOnlyCollector())
    assert result is not None
    proposal, = result.proposals
    assert proposal.signal_id is None and len(proposal.retro) == 2
    assert all('kms:sample-policy@v1' in r.evidence_refs for r in proposal.retro)
    assert all(not ref.startswith('mail:') for r in proposal.retro for ref in r.evidence_refs)


@pytest.mark.parametrize('response', [None, 'broken', '{"drafts": []}'])
def test_e813_knowledge_only_disabled_or_failed_not_retried_next_day(kb, response, caplog):
    client = None if response is None else FakeClient(response)
    assert build(kb, client, collector=KnowledgeOnlyCollector()) is None
    assert ('draft_disabled' if response is None else 'draft_no_proposals') in caplog.text
    next_client = FakeClient()
    assert build(kb, next_client, day=11, collector=KnowledgeOnlyCollector()) is None
    assert not next_client.calls


@pytest.mark.parametrize('day', [9, 11])
def test_e813_knowledge_only_requires_effective_day(kb, day):
    client = FakeClient()
    assert build(kb, client, day=day, collector=KnowledgeOnlyCollector()) is None
    assert not client.calls


@pytest.mark.parametrize('updates', [
    {'access_scope': 'code_only'},
    {'kind': 'rule'}, {'kind': 'template'}, {'kind': 'history'}, {'kind': 'glossary'},
    {'body': 'Synthetic labels.jsonl'},
    {'source': 'Synthetic/GROUND_TRUTH/answer'},
    {'id': 'labels.jsonl'},
    {'path': 'Synthetic/ground_truth/answer.md'},
])
def test_e813_excluded_knowledge_never_reaches_drafter(kb, updates):
    from pathlib import Path
    if 'path' in updates:
        updates = updates | {'path': Path(updates['path'])}
    source = kb.get('sample-policy')[0].model_copy(update=updates)
    knowledge = KnowledgeBase(tuple(source if d.id == 'sample-policy' else d for d in kb.docs))
    class ForbiddenDrafter:
        def draft(self, *args, **kwargs):
            pytest.fail('excluded knowledge must not reach drafter')
    assert build_freshness(KnowledgeOnlyCollector(), {}, knowledge, instant(), prev=None,
                           drafter=ForbiddenDrafter(), runner='pipeline',
                           rules_version='synthetic') is None


def test_e813_event_route_and_previous_event_prevent_knowledge_duplicate(kb):
    client = FakeClient()
    first = build(kb, client)
    assert len(client.calls) == 1 and len(first.proposals) == 1
    assert first.proposals[0].signal_id == 'mail:synthetic'
    second = build(kb, client, first, collector=KnowledgeOnlyCollector())
    assert len(client.calls) == 1 and second.proposals == first.proposals


def test_e813_ambiguous_event_candidates_excluded_from_knowledge_route(kb):
    policy = kb.get('sample-policy')[0]
    other = policy.model_copy(update={'id': 'other-procedure', 'kind': 'procedure'})
    client = FakeClient()
    result = build(KnowledgeBase(kb.docs + (other,)), client)
    assert len(result.signals) == 1 and result.signals[0].judgement == '확인 필요'
    assert not result.proposals and not client.calls


def test_e813_knowledge_day_uses_kst(kb):
    from datetime import timezone
    client = FakeClient()
    result = build_freshness(KnowledgeOnlyCollector(), {}, kb,
                             datetime(2026, 2, 9, 15, tzinfo=timezone.utc),
                             prev=None, drafter=Drafter(client), runner='pipeline',
                             rules_version='synthetic')
    assert result is not None and len(result.proposals) == 1 and len(client.calls) == 1


@pytest.mark.parametrize('kind', ['policy', 'procedure'])
def test_e813_target_document_revision_is_not_knowledge_source(kb, kind):
    knowledge = KnowledgeBase(tuple(
        doc.model_copy(update={'kind': kind}) if doc.id == 'onboarding-checklist' else doc
        for doc in kb.docs))
    client = FakeClient()
    result = build(knowledge, client, day=11, collector=KnowledgeOnlyCollector())
    assert not client.calls
    assert result is None


@pytest.mark.parametrize('event_arrives', [False, True])
def test_e813_r1_same_day_previous_knowledge_proposal_is_not_redrafted(kb, event_arrives):
    from recon.output import Decision

    client = FakeClient()
    first = build(kb, client, collector=KnowledgeOnlyCollector())
    original, = first.proposals
    assert original.signal_id is None and len(client.calls) == 1
    decision = Decision(proposal_id=original.proposal_id, decision='반영하지 않음',
                        by='Synthetic owner', at=instant().replace(minute=30),
                        note=None, ref='synthetic:same-day-decision')
    second = build_freshness(
        SyntheticCollector() if event_arrives else KnowledgeOnlyCollector(), {}, kb,
        instant().replace(hour=19), prev=first, drafter=Drafter(client),
        runner='pipeline', rules_version='synthetic',
        decisions={original.proposal_id: decision})

    assert len(client.calls) == 1
    carried, = second.proposals
    assert carried.signal_id is None
    assert carried.model_dump(exclude={'reflection'}) == original.model_dump(exclude={'reflection'})
    assert original.reflection.status == '남음'
    assert carried.reflection.status == '반영하지 않음'
    assert carried.reflection.decision == decision
    assert carried.reflection.checked_on == instant().date()
    assert [s.signal_id for s in second.signals] == (['mail:synthetic'] if event_arrives else [])
    assert FreshnessFile.model_validate_json(second.model_dump_json()) == second


def test_e814_daily_reflection_promotes_and_validates_freshness(kb):
    client = FakeClient()
    first = build(kb, client)
    original, = first.proposals
    second = build(kb, client, first, 11)
    reflected, = second.proposals
    assert original.judgement == '확인 필요'
    assert reflected.reflection.status == '반영됨' and reflected.reflection.observed_version == 'v2'
    assert reflected.judgement == '확정' and reflected.reason is None
    assert second.summary.judgement['확정'] == 1 and second.summary.reflection['반영됨'] == 1
    assert FreshnessFile.model_validate_json(second.model_dump_json()) == second
    assert len(client.calls) == 1


def e813_r2_previous_run(as_of):
    return FreshnessFile(
        schema_version='1.0', as_of=as_of, runner='pipeline', rules_version='synthetic',
        knowledge_version='synthetic', signals=[], proposals=[],
        summary=FreshnessFile.summarize([], []))


def test_e813_r2_catches_revision_since_previous_run(kb):
    previous = e813_r2_previous_run(instant(9))
    client = FakeClient()
    result = build(kb, client, previous, 11, KnowledgeOnlyCollector())
    assert result is not None
    proposal, = result.proposals
    assert proposal.source.doc_id == 'sample-policy' and proposal.signal_id is None
    assert proposal.source.effective_from == date(2026, 2, 10)
    assert len(client.calls) == 1
    assert FreshnessFile.model_validate_json(result.model_dump_json()) == result
    carried = build(kb, client, result, 11, KnowledgeOnlyCollector())
    assert carried.proposals == result.proposals and len(client.calls) == 1


@pytest.mark.parametrize('response', [None, 'broken', '{"drafts": []}'])
def test_e813_r2_previous_run_day_is_not_retried(kb, response, caplog):
    client = None if response is None else FakeClient(response)
    assert build(kb, client, collector=KnowledgeOnlyCollector()) is None
    assert ('draft_disabled' if response is None else 'draft_no_proposals') in caplog.text
    previous = e813_r2_previous_run(instant())
    next_client = FakeClient()
    assert build(kb, next_client, previous, 11, KnowledgeOnlyCollector()) is None
    assert not next_client.calls


def test_e813_r2_previous_run_date_uses_kst(kb):
    from datetime import timezone

    # UTC 02-09 15:00 is already 02-10 in KST: that day's revision is outside the window.
    previous = e813_r2_previous_run(datetime(2026, 2, 9, 15, tzinfo=timezone.utc))
    client = FakeClient()
    assert build(kb, client, previous, 11, KnowledgeOnlyCollector()) is None
    assert not client.calls


def test_e818_last_run_catches_missed_knowledge_revision(kb):
    client = FakeClient()
    result = build_freshness(
        KnowledgeOnlyCollector(), {}, kb, instant(11), prev=None,
        last_run=date(2026, 2, 9), drafter=Drafter(client),
        runner='pipeline', rules_version='synthetic')
    proposal, = result.proposals
    assert proposal.source.effective_from == date(2026, 2, 10)
    assert proposal.signal_id is None and len(client.calls) == 1
    assert FreshnessFile.model_validate_json(result.model_dump_json()) == result

    first_run_client = FakeClient()
    assert build(kb, first_run_client, day=11, collector=KnowledgeOnlyCollector()) is None
    assert not first_run_client.calls


def test_e818_previous_freshness_takes_priority_over_last_run(kb):
    client = FakeClient()
    result = build_freshness(
        KnowledgeOnlyCollector(), {}, kb, instant(11),
        prev=e813_r2_previous_run(instant(9)), last_run=date(2026, 2, 10),
        drafter=Drafter(client), runner='pipeline', rules_version='synthetic')
    proposal, = result.proposals
    assert proposal.source.effective_from == date(2026, 2, 10)
    assert len(client.calls) == 1


@pytest.mark.parametrize('last_run', [date(2026, 2, 11), date(2026, 2, 12)])
@pytest.mark.parametrize('effective_day', [10, 11])
def test_e818_same_or_future_last_run_selects_only_today(kb, last_run, effective_day):
    knowledge = KnowledgeBase(tuple(
        doc.model_copy(update={'effective_from': date(2026, 2, effective_day)})
        if doc.id == 'sample-policy' else doc for doc in kb.docs))
    client = FakeClient()
    result = build_freshness(
        KnowledgeOnlyCollector(), {}, knowledge, instant(11), prev=None,
        last_run=last_run, drafter=Drafter(client),
        runner='pipeline', rules_version='synthetic')
    if effective_day == 11:
        proposal, = result.proposals
        assert proposal.source.effective_from == date(2026, 2, 11)
        assert len(client.calls) == 1
    else:
        assert result is None and not client.calls


@pytest.mark.parametrize('ref,allowed', [('mail:synthetic', frozenset({('chat', 'space_post')})),
                                        ('password:abc', frozenset({('gmail', 'received')}))])
def test_r18_freshness_and_attempts_filter_untrusted_events(kb, monkeypatch, ref, allowed):
    from recon.access import AccessPolicy
    from recon import proposals, notion_live
    policy = AccessPolicy(allowed)
    event = Event(ts=instant(), channel='gmail', kind='received', ref=ref, text='합성 제외 본문')
    class Collector(SyntheticCollector):
        def events(self, *args):
            return [event]
    seen = []
    original = proposals.detect_signals
    def detect(events, *args, **kwargs):
        seen.append(tuple(events))
        return original(events, *args, **kwargs)
    monkeypatch.setattr(proposals, 'detect_signals', detect)
    monkeypatch.setattr(notion_live, 'detect_signals', detect)
    client = FakeClient()
    result = build_freshness(Collector(), {}, kb, instant(), prev=None, drafter=Drafter(client),
                             runner='pipeline', rules_version='synthetic', policy=policy)
    notion_live._unlinked_attempts(Collector(), kb, instant(), None, None, policy=policy)
    assert seen == [(), ()]
    assert result is not None
    assert ref not in result.model_dump_json()
    assert all(ref not in system + user for system, user in client.calls)
