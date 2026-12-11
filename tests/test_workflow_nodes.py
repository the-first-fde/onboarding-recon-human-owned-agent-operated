import json
from dataclasses import replace
from datetime import timedelta
from types import SimpleNamespace

import pytest
from langgraph.runtime import Runtime

from recon import drafter, freshness, proposals, reflection
from recon.access import AccessPolicyError, KnowledgePolicyError
from recon.drafter import DraftItem, DraftOutcome
from recon.knowledge import KnowledgeBase
from recon.snapshot import ObservationAmbiguous
from recon.workflow import graph, nodes
from recon.workflow.scope import open_scope
from recon.workflow.state import WorkflowInput, WorkflowState
from test_workflow_graph import AS_OF, REQUEST, candidate, deps, no_network, seed_cache


@pytest.mark.parametrize("error,reason", [
    (ObservationAmbiguous(), "observation_ambiguous"),
    (KnowledgePolicyError("replay_assumption_not_allowed", "PRIVATE EXCEPTION"), "replay_assumption_not_allowed"),
    (KnowledgePolicyError("unknown", "PRIVATE EXCEPTION"), "knowledge_policy_refused"),
    (AccessPolicyError("unknown_kind"), "unknown_kind"),
])
def test_ac08_classification_failure_preserves_approved_code(deps, monkeypatch, caplog, error, reason):
    def fail(*args):
        raise error
    monkeypatch.setattr(freshness, "detect_signals", fail)
    result = graph.run_signal(REQUEST, deps())
    assert (result.state.run_status, result.state.reason) == ("failed", reason)
    assert [step.node for step in result.state.steps] == ["collect", "classify_signal"]
    assert "PRIVATE EXCEPTION" not in repr(result) + caplog.text


def test_ac08_observation_error_before_nodes(deps):
    current = deps()
    template, source = current.kb.docs
    source = source.model_copy(update={"observed_kind": "replay_assumption", "observed_precision": "month"})
    current = replace(current, kb=KnowledgeBase((template, source), allow_replay=True))
    state = graph.run_signal(REQUEST, current).state
    assert (state.run_status, state.reason, state.steps) == ("failed", "observation_ambiguous", ())


@pytest.mark.parametrize("problem,reason,status", [
    ("missing", "template_not_effective", "completed"),
    ("denied", "template_access_denied", "failed"),
    ("unavailable", "source_unavailable", "failed"),
])
def test_ac09_template_failure_codes(deps, monkeypatch, problem, reason, status):
    current = deps(template_scope="code_only" if problem == "denied" else "llm_allowed")
    if problem == "missing":
        current = replace(current, kb=KnowledgeBase((current.kb.docs[1],)))
    elif problem == "unavailable":
        original = proposals.draft_template
        monkeypatch.setattr(proposals, "draft_template",
                            lambda kb, source, as_of: original(KnowledgeBase((kb.docs[0],)), source, as_of))
    result = graph.run_signal(REQUEST, current)
    assert (result.state.run_status, result.state.reason) == (status, reason)
    assert result.state.steps[-1].node == "select_template"
    assert result.state.draft_attempts == 0


@pytest.mark.parametrize("status,reason", [
    ("cache_miss", "draft_cache_miss"), ("empty", "draft_empty"),
    ("rejected_only", "draft_rejected_only"), ("schema_failed", "draft_schema_failed"),
    ("context_error", "draft_context_rejected"), ("knowledge_access_denied", "draft_context_rejected"),
    ("future_knowledge", "draft_context_rejected"), ("answer_markers", "draft_context_rejected"),
    ("private_template_columns", "draft_context_rejected"), ("prompt_read_failed", "prompt_read_failed"),
    ("model_input_blocked:credential", "model_input_blocked"),
    ("client_failed", "dependency_failed"), ("unsupported_prompt_item_id", "unsupported_prompt_item_id"),
])
def test_ac07_attempt_status_is_queried_since_current_attempt(deps, monkeypatch, status, reason):
    scope = open_scope(WorkflowInput(**REQUEST), deps())
    source = scope.kb.docs[1]
    scope.link = SimpleNamespace(knowledge=source)
    scope.template = scope.kb.docs[0]
    calls = []

    def draft(*args, **kwargs):
        calls.append("draft")
        return DraftOutcome((), (), "synthetic", "draft_change.v5", 1)

    def mark():
        calls.append("mark")
        return 17

    def attempt_status(*args):
        assert args == (source.id, source.version, 17)
        calls.append("status")
        return status

    def make_drafter(cache_dir):
        assert cache_dir == scope.llm_cache_dir
        calls.append("create")
        return SimpleNamespace(draft=draft, attempt_mark=mark, attempt_status=attempt_status)

    monkeypatch.setattr(nodes, "evaluation_drafter", make_drafter)
    step = nodes.draft(WorkflowState(**REQUEST), Runtime(context=scope))
    assert calls == ["create", "mark", "draft", "status"]
    assert step["reason"] == reason


@pytest.mark.parametrize("code,reason", [("unexpected", "model_gate_error"),
                                        ("credential", "model_input_blocked")])
def test_ac08_ac11_guard_precedes_cache(deps, monkeypatch, code, reason):
    from recon import access

    monkeypatch.setattr(access, "check_model_input", lambda *args: code)
    monkeypatch.setattr(drafter.CachedClient, "complete", lambda *args: pytest.fail("cache called"))
    result = graph.run_signal(REQUEST, deps())
    assert (result.state.run_status, result.state.reason) == ("failed", reason)
    assert result.state.steps[-1].node == "draft"


_EXPECTED_MODIFY = (("onboarding-checklist@sample-policy@v1/ON-57/modify", "확인 필요",
                     "PRIVATE PROPOSAL TEXT"),)


@pytest.mark.parametrize("scenario,expected,counts,log_codes", [
    ("normal", _EXPECTED_MODIFY, (1, 0, 0, False), ()),
    ("duplicate", _EXPECTED_MODIFY, (1, 0, 0, False), ()),
    ("no_impact", (), (0, 1, 0, False), ("proposal_no_impact",)),
    ("contract_rejected", (), (0, 0, 1, False), ("proposal_contract_rejected",)),
    ("template_unavailable", (), (0, 0, 0, True), ("proposal_template_unavailable",)),
])
def test_ac04_ac10_proposal_report_matches_fixed_baseline(deps, caplog, scenario, expected, counts, log_codes):
    current = deps()
    template, source = current.kb.docs
    kb, as_of = current.kb, AS_OF
    draft = DraftItem.model_validate(candidate())
    drafts = (draft,)
    if scenario == "duplicate":
        drafts += (draft.model_copy(update={"proposed": "Alternate synthetic wording"}),)
    elif scenario == "no_impact":
        as_of += timedelta(days=1)
        kb = KnowledgeBase((template, source.model_copy(update={"effective_to": as_of.date()})))
    elif scenario == "contract_rejected":
        drafts = (DraftItem.model_validate(candidate() | {"proposed": None}),)
    elif scenario == "template_unavailable":
        kb = KnowledgeBase((source,))
    link, = freshness.detect_signals(current.collector.records, kb, as_of)
    args = (link, drafts, kb, current.collector.cases(as_of), current.rules, as_of)

    def log_messages():
        return tuple(record.getMessage().split()[0] for record in caplog.records
                     if record.name == proposals.__name__)

    report = proposals.to_proposals_report(*args)
    assert tuple((p.proposal_id, p.judgement, p.proposed) for p in report.proposals) == expected
    assert (len(report.proposals), report.no_impact, report.contract_rejected, report.template_unavailable) == counts
    assert log_messages() == log_codes

    caplog.clear()
    legacy = proposals.to_proposals(*args)
    assert tuple((p.proposal_id, p.judgement, p.proposed) for p in legacy) == expected
    assert log_messages() == log_codes


@pytest.mark.parametrize("report,reason", [
    (proposals.ProposalReport(()), "no_proposals"),
    (proposals.ProposalReport((), no_impact=1), "proposals_rejected"),
    (proposals.ProposalReport((), contract_rejected=1), "proposals_rejected"),
    (proposals.ProposalReport((), template_unavailable=True), "result_contract_failed"),
])
def test_ac10_report_stops_before_reflection(deps, monkeypatch, report, reason):
    current = deps()
    seed_cache(current, json.dumps({"drafts": [candidate()]}, ensure_ascii=False))
    monkeypatch.setattr(proposals, "to_proposals_report", lambda *args: report)
    result = graph.run_signal(REQUEST, current)
    assert result.state.steps[-1].node == "judge_rules"
    assert result.state.reason == reason and result.proposals == ()


@pytest.mark.parametrize("module,method,node", [
    (proposals, "to_proposals_report", "judge_rules"),
    (reflection, "reflect_report", "verify_reflection"),
])
def test_ac08_result_contract_failure_has_no_exception_payload(deps, monkeypatch, caplog, module, method, node):
    current = deps()
    seed_cache(current, json.dumps({"drafts": [candidate()]}, ensure_ascii=False))

    def fail(*args):
        raise ValueError("PRIVATE EXCEPTION")

    monkeypatch.setattr(module, method, fail)
    result = graph.run_signal(REQUEST, current)
    assert result.state.steps[-1].node == node
    assert (result.state.run_status, result.state.reason, result.proposals) == (
        "failed", "result_contract_failed", ())
    assert "PRIVATE EXCEPTION" not in repr(result) + caplog.text


def test_ac12_scope_passes_same_observed_view_to_adapters(deps, monkeypatch):
    current = deps()
    seed_cache(current, json.dumps({"drafts": [candidate()]}, ensure_ascii=False))
    views = []
    originals = [(freshness, "detect_signals", 1), (proposals, "draft_template", 0),
                 (proposals, "to_proposals_report", 2), (reflection, "reflect_report", 1)]
    for module, name, index in originals:
        def spy(*args, original=getattr(module, name), index=index):
            views.append(args[index])
            return original(*args)
        monkeypatch.setattr(module, name, spy)
    assert graph.run_signal(REQUEST, current).state.reason == "proposals_ready"
    assert len(views) == 4
    assert all(view is views[0] and view is not current.kb for view in views)


@pytest.mark.parametrize("scenario,reason,contract_failed", [
    ("normal", "proposals_ready", False),
    ("fallback", "proposals_ready", False),
    ("fallback_failed", "result_contract_failed", True),
])
def test_pr72_r1_reflection_real_fallback_paths(deps, monkeypatch, caplog, scenario, reason, contract_failed):
    from pydantic import ValidationError
    from recon.output import Reflection

    current = deps()
    seed_cache(current, json.dumps({"drafts": [candidate()]}, ensure_ascii=False))
    link, = freshness.detect_signals(current.collector.records, current.kb, AS_OF)
    draft = DraftItem.model_validate(candidate())
    proposal, = proposals.to_proposals(link, (draft,), current.kb, current.collector.cases(AS_OF), {}, AS_OF)
    try:
        Reflection.model_validate({})
    except ValidationError as error:
        contract_error = error
    calls = []
    original_check = reflection.check_reflection
    original_rebuild = reflection._rebuild

    def check(*args):
        calls.append("check")
        if scenario != "normal":
            raise contract_error
        return original_check(*args)

    def rebuild(*args):
        calls.append("rebuild")
        if scenario == "fallback_failed":
            raise contract_error
        return original_rebuild(*args)

    monkeypatch.setattr(reflection, "check_reflection", check)
    monkeypatch.setattr(reflection, "_rebuild", rebuild)
    args = (proposal, current.kb, current.collector.cases(AS_OF), current.rules, AS_OF, {})
    report = reflection.reflect_report(*args)
    report_logs = [record.getMessage() for record in caplog.records if record.name == reflection.__name__]
    assert report.contract_failed is contract_failed
    assert calls == ["check", "rebuild"]
    calls.clear()
    caplog.clear()
    assert reflection.reflect(*args) == report.proposal
    assert [record.getMessage() for record in caplog.records if record.name == reflection.__name__] == report_logs
    calls.clear()
    caplog.clear()
    result = graph.run_signal(REQUEST, current)
    assert result.state.reason == reason
    assert result.state.steps[-1].node == "verify_reflection"
    if contract_failed:
        assert result.proposals == () and result.state.proposal_ids == ()
    else:
        assert len(result.proposals) == 1 and result.proposals[0] == report.proposal
        if scenario == "fallback":
            assert result.proposals[0].reflection.status == "확인 필요"


def test_pr72_r1_any_failed_reflection_discards_all_results(deps, monkeypatch):
    from pydantic import ValidationError
    from recon.output import Reflection

    current = deps()
    seed_cache(current, json.dumps({"drafts": [candidate()]}, ensure_ascii=False))
    original_rebuild = reflection._rebuild
    calls = 0

    def rebuild(*args):
        nonlocal calls
        calls += 1
        if calls > 1:
            Reflection.model_validate({})
        return original_rebuild(*args)

    original_report = proposals.to_proposals_report

    def duplicate(*args):
        report = original_report(*args)
        return replace(report, proposals=report.proposals * 2)

    monkeypatch.setattr(proposals, "to_proposals_report", duplicate)
    monkeypatch.setattr(reflection, "_rebuild", rebuild)
    result = graph.run_signal(REQUEST, current)
    assert calls == 3
    assert (result.state.run_status, result.state.reason) == ("failed", "result_contract_failed")
    assert result.proposals == () and result.state.proposal_ids == ()
