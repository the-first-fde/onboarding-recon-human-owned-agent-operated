from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from recon.workflow.state import StepResult, WorkflowInput, WorkflowState


INPUT = dict(run_id="synthetic-run", signal_ref="synthetic-event", mode="evaluation",
             as_of=datetime(2026, 2, 10, 15, tzinfo=timezone.utc))

COMPLETED = {
    "analyzed": ("proposals_ready", "no_proposals"),
    "not_applicable": ("not_signal_kind",),
    "needs_review": ("proposals_rejected", "no_linked_knowledge", "signal_ambiguous",
                     "template_not_effective", "draft_empty", "draft_rejected_only",
                     "draft_schema_failed"),
    "not_measured": ("draft_cache_miss",),
    "unsupported": ("unsupported_prompt_item_id",),
}
FAILED = (
    "signal_not_collected", "signal_not_observed", "collection_failed", "access_denied",
    "observation_ambiguous", "knowledge_policy_refused", "replay_assumption_not_allowed",
    "observed_knowledge_cannot_be_promoted", "observation_precision_invalid",
    "access_policy_unavailable", "dm_not_allowed", "unknown_kind", "model_gate_error",
    "model_input_blocked", "draft_context_rejected", "prompt_read_failed", "dependency_failed",
    "source_unavailable", "template_access_denied", "result_contract_failed", "collector_unsupported",
)


@pytest.mark.parametrize("field,value", [
    ("mode", "operation"), ("run_id", "unsafe value"), ("signal_ref", "unsafe@value"),
    ("as_of", datetime(2026, 2, 10)), ("as_of", 1770768000), ("as_of", "1770768000"),
])
def test_ac01_input_rejects_invalid_values(field, value):
    with pytest.raises(ValidationError):
        WorkflowInput.model_validate(INPUT | {field: value})


def test_ac02_state_round_trip_and_ac13_extensible_proposal_id():
    state = WorkflowState(**INPUT, rules_version="rules-v1", knowledge_version="v1",
                          source_ref="kms:synthetic-policy@v1",
                          template_ref="kms:synthetic-template@v1",
                          proposal_ids=("template@source@v1/ON-100/modify",))
    assert state.as_of.isoformat() == "2026-02-11T00:00:00+09:00"
    assert WorkflowState.model_validate_json(state.model_dump_json()) == state
    assert set(state.model_dump()) == {
        *INPUT, "run_status", "analysis", "reason", "rules_version", "knowledge_version",
        "source_ref", "template_ref", "prompt_version", "draft_attempts", "draft_valid",
        "draft_rejected", "proposal_ids", "steps",
    }
    with pytest.raises(ValidationError):
        state.run_id = "changed"


@pytest.mark.parametrize("ref", ["synthetic@v1", "kms:synthetic", "kms:@v1", "kms:doc@",
                                "kms:doc@bad@v1", "kms:doc@bad value", "kms:" + "a" * 122 + "@v1"])
def test_ac02_kms_refs_validate_components_and_length(ref):
    with pytest.raises(ValidationError):
        WorkflowState(**INPUT, source_ref=ref)


@pytest.mark.parametrize("field", ["event", "title", "actor", "case_id", "proposed", "reflection",
                                   "note", "response", "error", "deps", "context"])
def test_ac02_state_has_no_channel_for_transient_data(field):
    with pytest.raises(ValidationError):
        WorkflowState(**INPUT, **{field: "synthetic-private"})


@pytest.mark.parametrize("status,analysis,reason", [
    *(("completed", analysis, reason) for analysis, reasons in COMPLETED.items() for reason in reasons),
    *(("failed", None, reason) for reason in FAILED),
])
def test_ac03_mapping(status, analysis, reason):
    assert WorkflowState(**INPUT, run_status=status, analysis=analysis, reason=reason).reason == reason


@pytest.mark.parametrize("status,analysis,reason", [
    ("completed", "analyzed", "draft_cache_miss"), ("failed", "needs_review", "collection_failed"),
    ("failed", None, "unapproved_code"), ("running", None, "no_proposals"),
    ("running", "analyzed", None), ("completed", None, None),
])
def test_ac03_rejects_unapproved_combinations(status, analysis, reason):
    with pytest.raises(ValidationError):
        WorkflowState(**INPUT, run_status=status, analysis=analysis, reason=reason)


def test_ac01_only_invalid_result_can_omit_request():
    assert WorkflowState(run_status="failed", reason="invalid_input").run_id is None
    with pytest.raises(ValidationError):
        WorkflowState(run_status="failed", reason="collection_failed")


def test_pr72_r2_collector_unsupported_is_not_a_node_reason():
    with pytest.raises(ValidationError):
        StepResult(node="collect", status="failed", reason="collector_unsupported")


@pytest.mark.parametrize("value", ["synthetic" + "@" + "example.invalid",
                                   "template@source@v1/ON-00/modify", "template@source@v1/ON-100/other"])
def test_ac02_proposal_channel_requires_a_valid_domain_id(value):
    with pytest.raises(ValidationError):
        WorkflowState(**INPUT, proposal_ids=(value,))
