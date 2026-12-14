"""Thin adapters from the workflow runtime to the existing decision modules."""
from __future__ import annotations

from collections.abc import Callable
from datetime import datetime
from typing import Any

from langgraph.runtime import Runtime

from recon import freshness, proposals, reflection
from recon.access import AccessPolicyError, KnowledgePolicyError, ModelGateError
from recon.clock import KST
from recon.collectors import is_collectable
from recon.knowledge import KnowledgeError
from recon.snapshot import CollectionFailed, ObservationAmbiguous, require_collection
from recon.tracing import NullTracer
from recon.workflow.scope import RunScope, digest_drafter, evaluation_drafter
from recon.workflow.state import COMPLETED_REASONS, NodeName, StepResult, WorkflowState

Update = dict[str, Any]
Handler = Callable[[WorkflowState, RunScope], Update]

_TEMPLATE_REASONS = {
    "proposal_source_unavailable": "source_unavailable",
    "proposal_template_not_effective": "template_not_effective",
    "proposal_template_access_denied": "template_access_denied",
}
_DRAFT_REASONS = {
    "cache_miss": "draft_cache_miss",
    "empty": "draft_empty",
    "rejected_only": "draft_rejected_only",
    "schema_failed": "draft_schema_failed",
    "unsupported_prompt_item_id": "unsupported_prompt_item_id",
    "context_error": "draft_context_rejected",
    "knowledge_access_denied": "draft_context_rejected",
    "future_knowledge": "draft_context_rejected",
    "answer_markers": "draft_context_rejected",
    "private_template_columns": "draft_context_rejected",
    "prompt_read_failed": "prompt_read_failed",
    "client_failed": "dependency_failed",
}


def _update(state: WorkflowState, node: NodeName, fields: Update) -> Update:
    reason = fields.get("reason")
    analysis = COMPLETED_REASONS.get(reason) if reason is not None else None
    run_status = "running" if reason is None else "completed" if analysis is not None else "failed"
    step_status = {"running": "ok", "completed": "stopped", "failed": "failed"}[run_status]
    step = StepResult(node=node, status=step_status, reason=reason)
    update = fields | {"run_status": run_status, "analysis": analysis, "steps": (step,)}
    checked = WorkflowState.model_validate(state.model_dump() | update)
    return checked.model_dump(include=update.keys())


def _failure_reason(node: NodeName, error: Exception) -> str:
    if node == "collect":
        if isinstance(error, CollectionFailed):
            return error.code
        return "access_denied" if isinstance(error, PermissionError) else "collection_failed"
    if isinstance(error, (ObservationAmbiguous, KnowledgePolicyError, AccessPolicyError, ModelGateError)):
        return error.code
    if isinstance(error, ValueError) or node in {"judge_rules", "verify_reflection"}:
        return "result_contract_failed"
    return "dependency_failed"


def _adapt(node: NodeName, handler: Handler):
    def execute(state: WorkflowState, runtime: Runtime[RunScope]) -> Update:
        try:
            return _update(state, node, handler(state, runtime.context))
        except Exception as error:
            return _update(state, node, {"reason": _failure_reason(node, error)})
    return execute


def _collect(state: WorkflowState, scope: RunScope) -> Update:
    require_collection(scope.collector, scope.as_of, scope.policy)
    scope.cases = tuple(case.model_copy(deep=True) for case in scope.collector.cases(scope.as_of))
    since = datetime.min.replace(tzinfo=KST)
    visible = {}
    future_ref_returned = False
    for case in scope.cases:
        for event in scope.collector.events(case, since, scope.as_of):
            if not is_collectable(event, scope.policy):
                continue
            timestamp = event.ts if event.ts.utcoffset() is not None else event.ts.replace(tzinfo=KST)
            if timestamp <= scope.as_of:
                if event.ref not in visible:
                    visible[event.ref] = event.model_copy()
            elif event.ref == state.signal_ref:
                future_ref_returned = True
    scope.events = tuple(visible.values())
    scope.requested_event = visible.get(state.signal_ref)
    scope.future_ref_returned = future_ref_returned
    return {}


def _classify_signal(state: WorkflowState, scope: RunScope) -> Update:
    links = freshness.detect_signals(scope.events, scope.kb, scope.as_of)
    event = scope.requested_event
    if event is None:
        return {"reason": "signal_not_observed" if scope.future_ref_returned else "signal_not_collected"}
    if (event.channel, event.kind) not in freshness.SIGNAL_CHANNEL_KINDS:
        return {"reason": "not_signal_kind"}
    link = next((link for link in links if link.event.ref == state.signal_ref), None)
    if link is None:
        return {"reason": "no_linked_knowledge"}
    scope.signal = proposals.change_signal(link)
    if link.knowledge is None:
        return {"reason": "signal_ambiguous"}
    scope.link = link
    return {"source_ref": f"kms:{link.knowledge.id}@{link.knowledge.version}"}


def _select_template(state: WorkflowState, scope: RunScope) -> Update:
    assert scope.link is not None and scope.link.knowledge is not None
    try:
        scope.template = proposals.draft_template(scope.kb, scope.link.knowledge, scope.as_of)
    except KnowledgeError as error:
        code, *_ = error.args or (None,)
        return {"reason": _TEMPLATE_REASONS.get(code, "result_contract_failed")}
    return {"template_ref": f"kms:{scope.template.id}@{scope.template.version}"}


def _draft(state: WorkflowState, scope: RunScope) -> Update:
    assert scope.link is not None and scope.link.knowledge is not None and scope.template is not None
    source = scope.link.knowledge
    try:
        if scope.capture_draft_digest:
            drafter = digest_drafter(scope)
        elif isinstance(scope.observer, NullTracer):
            drafter = evaluation_drafter(scope.llm_cache_dir)
        else:
            drafter = evaluation_drafter(scope.llm_cache_dir, scope.observer)
    except ValueError:
        return {"reason": "dependency_failed"}
    mark = drafter.attempt_mark()
    outcome = drafter.draft(source, scope.template, as_of=scope.as_of,
                            allow_replay=scope.kb.allow_replay)
    status = drafter.attempt_status(source.id, source.version, mark)
    if scope.capture_draft_digest:
        scope.draft_rejections = outcome.rejected
        scope.draft_status = status
    update = {"prompt_version": outcome.prompt_version, "draft_attempts": outcome.attempts,
              "draft_valid": len(outcome.drafts), "draft_rejected": len(outcome.rejected)}
    if outcome.drafts:
        scope.drafts = outcome.drafts
        return update
    if status is not None and status.startswith("model_input_blocked:"):
        return update | {"reason": "model_input_blocked"}
    return update | {"reason": _DRAFT_REASONS.get(status, "dependency_failed")}


def _judge_rules(state: WorkflowState, scope: RunScope) -> Update:
    assert scope.link is not None
    report = proposals.to_proposals_report(
        scope.link, scope.drafts, scope.kb, scope.cases, scope.rules, scope.as_of,
    )
    if report.template_unavailable:
        return {"reason": "result_contract_failed"}
    if not report.proposals:
        reason = "proposals_rejected" if report.no_impact or report.contract_rejected else "no_proposals"
        return {"reason": reason}
    scope.candidates = report.proposals
    return {}


def _verify_reflection(state: WorkflowState, scope: RunScope) -> Update:
    reports = tuple(
        reflection.reflect_report(proposal, scope.kb, scope.cases, scope.rules,
                                  scope.as_of, scope.decisions)
        for proposal in scope.candidates
    )
    if any(report.contract_failed for report in reports):
        return {"reason": "result_contract_failed"}
    scope.proposals = tuple(report.proposal for report in reports)
    return {"proposal_ids": tuple(proposal.proposal_id for proposal in scope.proposals),
            "reason": "proposals_ready"}


collect = _adapt("collect", _collect)
classify_signal = _adapt("classify_signal", _classify_signal)
select_template = _adapt("select_template", _select_template)
draft = _adapt("draft", _draft)
judge_rules = _adapt("judge_rules", _judge_rules)
verify_reflection = _adapt("verify_reflection", _verify_reflection)
