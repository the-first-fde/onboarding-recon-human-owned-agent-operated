"""Compile the single-signal graph and execute it in read-only evaluation mode."""
from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass

from langchain_core.runnables.config import var_child_runnable_config
from langchain_core.tracers.context import tracing_v2_callback_var
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langsmith import tracing_context
from pydantic import ValidationError

from recon.access import AccessPolicyError, KnowledgePolicyError
from recon.output import ChangeProposal, ChangeSignal
from recon.snapshot import ObservationAmbiguous
from recon.tracing import Tracer
from recon.workflow import nodes
from recon.workflow.observe import observed, workflow_attempt
from recon.workflow.scope import CollectorUnsupported, RunScope, WorkflowDeps, open_scope
from recon.workflow.state import WorkflowInput, WorkflowState


__all__ = ["run_signal", "WorkflowResult", "WorkflowInput", "WorkflowDeps"]


@dataclass(frozen=True)
class WorkflowResult:
    state: WorkflowState
    signal: ChangeSignal | None = None
    proposals: tuple[ChangeProposal, ...] = ()


def _continue(state: WorkflowState) -> bool:
    return state.run_status == "running" and state.reason is None


@contextmanager
def _without_tracing():
    # LangChain can carry an active tracer and callbacks independently of LangSmith.
    tracer = tracing_v2_callback_var.set(None)
    callbacks = var_child_runnable_config.set(None)
    try:
        with tracing_context(enabled=False, parent=False):
            yield
    finally:
        var_child_runnable_config.reset(callbacks)
        tracing_v2_callback_var.reset(tracer)


def _build_graph(checkpointer=None) -> CompiledStateGraph:
    """Build nodes for entry points that disable inherited tracing."""
    builder = StateGraph(WorkflowState, context_schema=RunScope)
    for name in ("collect", "classify_signal", "select_template", "draft", "judge_rules",
                 "verify_reflection"):
        builder.add_node(name, observed(name, getattr(nodes, name)))
    builder.add_edge(START, "collect")
    # extract_change follows classification (E12-01); find_impact follows
    # template selection (E12-02/E13-03); human_review precedes reflection (E13-04).
    for current, following in (
        ("collect", "classify_signal"),
        ("classify_signal", "select_template"),
        ("select_template", "draft"),
        ("draft", "judge_rules"),
        ("judge_rules", "verify_reflection"),
    ):
        builder.add_conditional_edges(current, _continue, {True: following, False: END})
    builder.add_edge("verify_reflection", END)
    return builder.compile(checkpointer=checkpointer)


def run_signal(request: WorkflowInput | Mapping[str, object], deps: WorkflowDeps, *,
               tracer: Tracer | None = None) -> WorkflowResult:
    with workflow_attempt(tracer, "run_signal") as observer:
        result = _run_signal(request, deps, observer)
        observer.status(result.state, lifecycle_field="run_status")
        return result


def _run_signal(request, deps, observer):
    observer.identify()
    try:
        validated = WorkflowInput.model_validate(request)
    except ValidationError:
        return WorkflowResult(WorkflowState(run_status="failed", reason="invalid_input"))

    request_fields = validated.model_dump()
    with _without_tracing():
        try:
            initial = WorkflowState(**request_fields, rules_version=deps.rules_version)
            scope = open_scope(validated, deps)
            if observer.enabled:
                scope.observer = observer
            editions = sorted((doc.id, doc.version) for doc in scope.kb.docs)
            digest = hashlib.sha256(json.dumps(editions, ensure_ascii=False).encode("utf-8")).hexdigest()
            initial = WorkflowState(**request_fields, rules_version=deps.rules_version,
                                    knowledge_version=f"sha256:{digest}")
        except CollectorUnsupported:
            return WorkflowResult(WorkflowState(**request_fields, run_status="failed", reason="collector_unsupported"))
        except (ObservationAmbiguous, KnowledgePolicyError, AccessPolicyError) as error:
            return WorkflowResult(WorkflowState(**request_fields, run_status="failed", reason=error.code))
        except ValidationError:
            return WorkflowResult(WorkflowState(**request_fields, run_status="failed",
                                                 reason="result_contract_failed"))
        except Exception:
            return WorkflowResult(WorkflowState(**request_fields, run_status="failed",
                                                 reason="dependency_failed"))
        try:
            output = _build_graph().invoke(initial, context=scope)
            state = WorkflowState.model_validate(output)
        except ValidationError:
            state = WorkflowState(**request_fields, run_status="failed", reason="result_contract_failed")
        except Exception:
            state = WorkflowState(**request_fields, run_status="failed", reason="dependency_failed")

    return WorkflowResult(state, scope.signal, scope.proposals if state.reason == "proposals_ready" else ())
