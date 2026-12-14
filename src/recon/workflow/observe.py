"""Execution-local observation for the evaluation workflow."""
from __future__ import annotations

from contextlib import contextmanager
from hashlib import sha256
import logging
from typing import Annotated, Literal
from uuid import uuid4

from langgraph.errors import GraphBubbleUp
from langgraph.runtime import Runtime
from pydantic import Field, field_validator, model_validator

from recon.drafter import PROMPT_VERSION
from recon.tracing import Count, TraceFields, TraceProfile, Tracer, UsageFields, register_trace_profile
from recon.workflow.checkpoint import GRAPH_VERSION, NODES, STATE_SCHEMA_VERSION
from recon.workflow.ledger import REFUSALS, new_server_ref
from recon.workflow.scope import RunScope
from recon.workflow.state import Analysis, RunStatus, WorkflowState

_LOG = logging.getLogger(__name__)
_REASONS = frozenset(REFUSALS) | {"resumed", "run_not_found"}
Correlation = Annotated[str, Field(pattern=r"^obs-[0-9a-f]{32}$")]


class _ResultFields(TraceFields):
    reason: str | None = None

    @field_validator("reason")
    @classmethod
    def _public_reason(cls, reason):
        if reason is not None and reason not in _REASONS:
            raise ValueError("invalid_trace_reason")
        return reason


class _RunFields(_ResultFields):
    entry: Literal["run_signal", "start_run", "resume_run"]
    mode: Literal["evaluation"] = "evaluation"
    correlation_ref: Correlation | None = None
    execution_epoch: Annotated[Count, Field(ge=1)] | None = None
    lifecycle: RunStatus | None = None
    analysis: Analysis | None = None
    nodes_executed: Count = 0


class _NodeFields(_ResultFields):
    status: Literal["ok", "stopped", "failed"] | None = None


class _RehydrateFields(TraceFields):
    nodes_rehydrated: Count | None = None


class _Measurements(TraceFields):
    elapsed_ms: Count
    completion_attempts: Count
    cache_hits: Count
    cache_misses: Count
    provider_requests: Count


class _RunOutputs(_RunFields, _Measurements, UsageFields):
    graph_version: Literal[GRAPH_VERSION]
    state_schema_version: Literal[STATE_SCHEMA_VERSION]
    prompt_version: Literal[PROMPT_VERSION]
    cost_status: Literal["no_provider_requests", "not_measured", "unknown"]
    truncated: bool


class _NodeOutputs(_NodeFields, _Measurements):
    @model_validator(mode="after")
    def _complete_outcome(self):
        fields = {"status", "reason"} & self.model_fields_set
        if fields and (fields != {"status", "reason"} or self.status is None):
            raise ValueError("incomplete_node_outcome")
        if self.status == "failed" and self.reason is None:
            raise ValueError("incomplete_node_outcome")
        return self


class _RehydrateOutputs(_RehydrateFields, _Measurements):
    pass


def _root_outputs(requests: int, truncated: bool) -> dict:
    return {"graph_version": GRAPH_VERSION, "state_schema_version": STATE_SCHEMA_VERSION,
            "prompt_version": PROMPT_VERSION, "truncated": truncated,
            "cost_status": "not_measured" if requests else "no_provider_requests"}


def _outcome_error(name: str, outputs: dict, current: str | None) -> str | None:
    if name == "run":
        if outputs.get("reason") == "db_unavailable":
            return "db_unavailable"
        if outputs.get("lifecycle") == "failed":
            if outputs.get("reason") is None:
                raise ValueError("incomplete_run_outcome")
            return outputs.get("reason")
        if outputs.get("lifecycle") is None and outputs.get("reason") is None and current == "node_failed":
            return current
        return None
    if name == "rehydrate":
        return None
    return outputs.get("reason") if outputs.get("status") == "failed" else None


WORKFLOW_PROFILE = register_trace_profile(TraceProfile(
    project="recon-v2-workflow",
    steps=frozenset(("run", "rehydrate", *NODES)),
    reasons=_REASONS,
    models={"run": _RunOutputs, "rehydrate": _RehydrateOutputs,
            **dict.fromkeys(NODES, _NodeOutputs)},
    annotations={"run": _RunFields, "rehydrate": _RehydrateFields,
                 **dict.fromkeys(NODES, _NodeFields)},
    counters={name: name for name in ("completion_attempts", "cache_hits", "cache_misses", "provider_requests")},
    span_defaults={"run": {"nodes_executed": 0}, "rehydrate": {"nodes_rehydrated": None}},
    optional_outputs=dict.fromkeys(NODES, frozenset({"status", "reason"})),
    counted_steps=frozenset(NODES),
    isolated_steps=frozenset({"rehydrate"}),
    root_outputs=_root_outputs,
    outcome_error=_outcome_error,
))


def correlation_ref(run_id: str) -> str:
    return "obs-" + sha256(("recon.workflow.observation:" + run_id).encode("utf-8")).hexdigest()[:32]


class _Observation:
    """Guard optional instrumentation without exposing a business exception to it."""

    def __init__(self, tracer: Tracer | None):
        self._tracer = None
        self._broken = False
        self._discard = False
        if tracer is not None:
            try:
                if tracer.claim():
                    self._tracer = tracer
            except Exception as error:
                self._broken = True
                self._mark_broken(tracer, error)

    @staticmethod
    def _mark_broken(tracer, error):
        _LOG.debug("trace_observation_failed %s", type(error).__name__)
        try:
            tracer.mark_broken(error)
        except Exception as mark_error:
            _LOG.debug("trace_observation_failed %s", type(mark_error).__name__)
            return False
        return True

    def fail(self, error: Exception) -> None:
        if not self._broken:
            self._broken = True
            if self._tracer is not None:
                self._discard = not self._mark_broken(self._tracer, error)

    mark_broken = fail

    @property
    def enabled(self):
        return self._tracer is not None and not self._broken

    def _call(self, name, *args, **kwargs):
        tracer = self._tracer
        if tracer is not None and not self._broken:
            try:
                return getattr(tracer, name)(*args, **kwargs)
            except Exception as error:
                self.fail(error)
        return None

    def annotate(self, **fields):
        self._call("annotate", **fields)

    def node_exception(self):
        self._call("node_exception")

    def count_call(self):
        self._call("count_call")

    def count_cache(self, hit):
        self._call("count_cache", hit)

    def identify(self, run_id=None):
        if self._tracer is None or self._broken:
            return
        try:
            ref = new_server_ref("obs", uuid4) if run_id is None else correlation_ref(run_id)
            self.annotate(correlation_ref=ref)
        except Exception as error:
            self.fail(error)

    def result(self, *, reason, lifecycle=None, analysis=None):
        self.annotate(reason=reason, lifecycle=lifecycle, analysis=analysis)

    def status(self, result, *, lifecycle_field="lifecycle", default_reason=None):
        if self.enabled:
            try:
                self.result(reason=result.reason or default_reason,
                            lifecycle=getattr(result, lifecycle_field), analysis=result.analysis)
            except Exception as error:
                self.fail(error)

    @contextmanager
    def span(self, name):
        context = self._call("span", name)
        if context is not None:
            try:
                context.__enter__()
            except Exception as error:
                self.fail(error)
                context = None
        try:
            yield
        finally:
            if context is not None:
                try:
                    context.__exit__(None, None, None)
                except Exception as error:
                    self.fail(error)

    def close(self, *, discard: bool = False):
        tracer = self._tracer
        if tracer is not None:
            try:
                if discard or self._discard:
                    tracer.close(discard=True)
                else:
                    tracer.close()
            except Exception as error:
                self.fail(error)


def workflow_tracer(tracer: Tracer | None) -> _Observation:
    return _Observation(tracer)


@contextmanager
def workflow_attempt(tracer: Tracer | None, entry: str):
    observation = workflow_tracer(tracer)
    try:
        observation.annotate(entry=entry)
        yield observation
    finally:
        observation.close()


def observed(name, handler):
    def execute(state: WorkflowState, runtime: Runtime[RunScope]):
        observer = runtime.context.observer
        if not isinstance(observer, _Observation):
            return handler(state, runtime)
        with observer.span(name):
            try:
                result = handler(state, runtime)
            except GraphBubbleUp:
                raise
            except BaseException:
                observer.annotate(status="failed", reason="node_failed")
                observer.node_exception()
                raise
            try:
                step = result["steps"][0]
                observer.annotate(status=step["status"], reason=step["reason"])
            except Exception as error:
                observer.fail(error)
            return result
    return execute
