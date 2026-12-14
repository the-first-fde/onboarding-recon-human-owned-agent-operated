"""Explicit metadata-only observation with a bounded, validated transport."""
from __future__ import annotations

from collections.abc import Callable, Mapping
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
import json
import logging
import os
from threading import Lock
from time import perf_counter
from types import MappingProxyType, UnionType
from typing import Annotated, ContextManager, Literal, Protocol, Union, get_args, get_origin
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field

from recon.access import KNOWLEDGE_POLICY_DEFAULT, POLICY_CODES, check_model_input

_LOG = logging.getLogger(__name__)
PROJECT_NAME = "e825"
STEPS = frozenset({"run", "freshness"})
ERRORS = frozenset({"invalid_path", "invalid_snapshot", "version_conflict",
                    "effective_order", "invalid_previous", "stale_snapshot",
                    "draft_incomplete", "engine_failed", "run_exists", "write_failed",
                    "policy_changed", "policy_unverified"})
_USAGE_STATUSES = Literal["no_provider_requests", "reported", "partial", "not_reported", "invalid"]
_MAX_SPANS = 16
_SEND_BUDGET_SECONDS = 3.0
_ENDPOINT = "https://api.smith.langchain.com"
_FORMAT_VALIDATED_FIELDS = frozenset({
    "id", "trace_id", "parent_run_id", "dotted_order", "start_time", "end_time",
})
# Bound integer size as well as span count. This covers provider counts and
# elapsed times without allowing arbitrary-size integers into logging or JSON.
Count = Annotated[int, Field(ge=0, le=2**63 - 1)]


def _integer_annotation(annotation):
    if annotation is int:
        return True
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin is Annotated:
        return _integer_annotation(args[0])
    if origin not in (Union, UnionType):
        return False
    return bool(args) and any(_integer_annotation(arg) for arg in args) and all(
        arg is type(None) or _integer_annotation(arg) for arg in args)


class CompletionCounter(Protocol):
    def count_call(self) -> None: ...
    def mark_broken(self, error: Exception) -> None: ...
    def close(self, *, discard: bool = False) -> None: ...


class RunObserver(CompletionCounter, Protocol):
    def span(self, step: str) -> ContextManager: ...
    def annotate(self, **fields) -> None: ...
    def count_cache(self, hit: bool) -> None: ...


class Tracer(RunObserver, Protocol):
    def claim(self) -> bool: ...
    def count_api_request(self) -> None: ...
    def count_usage(self, input_tokens: int | None, output_tokens: int | None) -> None: ...
    def fail(self, code: str) -> None: ...
    def node_exception(self) -> None: ...


class NullTracer:
    def claim(self) -> bool:
        return False

    def span(self, step: str):
        return nullcontext()

    def annotate(self, **fields) -> None:
        pass

    def count_call(self) -> None:
        pass

    def count_cache(self, hit: bool) -> None:
        pass

    def count_api_request(self) -> None:
        pass

    def count_usage(self, input_tokens: int | None, output_tokens: int | None) -> None:
        pass

    def fail(self, code: str) -> None:
        pass

    def node_exception(self) -> None:
        pass

    def mark_broken(self, error: Exception) -> None:
        pass

    def close(self, *, discard: bool = False) -> None:
        pass


def _send_failed(error: Exception) -> None:
    _LOG.debug("trace_send_failed %s", type(error).__name__)


class TraceFields(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, hide_input_in_errors=True)


class UsageFields(TraceFields):
    input_tokens: Count | None
    output_tokens: Count | None
    usage_status: _USAGE_STATUSES


class _FreshnessFields(TraceFields):
    elapsed_ms: Count
    calls: Count
    completion_attempts: Count
    anthropic_requests: Count
    error_code: str = Field(default="", max_length=64)


class _FreshnessRoot(_FreshnessFields, UsageFields):
    pass


class _Record(TraceFields):
    id: str
    name: str
    run_type: Literal["chain"]
    inputs: dict
    outputs: dict
    parent_run_id: str | None
    trace_id: str
    project_name: str
    start_time: datetime
    end_time: datetime
    dotted_order: str
    error: str | None


@dataclass(frozen=True)
class TraceProfile:
    project: str
    steps: frozenset[str]
    reasons: frozenset[str]
    models: Mapping[str, type[TraceFields]]
    counters: Mapping[str, str]
    annotations: Mapping[str, type[TraceFields]] = field(default_factory=dict)
    span_defaults: Mapping[str, Mapping[str, object]] = field(default_factory=dict)
    optional_outputs: Mapping[str, frozenset[str]] = field(default_factory=dict)
    counted_steps: frozenset[str] = frozenset()
    isolated_steps: frozenset[str] = frozenset()
    error_field: str | None = None
    root_outputs: Callable[[int, bool], Mapping[str, object]] | None = None
    outcome_error: Callable[[str, dict, str | None], str | None] | None = None

    def outputs(self, span: _Span, elapsed_ms: int, truncated: bool) -> dict:
        outputs = {"elapsed_ms": elapsed_ms}
        outputs.update({name: getattr(span.counts, counter) for name, counter in self.counters.items()})
        outputs.update(span.fields)
        if self.error_field is not None and span.error_code is not None:
            outputs[self.error_field] = span.error_code
        if span.parent is None:
            outputs.update(span.counts.usage())
            if self.root_outputs is not None:
                outputs.update(self.root_outputs(span.counts.provider_requests, truncated))
        return outputs

    def validate_outputs(self, row: _Record) -> dict:
        model = self.models[row.name]
        required = model.model_fields.keys() - self.optional_outputs.get(row.name, ())
        if not required <= row.outputs.keys():
            raise ValueError("incomplete_trace_record")
        outputs = model.model_validate(row.outputs)
        if self.outcome_error is not None and row.error != self.outcome_error(row.name, row.outputs, row.error):
            raise ValueError("inconsistent_trace_error")
        if self.error_field is not None and row.outputs.get(self.error_field) != row.error:
            raise ValueError("inconsistent_trace_error")
        for name, counter in self.counters.items():
            if counter in self.counters and row.outputs[name] != row.outputs[counter]:
                raise ValueError("inconsistent_trace_counter")
        return outputs.model_dump(exclude_unset=True)


_REGISTERED_PROFILES: dict[str, TraceProfile] = {}


def register_trace_profile(profile: TraceProfile) -> TraceProfile:
    """Register one immutable, code-owned profile per approved project."""
    if profile.project not in {PROJECT_NAME, "recon-v2-workflow"} or profile.project in _REGISTERED_PROFILES:
        raise ValueError("invalid_trace_profile")
    mappings = {name: MappingProxyType(dict(getattr(profile, name)))
                for name in ("models", "annotations", "counters", "optional_outputs")}
    defaults = {step: MappingProxyType(dict(fields)) for step, fields in profile.span_defaults.items()}
    profile = replace(profile, **mappings, span_defaults=MappingProxyType(defaults))
    _REGISTERED_PROFILES[profile.project] = profile
    return profile


FRESHNESS = register_trace_profile(TraceProfile(
    project=PROJECT_NAME, steps=STEPS, reasons=ERRORS | POLICY_CODES | {KNOWLEDGE_POLICY_DEFAULT},
    models={"run": _FreshnessRoot, "freshness": _FreshnessFields},
    counters={"calls": "completion_attempts", "completion_attempts": "completion_attempts",
              "anthropic_requests": "provider_requests"},
    optional_outputs=dict.fromkeys(STEPS, frozenset({"error_code"})),
    error_field="error_code",
))


@dataclass
class _Counts:
    completion_attempts: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    provider_requests: int = 0
    usage_reports: int = 0
    invalid_reports: int = 0
    input_tokens: int = 0
    output_tokens: int = 0

    def usage(self):
        if not self.provider_requests:
            status = "no_provider_requests"
        elif self.invalid_reports:
            status = "invalid"
        elif not self.usage_reports:
            status = "not_reported"
        elif self.usage_reports < self.provider_requests:
            status = "partial"
        else:
            status = "reported"
        reported = status in {"reported", "partial"}
        return dict(input_tokens=self.input_tokens if reported else None,
                    output_tokens=self.output_tokens if reported else None, usage_status=status)


@dataclass
class _Span:
    step: str
    id: str
    parent: str | None
    start: float
    started_at: datetime
    dotted_order: str
    counts: _Counts = field(default_factory=_Counts)
    fields: dict = field(default_factory=dict)
    error_code: str | None = None


class LangSmithTracer:
    """One run, one thread owns the tracer. Revisit before adding parallel nodes."""

    def __init__(self, client_factory, *, profile: TraceProfile = FRESHNESS, **client_options):
        if _REGISTERED_PROFILES.get(profile.project) is not profile:
            raise ValueError("invalid_trace_profile")
        self.profile = profile
        self._lock = Lock()
        self._claimed = False
        self.closed = False
        self.broken = False
        self.send_failed = False
        self.payload_rejected = False
        self._truncated = False
        self._last_timestamp: datetime | None = None
        self.root = self._new_span("run", None)
        self.stack = [self.root]
        self.records: list[dict] = []
        self._opened = 1
        self._unrecorded_depth = 0
        self.client = client_factory(**client_options)

    def claim(self) -> bool:
        with self._lock:
            if self._claimed or self.closed or self.broken:
                return False
            self._claimed = True
            self.root.start = perf_counter()
            self.root.started_at = self._timestamp()
            self.root.dotted_order = self._order(self.root.started_at, self.root.id)
            return True

    def mark_broken(self, error: Exception) -> None:
        self.broken = True
        _LOG.debug("trace_observation_failed %s", type(error).__name__)

    def _timestamp(self) -> datetime:
        # Keep dotted order stable when wall-clock readings tie or move backwards.
        now = datetime.now(timezone.utc)
        if self._last_timestamp is not None and now <= self._last_timestamp:
            now = self._last_timestamp + timedelta(microseconds=1)
        self._last_timestamp = now
        return now

    @staticmethod
    def _order(at, span_id):
        return at.strftime("%Y%m%dT%H%M%S%fZ") + span_id

    def _new_span(self, step: str, parent: _Span | None) -> _Span:
        span_id = str(uuid4())
        started_at = self._timestamp()
        order = self._order(started_at, span_id)
        if parent is not None:
            order = parent.dotted_order + "." + order
        span = _Span(step, span_id, parent.id if parent else None, perf_counter(), started_at, order)
        span.fields.update(self.profile.span_defaults.get(step, ()))
        return span

    @property
    def calls(self):
        return self.root.counts.completion_attempts

    @property
    def anthropic_requests(self):
        return self.root.counts.provider_requests

    def _buckets(self) -> list[_Counts]:
        if self.broken or self.closed:
            return []
        if any(span.step in self.profile.isolated_steps for span in self.stack):
            return [self.stack[-1].counts]
        return [span.counts for span in self.stack]

    def _increment(self, name):
        try:
            for counts in self._buckets():
                setattr(counts, name, getattr(counts, name) + 1)
        except Exception as error:
            self.mark_broken(error)

    def count_call(self) -> None:
        self._increment("completion_attempts")

    def count_cache(self, hit: bool) -> None:
        self._increment("cache_hits" if hit else "cache_misses")

    def count_api_request(self) -> None:
        self._increment("provider_requests")

    def count_usage(self, input_tokens: int | None, output_tokens: int | None) -> None:
        try:
            if any(type(value) is not int or not 0 <= value <= 2**63 - 1
                   for value in (input_tokens, output_tokens)):
                self._increment("invalid_reports")
                return
            for counts in self._buckets():
                counts.input_tokens += input_tokens
                counts.output_tokens += output_tokens
                counts.usage_reports += 1
        except Exception as error:
            self.mark_broken(error)

    def fail(self, code: str) -> None:
        # Legacy freshness ignores unknown codes without retaining them.
        if not self.broken and not self.closed and type(code) is str and code in self.profile.reasons:
            for span in self.stack:
                span.error_code = code

    def node_exception(self) -> None:
        if not self.broken and not self.closed:
            self.root.error_code = "node_failed"

    def _reject_payload(self) -> None:
        self.broken = self.payload_rejected = True
        _LOG.debug("trace_payload_rejected")

    def annotate(self, **fields) -> None:
        if self.broken or self.closed or self._unrecorded_depth:
            return
        try:
            span = self.stack[-1]
            model = self.profile.annotations[span.step]
            validated = model.model_validate(span.fields | fields)
            span.fields = validated.model_dump()
        except Exception:
            self._reject_payload()

    def _record(self, span: _Span) -> None:
        elapsed_ms = max(0, round((perf_counter() - span.start) * 1000))
        outputs = self.profile.outputs(span, elapsed_ms, self._truncated)
        if self.profile.outcome_error is not None:
            span.error_code = self.profile.outcome_error(span.step, outputs, span.error_code)
        self.records.append(dict(id=span.id, name=span.step, run_type="chain", inputs={},
                                 outputs=outputs, parent_run_id=span.parent,
                                 trace_id=self.root.id, project_name=self.profile.project,
                                 start_time=span.started_at, end_time=self._timestamp(),
                                 dotted_order=span.dotted_order, error=span.error_code))

    @contextmanager
    def span(self, step: str):
        if self.broken or self.closed or step not in self.profile.steps or step == "run":
            yield
            return
        try:
            if step in self.profile.counted_steps:
                self.root.fields["nodes_executed"] += 1
        except Exception as error:
            self.mark_broken(error)
        if self._opened >= _MAX_SPANS:
            self._truncated = True
            self._unrecorded_depth += 1
            try:
                yield
            finally:
                self._unrecorded_depth -= 1
            return
        try:
            span = self._new_span(step, self.stack[-1])
            self._opened += 1
            self.stack.append(span)
        except Exception as error:
            self.mark_broken(error)
            yield
            return
        try:
            yield
        finally:
            try:
                self.stack.pop()
                if not self.broken:
                    self._record(span)
            except Exception as error:
                self.mark_broken(error)

    def _validated_records(self):
        records = [_Record.model_validate(raw) for raw in self.records]
        records.sort(key=lambda item: item.dotted_order)
        seen = {}
        payload = []
        for row in records:
            parent = seen.get(row.parent_run_id)
            parsed = UUID(row.id)
            order = self._order(row.start_time, row.id)
            if parent is not None:
                order = parent.dotted_order + "." + order
            if (parsed.version != 4 or str(parsed) != row.id or row.id in seen
                    or row.inputs or row.name not in self.profile.steps
                    or row.project_name != self.profile.project or row.trace_id != self.root.id
                    or (row.error is not None and row.error not in self.profile.reasons)
                    or row.start_time.utcoffset() != timezone.utc.utcoffset(None)
                    or row.end_time.utcoffset() != timezone.utc.utcoffset(None)
                    or row.end_time < row.start_time or row.dotted_order != order
                    or (row.name == "run" and (row.id != row.trace_id or row.parent_run_id is not None))
                    or (row.name != "run" and (parent is None or not
                        parent.start_time <= row.start_time <= row.end_time <= parent.end_time))):
                raise ValueError("invalid_trace_record")
            outputs = self.profile.validate_outputs(row)
            seen[row.id] = row
            payload.append(row.model_dump() | {"outputs": outputs})
        if not records or records[0].name != "run" or len(records) > _MAX_SPANS:
            raise ValueError("invalid_trace_tree")
        # These identifiers and timestamps already passed format validation.
        scan_payload = []
        for record in payload:
            scan_record = {key: value for key, value in record.items() if key not in _FORMAT_VALIDATED_FIELDS}
            model = self.profile.models[record["name"]]
            scan_record["outputs"] = {
                key: value for key, value in record["outputs"].items()
                if key != "correlation_ref" and not (
                    type(value) is int and key in model.model_fields
                    and _integer_annotation(model.model_fields[key].annotation))
            }
            scan_payload.append(scan_record)
        if check_model_input("", json.dumps(scan_payload, default=str, ensure_ascii=False)):
            raise ValueError("unsafe_trace_payload")
        return payload

    def close(self, *, discard: bool = False) -> None:
        with self._lock:
            if self.closed:
                return
            self.closed = True
        try:
            if discard or self.broken:
                return
            self._record(self.root)
            try:
                records = self._validated_records()
            except Exception:
                self._reject_payload()
                return
            deadline = perf_counter() + _SEND_BUDGET_SECONDS
            for record in records:
                if perf_counter() >= deadline:
                    raise TimeoutError("trace_budget_exceeded")
                self.client.create_run(**record)
        except Exception as error:
            self.broken = self.send_failed = True
            _send_failed(error)
        finally:
            try:
                self.client.close()
            except Exception as error:
                self.broken = self.send_failed = True
                _send_failed(error)


def _client_factory(**options):
    # Optional dependency, imported only after explicit opt-in and a key.
    from langsmith import Client
    from requests import Session
    from urllib3.util.retry import Retry

    # The optional Rust transport would bypass the pinned synchronous session.
    if any(name in os.environ for name in ("LANGSMITH_USE_PYO3_CLIENT", "LANGCHAIN_USE_PYO3_CLIENT")):
        raise RuntimeError("trace_transport_disabled")

    class TraceSession(Session):
        def get_redirect_target(self, response):
            return None

        def request(self, method, url, **kwargs):
            # Keep redirects, proxies, and SDK auxiliary traffic off the wire.
            if method != "POST" or url != endpoint:
                raise RuntimeError("trace_destination_rejected")
            kwargs["stream"] = True
            try:
                with super().request(method, url, allow_redirects=False, **kwargs) as response:
                    # The SDK needs the acknowledgment only. Do not consume response bodies.
                    if not 200 <= response.status_code < 300:
                        raise RuntimeError("trace_http_failed")
                    return response
            except Exception:
                raise RuntimeError("trace_request_failed") from None

    options.pop("session", None)
    endpoint = next(iter(options["api_urls"])) + "/runs"
    session = TraceSession()
    session.trust_env = False
    try:
        return Client(retry_config=Retry(total=0), session=session, **options)
    except Exception:
        session.close()
        raise


def make_tracer(mode: str = "none", *, profile: TraceProfile = FRESHNESS, client_factory=None,
                environ: Mapping[str, str] | None = None) -> Tracer:
    try:
        if mode != "langsmith":
            return NullTracer()
        environment = os.environ if environ is None else environ
        key = environment.get("LANGSMITH_API_KEY", "").strip()
        if not key:
            return NullTracer()
        return LangSmithTracer(client_factory or _client_factory, profile=profile,
            api_key=key, api_urls={_ENDPOINT: key}, auto_batch_tracing=False,
            timeout_ms=1000, hide_inputs=True, hide_outputs=False, hide_metadata=True,
            omit_traced_runtime_info=True, tracing_mode="langsmith",
            tracing_sampling_rate=1.0, workspace_id="")
    except Exception as error:
        _send_failed(error)
        return NullTracer()


class CountingClient:
    def __init__(self, inner, tracer: CompletionCounter):
        self.inner, self.tracer = inner, tracer

    @property
    def model(self):
        return self.inner.model

    def complete(self, system: str, user: str) -> str:
        record_trace(self.tracer, self.tracer.count_call)
        return self.inner.complete(system, user)


def record_trace(tracer: CompletionCounter, record: Callable, *args) -> None:
    """Isolate a counter or error callback outside a workflow observation."""
    try:
        record(*args)
    except Exception as error:
        try:
            tracer.mark_broken(error)
        except Exception as mark_error:
            _LOG.debug("trace_observation_failed %s", type(mark_error).__name__)
            try:
                tracer.close(discard=True)
            except Exception as close_error:
                _LOG.debug("trace_observation_failed %s", type(close_error).__name__)
