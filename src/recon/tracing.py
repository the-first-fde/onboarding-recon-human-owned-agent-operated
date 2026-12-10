"""Explicit metadata-only observation. No decorators or automatic child tracing."""
from __future__ import annotations

from collections.abc import Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
import logging
import os
from time import perf_counter
from typing import ContextManager, Protocol
from uuid import uuid4

from recon.access import KNOWLEDGE_POLICY_DEFAULT, POLICY_CODES

_LOG = logging.getLogger(__name__)
PROJECT_NAME = 'e825'
STEPS = frozenset({'run', 'freshness'})
ERRORS = frozenset({'invalid_path', 'invalid_snapshot', 'version_conflict',
                    'effective_order', 'invalid_previous', 'stale_snapshot',
                    'draft_incomplete', 'engine_failed', 'run_exists', 'write_failed',
                    'policy_changed', 'policy_unverified'})


class Tracer(Protocol):
    def span(self, step: str) -> ContextManager: ...
    def count_call(self) -> None: ...
    def count_api_request(self) -> None: ...
    def fail(self, code: str) -> None: ...
    def close(self) -> None: ...


class NullTracer:
    @contextmanager
    def span(self, step: str):
        yield

    def count_call(self) -> None:
        pass

    def count_api_request(self) -> None:
        pass

    def fail(self, code: str) -> None:
        pass

    def close(self) -> None:
        pass


def _send_failed(error: Exception) -> None:
    _LOG.debug('trace_send_failed %s', type(error).__name__)


@dataclass
class _Span:
    step: str
    id: str
    parent: str | None
    start: float
    calls: int
    anthropic_requests: int
    started_at: datetime
    dotted_order: str
    error_code: str | None = None


class LangSmithTracer:
    def __init__(self, client_factory, **client_options):
        self.client = client_factory(**client_options)
        self.calls = 0
        self.anthropic_requests = 0
        self.root = self._new_span('run', None)
        self.stack = [self.root]
        self.records: list[dict] = []
        self.closed = False
        self.send_failed = False

    def _new_span(self, step: str, parent: _Span | None) -> _Span:
        run_id = str(uuid4())
        started_at = datetime.now(timezone.utc)
        order = started_at.strftime('%Y%m%dT%H%M%S%fZ') + run_id
        if parent is not None:
            order = parent.dotted_order + '.' + order
        return _Span(step, run_id, parent.id if parent else None, perf_counter(),
                     self.calls, self.anthropic_requests, started_at, order)

    def count_call(self) -> None:
        self.calls += 1

    def count_api_request(self) -> None:
        self.anthropic_requests += 1

    def fail(self, code: str) -> None:
        if code in ERRORS or code in POLICY_CODES or code == KNOWLEDGE_POLICY_DEFAULT:
            for span in self.stack:
                span.error_code = code

    def _record(self, span: _Span) -> None:
        outputs = {'elapsed_ms': max(0, round((perf_counter() - span.start) * 1000)),
                   'calls': self.calls - span.calls,
                   'completion_attempts': self.calls - span.calls,
                   'anthropic_requests': self.anthropic_requests - span.anthropic_requests}
        if span.error_code is not None:
            outputs['error_code'] = span.error_code
        self.records.append(dict(id=span.id, name=span.step, run_type='chain', inputs={},
                                 outputs=outputs, parent_run_id=span.parent,
                                 trace_id=self.root.id, project_name=PROJECT_NAME,
                                 start_time=span.started_at, end_time=datetime.now(timezone.utc),
                                 dotted_order=span.dotted_order, error=span.error_code))

    @contextmanager
    def span(self, step: str):
        if step not in STEPS or self.closed:
            yield
            return
        span = self._new_span(step, self.stack[-1])
        self.stack.append(span)
        try:
            yield
        finally:
            self.stack.pop()
            self._record(span)

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        self._record(self.root)
        try:
            # Parent first; all runs are finalized, with empty inputs.
            for record in reversed(self.records):
                self.client.create_run(**record)
        except Exception as error:
            self.send_failed = True
            _send_failed(error)
        finally:
            try:
                self.client.close()
            except Exception as error:
                self.send_failed = True
                _send_failed(error)


def _client_factory(**options):
    # Optional dependency, imported only after explicit opt-in and a key.
    from langsmith import Client
    from urllib3.util.retry import Retry
    return Client(retry_config=Retry(total=0), **options)


def make_tracer(mode: str = 'none', *, client_factory=None,
                environ: Mapping[str, str] | None = None) -> Tracer:
    try:
        if mode != 'langsmith':
            return NullTracer()
        environment = os.environ if environ is None else environ
        key = environment.get('LANGSMITH_API_KEY', '').strip()
        if not key:
            return NullTracer()
        # Explicit destination prevents environment-driven multi-destination sends.
        url = 'https://api.smith.langchain.com'
        return LangSmithTracer(client_factory or _client_factory,
            api_key=key, api_urls={url: key}, auto_batch_tracing=False,
            timeout_ms=1000, hide_inputs=True, hide_outputs=False, hide_metadata=True,
            omit_traced_runtime_info=True, tracing_mode='langsmith',
            tracing_sampling_rate=1.0, workspace_id='')
    except Exception as error:
        _send_failed(error)
        return NullTracer()


class CountingClient:
    def __init__(self, inner, tracer: Tracer):
        self.inner, self.tracer = inner, tracer

    @property
    def model(self):
        return self.inner.model

    def complete(self, system: str, user: str) -> str:
        self.tracer.count_call()
        return self.inner.complete(system, user)
