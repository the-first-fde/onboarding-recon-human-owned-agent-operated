"""Per-execution dependencies and working data, supplied as graph context."""
from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from datetime import datetime
from hashlib import sha256
from pathlib import Path

from recon.access import AccessPolicy
from recon.collectors import Collector, MockCollector, PolicyCollector
from recon.drafter import CachedClient, Drafter, DraftItem
from recon.freshness import SignalLink
from recon.knowledge import KnowledgeBase, KnowledgeDoc
from recon.models import Case, Event
from recon.output import ChangeProposal, ChangeSignal, Decision
from recon.tracing import CountingClient, NullTracer, RunObserver
from recon.workflow.state import WorkflowInput


SUPPORTED_SOURCE_COLLECTORS = frozenset({MockCollector})


@dataclass(frozen=True)
class WorkflowDeps:
    collector: Collector
    rules: dict
    rules_version: str
    kb: KnowledgeBase
    policy: AccessPolicy
    decisions: Mapping[str, Decision]
    llm_cache_dir: Path


@dataclass
class RunScope:
    as_of: datetime
    kb: KnowledgeBase
    rules: dict
    policy: AccessPolicy
    decisions: Mapping[str, Decision]
    collector: PolicyCollector
    llm_cache_dir: Path
    cases: tuple[Case, ...] = ()
    events: tuple[Event, ...] = ()
    requested_event: Event | None = None
    future_ref_returned: bool = False
    link: SignalLink | None = None
    signal: ChangeSignal | None = None
    template: KnowledgeDoc | None = None
    drafts: tuple[DraftItem, ...] = ()
    candidates: tuple[ChangeProposal, ...] = ()
    proposals: tuple[ChangeProposal, ...] = ()
    capture_draft_digest: bool = False
    draft_response_hashes: tuple[str, ...] = ()
    draft_rejections: tuple[tuple[int, str], ...] = ()
    draft_status: str | None = None
    observer: RunObserver = field(default_factory=NullTracer, repr=False, compare=False)


def evaluation_drafter(cache_dir: Path, observer: RunObserver | None = None) -> Drafter:
    if observer is None or isinstance(observer, NullTracer):
        return Drafter(CachedClient(None, cache_dir))
    client = CachedClient(None, cache_dir, cache_observer=observer.count_cache)
    return Drafter(CountingClient(client, observer))


class _DigestCachedClient(CachedClient):
    def __init__(self, scope: RunScope):
        callback = None if isinstance(scope.observer, NullTracer) else scope.observer.count_cache
        super().__init__(None, scope.llm_cache_dir, cache_observer=callback)
        self._scope = scope

    def complete(self, system: str, user: str) -> str:
        response = super().complete(system, user)
        self._scope.draft_response_hashes += (sha256(response.encode("utf-8")).hexdigest(),)
        return response


def digest_drafter(scope: RunScope) -> Drafter:
    client = _DigestCachedClient(scope)
    if isinstance(scope.observer, NullTracer):
        return Drafter(client)
    return Drafter(CountingClient(client, scope.observer))


class CollectorUnsupported(Exception):
    """A policy collector cannot be given a fresh report cache safely."""


def _collector_for_run(collector: Collector, policy: AccessPolicy) -> PolicyCollector:
    # Keep existing policy layers but give each layer a fresh reporting cache.
    if isinstance(collector, PolicyCollector):
        if type(collector) is not PolicyCollector:
            raise CollectorUnsupported
        collector = _collector_for_run(collector.inner, collector.policy)
    return PolicyCollector(collector, policy)


def open_scope(request: WorkflowInput, deps: WorkflowDeps) -> RunScope:
    collector = deps.collector
    visited = set()
    while type(collector) is PolicyCollector:
        if id(collector) in visited:
            raise CollectorUnsupported
        visited.add(id(collector))
        collector = collector.inner
    if type(collector) not in SUPPORTED_SOURCE_COLLECTORS:
        raise CollectorUnsupported
    return RunScope(
        as_of=request.as_of,
        kb=deps.kb.observable(request.as_of),
        rules=deepcopy(deps.rules),
        policy=deps.policy,
        decisions={key: decision.model_copy(deep=True) for key, decision in deps.decisions.items()},
        collector=_collector_for_run(deps.collector, deps.policy),
        llm_cache_dir=deps.llm_cache_dir,
    )
