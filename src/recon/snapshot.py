"""E10-02: immutable, content-free collection and observation boundaries."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from recon.access import FailClosedError
from recon.clock import aware
from recon.access import AccessPolicy, is_safe_ref
from typing import Iterable, Protocol
import logging

_LOG = logging.getLogger(__name__)


class CollectionFailed(FailClosedError):
    def __init__(self, code: str = 'collection_failed') -> None:
        self.code = code if code == 'access_denied' else 'collection_failed'
        super().__init__(self.code)


class ObservationAmbiguous(FailClosedError):
    code = 'observation_ambiguous'

    def __init__(self) -> None:
        super().__init__(self.code)


@dataclass(frozen=True)
class SourceOutcome:
    """One source result; excluded is policy-only, not a successful required source."""
    source: str
    status: Literal['ok', 'excluded', 'access_denied', 'collection_failed']
    observed_at: datetime
    count: int = 0
    code: str | None = None

    def __post_init__(self) -> None:
        if not is_safe_ref(self.source) or self.status not in {'ok', 'excluded', 'access_denied', 'collection_failed'}:
            raise ValueError('invalid source outcome')
        if type(self.count) is not int or self.count < 0 or (self.status != 'ok' and self.count != 0):
            raise ValueError('invalid source count')
        expected = None if self.status == 'ok' else ('policy_excluded' if self.status == 'excluded' else self.status)
        if self.code is not None and self.code != expected:
            raise ValueError('invalid source code')
        object.__setattr__(self, 'code', expected)
        object.__setattr__(self, 'observed_at', aware(self.observed_at))


@dataclass(frozen=True)
class CollectionReport:
    """Immutable source inventory for one exact execution cutoff."""
    as_of: datetime
    outcomes: tuple[SourceOutcome, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, 'as_of', aware(self.as_of))
        object.__setattr__(self, 'outcomes', tuple(self.outcomes))
        if any(not isinstance(item, SourceOutcome) for item in self.outcomes):
            raise ValueError('invalid collection report')

    def failures(self) -> tuple[SourceOutcome, ...]:
        return tuple(item for item in self.outcomes if item.status in {'access_denied', 'collection_failed'})

    def require_complete(self, expected_sources: Iterable[str]) -> None:
        expected = frozenset(expected_sources)
        by_source = {}
        for item in self.outcomes:
            if item.source in by_source or item.observed_at > self.as_of:
                raise CollectionFailed()
            by_source[item.source] = item
        if any(item.source in expected and item.status == 'access_denied' for item in self.outcomes):
            raise CollectionFailed('access_denied')
        for source in sorted(expected):
            item = by_source.get(source)
            if item is None or item.status == 'excluded':
                raise CollectionFailed()
        failures = [by_source[source] for source in sorted(expected)
                    if by_source[source].status in {'access_denied', 'collection_failed'}]
        if failures:
            raise CollectionFailed('access_denied' if any(item.status == 'access_denied' for item in failures) else 'collection_failed')


class ReportingCollector(Protocol):
    """The minimal boundary needed for complete collection validation."""
    def report(self, as_of: datetime) -> CollectionReport: ...


def expected_sources(policy: AccessPolicy) -> frozenset[str]:
    return frozenset(f'{channel}:{kind}' for channel, kind in policy.allowed)


def require_collection(collector: ReportingCollector, as_of: datetime, policy: AccessPolicy) -> CollectionReport:
    """No implicit success for a legacy collector or an omitted source."""
    try:
        report = collector.report(as_of)
        if not isinstance(report, CollectionReport) or report.as_of != aware(as_of):
            raise CollectionFailed()
        report.require_complete(expected_sources(policy))
        return report
    except CollectionFailed:
        raise
    except PermissionError as error:
        _LOG.debug('%s', type(error).__name__)
        raise CollectionFailed('access_denied') from None
    except Exception as error:
        _LOG.debug('%s', type(error).__name__)
        raise CollectionFailed() from None
