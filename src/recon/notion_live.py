"""E8-21: Notion 관측을 접어 기존 최신화 엔진에 전달한다."""
from __future__ import annotations

import hashlib
import json
import logging
import re
import shutil
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path

from recon.access import AccessPolicy, default_access_policy
from recon.collectors import Collector, PolicyCollector, is_collectable
from recon.snapshot import CollectionFailed, ObservationAmbiguous, require_collection
from recon.drafter import Drafter
from recon.freshness import detect_signals, unlinked_knowledge
from recon.judge import KST
from recon.knowledge import KnowledgeBase, KnowledgeDoc, KnowledgePolicyError, with_capture, _check_versions, load_knowledge
from recon.notion_normalize import DOC_ID, NotionReadError, checked_path
from recon.output import Decision, FreshnessFile, freshness_path, read_freshness, write_json
from recon.proposals import TARGET_DOCS, build_freshness
from recon.reflection import load_decisions

_LOG = logging.getLogger(__name__)
NOTION_PREFIX = 'notion · '
_POLICY_STATE = '_policy.json'


class LiveRunError(ValueError):
    """외부 본문과 경로를 담지 않는 실행 오류."""

    def __init__(self, code: str, doc_id: str | None = None) -> None:
        _LOG.debug('%s', type(self).__name__)
        self.code = code
        self.doc_id = doc_id if isinstance(doc_id, str) and DOC_ID.fullmatch(doc_id) else None
        super().__init__(f'{self.doc_id}: {code}' if self.doc_id else code)


@dataclass(frozen=True)
class Observation:
    folder: Path
    observed_at: datetime
    docs: tuple[KnowledgeDoc, ...]


def _path(path: Path) -> Path:
    try:
        return checked_path(path)
    except NotionReadError as error:
        _LOG.debug('%s', type(error).__name__)
        raise LiveRunError('invalid_path') from None


def _tree(root: Path) -> None:
    """읽기 전 모든 자식의 링크 및 저장소 밖 경로를 거부한다."""
    for child in root.iterdir():
        child = _path(child)
        if child.is_dir():
            _tree(child)


def load_observations(root: Path) -> tuple[Observation, ...]:
    root = _path(root)
    try:
        observations = []
        for folder in sorted(root.iterdir()):
            if folder.name.startswith('.'):
                continue
            folder = _path(folder)
            if not folder.is_dir():
                continue
            _tree(folder)
            manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
            documents = manifest['documents']
            if not isinstance(documents, dict) or not documents:
                raise ValueError
            times = []
            for metadata in documents.values():
                observed_at = datetime.fromisoformat(metadata['observed_at'])
                if observed_at.tzinfo is None or observed_at.utcoffset() is None:
                    raise ValueError
                times.append(observed_at.astimezone(KST))
            kb = load_knowledge(folder, observation_times={
                key: datetime.fromisoformat(value['observed_at'])
                for key, value in documents.items()})
            docs = tuple(with_capture(doc, datetime.fromisoformat(documents[doc.id]['observed_at']), 'manifest') for doc in kb.docs)
            if {doc.id for doc in kb.docs} != set(documents) or len(kb.docs) != len(documents):
                raise ValueError
            observations.append(Observation(folder, max(times), docs))
        if not observations:
            raise ValueError
        return tuple(sorted(observations, key=lambda o: (o.observed_at, o.folder.name)))
    except LiveRunError:
        raise
    except KnowledgePolicyError:
        raise
    except Exception as error:
        _LOG.debug('%s', type(error).__name__)
        raise LiveRunError('invalid_snapshot') from None


def fold(observations: tuple[Observation, ...]) -> KnowledgeBase:
    # 비교에는 원본을 사용한다. 접기로 닫은 effective_to는 관측된 변경이 아니다.
    originals: dict[tuple[str, str], KnowledgeDoc] = {}
    latest: dict[str, tuple[str, str]] = {}
    folded: dict[tuple[str, str], KnowledgeDoc] = {}
    for doc in sorted((doc for observation in observations for doc in observation.docs),
                      key=lambda doc: (doc.observed_at, doc.id, doc.version, doc.path.as_posix())):
        key = (doc.id, doc.version)
        if key in originals:
            if doc.model_dump(exclude={'path', 'observed_at'}) != originals[key].model_dump(exclude={'path', 'observed_at'}):
                raise LiveRunError('version_conflict', doc.id)
            continue
        previous_key = latest.get(doc.id)
        if previous_key is not None:
            previous = folded[previous_key]
            if doc.effective_from <= previous.effective_from:
                raise LiveRunError('effective_order', doc.id)
            folded[previous_key] = previous.model_copy(update={'effective_to': doc.effective_from})
        originals[key] = doc
        folded[key] = doc
        latest[doc.id] = key
    docs = tuple(sorted(folded.values(), key=lambda d: (d.id, d.effective_from)))
    try:
        _check_versions(docs)
    except ValueError as error:
        _LOG.debug('%s', type(error).__name__)
        raise LiveRunError('effective_order') from None
    return KnowledgeBase(docs)


def _policy_fingerprint(policy: AccessPolicy) -> str:
    normalized = json.dumps(sorted(policy.allowed), ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def write_policy_state(folder: Path, policy: AccessPolicy) -> None:
    """Write the normalized policy fingerprint inside a checked run folder."""
    state_path = _path(folder / _POLICY_STATE)
    state_path.write_text(json.dumps({"policy_sha256": _policy_fingerprint(policy)}) + "\n",
                          encoding="utf-8", newline="\n")


def _verify_policy(folder: Path, policy: AccessPolicy) -> None:
    try:
        path = _path(folder / _POLICY_STATE)
        state = json.loads(path.read_text(encoding="utf-8"))
        if (not isinstance(state, dict) or set(state) != {"policy_sha256"}
                or not isinstance(state["policy_sha256"], str)
                or not re.fullmatch(r"[0-9a-f]{64}", state["policy_sha256"])):
            raise ValueError
    except Exception as error:
        _LOG.debug('%s', type(error).__name__)
        raise LiveRunError("policy_unverified") from None
    if state["policy_sha256"] != _policy_fingerprint(policy):
        raise LiveRunError("policy_changed")


def latest_run(runs_root: Path, *, policy: AccessPolicy) -> FreshnessFile | None:
    runs_root = _path(runs_root)
    try:
        if not runs_root.exists():
            return None
        folders = []
        for folder in sorted(runs_root.iterdir()):
            if not re.fullmatch(r'\d{8}T\d{6}', folder.name):
                continue
            folder = _path(folder)
            if folder.is_dir():
                folders.append(folder)
        if not folders:
            return None
        folder = folders[-1]
        _verify_policy(folder, policy)
        _tree(folder)
        paths = list(folder.glob('*/freshness.json'))
        if len(paths) != 1:
            raise ValueError
        result = read_freshness(_path(paths[0]))
        if result.as_of.tzinfo is None or result.as_of.utcoffset() is None:
            raise ValueError
        return result
    except LiveRunError:
        raise
    except Exception as error:
        _LOG.debug('%s', type(error).__name__)
        raise LiveRunError('invalid_previous') from None


def _unlinked_attempts(collector: Collector, kb: KnowledgeBase, as_of: datetime,
                       prev: FreshnessFile | None, last_run: date | None, *,
                       policy: AccessPolicy | None = None) -> set[tuple[str, str]]:
    """엔진과 같은 이벤트·기간·기시도 필터로 비신호 초안 시도 대상을 구한다."""
    policy = default_access_policy() if policy is None else policy
    events = {}
    for case in collector.cases(as_of):
        for event in collector.events(case, datetime.min.replace(tzinfo=KST), as_of):
            if is_collectable(event, policy):
                events.setdefault(event.ref, event)
    links = detect_signals(tuple(events.values()), kb, as_of)
    attempted = {(link.knowledge.id, link.knowledge.version)
                 for link in links if link.knowledge is not None}
    if prev is not None:
        attempted.update((s.knowledge.doc_id, s.knowledge.version)
                         for s in prev.signals if s.knowledge is not None)
        attempted.update((p.source.doc_id, p.source.version) for p in prev.proposals)
    previous_day = prev.as_of.astimezone(KST).date() if prev else last_run
    since = min(previous_day + timedelta(days=1), as_of.date()) if previous_day is not None else as_of.date()
    return {(doc.id, doc.version) for doc in unlinked_knowledge(kb, links, as_of, since=since)
            if doc.id not in TARGET_DOCS and (doc.id, doc.version) not in attempted}


def _completed_sources(expected: set[tuple[str, str]], result: FreshnessFile | None,
                       prev: FreshnessFile | None, drafter: Drafter | None,
                       attempt_mark: int) -> set[tuple[str, str]]:
    sources = {(p.source.doc_id, p.source.version) for p in result.proposals} if result else set()
    if prev is not None:
        sources.update((signal.knowledge.doc_id, signal.knowledge.version)
                       for signal in prev.signals
                       if signal.judgement == '확정' and signal.knowledge is not None)
    if drafter is not None:
        for doc_id, version in expected:
            status = drafter.attempt_status(doc_id, version, attempt_mark)
            if status in ('empty', 'rejected_only'):
                sources.add((doc_id, version))
                if status == 'rejected_only':
                    _LOG.warning('draft_rejected_only source=%s@%s', doc_id, version)
    return sources


def run_live(snapshots_root: Path, runs_root: Path, collector: Collector, rules: dict,
             drafter: Drafter | None, decisions: Path | Mapping[str, Decision], *,
             rules_version: str) -> Path | None:
    """결과를 원자적으로 확정한다. 결과 파일이 없으면 빈 응답도 재시도된다."""
    policy = default_access_policy()
    snapshots_root, runs_root = _path(snapshots_root), _path(runs_root)
    observations = load_observations(snapshots_root)
    kb = fold(observations)
    as_of = observations[-1].observed_at
    prev = latest_run(runs_root, policy=policy)
    if prev is not None and as_of < prev.as_of:
        raise LiveRunError('stale_snapshot')
    try:
        collector = PolicyCollector(collector, policy)
        require_collection(collector, as_of, policy)
        if prev is not None:
            last_run = prev.as_of.astimezone(KST).date()
        else:
            earliest = min((doc.effective_from for doc in kb.docs if doc.id not in TARGET_DOCS),
                           default=None)
            last_run = earliest - timedelta(days=1) if earliest is not None else None
        expected = _unlinked_attempts(collector, kb, as_of, prev, last_run, policy=policy)
        selected = load_decisions(decisions, as_of) if isinstance(decisions, Path) else {
            key: decision for key, decision in decisions.items() if decision.at <= as_of
        }
        attempt_mark = drafter.attempt_mark() if drafter is not None else 0
        result = build_freshness(collector, rules, kb, as_of, prev=prev, drafter=drafter,
                                 runner='pipeline', rules_version=rules_version,
                                 decisions=selected, last_run=last_run, policy=policy)
        if result is not None:
            expected.update((signal.knowledge.doc_id, signal.knowledge.version)
                            for signal in result.signals
                            if signal.judgement == '확정' and signal.knowledge is not None)
        sources = _completed_sources(expected, result, prev, drafter, attempt_mark)
        missing = sorted(expected - sources)
        if missing:
            raise LiveRunError('draft_incomplete', missing[0][0])
        if result is None:
            return None
        result = FreshnessFile.model_validate(result.model_dump() | {
            'knowledge_version': f'{NOTION_PREFIX}{result.knowledge_version}'})
    except LiveRunError:
        raise
    except (CollectionFailed, ObservationAmbiguous) as error:
        raise LiveRunError(error.code) from None
    except KnowledgePolicyError:
        raise
    except Exception as error:
        _LOG.debug('%s', type(error).__name__)
        raise LiveRunError('engine_failed') from None
    destination = _path(runs_root / as_of.strftime('%Y%m%dT%H%M%S'))
    target = _path(freshness_path(as_of.date(), destination))
    temp = None
    try:
        if destination.exists():
            _verify_policy(destination, policy)
            _tree(destination)
            if read_freshness(target) == result:
                return target
            raise LiveRunError('run_exists')
        runs_root.mkdir(parents=True, exist_ok=True)
        temp = Path(tempfile.mkdtemp(prefix='.notion-run-', dir=runs_root))
        write_json(result, freshness_path(as_of.date(), temp))
        write_policy_state(temp, policy)
        temp.rename(destination)
        return target
    except LiveRunError:
        raise
    except Exception as error:
        _LOG.debug('%s', type(error).__name__)
        raise LiveRunError('write_failed') from None
    finally:
        if temp is not None and temp.exists():
            shutil.rmtree(temp)
