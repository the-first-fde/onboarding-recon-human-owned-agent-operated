"""E8-31: local, cache-only engine adapter. No network or result-file writes."""
from __future__ import annotations

import os
import json
import stat
import sys
from copy import deepcopy
import re
from dataclasses import replace
from datetime import date, datetime, time, timedelta
from pathlib import Path
from threading import Lock, RLock, Thread

import yaml

from eval import baseline
from eval.replay import CachedMapClient, DEFAULT_FROM, DEFAULT_TO, days
from recon import pipeline
from recon.access import FailClosedError
from recon.collectors import MockCollector
from recon.drafter import CachedClient, DRAFT_MODEL, Drafter
from recon.judge import KST
from recon.knowledge import KnowledgeBase, load_knowledge
from recon.mapper import Mapper
from recon.notion_live import NOTION_PREFIX, Observation, fold
from recon.output import FreshnessFile, StatusFile
from recon.proposals import build_freshness, knowledge_version
from recon.reflection import DEFAULT_DECISIONS, load_decisions

ROOT = Path(__file__).resolve().parents[2]
INPUT_FOLDERS = ('mock_notion', 'mock_normal_notion')
RUNNERS = {name: (name, INPUT_FOLDERS) for name in ('pipeline', 'baseline')}


class ApiError(Exception):
    """Only server-owned, short reasons may cross the HTTP boundary."""

    def __init__(self, status_code: int, detail: str):
        self.status_code, self.detail = status_code, detail
        super().__init__(detail)


class DecisionConflictError(ApiError):
    """Conflicting decision values; metadata differences keep the first record."""

    def __init__(self):
        super().__init__(500, '사람 결정 충돌')


def parse_day(value: str | date | None) -> date | None:
    if value is None or type(value) is date:
        return value
    if not isinstance(value, str) or not re.fullmatch(r'[0-9]{4}-[0-9]{2}-[0-9]{2}', value):
        raise ApiError(400, '날짜 형식 오류')
    try:
        return date.fromisoformat(value)
    except ValueError:
        raise ApiError(400, '날짜 형식 오류') from None


def log_failure(error: Exception, runner: str, stage: str) -> None:
    name = runner if runner in RUNNERS else 'unknown'
    if isinstance(error, FailClosedError):
        print(f'api_failure code={error.code} runner={name} stage={stage}', file=sys.stderr)
    else:
        print(f'api_failure type={type(error).__name__} runner={name} stage={stage}', file=sys.stderr)


def is_junction(path: Path) -> bool:
    """Public, cross-platform reparse-point check (including Python 3.11)."""
    if hasattr(path, 'is_junction'):
        return path.is_junction()
    try:
        metadata = os.lstat(path)
    except FileNotFoundError:
        return False
    return getattr(metadata, 'st_reparse_tag', None) == getattr(stat, 'IO_REPARSE_TAG_MOUNT_POINT', 0xA0000003)


def _safe_path(path: Path, allowed: Path) -> None:
    path, allowed = path.absolute(), allowed.absolute()
    if not path.is_relative_to(allowed):
        raise ApiError(503, '입력 경로 확인 필요')
    for part in (path, *path.parents):
        if part.is_symlink() or is_junction(part):
            raise ApiError(503, '입력 경로 확인 필요')
        if part == allowed:
            break
    if not path.resolve().is_relative_to(allowed.resolve()):
        raise ApiError(503, '입력 경로 확인 필요')


def _safe_tree(path: Path, allowed: Path) -> None:
    """Full validation only before loading input, never on a listing cache hit."""
    _safe_path(path, allowed)
    if path.is_dir():
        for child in path.iterdir():
            _safe_tree(child, allowed)


def _directory_signature(path: Path, allowed: Path, *, snapshots=False):
    """Cheap directory metadata, file counts and immediate snapshot file stats."""
    _safe_path(path, allowed)
    if not path.is_dir():
        return None
    entries = sorted(path.iterdir())
    result = [path.stat().st_mtime_ns, len(entries)]
    for entry in entries:
        _safe_path(entry, allowed)
        info = entry.stat()
        row = [entry.name, info.st_mtime_ns, info.st_size]
        if snapshots and entry.is_dir() and not entry.name.startswith('.'):
            files = sorted(entry.iterdir())
            row.append(len(files))
            for file in files:
                _safe_path(file, allowed)
                metadata = file.stat()
                row.append((file.name, metadata.st_mtime_ns, metadata.st_size))
        result.append(tuple(row))
    return tuple(result)


class _MapperCache(CachedMapClient):
    def __post_init__(self):
        # The API validates the operator-configured root before construction.
        # Preserve the existing response format without its checkout-name restriction.
        if self.inner is not None:
            raise ValueError('read_only_cache_required')


class _ResponseCache(CachedClient):
    def __init__(self, path: Path):
        self.inner, self.cache_dir = None, path
        self.model = os.environ.get('RECON_DRAFT_MODEL', DRAFT_MODEL)


class _DraftCache:
    def __init__(self, path: Path):
        self.cache = _ResponseCache(path)
        self.model = self.cache.model
        self.misses = 0

    def complete(self, system: str, user: str) -> str:
        try:
            return self.cache.complete(system, user)
        except LookupError:
            self.misses += 1
            raise


class _CombinedCollector:
    """Route each case to its source collector; do not combine event streams."""

    def __init__(self, collectors):
        self.collectors = tuple(collectors)

    def _sources(self, as_of):
        sources = {}
        cases = []
        for collector in self.collectors:
            for case in collector.cases(as_of):
                if case.case_id in sources:
                    raise ApiError(500, '입사자 중복')
                sources[case.case_id] = collector
                cases.append(case)
        return cases, sources

    def cases(self, as_of):
        return self._sources(as_of)[0]

    def events(self, case, since, until):
        return self._sources(until)[1][case.case_id].events(case, since, until)

    def checklist_state(self, case, as_of):
        return self._sources(as_of)[1][case.case_id].checklist_state(case, as_of)


class ApiEngine:
    def __init__(self, *, root: Path = ROOT, data_root: Path | None = None, out_root: Path | None = None):
        # Paths are server configuration only, never request parameters.
        self.root = Path(root)
        self.data_root = Path(data_root if data_root is not None else os.environ.get('RECON_DATA_ROOT', self.root / 'data'))
        self.out_root = Path(out_root if out_root is not None else os.environ.get('RECON_OUT_ROOT', self.root / 'out'))
        self._locks = {name: RLock() for name in RUNNERS}
        self._status: dict[str, dict[date, StatusFile]] = {}
        self._members = {}
        self._live: dict[str, dict[datetime, FreshnessFile | None]] = {}
        self._clients = {}
        self._versions = {}
        empty = {'rules_version': None, 'knowledge_version': None}
        self._metadata = dict(empty), dict(empty)
        self._metadata_signature = None
        self._metadata_lock = Lock()
        self._metadata_thread = None
        self._listing_lock = RLock()
        self._snapshot_cache = None
        self._runners_cache = None
        self._knowledge_by_runner = {}
        self._live_sources = {}

    def _runner(self, runner: str) -> None:
        if runner not in RUNNERS:
            raise ApiError(400, '알 수 없는 판정기')

    def _day(self, runner: str, day, *, live: bool = False) -> date | None:
        self._runner(runner)
        day = parse_day(day)
        if live:
            return day
        day = DEFAULT_TO if day is None else day
        if not DEFAULT_FROM <= day <= DEFAULT_TO:
            raise ApiError(400, '판정 기간 밖의 날짜')
        return day

    def clients(self, runner: str, folder: str | None = None):
        self._runner(runner)
        key = (runner, folder) if folder is not None else runner
        with self._locks[runner]:
            if key not in self._clients:
                path = self.data_root / 'mock' / 'llm_cache'
                _safe_tree(path, self.data_root)
                client = _MapperCache(None, path, os.environ.get('RECON_LLM_MODEL', 'claude-haiku-5-5'))
                mapper = Mapper(client, KnowledgeBase(()), ())  # knowledge assigned per run below
                self._clients[key] = mapper, Drafter(_DraftCache(path))
            return self._clients[key]

    def _inputs(self, runner: str, folder: str | None = None):
        self._runner(runner)
        if folder is None:
            collectors = [self._inputs(runner, name)[0] for name in RUNNERS[runner][1]]
            return _CombinedCollector(collectors), self._rules()
        mock = self.data_root / folder
        _safe_tree(mock, self.data_root)
        if not all((mock / name).is_file() for name in
                   ('cases.json', 'events.jsonl', 'distractors.jsonl', 'checklist.jsonl')):
            raise ApiError(503, '새로고침 · 입력 생성 명령 필요')
        return MockCollector(mock), self._rules()

    def _rules(self):
        path = self.root / 'rules' / 'evidence_rules.yaml'
        _safe_tree(path, self.root)
        if not path.is_file():
            raise ApiError(503, '새로고침 · 입력 생성 명령 필요')
        return yaml.safe_load(path.read_text(encoding='utf-8'))

    def _knowledge(self):
        path = self.data_root / 'knowledge'
        _safe_tree(path, self.data_root)
        if not path.is_dir():
            raise ApiError(503, '새로고침 · 입력 생성 명령 필요')
        kb = load_knowledge(path)
        if not kb.docs:
            raise ApiError(503, '새로고침 · 입력 생성 명령 필요')
        return kb

    def _decisions(self, runner: str, as_of: datetime):
        combined = {}
        for folder in RUNNERS[runner][1]:
            path = self.data_root / folder / DEFAULT_DECISIONS.name
            _safe_tree(path, self.data_root)
            for proposal_id, decision in load_decisions(path, as_of).items():
                if proposal_id in combined:
                    if combined[proposal_id].decision != decision.decision:
                        raise DecisionConflictError()
                    continue
                combined[proposal_id] = decision
        return combined

    def _compute(self, runner: str, folder: str) -> None:
        collector, rules = self._inputs(runner, folder)
        kb = self._knowledge() if runner != 'baseline' or (self.data_root / 'knowledge').exists() else None
        mapper, drafter = self.clients(runner, folder)
        mapper = replace(mapper, kb=kb, client=replace(mapper.client))
        self._clients[runner, folder] = mapper, drafter
        statuses = {}
        prev, memo = None, {}
        for day in days(DEFAULT_FROM, DEFAULT_TO):
            as_of = datetime.combine(day, time(18), tzinfo=KST)
            if RUNNERS[runner][0] == 'baseline':
                current = baseline.run(collector, rules, as_of, prev=prev)
            else:
                current = pipeline.run(collector, rules, as_of, prev=prev, mapper=mapper,
                                       knowledge=kb, memo=memo)
            statuses[day], prev = current, current
        self._members[runner, folder] = statuses
        self._knowledge_by_runner[runner] = kb

    def _member_status(self, runner, folder, day):
        # The runner lock serializes all its member caches. It is reentrant for
        # status() and clients(); folders are visited in the fixed input order.
        with self._locks[runner]:
            if (runner, folder) not in self._members:
                self._compute(runner, folder)
            if day not in self._members[runner, folder]:
                raise ApiError(503, '새로고침 · 입력 생성 명령 필요')
            return self._members[runner, folder][day]

    def _record_version(self, runner: str, kind: str, doc, kb=None):
        version = {'rules_version': doc.rules_version, 'as_of': doc.as_of.isoformat(),
                   'knowledge_version': (doc.knowledge_version if kind == 'freshness'
                                         else knowledge_version(kb, doc.as_of.date()) if kb else None)}
        self._versions[runner] = dict(self._versions.get(runner, {}), **{kind: version})

    def status(self, runner: str = 'pipeline', day=None) -> StatusFile:
        try:
            day = self._day(runner, day)
            with self._locks[runner]:
                result = self._group_status(runner, day)
                self._record_version(runner, 'status', result, self._knowledge_by_runner.get(runner))
                return result.model_copy(deep=True)
        except ApiError as error:
            log_failure(error, runner, 'status')
            raise
        except Exception as error:
            log_failure(error, runner, 'status')
            raise ApiError(500, '판정 실패') from None

    def _group_status(self, runner: str, day: date) -> StatusFile:
        cached = self._status.get(runner, {})
        if day not in cached:
            documents = [self._member_status(runner, folder, day) for folder in RUNNERS[runner][1]]
            first = documents[0]
            if any(doc.as_of != first.as_of or doc.rules_version != first.rules_version
                   for doc in documents[1:]):
                raise ApiError(500, '판정 결과 기준 불일치')
            cases = [case for doc in documents for case in doc.cases]
            ids = [case.case_id for case in cases]
            if len(ids) != len(set(ids)):
                raise ApiError(500, '입사자 중복')
            cached[day] = first.model_copy(update={'cases': cases}, deep=True)
            self._status[runner] = cached
        return cached[day]

    def _snapshots_path(self):
        return self.out_root / 'notion' / 'snapshots'

    def _load_observations(self, path: Path):
        # Existing load_observations is bound to its module's checkout OUT_ROOT.
        # Validate and assemble the same public Observation model for server roots.
        _safe_tree(path, self.out_root)
        observations = []
        for folder in sorted(path.iterdir()):
            if not folder.is_dir() or folder.name.startswith('.'):
                continue
            manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
            documents = manifest['documents']
            if not isinstance(documents, dict) or not documents:
                raise ValueError('invalid_snapshot')
            times = [datetime.fromisoformat(item['observed_at']) for item in documents.values()]
            if any(t.tzinfo is None or t.utcoffset() is None for t in times):
                raise ValueError('invalid_snapshot')
            kb = load_knowledge(folder)
            if not kb.docs or {doc.id for doc in kb.docs} != set(documents):
                raise ValueError('invalid_snapshot')
            observations.append(Observation(folder, max(t.astimezone(KST) for t in times), kb.docs))
        if not observations:
            raise ApiError(503, '새로고침 · 입력 생성 명령 필요')
        return tuple(sorted(observations, key=lambda o: (o.observed_at, o.folder.name)))

    def _invalidate_live(self):
        # Called under the listing lock. In-flight readers own their observation
        # tuple; the source-identity check below protects their next request.
        for name in RUNNERS:
            self._live.pop(name, None)
            self._live_sources.pop(name, None)

    def _observations(self):
        with self._listing_lock:
            path = self._snapshots_path()
            signature = _directory_signature(path, self.out_root, snapshots=True)
            if signature is None:
                if self._snapshot_cache is not None:
                    self._invalidate_live()
                    self._snapshot_cache = None
                raise ApiError(503, '새로고침 · 입력 생성 명령 필요')
            if self._snapshot_cache is None or self._snapshot_cache[0] != signature:
                self._invalidate_live()
                self._snapshot_cache = None
                observations = self._load_observations(path)
                self._snapshot_cache = signature, observations
            return self._snapshot_cache[1]

    def _live_freshness(self, runner: str, day: date | None):
        observations = self._observations()
        # A metadata refresh may invalidate a running request's local cache.
        # Remember its immutable observation tuple so the next request cannot
        # reuse results from an earlier snapshot generation.
        if self._live_sources.get(runner) is not observations:
            self._live[runner] = {}
            self._live_sources[runner] = observations
        selected = tuple(sorted((o for o in observations if day is None or o.observed_at.date() <= day),
                                key=lambda o: (o.observed_at, o.folder.name)))
        if not selected:
            raise ApiError(404, '해당 날짜까지 관측된 스냅샷 없음')
        target = max(selected, key=lambda o: o.observed_at).observed_at
        decisions = {o.observed_at: self._decisions(runner, o.observed_at) for o in selected}
        cached = self._live.setdefault(runner, {})
        if target not in cached:
            collector, rules = self._inputs(runner)
            _, drafter = self.clients(runner)
            prev, last_run, pending = None, None, {}
            for index, observation in enumerate(selected):
                as_of = observation.observed_at
                if as_of in cached:
                    prev, last_run = cached[as_of], as_of.date()
                    continue
                kb = fold(selected[:index + 1])
                if last_run is None:
                    earliest = min((d.effective_from for d in kb.docs
                                    if d.id not in ('onboarding-checklist', 'onboarding-page-template')), default=None)
                    last_run = earliest - timedelta(days=1) if earliest else None
                prev = build_freshness(
                    collector, rules, kb, as_of, prev=prev, drafter=drafter, last_run=last_run,
                    decisions=decisions[as_of], runner=RUNNERS[runner][0],
                    rules_version=baseline.rules_version(rules))
                if prev is not None:
                    prev = FreshnessFile.model_validate(prev.model_dump() | {
                        'knowledge_version': NOTION_PREFIX + prev.knowledge_version.removeprefix(NOTION_PREFIX)})
                last_run = as_of.date()
                pending[as_of] = prev
            cached.update(pending)
        return cached[target]

    def freshness(self, runner: str = 'pipeline', day=None) -> FreshnessFile:
        try:
            day = self._day(runner, day, live=True)
            with self._locks[runner]:
                try:
                    result = self._live_freshness(runner, day)
                except DecisionConflictError:
                    self._live.pop(runner, None)
                    raise
                if result is None:
                    raise ApiError(404, '최신화 결과 없음')
                self._record_version(runner, 'freshness', result)
                return result.model_copy(deep=True)
        except ApiError as error:
            log_failure(error, runner, 'freshness')
            raise
        except Exception as error:
            log_failure(error, runner, 'freshness')
            raise ApiError(500, '판정 실패') from None

    def _list_runners(self) -> list[dict]:
        snapshots = []
        observed_at = None
        try:
            observations = self._observations()
            snapshots = sorted({o.observed_at.date().isoformat() for o in observations})
            observed_at = max(observations, key=lambda o: o.observed_at).observed_at.isoformat()
        except Exception as error:
            log_failure(error, 'pipeline', 'snapshots')
        folders = {}
        for folder in INPUT_FOLDERS:
            try:
                path = self.data_root / folder
                _safe_tree(path, self.data_root)
                available = all((path / n).is_file() for n in
                                ('cases.json', 'events.jsonl', 'distractors.jsonl', 'checklist.jsonl'))
            except Exception as error:
                log_failure(error, 'pipeline', 'runners')
                available = False
            folders[folder] = (available, {d.isoformat() for d in days(DEFAULT_FROM, DEFAULT_TO)})
        result = []
        for name, (_, members) in RUNNERS.items():
            dates = sorted(set.intersection(*(folders[folder][1] for folder in members)))
            result.append({'name': name, 'available': all(folders[folder][0] for folder in members),
                           'supports_freshness': True,
                           'from': dates[0] if dates else None, 'to': dates[-1] if dates else None,
                           'dates': dates, 'snapshot_dates': snapshots, 'observed_at': observed_at})
        return result

    def runners(self) -> list[dict]:
        with self._listing_lock:
            signatures = []
            for name, path, allowed, snapshots in [
                *(('pipeline', self.data_root / folder, self.data_root, False) for folder in INPUT_FOLDERS),
                ('snapshots', self._snapshots_path(), self.out_root, True),
            ]:
                try:
                    signatures.append(_directory_signature(path, allowed, snapshots=snapshots))
                except Exception as error:
                    log_failure(error, name, 'runners')
                    signatures.append(('invalid',))
            signature = tuple(signatures)
            if self._runners_cache is None or self._runners_cache[0] != signature:
                self._runners_cache = signature, self._list_runners()
            return deepcopy(self._runners_cache[1])

    def _metadata_input_signature(self):
        values = []
        for path, allowed, snapshots in (
            (self.root / 'rules', self.root, False),
            (self.data_root / 'knowledge', self.data_root, False),
            (self._snapshots_path(), self.out_root, True),
        ):
            try:
                values.append(_directory_signature(path, allowed, snapshots=snapshots))
            except Exception:
                values.append(('unavailable',))
        return tuple(values)

    def _health_metadata(self):
        """Refresh in the single background worker, publishing a complete snapshot."""
        signature = self._metadata_input_signature()
        if (signature == self._metadata_signature
                and all(value for info in self._metadata for value in info.values())):
            return self._metadata
        standard = {'rules_version': None, 'knowledge_version': None}
        try:
            standard['rules_version'] = baseline.rules_version(self._rules())
        except Exception:
            pass
        try:
            standard['knowledge_version'] = knowledge_version(self._knowledge(), DEFAULT_TO)
        except Exception:
            pass
        live = dict(standard, knowledge_version=None)
        try:
            observations = self._observations()
            live['knowledge_version'] = NOTION_PREFIX + knowledge_version(
                fold(observations), max(observations, key=lambda o: o.observed_at).observed_at.date())
        except Exception:
            pass
        self._metadata = standard, live
        self._metadata_signature = signature
        return self._metadata

    def _request_metadata_refresh(self):
        # Never wait on metadata, listing, or runner work from the health path.
        if not self._metadata_lock.acquire(blocking=False):
            return

        def refresh():
            try:
                self._health_metadata()
            except Exception as error:
                log_failure(error, 'unknown', 'metadata')
            finally:
                self._metadata_lock.release()

        thread = Thread(target=refresh, name='recon-api-metadata', daemon=True)
        self._metadata_thread = thread
        try:
            thread.start()
        except Exception as error:
            self._metadata_lock.release()
            log_failure(error, 'unknown', 'metadata')

    def health(self) -> dict:
        self._request_metadata_refresh()
        standard, live = self._metadata
        runners = {}
        # Counter objects and published version dictionaries are snapshotted without
        # acquiring a runner/listing lock or touching disk. Computations publish new dicts.
        for name in RUNNERS:
            clients = [self._clients[key] for key in (name, *((name, folder) for folder in INPUT_FOLDERS))
                       if key in self._clients]
            mapper_misses = sum(pair[0].client.misses for pair in clients)
            draft_misses = sum(pair[1].client.misses for pair in clients)
            versions = self._versions.get(name, {})
            runners[name] = {
                'status': dict(versions.get('status', standard)),
                'freshness': dict(versions.get('freshness', live)),
                'mapper_cache_misses': mapper_misses, 'draft_cache_misses': draft_misses,
                'refresh_required': bool(mapper_misses + draft_misses)}
        return {'status': 'ok', 'engine_version': 'recon 0.1.0', 'runners': runners}
