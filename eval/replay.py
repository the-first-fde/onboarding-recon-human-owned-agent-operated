"""리플레이 실행기. 설계: docs/05_evaluation.md · 출력 계약: docs/07_output_contract.md. 백로그: E5-01 (박정현).

python -m eval.replay                          # 엔진(recon.pipeline.run)으로 08-10 ~ 11-23 → out/replay/pipeline/
python -m eval.replay --runner baseline        # 체크박스만 믿는 기준선 → out/replay/baseline/
python -m eval.replay --from 2026-09-01 --to 2026-09-14   # 부분 기간: 개발 · 디버깅 전용 (아래)
python -m eval.replay --mapper anthropic       # 매퍼 실호출 (호출 상한 --max-calls) → 응답을 data/mock/llm_cache 에 저장
python -m eval.replay --mapper cached          # 저장한 응답만으로 다시 돌린다. 없는 응답이 있으면 멈춘다

→ <out>/<YYYY-MM-DD>/status.json · <out>/manifest.json · <out>/bundle.json · <out>/run.json(실행 조건)
  작업 폴더 <out>/../.<이름>.partial 에 다 쓴 뒤에만 <out> 으로 옮긴다. 실패하면 <out> 은 그대로다.

하루마다: 전날 결과(prev) → 판정기(collector, rules, as_of, prev=…, mapper=…) → status.json.
리플레이는 판정하지 않는다. 부르고 · 이어 붙이고 · 쓰기만 한다.

- 판정기는 명시적으로 고른다. 기본은 엔진이고, 엔진이 아직 없으면(E3-06) 조용히 기준선으로 바꾸지 않고 멈춘다.
- 판정기마다 출력 폴더가 다르다. 엔진 결과와 기준선 결과가 서로 덮어쓰지 않는다. manifest 에 runner · mapper 를 남긴다.
- 부분 기간 리플레이는 첫날을 prev=None 으로 시작하므로 history · days_wrong 이 전체 실행과 다르다.
  **채점 · 제출 수치는 전체 기간(08-10 ~ 11-23) 실행 결과만 쓴다** (docs/05 4절).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
import sys
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path

import yaml

from eval import baseline, mapper_eval
from recon import pipeline
from recon.clock import DAILY_AT
from recon.access import (AccessPolicy, AccessPolicyError, FailClosedError, ModelInputBlocked,
                          default_access_policy, enforce_model_input)
from recon.collectors import Collector, MockCollector, PolicyCollector
from recon.snapshot import require_collection
from recon.drafter import PROMPT_VERSION, CachedClient, Drafter
from recon.drafter import AnthropicDraftClient as AnthropicClient
from recon.knowledge import KnowledgeBase, KnowledgeError, KnowledgePolicyError, load_knowledge
from recon.mapper import LlmClient, Mapper, MappingOutcome
from recon.mapper import PROMPT_VERSION as MAP_PROMPT_VERSION
from recon.proposals import build_freshness
from recon.reflection import DEFAULT_DECISIONS, load_decisions
from recon.output import (SCHEMA_VERSION, Bundle, Manifest, ManifestCase, RunSummary, StatusFile, freshness_path,
                          replay_dir, run_summary_path, status_path, write_json)
from recon.report import report_path, write_report

KST = timezone(timedelta(hours=9))
ROOT = Path(__file__).resolve().parents[1]
RULES_PATH = ROOT / "rules" / "evidence_rules.yaml"
DEFAULT_FROM, DEFAULT_TO, DEFAULT_AT = date(2026, 8, 10), date(2026, 11, 23), DAILY_AT.strftime("%H:%M")
UNIMPLEMENTED = "E3-06"   # recon.pipeline.run 이 구현 전에 내는 NotImplementedError 메시지
_LOG = logging.getLogger(__name__)

Runner = Callable[..., StatusFile]
RUNNERS: dict[str, Runner] = {"pipeline": pipeline.run, "baseline": baseline.run}


def days(start: date, end: date) -> list[date]:
    return [start + timedelta(days=n) for n in range((end - start).days + 1)]


def is_full_range(start: date, end: date) -> bool:
    return (start, end) == (DEFAULT_FROM, DEFAULT_TO)


MAPPER_MODES = ("none", "fake", "cached", "anthropic")   # --drafter(E8-05) 와 같은 이름 + 기능 검증용 fake
CACHE_PARTS = ("data", "mock", "llm_cache")             # 로컬 전용 (data/mock 은 커밋하지 않는다)


class MapperCacheMiss(RuntimeError):
    """--mapper cached 에서 저장된 응답이 없다. 원문 없이 개수만 알린다."""


@dataclass
class CachedMapClient:
    """매퍼 응답 캐시. E8-05 CachedClient 와 같은 키: sha256(model, prompt_version, system, user).

    같은 프롬프트의 응답을 **순서대로** 저장해 Mapper 재시도(잘못된 응답 → 다시 호출)까지 그대로 재현한다.
    inner 가 None 이면(cached) 저장된 응답만 쓰고, 없으면 LookupError — 실행이 끝까지 가도 결과가 달라지지 않게
    _ReplayMapper 가 MapperCacheMiss 로 멈춘다.

    재현 범위: 성공한 응답(잘못된 형식 포함)의 순서까지. inner 의 예외(타임아웃 · 호출 상한 등)는 저장하지 않고
    순번도 쓰지 않으므로 cached 실행에서 다시 일어나지 않는다 — 실행 결과가 다를 수 있는 경계다."""

    inner: LlmClient | None
    cache_dir: Path
    model: str
    hits: int = 0
    misses: int = 0
    writes: int = 0
    _uses: Counter[str] = field(default_factory=Counter, init=False, repr=False)
    _missed: bool = field(default=False, init=False, repr=False)

    def take_miss(self) -> bool:
        """마지막 확인 뒤 응답이 없었는지 돌려주고 지운다 (Mapper 는 클라이언트 예외를 삼키므로 캐시가 직접 알린다)."""
        missed, self._missed = self._missed, False
        return missed

    def __post_init__(self) -> None:
        if self.cache_dir.resolve().parts[-3:] != CACHE_PARTS:
            raise ValueError("cache_dir must be data/mock/llm_cache")

    def complete(self, system: str, user: str) -> str:
        enforce_model_input(system, user)
        meta = {"model": self.model, "prompt_version": MAP_PROMPT_VERSION}
        payload = json.dumps([self.model, MAP_PROMPT_VERSION, system, user], ensure_ascii=False)
        key = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        path = self.cache_dir / f"map-{key}.json"
        n, self._uses[key] = self._uses[key], self._uses[key] + 1
        responses: list[str] = []
        try:
            cached = json.loads(path.read_text(encoding="utf-8"))
            if all(cached.get(k) == v for k, v in meta.items()) and isinstance(cached.get("responses"), list):
                responses = [r for r in cached["responses"] if isinstance(r, str)]
        except (OSError, ValueError, AttributeError):
            pass
        if n < len(responses):
            self.hits += 1
            return responses[n]
        if self.inner is None:
            self.misses += 1
            self._missed = True
            raise LookupError("mapper_cache_miss")
        try:
            response = self.inner.complete(system, user)
        except Exception:
            # 타임아웃 · 호출 상한 같은 클라이언트 예외는 저장하지 않고 순번도 쓰지 않는다. 그래야 다음 성공 응답이
            # 다음 자리에 맞게 저장된다. 예외 자체는 캐시로 재현하지 않는다: cached 실행에서는 그 호출이 다음
            # 저장 응답을 받거나, 남은 응답이 없으면 mapper_cache_miss 로 멈춘다 (#79 리뷰)
            self._uses[key] -= 1
            raise
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(meta | {"responses": [*responses[:n], response]}, ensure_ascii=False),
                        encoding="utf-8", newline="\n")
        self.writes += 1
        return response


@dataclass
class _ReplayMapper:
    """매퍼 호출 중 상한으로 차단된 이벤트 수를 추가 집계하고, cached 에서 응답이 없으면 멈춘다."""

    mapper: Mapper
    meter: mapper_eval.MeteredClient
    mode: str
    cache: CachedMapClient | None = None
    blocked_events: int = 0

    @property
    def policy(self):
        return self.mapper.policy

    @property
    def kb(self):
        return self.mapper.kb

    @property
    def general_affairs(self):
        return self.mapper.general_affairs

    @property
    def client(self):
        return self.mapper.client

    def map(self, event, **kwargs) -> MappingOutcome:
        outcome, blocked = self.meter.map_with_budget_status(self.mapper, event, **kwargs)
        if self.cache is not None and self.cache.take_miss():
            raise MapperCacheMiss("mapper_cache_miss")   # 조용히 「거부」로 넘기지 않고 멈춘다
        if blocked:
            self.blocked_events += 1
            return outcome.model_copy(update={"status": "rejected", "result": None,
                                               "reason_code": "call_budget_exceeded"})
        return outcome


def _rule_signals(node: dict) -> set[str]:
    """이벤트를 다시 평가하지 않고 규칙 노드에 선언된 llm_signal만 모은다."""
    if "llm_signal" in node:
        return {node["llm_signal"]}
    return {signal for key in ("any_of", "all_of") for child in node.get(key, ())
            for signal in _rule_signals(child)}


def _make_mapper(mode: str, kb: KnowledgeBase, max_calls: int, *, rules: dict | None = None,
                 cache_dir: Path | None = None, policy: AccessPolicy | None = None) -> _ReplayMapper | None:
    """none · fake(규칙으로 답하는 가짜, 기능 검증) · cached(저장 응답만) · anthropic(실호출 + 저장).

    호출 상한은 실제 API 호출에만 센다: Mapper → 캐시 → 계측기 → Anthropic. 캐시 적중은 상한을 쓰지 않는다."""
    if max_calls < 0:
        raise ValueError("invalid_max_calls")
    if mode not in MAPPER_MODES:
        raise ValueError("invalid_mapper_mode")
    if mode == "none":
        return None
    policy = default_access_policy() if policy is None else policy
    if mode == "fake":
        signals = {rule["id"]: frozenset(
            signal for node in rule.get("evidence", ()) for signal in _rule_signals(node))
            for rule in (rules or {}).get("items", ())}
        client = mapper_eval.make_client(
            "fake", allow_live=False, signal_lookup=lambda ref, case, item: signals.get(item, frozenset()))
        meter = mapper_eval.MeteredClient(client)
        return _ReplayMapper(Mapper(meter, kb, (), policy=policy), meter, mode)
    cache_dir = cache_dir or ROOT.joinpath(*CACHE_PARTS)
    if mode == "anthropic":
        meter = mapper_eval.MeteredClient(mapper_eval.make_client("live", allow_live=True), max_calls=max_calls)
        cache = CachedMapClient(meter, cache_dir, meter.model)
    else:   # 키 · SDK 없이 모델 이름만 읽는다 (AnthropicClient 는 호출할 때 SDK 를 불러온다)
        cache = CachedMapClient(None, cache_dir, mapper_eval.AnthropicClient().model)
        meter = mapper_eval.MeteredClient(cache)   # 실호출 없음. 차단 여부 집계 자리만 맞춘다
    return _ReplayMapper(Mapper(cache, kb, (), policy=policy), meter, mode, cache)


_RUN_FILES = ("manifest.json", "bundle.json", "run.json")


def _is_day_dir(p: Path) -> bool:
    try:
        return p.is_dir() and len(p.name) == 10 and date.fromisoformat(p.name) is not None
    except ValueError:
        return False


def _staging_dir(run_dir: Path) -> Path:
    """run_dir 옆의 작업 폴더. 실행이 끝까지 성공해야 run_dir 로 옮긴다 (#79 리뷰: 이전 실행과 섞이지 않게)."""
    work = run_dir.parent / f".{run_dir.name}.partial"
    if work.exists():                 # 지난번에 죽은 실행이 남긴 것
        shutil.rmtree(work)
    work.mkdir(parents=True)
    return work


def _publish(work: Path, run_dir: Path) -> None:
    """run_dir 에서 리플레이가 만드는 것(날짜 폴더 · manifest · bundle · run.json)만 지우고 새 결과로 바꾼다.

    --out 에 다른 파일이 있어도 건드리지 않는다. 지난 실행의 날짜 폴더가 남아 새 결과와 섞이는 일도 없다.

    옮기는 도중 실패하면(파일이 잠김 등) 옮긴 새 결과를 지우고 이전 결과를 제자리로 되돌린 뒤 예외를 올린다.
    이전 결과는 지우지 않고 .<이름>.previous 로 옮겨 두었다가, 모두 성공한 뒤에만 지운다 (#79 리뷰)."""
    run_dir.mkdir(parents=True, exist_ok=True)
    backup = run_dir.parent / f".{run_dir.name}.previous"
    if backup.exists():
        shutil.rmtree(backup)
    backup.mkdir()
    old_names: list[str] = []
    new_names: list[str] = []
    try:
        for old in sorted(run_dir.iterdir()):
            if _is_day_dir(old) or (old.is_file() and old.name in _RUN_FILES):
                old.rename(backup / old.name)
                old_names.append(old.name)
        for new in sorted(work.iterdir()):
            new.rename(run_dir / new.name)
            new_names.append(new.name)
    except OSError:
        for name in new_names:
            placed = run_dir / name
            shutil.rmtree(placed) if placed.is_dir() else placed.unlink()
        for name in old_names:
            (backup / name).rename(run_dir / name)
        shutil.rmtree(backup, ignore_errors=True)
        shutil.rmtree(work, ignore_errors=True)
        raise
    shutil.rmtree(backup)
    work.rmdir()


def _counters(mapper, drafter) -> dict[str, int]:
    """매퍼 · 초안 인스턴스의 누적 카운터. 실행 시작과 끝의 차이만 이번 실행 몫으로 센다 (#95 리뷰 P3)."""
    meter, cache = getattr(mapper, "meter", None), getattr(mapper, "cache", None)
    return {"api_calls": meter.total_calls if meter is not None else 0,
            "blocked": getattr(mapper, "blocked_events", 0),
            "cache_hits": cache.hits if cache is not None else 0,
            "cache_writes": cache.writes if cache is not None else 0,
            "draft_cache_misses": getattr(drafter, "cache_misses", 0),
            "draft_failures": getattr(drafter, "failures", 0)}


def _run_summary(start: date, end: date, at: str, runner_name: str, mapper, drafter, drafter_mode: str | None,
                 freshness_failed: list[date], since: dict[str, int] | None = None) -> RunSummary:
    """실행 조건을 그대로 적고, 측정으로 쓰기 전에 볼 것(limits)을 코드로 정한다.

    since: 실행 시작 때의 `_counters`. 같은 인스턴스로 여러 번 돌려도 이번 실행 몫만 센다."""
    mapper_mode = "none" if mapper is None else getattr(mapper, "mode", "custom")
    drafter_mode = drafter_mode or ("none" if drafter is None else "custom")
    now, base = _counters(mapper, drafter), since or {}
    run = {k: v - base.get(k, 0) for k, v in now.items()}
    limits = [name for name, hit in (
        ("partial_range", not is_full_range(start, end)),
        ("fake_mapper", mapper_mode == "fake"),
        ("call_budget_exceeded", run["blocked"] > 0),
        ("draft_disabled", drafter_mode == "none"),
        ("draft_cache_miss", run["draft_cache_misses"] > 0),
        ("draft_failed", run["draft_failures"] > 0),
        ("freshness_failed", bool(freshness_failed)),
        ("custom_component", "custom" in (mapper_mode, drafter_mode))) if hit]
    return RunSummary(
        schema_version=SCHEMA_VERSION, generated_at=datetime.now(KST), from_=start, to=end, at=at,
        runner=runner_name, full_range=is_full_range(start, end), mapper_mode=mapper_mode,
        drafter_mode=drafter_mode, api_calls=run["api_calls"], blocked_events=run["blocked"],
        cache_hits=run["cache_hits"], cache_writes=run["cache_writes"],
        freshness_failed=freshness_failed, limits=limits)


def replay(collector: Collector, rules: dict, start: date, end: date, *, at: str = DEFAULT_AT,
           runner: Runner, runner_name: str, run_dir: Path, mapper=None, mapper_name: str | None = None,
           knowledge: KnowledgeBase | None = None, drafter: Drafter | None = None,
           kb: KnowledgeBase | None = None, decisions_path: Path | None = None,
           drafter_mode: str | None = None, policy: AccessPolicy | None = None,
           allow_replay: bool = False) -> Bundle:
    """start ~ end 를 하루씩 돌려 run_dir 아래에 날짜별 status.json 과 manifest · bundle · run.json 을 쓴다.

    작업 폴더에 모두 쓴 뒤에만 run_dir 로 옮긴다. 중간에 실패하면(MapperCacheMiss 등) run_dir 는 그대로다."""
    mapper_policy = getattr(mapper, "policy", None)
    if not isinstance(mapper_policy, AccessPolicy):
        mapper_policy = None  # Existing custom mappers may have no policy interface.
    if policy is not None and mapper_policy is not None and policy != mapper_policy:
        raise AccessPolicyError("access_policy_unavailable")
    if policy is None:
        policy = mapper_policy if mapper_policy is not None else default_access_policy()
    def replay_view(value: KnowledgeBase | None) -> KnowledgeBase | None:
        if value is None:
            return None
        assumed = any(doc.observed_kind == 'replay_assumption' for doc in value.docs)
        if assumed and not allow_replay:
            raise KnowledgePolicyError('replay_assumption_not_allowed')
        if allow_replay and any(doc.observed_kind == 'observed' for doc in value.docs):
            raise KnowledgePolicyError('observed_knowledge_cannot_be_promoted')
        return replace(value, allow_replay=allow_replay)
    knowledge, kb = replay_view(knowledge), replay_view(kb)
    collector = PolicyCollector(collector, policy)
    work = _staging_dir(run_dir)
    try:
        bundle = _replay_into(work, collector, rules, start, end, at=at, runner=runner, runner_name=runner_name,
                              mapper=mapper, mapper_name=mapper_name, knowledge=knowledge, drafter=drafter,
                              kb=kb, decisions_path=decisions_path, drafter_mode=drafter_mode, policy=policy)
    except BaseException:
        shutil.rmtree(work, ignore_errors=True)
        raise
    _publish(work, run_dir)
    return bundle


def _replay_into(run_dir: Path, collector: Collector, rules: dict, start: date, end: date, *, at: str,
                 runner: Runner, runner_name: str, mapper, mapper_name: str | None,
                 knowledge: KnowledgeBase | None, drafter: Drafter | None, kb: KnowledgeBase | None,
                 decisions_path: Path | None, drafter_mode: str | None, policy: AccessPolicy) -> Bundle:
    hh, mm = map(int, at.split(":"))
    freshness_failed: list[date] = []
    results: dict[date, StatusFile] = {}
    prev: StatusFile | None = None
    memo = {}
    if mapper is not None and mapper_name is None:
        # 이슈 #31: 모드까지 남긴다. 같은 모델이라도 cached(저장 응답) · anthropic(실호출)을 구분해야 한다
        mode = getattr(mapper, "mode", None)
        mapper_name = " · ".join(filter(None, (mapper.client.model, MAP_PROMPT_VERSION, mode)))
    prev_freshness = None
    last_run: date | None = None
    since = _counters(mapper, drafter)
    if drafter is not None:
        print(f"Drafter: {drafter.client.model} · {PROMPT_VERSION}")
    for day in days(start, end):
        as_of = datetime.combine(day, time(hh, mm), tzinfo=KST)
        require_collection(collector, as_of, policy)
        options = {}
        if knowledge is not None:
            options["knowledge"] = knowledge.observable(as_of)
        if runner is pipeline.run:
            options["memo"] = memo
            options["policy"] = policy
        status = runner(collector, rules, as_of, prev=prev, mapper=mapper, **options)
        write_json(status, status_path(day, run_dir))
        write_report(status, report_path(day, run_dir))
        results[day] = status
        prev = status
        if kb is not None:
            try:
                prev_freshness = build_freshness(
                    collector, rules, kb.observable(as_of), as_of, prev=prev_freshness, drafter=drafter,
                    last_run=last_run, policy=policy,
                    runner=runner_name, rules_version=baseline.rules_version(rules),
                    decisions=load_decisions(decisions_path if decisions_path is not None
                                             else ROOT / DEFAULT_DECISIONS, as_of))
            except (KnowledgeError, ValueError) as error:
                _LOG.warning("freshness_build_failed exception=%s", type(error).__name__)
                freshness_failed.append(day)
                continue
            last_run = as_of.astimezone(KST).date()
            if prev_freshness is not None:
                write_json(prev_freshness, freshness_path(day, run_dir))

    seen: dict[str, str] = {}
    for status in results.values():
        for c in status.cases:
            seen.setdefault(c.case_id, c.name)
    manifest = Manifest(
        schema_version=SCHEMA_VERSION, generated_at=datetime.now(KST), from_=start, to=end, at=at,
        cases=[ManifestCase(case_id=k, name=v) for k, v in seen.items()], dates=list(results),
        runner=runner_name, mapper=mapper_name, rules_version=baseline.rules_version(rules))
    bundle = Bundle(manifest=manifest, days=results)
    write_json(manifest, run_dir / "manifest.json")
    write_json(bundle, run_dir / "bundle.json")
    write_json(_run_summary(start, end, at, runner_name, mapper, drafter, drafter_mode, freshness_failed, since),
               run_summary_path(run_dir))
    return bundle


def _arguments(argv):
    ap = argparse.ArgumentParser(description="채다온 리플레이 → out/replay/<runner>/")
    ap.add_argument("--runner", choices=sorted(RUNNERS), default="pipeline",
                    help="pipeline = recon.pipeline.run (기본) · baseline = 체크박스만 믿는 기준선")
    ap.add_argument("--from", dest="start", type=date.fromisoformat, default=DEFAULT_FROM)
    ap.add_argument("--to", dest="end", type=date.fromisoformat, default=DEFAULT_TO)
    ap.add_argument("--at", default=DEFAULT_AT, help="매일 실행 시각 HH:MM (KST)")
    ap.add_argument("--out", type=Path, help="출력 폴더 (저장소 out/ 아래만, 기본 out/replay/<runner>)")
    ap.add_argument("--mapper", choices=MAPPER_MODES, default="none",
                    help="none = 매퍼 없음 (기본) · fake = 규칙으로 답하는 가짜 (기능 검증) · "
                         "cached = data/mock/llm_cache 응답만 · anthropic = 실호출하고 응답 저장")
    ap.add_argument("--max-calls", type=int, default=20, help="anthropic 실호출 상한 (캐시 적중은 세지 않음)")
    ap.add_argument("--drafter", choices=("none", "cached", "anthropic"), default="none",
                    help="수정 초안: none(기본) · cached(로컬 캐시만) · anthropic(호출 후 캐시)")
    ap.add_argument("--knowledge", type=Path, default=ROOT / "data" / "knowledge",
                    help="지식 폴더 (pipeline 판정에는 필수, 기준선은 없으면 freshness 생략)")
    ap.add_argument("--allow-replay-assumptions", action="store_true",
                    help="명시된 리플레이 가정 지식만 허용 (실제 관측 판 혼합 금지)")
    ap.add_argument("--decisions", type=Path, default=ROOT / DEFAULT_DECISIONS,
                    help="담당자의 반영하지 않음 결정 JSONL")
    ap.add_argument("--mock", type=Path,
                    help="입력 폴더 (저장소 data/ 아래, 기본 data/mock). 다른 폴더면 --out 필수 "
                         "(예: data/mock_normal 정상 비교 케이스, E1-06)")
    return ap.parse_args(argv)


def _make_drafter(mode: str) -> Drafter | None:
    if mode == "none":
        return None
    inner = AnthropicClient() if mode == "anthropic" else None
    return Drafter(CachedClient(inner, ROOT / "data" / "mock" / "llm_cache"))


def _load_freshness_knowledge(path: Path, *, allow_replay: bool = False) -> KnowledgeBase | None:
    if path.is_symlink():
        raise KnowledgeError("knowledge_unavailable")
    if not path.exists():
        return None
    if not path.is_dir():
        raise KnowledgeError("knowledge_unavailable")
    try:
        return load_knowledge(path, allow_replay=allow_replay)
    except (KnowledgeError, ValueError):
        raise KnowledgeError("knowledge_unavailable") from None


def _inside_out(path: Path) -> Path:
    """링크를 풀어 저장소 out/ 안인지 본다. 밖이거나 out/ 자체면 ValueError (mapper_eval · freshness_score 와 같은 방식)."""
    resolved = path.resolve()
    if resolved.is_symlink():
        raise ValueError("unresolved_symlink")
    out_root = (ROOT / "out").resolve()
    if resolved == out_root or not resolved.is_relative_to(out_root):
        raise ValueError("path_outside_out")
    return resolved


def main(argv: list[str] | None = None) -> int:
    args = _arguments(argv)
    if args.max_calls < 0 or (args.runner != "pipeline" and args.mapper != "none"):
        print("invalid_mapper_options", file=sys.stderr)
        return 1
    decisions_path = args.decisions.resolve()
    if not decisions_path.is_relative_to((ROOT / "data").resolve()):
        print("--decisions 는 저장소 data/ 아래 경로여야 합니다", file=sys.stderr)
        return 1

    default_mock = ROOT / "data" / "mock"
    mock = (args.mock or default_mock).resolve()
    if not mock.is_relative_to((ROOT / "data").resolve()):
        print("--mock 은 저장소 data/ 아래 경로여야 합니다", file=sys.stderr)
        return 1
    if mock != default_mock.resolve() and args.out is None:
        # 채다온 측정 폴더(out/replay/<runner>)를 다른 케이스 결과로 덮지 않는다
        print("--mock 을 바꾸면 --out 을 함께 주어야 합니다", file=sys.stderr)
        return 1
    if not (mock / "cases.json").exists():
        print(f"{args.mock or 'data/mock'} 가 없습니다 → python scripts/build_mock_events.py · build_normal_case.py",
              file=sys.stderr)
        return 1
    if args.end < args.start:
        print("--to 가 --from 보다 앞입니다", file=sys.stderr)
        return 1

    try:
        kb = None
        if args.runner == "pipeline":
            if not args.knowledge.is_dir():
                raise ValueError("knowledge_unavailable")
            kb = load_knowledge(args.knowledge, allow_replay=args.allow_replay_assumptions)
            if not kb.docs:
                raise ValueError("knowledge_unavailable")
        policy = default_access_policy()
        collector = MockCollector(mock, policy=policy)
        rules = yaml.safe_load(RULES_PATH.read_text(encoding="utf-8"))
        mapper = _make_mapper(args.mapper, kb, args.max_calls, rules=rules, policy=policy)
    except KnowledgePolicyError as error:
        print(error.code, file=sys.stderr)
        return 1
    except FailClosedError as error:
        print(str(error), file=sys.stderr)
        return 1
    except (OSError, ValueError, TypeError, KeyError, yaml.YAMLError):
        print("input_or_mapper_unavailable", file=sys.stderr)
        return 1
    try:   # 성공하면 이 폴더의 날짜 폴더 · manifest 등을 지우고 바꾸므로 저장소 out/ 아래만 받는다 (Sonar S8707)
        run_dir = _inside_out(args.out or replay_dir(args.runner, ROOT / "out"))
    except (OSError, ValueError):
        print("invalid_path: --out 은 저장소 out/ 아래 폴더여야 합니다", file=sys.stderr)
        return 1
    try:
        freshness_kb = kb if kb is not None else _load_freshness_knowledge(
            args.knowledge, allow_replay=args.allow_replay_assumptions)
        if not is_full_range(args.start, args.end):
            print(f"주의: 부분 기간 {args.start} ~ {args.end} — 개발 · 디버깅용. 채점 · 제출은 전체 기간 결과만 쓴다")
        bundle = replay(collector, rules, args.start, args.end, at=args.at, runner=RUNNERS[args.runner],
                        runner_name=args.runner, run_dir=run_dir, mapper=mapper, knowledge=kb,
                        drafter=_make_drafter(args.drafter), drafter_mode=args.drafter,
                        kb=freshness_kb,
                        decisions_path=decisions_path, policy=policy, allow_replay=args.allow_replay_assumptions)
    except NotImplementedError as e:
        if args.runner == "pipeline" and str(e) == UNIMPLEMENTED:
            print("recon.pipeline.run 이 아직 구현 전입니다 (E3-06). 기준선으로 보려면: --runner baseline",
                  file=sys.stderr)
            return 2
        raise   # 엔진 안쪽의 다른 미구현은 숨기지 않는다
    except KnowledgePolicyError as error:
        print(error.code, file=sys.stderr)
        return 1
    except (ModelInputBlocked, FailClosedError) as error:
        print(f"{error}", file=sys.stderr)
        return 1
    except KnowledgeError:
        print("knowledge_unavailable", file=sys.stderr)
        return 1
    except MapperCacheMiss:
        print("mapper_cache_miss: 저장된 매퍼 응답이 없습니다 → 먼저 --mapper anthropic 으로 채웁니다 "
              "(출력 폴더는 바꾸지 않았습니다)", file=sys.stderr)
        return 1

    if mapper is not None:
        purpose = "기능 검증 (실제 LLM 성과 아님)" if args.mapper == "fake" else "실제 LLM 측정"
        line = f"{purpose} · calls={mapper.meter.total_calls} · blocked_events={mapper.blocked_events}"
        if mapper.cache is not None:
            line += f" · cache_hits={mapper.cache.hits} · cache_writes={mapper.cache.writes}"
        print(line)
    summary_file = run_summary_path(run_dir)
    summary = RunSummary.model_validate_json(summary_file.read_text(encoding="utf-8")) \
        if summary_file.exists() else None
    if summary is not None and summary.limits:
        print(f"기능 검증용 실행 (제출 수치로 쓰지 않음): limits={','.join(summary.limits)} → run.json")
    last = bundle.days[max(bundle.days)]
    print(f"판정기: {args.runner} · {len(bundle.days)}일 → {run_dir}")
    for c in last.cases:
        counts = " · ".join(f"{k} {v}" for k, v in c.summary.status.items() if v)
        print(f"  {c.name} {max(bundle.days)}: {counts}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
