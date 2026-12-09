"""①③ 수집기. 설계: docs/01_architecture.md 3절.

판정 엔진은 MockCollector 인지 McpCollector 인지 모른다.
허용 목록 밖 속성을 읽지 않는다 (docs/04_security.md 2절).
"""
from __future__ import annotations

import json
from datetime import date, datetime
from pathlib import Path
from typing import Protocol

from recon.access import AccessPolicy, DEFAULT, default_access_policy, is_safe_ref, load_access_policy
from recon.clock import KST, kst_date, aware, template_version_on
import logging

_LOG = logging.getLogger(__name__)
from recon.models import Case, CheckState, Event, KINDS
from recon.snapshot import CollectionReport, SourceOutcome, CollectionFailed, require_collection


class Collector(Protocol):
    def report(self, as_of: datetime) -> CollectionReport: ...
    def cases(self, as_of: datetime) -> list[Case]: ...
    def events(self, case: Case, since: datetime, until: datetime) -> list[Event]: ...
    def checklist_state(self, case: Case, as_of: datetime) -> dict[str, CheckState]: ...


def is_collectable(event: Event, policy: AccessPolicy | None = None) -> bool:
    """수집 단계 사전 필터 (docs/04 S4): 챗 개인 메시지는 조회하지 않는다. McpCollector 도 같은 함수를 쓴다."""
    policy = policy if policy is not None else default_access_policy()
    return is_safe_ref(event.ref) and (event.channel, event.kind) in policy.allowed and not (event.channel == "chat" and event.kind == "dm")


class PolicyCollector:
    """Apply one execution policy even to an injected collector."""

    def __init__(self, inner: Collector, policy: AccessPolicy):
        self.inner, self.policy = inner, policy
        self._reports: dict[datetime, CollectionReport | str] = {}

    def report(self, as_of):
        """Collect once per timestamp; retries require a new wrapper instance."""
        as_of = aware(as_of)
        cached = self._reports.get(as_of)
        if isinstance(cached, CollectionReport):
            return cached
        if isinstance(cached, str):
            raise CollectionFailed(cached)
        try:
            report = require_collection(self.inner, as_of, self.policy)
        except CollectionFailed as error:
            self._reports[as_of] = error.code
            raise
        allowed = {f'{channel}:{kind}' for channel, kind in self.policy.allowed}
        outcomes = [item for item in report.outcomes if item.source in allowed]
        outcomes.extend(SourceOutcome(f'{channel}:{kind}', 'excluded', as_of)
                        for channel, kinds in KINDS.items() for kind in kinds
                        if (channel, kind) not in self.policy.allowed)
        result = CollectionReport(as_of, tuple(outcomes))
        self._reports[as_of] = result
        return result

    def _call(self, name, *args):
        try:
            return getattr(self.inner, name)(*args)
        except CollectionFailed:
            raise
        except PermissionError as error:
            _LOG.debug('%s', type(error).__name__)
            raise CollectionFailed('access_denied') from None
        except (OSError, ValueError) as error:
            _LOG.debug('%s', type(error).__name__)
            raise CollectionFailed() from None

    def cases(self, as_of):
        return self._call('cases', as_of)

    def checklist_state(self, case, as_of):
        return self._call('checklist_state', case, as_of)

    def events(self, case, since, until):
        return [event for event in self._call('events', case, since, until)
                if is_collectable(event, self.policy)]


class MockCollector:
    """data/mock/*.jsonl 을 읽는다. 리플레이 · 데모용 (E1 · E5).

    파일은 scripts/build_mock_events.py 가 만든다. 형식: docs/05_evaluation.md 1절.
    - 이벤트에는 케이스 표시(case_hint)가 없다. 어느 입사자 일인지는 엔진이 이름 · 문맥으로 찾는다
    - checklist.jsonl 은 케이스 구분이 없다 (리플레이는 채다온 한 명). 케이스가 둘 이상이면 이 부분을 바꾼다
    - labels.jsonl · unobservable.jsonl 은 정답 · 한계 기록이라 읽지 않는다
    - 챗 개인 메시지(DM)는 읽지 않는다 (docs/04 S4). 업무용 채널만 돌려준다: 메일 · 캘린더 · 노션 · 폼 ·
      드라이브 · 챗 스페이스(글 · 답장 · 멤버). 입력 파일에 DM 이 섞여 있어도 여기서 버린다.
      blocked_dm.jsonl 은 차단 검증용 fixture 라 읽지 않는다
    """

    def __init__(self, mock_dir: Path = Path("data/mock"), *,
                 policy: AccessPolicy | None = None, policy_path: Path = DEFAULT) -> None:
        self.policy = policy if policy is not None else load_access_policy(policy_path)
        self.mock_dir = mock_dir
        self._cases = [Case.model_validate(c) for c in self._json("cases.json")]
        loaded = (Event.model_validate(e) for name in ("events.jsonl", "distractors.jsonl") for e in self._jsonl(name))
        self._events = sorted((e for e in loaded if is_collectable(e, self.policy)), key=lambda e: e.ts)
        # 문자열이 아니라 시각으로 정렬한다 (시간대 표기가 섞여도 순서가 맞게)
        self._checks = sorted(self._jsonl("checklist.jsonl"), key=lambda c: datetime.fromisoformat(c["ts"]))
        if len(self._cases) > 1:
            raise NotImplementedError("checklist.jsonl 에 케이스 구분이 없다: 케이스 2명 이상은 아직 지원하지 않음")

    def report(self, as_of: datetime) -> CollectionReport:
        # All required files were validated at construction; an empty file is success.
        return CollectionReport(as_of, tuple(
            SourceOutcome(f'{channel}:{kind}', 'ok' if (channel, kind) in self.policy.allowed else 'excluded',
                          as_of, sum(e.channel == channel and e.kind == kind and e.ts <= as_of
                                     for e in self._events) if (channel, kind) in self.policy.allowed else 0)
            for channel, kinds in KINDS.items() for kind in kinds))

    def _json(self, name: str):
        return json.loads((self.mock_dir / name).read_text(encoding="utf-8"))

    def _jsonl(self, name: str) -> list[dict]:
        """필수 입력이 없으면 멈춘다 (#6 리뷰: 생성 실패와 「이벤트 없음」을 구분). 빈 파일은 「없음」으로 본다."""
        path = self.mock_dir / name
        if not path.exists():
            raise FileNotFoundError(f"{path} 가 없습니다 → python scripts/build_mock_events.py")
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]

    def cases(self, as_of: datetime) -> list[Case]:
        """합격 확정일이 지난 케이스 (docs/01 2절 ①). 수습 종료 뒤 제외는 리플레이 범위 밖이라 아직 하지 않는다.

        날짜 비교는 KST 날짜로 한다: UTC 로 들어온 as_of 도 확정 당일을 하루 늦게 잡지 않는다 (#62)."""
        return [c for c in self._cases if c.confirmed_on <= kst_date(as_of)]

    def events(self, case: Case, since: datetime, until: datetime) -> list[Event]:
        """since < ts <= until 인 모든 이벤트 (distractors 포함). 케이스로 거르지 않는다."""
        return [e for e in self._events if since < e.ts <= until]

    def checklist_state(self, case: Case, as_of: datetime) -> dict[str, CheckState]:
        """as_of 까지의 원래 체크박스 상태. 항목마다 마지막 기록이 이긴다."""
        state: dict[str, CheckState] = {}
        for c in self._checks:
            ts = datetime.fromisoformat(c["ts"])
            if ts > as_of:
                break
            state[c["item_id"]] = CheckState(item_id=c["item_id"], checked=c["checked"],
                                             checked_on=kst_date(ts) if c["checked"] else None)
        return state


class McpCollector:
    """구글 워크스페이스 · 노션 MCP. 다음 단계 (이번 범위 밖)."""
