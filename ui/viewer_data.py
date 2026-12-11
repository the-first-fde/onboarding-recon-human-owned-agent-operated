"""뷰어가 읽는 파일을 불러오고, 화면에 쓸 모양으로 펼친다. 백로그: E7-01 (박정현).

원칙 (ADR-005 · docs/07 1절): 판정 · 집계 · 문구 생성을 하지 않는다.
여기서 하는 일은 읽기 · 검증(계약 모델) · 걸러 보기 · 정렬 · 표시용 문자열 만들기뿐이다.
상태 · 불일치 · summary · days_wrong · suggestions 는 파일에 있는 값을 그대로 쓴다.
"""
from __future__ import annotations

import json
from hashlib import sha256
import os
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path
from typing import Literal

from recon.item_ids import item_id_sort_key
from recon.clock import KST, kst_date
from recon.output import (OUT_MISMATCHES, OUT_STATUSES, Bundle, CaseStatus, ItemStatus, Phase, ScoreFile,
                          StatusFile)

ROOT = Path(__file__).resolve().parents[1]
SAMPLE_PATH = ROOT / "docs" / "samples" / "status.sample.json"
REPLAY_ROOT = ROOT / "out" / "replay"     # 판정기별 폴더: out/replay/<runner>/ (07 2절)
RUNNER_ORDER = ("pipeline", "baseline", "notion-live", "notion-live-normal")
SCORE_PATH = ROOT / "out" / "score.json"
# 뷰어가 읽어도 되는 폴더. 이 밖의 경로는 --file 로 줘도 열지 않는다 (경로 조작 방지, SonarQube S8707)
ALLOWED_DIRS: tuple[Path, ...] = (ROOT / "out", ROOT / "docs" / "samples")

# 화면 순서 · 색 (표시 전용)
PHASES: tuple[str, ...] = Phase.__args__  # type: ignore[attr-defined]  # 07 4절 순서
STATUS_COLORS: dict[str, str] = {
    "완료": "#d3f0dc", "늦게 완료": "#fbe9c6", "진행 중": "#d6e6fb",
    "지연": "#f8d0d0", "예정": "#ececec", "해당 없음": "#f6f6f6",
}
MISMATCH_COLORS: dict[str, str] = {
    "체크 제안": "orange", "근거 확인": "violet", "날짜 차이": "blue", "막힘 신호": "red",
}
ACTION_LABELS: dict[str, str] = {
    "check": "체크할까요?", "ask": "담당에게 물을까요?", "fix_date": "완료일을 고칠까요?", "review": "근거를 확인할까요?",
}
GRADE_LABELS: dict[str, str] = {"A": "A 규칙 일치", "B": "B LLM 해석", "H": "H 사람 확인"}
RUNNER_LABELS: dict[str, str] = {
    "pipeline": "엔진 결과", "baseline": "기준선 (체크박스만 믿음)", "sample": "샘플 데이터 (docs/samples)",
}


@dataclass(frozen=True)
class Source:
    kind: Literal["bundle", "status", "sample", "api"]
    path: Path | None
    days: dict[date, StatusFile]

    @property
    def dates(self) -> list[date]:
        return sorted(self.days)

    @property
    def runner(self) -> str:
        """파일이 말하는 생성 주체 (07 3절 runner). 뷰어는 이 값으로만 엔진 · 기준선 · 샘플을 구분한다."""
        return self.days[self.dates[0]].runner

    @property
    def is_sample(self) -> bool:
        return self.runner == "sample"


def api_source(doc: StatusFile) -> Source:
    """An already validated API result enters the same rendering path."""
    return Source("api", None, {kst_date(doc.as_of): doc})


def safe_input_path(path: str | Path, allowed: tuple[Path, ...] = ALLOWED_DIRS) -> Path:
    """사용자가 준 경로를 실제 경로로 풀고, 허용 폴더 안의 .json 일 때만 돌려준다. 아니면 ValueError."""
    real = os.path.realpath(path)
    if not real.lower().endswith(".json"):
        raise ValueError(f"JSON 파일만 열 수 있습니다: {path}")
    for base in allowed:
        base_real = os.path.realpath(base)
        try:
            inside = os.path.commonpath([base_real, real]) == base_real
        except ValueError:  # Windows: 드라이브가 다르면 commonpath 가 실패한다
            inside = False
        if inside:
            return Path(real)
    names = ", ".join(str(b.relative_to(ROOT)) if b.is_relative_to(ROOT) else str(b) for b in allowed)
    raise ValueError(f"허용된 폴더({names}) 밖의 파일은 열지 않습니다: {path}")


def available_files() -> list[Path]:
    """뷰어가 열 수 있는 파일 목록. 사용자는 이 목록에서 고르기만 한다 (경로를 직접 입력하지 않음).

    순서: 판정기별 bundle.json (엔진 → 기준선) → 판정기별 날짜 status.json (최근부터) → docs/samples/status*.json
    (freshness.sample.json 은 형식이 달라 여기서 빼고, 최신화 탭 E8-07 이 따로 읽는다)
    """
    runs = [REPLAY_ROOT / r for r in RUNNER_ORDER if (REPLAY_ROOT / r).is_dir()]
    files: list[Path] = [r / "bundle.json" for r in runs if (r / "bundle.json").exists()]
    for r in runs:
        files += sorted(r.glob("*/status.json"), reverse=True)
    files += sorted(SAMPLE_PATH.parent.glob("status*.json"))
    return files


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def load(path: str | Path | None = None, allowed: tuple[Path, ...] = ALLOWED_DIRS) -> Source:
    """path 를 주면 그 파일(허용 폴더 안만), 없으면 available_files() 의 첫 파일(엔진 → 기준선 → 샘플).

    bundle.json(날짜 여러 개)과 status.json(하루) 둘 다 받는다. 형식은 계약 모델로 검증한다.
    """
    path = safe_input_path(path if path is not None else available_files()[0], allowed)
    data = _read(path)
    if "manifest" in data:
        bundle = Bundle.model_validate(data)
        return Source("bundle", path, dict(bundle.days))
    status = StatusFile.model_validate(data)
    kind = "sample" if path.resolve() == SAMPLE_PATH.resolve() else "status"
    return Source(kind, path, {kst_date(status.as_of): status})


def load_score(path: Path = SCORE_PATH, allowed: tuple[Path, ...] = ALLOWED_DIRS) -> ScoreFile | None:
    if not path.exists():
        return None
    return ScoreFile.model_validate(_read(safe_input_path(path, allowed)))


def source_signature(path: str | Path) -> tuple[tuple[str, int, int], ...]:
    """화면 캐시 키: 읽는 파일(폴더면 그 아래 */freshness.json) 전부의 (상대 경로, 수정 시각 ns, 크기).

    수정 시각 최댓값만 쓰면 다른 날짜 파일을 지우거나 같은 시각으로 바꿔 넣은 것을 못 알아챈다 (#57 리뷰)."""
    path = Path(path)
    files = sorted(path.glob("*/freshness.json")) if path.is_dir() else [path]
    out = []
    for f in files:
        st = f.stat()
        out.append((f.relative_to(path).as_posix() if path.is_dir() else f.name, st.st_mtime_ns, st.st_size))
    return tuple(out)


def kst(ts: datetime) -> datetime:
    """화면에 적는 시각은 KST 로 바꿔서 쓴다 (#62 날짜 기준 · #98 리뷰). 파일은 UTC 로 와도 된다."""
    return ts.astimezone(KST)


def cell_css(value: object, colors: dict[str, str]) -> str:
    """표 칸 색 (표시 전용). 배경이 밝은 색이라 글자색도 함께 정한다 — 어두운 테마에서 흰 글자가 묻히지 않게."""
    color = colors.get(value) if isinstance(value, str) else None
    return f"background-color: {color}; color: #1f2328" if color else ""


def fmt_date(d: date | None) -> str:
    return d.strftime("%m-%d") if d else ""


def checkbox_label(item: ItemStatus) -> str:
    cb = item.checkbox
    return f"☑ {fmt_date(cb.checked_on)}".strip() if cb.checked else "☐"


def item_rows(items: list[ItemStatus]) -> list[dict]:
    """현황 표 한 줄 = 항목 하나. 값은 파일 그대로, 모양만 바꾼다."""
    return [{
        "항목": i.item_id,
        "이름": i.title,
        "상태": i.status,
        "체크박스": checkbox_label(i),
        "불일치": " · ".join(i.mismatch),
        "기한": fmt_date(i.due),
        "단계": i.phase,
        "담당": i.owner + (f" (+{' · '.join(i.together)})" if i.together else ""),
        "완료일": fmt_date(i.completed_on),
        "틀린 날": f"{i.days_wrong}일" if i.days_wrong else "",
        "근거": len(i.evidence),
        "경로": i.tier,
    } for i in items]


def filter_items(items: list[ItemStatus], *, statuses: list[str] | None = None, owners: list[str] | None = None,
                 phases: list[str] | None = None, only_mismatch: bool = False) -> list[ItemStatus]:
    """걸러 보기. 빈 목록 · None 은 '전부'."""
    out = []
    for i in items:
        if statuses and i.status not in statuses:
            continue
        if owners and i.owner not in owners:
            continue
        if phases and i.phase not in phases:
            continue
        if only_mismatch and not i.mismatch:
            continue
        out.append(i)
    return out


def digest_items(items: list[ItemStatus]) -> list[ItemStatus]:
    """제안(suggestion)이 있는 항목. 불일치 종류 순(07 4절 값 순서) → 틀린 날 많은 순 → 항목 ID."""
    def key(i: ItemStatus):
        first = min((OUT_MISMATCHES.index(m) for m in i.mismatch), default=len(OUT_MISMATCHES))
        return first, -i.days_wrong, item_id_sort_key(i.item_id)
    return sorted((i for i in items if i.suggestions), key=key)


def evidence_rows(item: ItemStatus) -> list[dict]:
    return [{
        "시각": kst(e.ts).strftime("%m-%d %H:%M"),
        "등급": GRADE_LABELS[e.grade],
        "역할": e.role,
        "채널": f"{e.channel} · {e.kind}",
        "제목": e.title or "",
        "인용": e.quote or "",
        "누가": e.actor or "",
        "확신도": e.confidence,
        "참조": e.ref,
        "출처": e.source or "",
    } for e in item.evidence]


def history_rows(item: ItemStatus) -> list[dict]:
    return [{"날짜": fmt_date(h.date), "상태": h.status, "불일치": " · ".join(h.mismatch),
             "체크박스": "☑" if h.checked else "☐"} for h in item.history]


def options(case: CaseStatus) -> dict[str, list[str]]:
    """필터 선택지. 고정 순서 기준으로, 이 케이스에 실제로 있는 값만."""
    present = {"status": {i.status for i in case.items}, "owner": {i.owner for i in case.items},
               "phase": {i.phase for i in case.items}}
    return {
        "status": [s for s in OUT_STATUSES if s in present["status"]],
        "owner": sorted(present["owner"]),
        "phase": [p for p in PHASES if p in present["phase"]],
    }


def case_rows(cases: list[CaseStatus]) -> list[dict]:
    """입사자 목록. 상태 · 불일치 숫자는 응답 summary 그대로 표시한다."""
    return [{"이름": c.name, "부서": c.department if c.department and c.department.strip() else "—", "입사일": c.start_on.isoformat(),
             "지연": c.summary.status["지연"], "진행 중": c.summary.status["진행 중"],
             **{mismatch: c.summary.mismatch[mismatch] for mismatch in OUT_MISMATCHES},
             **{status: c.summary.status[status] for status in ("완료", "늦게 완료", "예정", "해당 없음")},
             "양식": c.template_version} for c in cases]


def filter_cases(cases: list[CaseStatus], *, name: str = "", departments: list[str] | None = None,
                 delayed: bool = False, mismatch: bool = False) -> list[CaseStatus]:
    """응답 값으로 거르기만 한다. 사람 수나 완료 비율을 집계하지 않는다."""
    return [c for c in cases if name.casefold() in c.name.casefold()
            and (not departments or c.department in departments)
            and (not delayed or c.summary.status["지연"] > 0)
            and (not mismatch or any(value > 0 for value in c.summary.mismatch.values()))]


def dataframe_key(prefix: str, context: object) -> str:
    """선택 상태의 문맥을 짧고 결정론적인 키로 구분한다."""
    return f"{prefix}:{sha256(repr(context).encode('utf-8')).hexdigest()}"


def filter_select(widget, label: str, values, **kwargs) -> list:
    """선택지가 있는 필터만 그리고 빈 선택은 전체를 뜻한다."""
    return widget.multiselect(label, values, placeholder="전체", **kwargs) if values else []
