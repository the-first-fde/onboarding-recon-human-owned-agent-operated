"""채점: 지표 M1~M5 (docs/05_evaluation.md 3절). 백로그: E5-02 (박정현).

python -m eval.score                                   # out/replay/pipeline 의 11-23 → out/score.json · out/score.md
python -m eval.score --run out/replay/baseline         # 기준선(체크박스만 믿음)도 같은 방식으로
python -m eval.score --compare out/replay/baseline     # 보고서에 기준선 M1 · M2 를 나란히

입력은 리플레이의 status.json(07 계약)과 정답 CSV(`scripts/build_ground_truth.py`), 증거 라벨(`data/mock/labels.jsonl`, M5)이다.
판정은 다시 하지 않는다: 파일의 status · completed_on · history · days_wrong · evidence 를 정답과 비교만 한다.

- M1 상태 일치: 11-23 56개 항목. 「다시 확인 후 완료」는 이력이라 증거일과 기한으로 완료 · 늦게 완료로 바꿔 비교한다 (2절).
  자동(auto) 항목은 판정 파일이 아니라 증거 규칙(rules/evidence_rules.yaml)의 tier 로 정한다 (37개). 파일에 없으면 틀림.
- M2 완료일 일치: 정답이 완료 · 늦게 완료인 항목에서 completed_on 이 같은 수.
- M3 선행일: ON-38 · ON-24 · ON-15 의 (실제 체크일 − history 에서 처음 「체크 제안」이 나온 날). 없으면 null (관측 불가).
- M4 체크박스 오류일: 항목별 days_wrong 합 (07 4절: 체크박스가 실제 상태와 달랐던 날 수).
- M5 오탐: 등급 B 증거 가운데 라벨에 없는 항목에 붙은 것 (distractors 포함).
측정 조건은 최신화 채점과 같다 (전체 기간 · 마지막 날 · run.json). 초안 관련 제한은 status.json 과 무관해 보지 않는다.
더해서 정답 CSV 의 대상(채다온 E-15) · 기준 시각(11-23 18:00 KST)이어야 하고, --compare 기준선도 같은 조건 + 판정기 baseline.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

import yaml

from eval.item_ids import DATAPACK_ITEM_IDS
from eval.freshness_score import FULL_TO, _inside, replay_conditions
from recon.item_ids import item_id_sort_key
from recon.clock import KST, DAILY_AT, daily_cutoff
from recon.output import M1, CaseStatus, Count, ItemStatus, ScoreFile, StatusFile, WrongItem, status_path, write_json

ROOT = Path(__file__).resolve().parents[1]
TRUTH_DAY = FULL_TO                                     # 정답 CSV(03 4절)는 11-23 18:00 기준 표다
TRUTH_AT = DAILY_AT                                  # 리플레이 실행 시각 (eval.replay DEFAULT_AT)
TRUTH_CASE = "E-15"                                     # 정답 CSV 의 입사자 채다온 (docs/07 3절 case_id)
RULES = ROOT / "rules" / "evidence_rules.yaml"
DONE = ("완료", "늦게 완료")
RECHECK = "다시 확인 후 완료"                            # 판정 상태가 아니라 이력 (docs/02 2절 · 05 2절)
M3_ITEMS = ("ON-38", "ON-24", "ON-15")
SUGGEST = "체크 제안"
# 05 2절 「관측 불가 사례」 · 1절 정답 파생. 정답은 고치지 않고 틀린 줄 옆에 이유만 적는다
NOTES = {
    "ON-15": "관측 불가: 흔적 없음 (대면 · 경영관리팀 스페이스)",
    "ON-24": "관측 불가: 리더 개인 메시지 (S4)",
    "ON-38": "관측 불가: 총무 개인 메시지 (S4)",
    "ON-44": "정답 파생 이벤트 (03-derived) — 발견이 아니라 엔진 동작 확인",
}
# status.json 과 상관없는 실행 제한 (수정 초안 · 최신화 파일). 상태 채점의 측정 조건에서 뺀다
STATUS_IGNORED_LIMITS = frozenset({"draft_disabled", "draft_cache_miss", "draft_failed", "freshness_failed"})


@dataclass(frozen=True)
class Result:
    score: ScoreFile
    case: CaseStatus
    runner: str
    auto_ids: tuple[str, ...]
    date_misses: tuple[str, ...] = ()          # M2 에서 완료일이 다른 항목 (보고서용)
    false_positives: tuple[str, ...] = ()      # M5 오탐 증거 (보고서용)


def read_truth(path: Path) -> dict[str, dict]:
    rows = list(csv.DictReader(path.open(encoding="utf-8", newline="")))
    if len(rows) != len(DATAPACK_ITEM_IDS) or {r["item_id"] for r in rows} != DATAPACK_ITEM_IDS:
        raise ValueError(f"정답 CSV 는 56개 항목이어야 합니다: {len(rows)}행")
    return {r["item_id"]: r for r in rows}


def read_labels(path: Path) -> dict[str, set[str]]:
    labels: dict[str, set[str]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            labels.setdefault(row["ref"], set()).update(row["items"])
    return labels


def truth_status(row: dict) -> str:
    """정답 상태. 「다시 확인 후 완료」는 증거일(completed_on)이 기한 안이면 완료, 넘으면 늦게 완료 (05 2절 표)."""
    if row["status"] != RECHECK:
        return row["status"]
    return "늦게 완료" if row["due"] and row["completed_on"] > row["due"] else "완료"


def lead_days(item: ItemStatus | None) -> int | None:
    """실제 체크일 − 처음 체크 제안한 날. 제안이 없었거나 아직 체크 전이면 None (관측 불가)."""
    if item is None or not item.checkbox.checked_on:
        return None
    first = next((h.date for h in item.history if SUGGEST in h.mismatch), None)
    return (item.checkbox.checked_on - first).days if first else None


def auto_items(path: Path = RULES) -> tuple[str, ...]:
    """자동 판정 항목 = 증거 규칙의 tier: auto. 판정 파일의 tier 를 쓰면 빠지거나 잘못 적힌 항목이 분모에서 사라진다."""
    rules = yaml.safe_load(path.read_text(encoding="utf-8"))["items"]
    return tuple(sorted((r["id"] for r in rules if r["tier"] == "auto" and r["id"] in DATAPACK_ITEM_IDS), key=item_id_sort_key))


def score(status: StatusFile, truth: dict[str, dict], labels: dict[str, set[str]],
          auto_ids: tuple[str, ...] | None = None) -> Result:
    if len(status.cases) != 1:
        raise ValueError(f"케이스가 하나인 리플레이만 채점합니다: {len(status.cases)}개")
    case = status.cases[0]
    items = {i.item_id: i for i in case.items}
    auto_ids = auto_items() if auto_ids is None else tuple(sorted(auto_ids, key=item_id_sort_key))
    if not set(auto_ids) <= set(truth):
        raise ValueError("자동 항목이 정답 CSV 에 없습니다")
    wrong, m1_all, m1_auto, m2, date_misses = [], 0, 0, Count(match=0, total=0), []
    for item_id, row in sorted(truth.items(), key=lambda pair: item_id_sort_key(pair[0])):
        expected, item = truth_status(row), items.get(item_id)
        judged = item.status if item else "없음"
        if judged == expected:
            m1_all += 1
            m1_auto += item_id in auto_ids
        else:
            wrong.append(WrongItem(item_id=item_id, truth=expected, judged=judged, reason=NOTES.get(item_id, "")))
        if expected in DONE:
            same_day = bool(item and item.completed_on and item.completed_on.isoformat() == row["completed_on"])
            m2 = Count(match=m2.match + same_day, total=m2.total + 1)
            if not same_day:
                got = item.completed_on.isoformat() if item and item.completed_on else "-"
                date_misses.append(f"{item_id} (정답 {row['completed_on']} · 판정 {got})")
    false_positives = [f"{item.item_id} ← {e.ref} ({e.role}, 라벨 {' · '.join(sorted(labels.get(e.ref, ()))) or '없음'})"
                       for item in case.items for e in item.evidence
                       if item.item_id in DATAPACK_ITEM_IDS and e.grade == "B" and item.item_id not in labels.get(e.ref, set())]
    result = ScoreFile(
        as_of=status.as_of,
        m1=M1(auto=Count(match=m1_auto, total=len(auto_ids)), all=Count(match=m1_all, total=len(truth))),
        m2=m2,
        m3={i: lead_days(items.get(i)) for i in M3_ITEMS},
        m4={"item_days": sum(i.days_wrong for i in case.items if i.item_id in DATAPACK_ITEM_IDS)},
        m5={"false_positive": len(false_positives)},
        wrong=wrong,
    )
    return Result(result, case, status.runner, auto_ids, tuple(date_misses), tuple(false_positives))


def status_conditions(run: Path, day: date, status: StatusFile, *, runner: str | None = None) -> list[str]:
    """측정 조건. runner 를 주면 그 판정기여야 한다 (--compare 기준선은 baseline)."""
    reasons = replay_conditions(run, day, status.as_of, status.runner, ignore_limits=STATUS_IGNORED_LIMITS)
    if day != TRUTH_DAY:
        reasons.append(f"정답 CSV 는 {TRUTH_DAY} 기준 (채점한 날 {day})")
    local = status.as_of.astimezone(KST)
    if local != daily_cutoff(day):
        reasons.append(f"기준 시각이 {TRUTH_AT:%H:%M} KST 가 아님 ({local:%m-%d %H:%M})")
    cases = [c.case_id for c in status.cases]
    if cases != [TRUTH_CASE]:
        reasons.append(f"정답 CSV 대상({TRUTH_CASE})이 아닌 케이스: {' · '.join(cases) or '없음'}")
    if runner and status.runner != runner:
        reasons.append(f"판정기가 {runner} 가 아님 ({status.runner})")
    return reasons


def _pct(c: Count) -> str:
    return f"{c.match}/{c.total}" + (f" ({c.match / c.total:.0%})" if c.total else "")


def render(r: Result, run: Path, conditions: list[str], baseline: Result | None = None,
           baseline_conditions: list[str] | None = None) -> str:
    s, day = r.score, TRUTH_DAY
    lines = [f"# 온보딩 상태 채점 — {day} (M1~M5)", "",
             f"- 입력: `{run.name}/{day}/status.json` (판정기 {r.runner}) · 정답 `chae_daon_{day}.csv` · 라벨 `labels.jsonl`",
             "- 기준: docs/05_evaluation.md 2절(정답 해석) · 3절(지표). 「다시 확인 후 완료」는 증거일 기준으로 바꿔 비교", ""]
    if conditions:
        lines += ["> **기능 검증용 — 실제 측정값으로 쓰지 않는다.**", ">"] + [f"> - {c}" for c in conditions] + [""]
    else:
        lines += ["- 실행 조건: 전체 기간 · 마지막 날 · 실행 조건 충족 → 측정", ""]
    if baseline and baseline_conditions:
        lines += ["> **기준선 비교도 기능 검증용 — 기준선이 측정 조건 미달.**", ">"]
        lines += [f"> - {c}" for c in baseline_conditions] + [""]
    head = ["| 지표 | 이 실행 |"] + (["기준선 (체크박스만) |"] if baseline else [])
    lines += [" ".join(head), "|---|---|" + ("---|" if baseline else "")]
    rows = [("M1 상태 일치 (전체)", _pct(s.m1.all), baseline and _pct(baseline.score.m1.all)),
            (f"M1 상태 일치 (자동 {len(r.auto_ids)}개)", _pct(s.m1.auto), baseline and _pct(baseline.score.m1.auto)),
            ("M2 완료일 일치", _pct(s.m2), baseline and _pct(baseline.score.m2)),
            ("M4 체크박스 오류일 (항목 · 일)", str(s.m4["item_days"]), None),
            ("M5 오탐 (등급 B)", str(s.m5["false_positive"]), None)]
    for name, mine, base in rows:
        lines.append(f"| {name} | {mine} |" + (f" {base or '—'} |" if baseline else ""))
    lines += ["", "## M2 완료일이 다른 항목", ""] + ([f"- {x}" for x in r.date_misses] or ["- 없음"])
    lines += ["", "## M5 오탐 (등급 B 증거가 라벨에 없는 항목에 붙음)", ""]
    lines += [f"- {x}" for x in r.false_positives] or ["- 없음"]
    lines += ["", "## M3 선행일 (실제 체크일 − 처음 체크 제안한 날)", ""]
    lines += [f"- {i}: " + (f"{v}일" if v is not None else "관측 불가 (체크 제안 없음)") for i, v in s.m3.items()]
    lines += ["", f"## M1 틀린 항목 ({len(s.wrong)})", "", "| 항목 | 정답 | 판정 | 비고 |", "|---|---|---|---|"]
    lines += [f"| {w.item_id} | {w.truth} | {w.judged} | {w.reason} |" for w in s.wrong]
    if baseline:
        mine, base = {w.item_id for w in s.wrong}, {w.item_id for w in baseline.score.wrong}
        lines += ["", "## 기준선과 차이", "",
                  f"- 기준선만 틀린 항목 ({len(base - mine)}): " + (" · ".join(sorted(base - mine)) or "없음"),
                  f"- 이 실행만 틀린 항목 ({len(mine - base)}): " + (" · ".join(sorted(mine - base)) or "없음")]
    return "\n".join(lines) + "\n"


def _load(run: Path, day: date | None, truth, labels, auto_ids) -> tuple[Result, date, StatusFile]:
    days = sorted(p.parent.name for p in run.glob("*/status.json"))
    if not days:
        raise FileNotFoundError("status.json 이 없음")
    day = day or date.fromisoformat(days[-1])
    status = StatusFile.model_validate_json(status_path(day, run).read_text(encoding="utf-8"))
    return score(status, truth, labels, auto_ids), day, status


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="온보딩 상태 채점 M1~M5 → out/score.json · out/score.md")
    ap.add_argument("--run", type=Path, help="리플레이 출력 폴더 (out 아래, 기본 out/replay/pipeline)")
    ap.add_argument("--compare", type=Path, help="나란히 볼 기준선 폴더 (out 아래, 예: out/replay/baseline)")
    ap.add_argument("--truth", type=Path, help="정답 CSV (data 아래, 기본 data/ground_truth/chae_daon_2026-11-23.csv)")
    ap.add_argument("--labels", type=Path, help="증거 라벨 (data 아래, 기본 data/mock/labels.jsonl)")
    ap.add_argument("--day", type=date.fromisoformat, help="채점할 날 (기본: 실행의 마지막 날)")
    ap.add_argument("--out", type=Path, help="보고서 (out 아래, 기본 out/score.md · 옆에 같은 이름 .json)")
    args = ap.parse_args(argv)
    out_root, data_root = ROOT / "out", ROOT / "data"
    try:
        run = _inside(args.run or out_root / "replay" / "pipeline", out_root)
        compare = _inside(args.compare, out_root) if args.compare else None
        truth_path = _inside(args.truth or data_root / "ground_truth" / f"chae_daon_{TRUTH_DAY}.csv", data_root)
        labels_path = _inside(args.labels or data_root / "mock" / "labels.jsonl", data_root)
        out = _inside(args.out or out_root / "score.md", out_root)
    except (OSError, ValueError):
        print("invalid_path: --run · --compare · --out 은 out, --truth · --labels 는 data 아래", file=sys.stderr)
        return 1
    try:
        truth, labels, auto_ids = read_truth(truth_path), read_labels(labels_path), auto_items()
        result, day, status = _load(run, args.day, truth, labels, auto_ids)
        baseline, _, base_status = _load(compare, day, truth, labels, auto_ids) if compare else (None, None, None)
    except (OSError, ValueError, KeyError) as error:
        print(f"score_input_unavailable: {type(error).__name__} → "
              "python scripts/build_ground_truth.py · python -m eval.replay", file=sys.stderr)
        return 1
    try:
        conditions = status_conditions(run, day, status)
    except (OSError, ValueError) as error:
        conditions = [f"실행 정보를 읽지 못함 ({type(error).__name__})"]
    write_json(result.score, out.with_suffix(".json"))
    base_conditions: list[str] = []
    if compare:
        try:
            base_conditions = status_conditions(compare, day, base_status, runner="baseline")
        except (OSError, ValueError) as error:
            base_conditions = [f"기준선 실행 정보를 읽지 못함 ({type(error).__name__})"]
    out.write_text(render(result, run, conditions, baseline, base_conditions), encoding="utf-8", newline="\n")
    if conditions:
        print("기능 검증용 (측정 아님): " + " / ".join(conditions))
    if base_conditions:
        print("기준선 비교도 기능 검증용: " + " / ".join(base_conditions))
    s = result.score
    print(f"M1 전체 {_pct(s.m1.all)} · 자동 {_pct(s.m1.auto)} · M2 {_pct(s.m2)} · M4 {s.m4['item_days']} · "
          f"M5 {s.m5['false_positive']}" + (f" | 기준선 M1 {_pct(baseline.score.m1.all)}" if baseline else ""))
    print(f"→ {out.relative_to(ROOT.resolve()).as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
