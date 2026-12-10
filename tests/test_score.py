"""E5-02: 온보딩 상태 채점 M1~M5 (eval/score.py). 데이터팩 없이 공개 샘플 · 합성 정답으로 돈다."""
import csv
import json
from datetime import date, timedelta

import pytest

from eval import freshness_score as fs
from eval import score as sc
from recon.clock import kst_date
from recon.output import ScoreFile, StatusFile

SAMPLE = sc.ROOT / "docs" / "samples" / "status.sample.json"
FIELDS = ["item_id", "title", "owner", "with", "due", "status", "completed_on", "note"]


@pytest.fixture
def status() -> StatusFile:
    return StatusFile.model_validate_json(SAMPLE.read_text(encoding="utf-8"))


def _truth_from(status: StatusFile) -> dict[str, dict]:
    """샘플 판정을 그대로 정답으로 (모두 일치하는 기준)."""
    return {i.item_id: {"item_id": i.item_id, "title": i.title, "owner": i.owner, "with": "",
                        "due": i.due.isoformat() if i.due else "", "status": i.status,
                        "completed_on": i.completed_on.isoformat() if i.completed_on else "", "note": ""}
            for i in status.cases[0].items}


def _auto(status: StatusFile) -> tuple[str, ...]:
    """합성 정답은 샘플 항목만 있어, 자동 항목도 샘플 안에서 고른다 (실제 채점은 규칙 파일 37개)."""
    return tuple(i.item_id for i in status.cases[0].items if i.tier == "auto")


def _labels_from(status: StatusFile) -> dict[str, set[str]]:
    labels: dict[str, set[str]] = {}
    for item in status.cases[0].items:
        for e in item.evidence:
            labels.setdefault(e.ref, set()).add(item.item_id)
    return labels


@pytest.mark.parametrize("row, expected", [
    ({"status": "다시 확인 후 완료", "due": "2026-08-28", "completed_on": "2026-08-27"}, "완료"),       # ON-15
    ({"status": "다시 확인 후 완료", "due": "2026-09-01", "completed_on": "2026-09-02"}, "늦게 완료"),  # ON-24
    ({"status": "다시 확인 후 완료", "due": "", "completed_on": "2026-09-02"}, "완료"),
    ({"status": "지연", "due": "2026-08-25", "completed_on": ""}, "지연"),
])
def test_truth_status_turns_recheck_history_into_status(row, expected):
    assert sc.truth_status(row) == expected


def test_score_all_match_when_truth_equals_file(status):
    r = sc.score(status, _truth_from(status), _labels_from(status), _auto(status))
    items = status.cases[0].items
    assert (r.score.m1.all.match, r.score.m1.all.total) == (len(items), len(items))
    assert r.score.m1.auto.total == sum(i.tier == "auto" for i in items) == r.score.m1.auto.match
    done = [i for i in items if i.status in sc.DONE]
    assert (r.score.m2.match, r.score.m2.total) == (len(done), len(done))
    assert r.score.wrong == [] and r.score.m5 == {"false_positive": 0}
    assert r.score.m4 == {"item_days": sum(i.days_wrong for i in items)}          # 파일 값 합
    ScoreFile.model_validate(r.score.model_dump())                                  # 계약 통과


def test_score_marks_wrong_items_with_unobservable_notes(status):
    truth = _truth_from(status)
    item_id = next(iter(truth))
    truth[item_id] = truth[item_id] | {"status": "해당 없음"}
    truth["ON-15"] = {"item_id": "ON-15", "due": "2026-08-28", "status": "다시 확인 후 완료",
                      "completed_on": "2026-08-27"}
    r = sc.score(status, truth, _labels_from(status), _auto(status))
    wrong = {w.item_id: w for w in r.score.wrong}
    assert wrong[item_id].truth == "해당 없음" and wrong[item_id].judged != "해당 없음"
    assert (wrong["ON-15"].truth, wrong["ON-15"].judged) == ("완료", "없음")
    assert wrong["ON-15"].reason.startswith("관측 불가")
    assert r.score.m2.total == r.score.m2.match + 1 and r.date_misses[-1].startswith("ON-15")


def test_auto_items_come_from_rules_not_the_judged_file(status):
    auto = sc.auto_items()
    assert len(auto) == 37 and "ON-38" not in auto                                # S4 뒤 자동 37개 (규칙 머리말)
    truth = _truth_from(status)
    gone = _auto(status)[0]
    items = [i for i in status.cases[0].items if i.item_id != gone]               # 파일에서 빠진 자동 항목
    mislabeled = items[0].model_copy(update={"tier": "manual"}) if items[0].tier == "auto" else items[0]
    case = status.cases[0].model_copy(update={"items": [mislabeled, *items[1:]]})
    r = sc.score(status.model_copy(update={"cases": [case]}), truth, _labels_from(status), _auto(status))
    assert r.score.m1.auto.total == len(_auto(status))                            # 분모는 그대로
    assert r.score.m1.auto.match == len(_auto(status)) - 1                         # 빠진 항목은 틀림
    assert any(w.item_id == gone and w.judged == "없음" for w in r.score.wrong)
    with pytest.raises(ValueError, match="정답 CSV"):
        sc.score(status, truth, {}, ("ON-99",))


def test_status_conditions_check_case_time_and_runner(tmp_path, status):
    day = kst_date(status.as_of)
    base = sc.status_conditions(tmp_path, day, status)
    assert not any("케이스" in c or "기준 시각" in c for c in base)               # 샘플은 E-15 · 18:00
    other = status.model_copy(update={
        "as_of": status.as_of.replace(hour=9),
        "cases": [status.cases[0].model_copy(update={"case_id": "S-01"})]})
    reasons = sc.status_conditions(tmp_path, day, other, runner="baseline")
    assert "기준 시각이 18:00 KST 가 아님 (09-03 09:00)" in reasons
    assert "정답 CSV 대상(E-15)이 아닌 케이스: S-01" in reasons
    assert "판정기가 baseline 가 아님 (sample)" in reasons


def test_m5_counts_grade_b_evidence_outside_labels(status):
    labels = _labels_from(status)
    b = [(i.item_id, e.ref) for i in status.cases[0].items for e in i.evidence if e.grade == "B"]
    assert b, "샘플에 등급 B 증거가 있어야 한다"
    labels[b[0][1]] = {"ON-99"}
    r = sc.score(status, _truth_from(status), labels, _auto(status))
    assert r.score.m5 == {"false_positive": 1} and r.false_positives[0].startswith(f"{b[0][0]} ← {b[0][1]}")


def test_m3_lead_days_from_first_check_suggestion(status):
    item = next(i for i in status.cases[0].items if any(sc.SUGGEST in h.mismatch for h in i.history))
    assert sc.lead_days(item) is None                                   # 아직 체크 전 → 관측 불가
    first = next(h.date for h in item.history if sc.SUGGEST in h.mismatch)
    checked = item.model_copy(update={"checkbox": item.checkbox.model_copy(
        update={"checked": True, "checked_on": date(2026, 9, 14)})})
    assert sc.lead_days(checked) == (date(2026, 9, 14) - first).days
    assert sc.lead_days(None) is None


def test_score_refuses_multi_case_files(status):
    two = status.model_copy(update={"cases": status.cases * 2})
    with pytest.raises(ValueError, match="케이스가 하나"):
        sc.score(two, {}, {})


def test_replay_conditions_ignore_limits_unrelated_to_status(tmp_path, monkeypatch):
    monkeypatch.setattr(fs, "ROOT", tmp_path)
    run = tmp_path / "out/replay/pipeline"
    run.mkdir(parents=True)
    full = [(fs.FULL_FROM + timedelta(days=n)).isoformat() for n in range(106)]
    (run / "manifest.json").write_text(json.dumps({
        "schema_version": "1.0", "generated_at": "2026-12-01T18:00:00+09:00", "from": "2026-08-10",
        "to": "2026-11-23", "at": "18:00", "cases": [], "dates": full, "runner": "pipeline", "mapper": None,
        "rules_version": "합성"}), encoding="utf-8")
    (run / "run.json").write_text(json.dumps({
        "schema_version": "1.0", "generated_at": "2026-12-01T18:00:00+09:00", "runner": "pipeline",
        "from": "2026-08-10", "to": "2026-11-23", "at": "18:00", "full_range": True, "mapper_mode": "cached",
        "drafter_mode": "none", "api_calls": 0, "blocked_events": 0, "cache_hits": 0, "cache_writes": 0,
        "freshness_failed": [], "limits": ["draft_disabled", "call_budget_exceeded"]}), encoding="utf-8")
    as_of = StatusFile.model_validate_json(SAMPLE.read_text(encoding="utf-8")).as_of.replace(month=11, day=23)
    args = (run, fs.FULL_TO, as_of, "pipeline")
    assert fs.replay_conditions(*args) == ["실행 조건 미달: draft_disabled · call_budget_exceeded"]
    assert fs.replay_conditions(*args, ignore_limits=sc.STATUS_IGNORED_LIMITS) == [
        "실행 조건 미달: call_budget_exceeded"]                                    # 매퍼 상한은 상태에도 영향


@pytest.fixture
def repo(tmp_path, monkeypatch, status):
    """합성 저장소: 샘플을 out/replay/pipeline/<날짜>/status.json 으로, 56행 합성 정답 · 라벨을 data 로."""
    day = kst_date(status.as_of)
    folder = tmp_path / "out/replay/pipeline" / day.isoformat()
    folder.mkdir(parents=True)
    (folder / "status.json").write_text(SAMPLE.read_text(encoding="utf-8"), encoding="utf-8")
    truth = _truth_from(status)
    rows = [truth.get(f"ON-{n:02d}", {"item_id": f"ON-{n:02d}", "title": "합성", "owner": "인사", "with": "",
                                      "due": "", "status": "예정", "completed_on": "", "note": ""})
            for n in range(1, 57)]
    (tmp_path / "data/ground_truth").mkdir(parents=True)
    with (tmp_path / f"data/ground_truth/chae_daon_{sc.TRUTH_DAY}.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    (tmp_path / "data/mock").mkdir(parents=True)
    (tmp_path / "data/mock/labels.jsonl").write_text("\n".join(
        json.dumps({"ref": ref, "items": sorted(items)}) for ref, items in _labels_from(status).items()),
        encoding="utf-8")
    monkeypatch.setattr(sc, "ROOT", tmp_path)
    monkeypatch.setattr(fs, "ROOT", tmp_path)
    return tmp_path


def test_cli_writes_contract_json_and_flags_non_measurement(repo, capsys, status):
    assert sc.main([]) == 0
    result = ScoreFile.model_validate_json((repo / "out/score.json").read_text(encoding="utf-8"))
    n = len(status.cases[0].items)
    assert result.m1.all.total == 56 and result.m1.all.match == n             # 나머지 52개는 파일에 없음
    text = (repo / "out/score.md").read_text(encoding="utf-8")
    assert "기능 검증용" in text and "manifest.json 없음" in text and f"정답 CSV 는 {sc.TRUTH_DAY} 기준" in text
    out = capsys.readouterr().out
    assert "M1 전체" in out and str(repo) not in out                           # 로컬 절대 경로를 찍지 않는다


def test_cli_compare_and_guards(repo, capsys):
    import shutil
    shutil.copytree(repo / "out/replay/pipeline", repo / "out/replay/baseline")
    assert sc.main(["--compare", str(repo / "out/replay/baseline")]) == 0
    text = (repo / "out/score.md").read_text(encoding="utf-8")
    assert "기준선 (체크박스만)" in text
    assert "기준선 비교도 기능 검증용" in text and "판정기가 baseline 가 아님 (sample)" in text   # 기준선도 조건 검사
    assert "기준선 비교도 기능 검증용" in capsys.readouterr().out
    assert sc.main(["--run", str(repo / "data")]) == 1                          # out 밖
    assert "invalid_path" in capsys.readouterr().err
    (repo / "data/mock/labels.jsonl").unlink()
    assert sc.main(["--out", str(repo / "out/y.md")]) == 1 and not (repo / "out/y.md").exists()


def test_read_truth_needs_56_unique_rows(tmp_path):
    path = tmp_path / "t.csv"
    path.write_text(",".join(FIELDS) + "\nON-01,a,인사,,,완료,,\n", encoding="utf-8")
    with pytest.raises(ValueError, match="56개"):
        sc.read_truth(path)


def test_s5_new_items_do_not_change_any_baseline_metric(status):
    from recon.output import CaseStatus, ItemStatus
    original = status.cases[0]
    base = next(item for item in original.items if any(e.grade == 'B' for e in item.evidence))
    additions = []
    for item_id in ('ON-57', 'ON-100'):
        data = base.model_dump()
        data['item_id'] = item_id
        data['days_wrong'] = 7
        data['mismatch'] = ['체크 제안']
        data['history'] = [{'date': date(2026, 9, 3), 'status': data['status'],
                            'mismatch': ['체크 제안'], 'checked': data['checkbox']['checked']}]
        additions.append(ItemStatus.model_validate(data))
    items = original.items + additions
    extended = original.model_copy(update={'items': items, 'summary': CaseStatus.summarize(items)})
    extended = CaseStatus.model_validate(extended.model_dump())
    extra_status = status.model_copy(update={'cases': [extended]})
    truth = _truth_from(status)
    labels = _labels_from(status)
    baseline = sc.score(status, truth, labels, _auto(status)).score
    actual = sc.score(extra_status, truth, labels, _auto(status)).score
    assert actual.model_dump() == baseline.model_dump()
