"""E3-05: StatusFile을 사람이 읽는 현황 표 · 다이제스트 · 타임라인으로 표시한다."""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from string import Formatter

from recon.item_ids import ITEM_ID_EXTRACT, is_item_id, item_id_sort_key
from recon.output import CaseStatus, StatusFile

TEMPLATES_PATH = Path(__file__).resolve().parents[2] / "prompts" / "ask_templates.md"


@dataclass(frozen=True)
class AskTemplate:
    template_id: str
    item_ids: tuple[str, ...]
    body: str


def _parse_template(heading: str, body: str) -> AskTemplate:
    match = re.fullmatch(r"(ask_\w+) — (.+)", heading)
    if not match or not body.strip():
        raise ValueError("확인 문구 템플릿 형식 오류")
    template_id, description = match.groups()
    if template_id == "ask_self":
        ids = re.search(r"\(ON-([0-9]{2,4}(?: · [0-9]{2,4})*)\)", description)
        item_ids = tuple(f"ON-{n}" for n in ids[1].split(" · ")) if ids else ()
        if any(not is_item_id(item) for item in item_ids):
            raise ValueError("확인 문구 항목 ID 오류")
    else:
        item_ids = tuple(ITEM_ID_EXTRACT.findall(description))
        allowed = {"name", "start", "due", "leader", "buddy"}
        for _, field, spec, conversion in Formatter().parse(body):
            if field is not None and (field not in allowed or spec or conversion):
                raise ValueError("확인 문구 자리 표시 오류")
    if not item_ids:
        raise ValueError("확인 문구 항목 ID 없음")
    return AskTemplate(template_id, item_ids, body.strip())


def load_templates(path: Path = TEMPLATES_PATH) -> dict[str, AskTemplate]:
    text = path.read_text(encoding="utf-8")
    sections = re.split(r"^## (.+)\r?$", text, flags=re.MULTILINE)
    if len(sections) == 1:
        raise ValueError("확인 문구 템플릿 없음")
    templates = {}
    for heading, body in zip(sections[1::2], sections[2::2], strict=True):
        template = _parse_template(heading, body)
        for item_id in template.item_ids:
            if item_id in templates:
                raise ValueError("확인 문구 항목 ID 중복")
            templates[item_id] = template
    return templates


def _cell(value: object) -> str:
    text = "—" if value is None else str(value)
    return (text.replace("\\", "\\\\").replace("|", "\\|")
            .replace("\r\n", "\n").replace("\r", "\n").replace("\n", "<br>"))


def _checked(checked: bool, checked_on: date | None = None) -> str:
    text = "체크" if checked else "미체크"
    return f"{text} ({checked_on.isoformat()})" if checked_on else text


def status_table(case: CaseStatus) -> str:
    rows = ["| 항목 ID | 이름 | 단계 | 담당 | 기한 | 상태 | 체크박스(체크일) | 불일치 | 누적 불일치 일수 |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for item in sorted(case.items, key=lambda x: item_id_sort_key(x.item_id)):
        values = (item.item_id, item.title, item.phase, item.owner, item.due, item.status,
                  _checked(item.checkbox.checked, item.checkbox.checked_on),
                  ", ".join(item.mismatch) or "없음", item.days_wrong)
        rows.append("| " + " | ".join(_cell(value) for value in values) + " |")
    return "\n".join(rows)


def _drafts(case: CaseStatus, templates: Mapping[str, AskTemplate] | None) -> list[str]:
    if templates is None:
        return ["템플릿을 읽지 못함"]
    drafts, self_ids = [], []
    for item in sorted(case.items, key=lambda x: item_id_sort_key(x.item_id)):
        if item.tier != "manual" or not item.applies or item.status != "지연":
            continue
        template = templates.get(item.item_id)
        if template is None:
            continue
        if template.template_id == "ask_self":
            self_ids.append(item.item_id)
        else:
            body = template.body.format(name=case.name, start=case.start_on.isoformat(),
                                        due=item.due.isoformat() if item.due else "—",
                                        leader="리더", buddy="버디")
            drafts.append(f"{item.item_id}\n\n{body}")
    if self_ids:
        drafts.append("본인 확인 필요: " + ", ".join(self_ids))
    return drafts


def _single_line(text: str) -> str:
    return text.replace("\r\n", " ").replace("\r", " ").replace("\n", " ")


def digest(case: CaseStatus, templates: Mapping[str, AskTemplate] | None) -> str:
    """이미 판정된 지연과 제안 문구만 표시한다."""
    groups: dict[str, list[str]] = {key: [] for key in
                                 ("체크 제안", "막힘 신호", "지연", "근거 확인", "날짜 차이", "확인 문구 초안")}
    actions = {"check": "체크 제안", "ask": "막힘 신호", "review": "근거 확인", "fix_date": "날짜 차이"}
    for item in sorted(case.items, key=lambda x: item_id_sort_key(x.item_id)):
        for suggestion in item.suggestions:
            groups[actions[suggestion.action]].append(_single_line(f"{item.item_id} · {suggestion.text}"))
        if item.status == "지연":
            groups["지연"].append(_single_line(f"{item.item_id} · {item.title} · {item.due or '—'} · {item.owner}"))
    groups["확인 문구 초안"] = _drafts(case, templates)
    return "\n\n".join(f"#### {key}\n\n" + ("\n\n".join(values) or "없음")
                        for key, values in groups.items())


def timeline(case: CaseStatus) -> str:
    rows = []
    for item in case.items:
        suggested, checked = False, False
        for history in sorted(item.history, key=lambda x: x.date):
            restored = suggested and history.checked and not checked
            line = (f"{history.date:%m-%d} · {item.item_id} {item.title} · {history.status} · "
                    f"{', '.join(history.mismatch) or '없음'} · {_checked(history.checked)}")
            if restored:
                line += " · 다시 확인 후 완료"
            rows.append((history.date, item_id_sort_key(item.item_id), line))
            suggested = suggested or "체크 제안" in history.mismatch
            checked = history.checked
    return "\n".join(f"- {line}" for _, _, line in sorted(rows)) or "없음"


def render(status: StatusFile, templates: Mapping[str, AskTemplate] | None) -> str:
    parts = [f"# 온보딩 현황\n\nas_of: {status.as_of.isoformat()} · runner: {status.runner}"
             f" · rules_version: {status.rules_version}"]
    for case in sorted(status.cases, key=lambda x: x.case_id):
        summary = digest(case, templates)
        parts.extend([f"## {case.name} ({case.case_id})", "### 현황 표\n\n" + status_table(case),
                      "### 다이제스트\n\n" + summary, "### 타임라인\n\n" + timeline(case)])
    return "\n\n".join(parts) + "\n"


def report_path(day: date, run_dir: Path) -> Path:
    return run_dir / day.isoformat() / "report.md"


def write_report(status: StatusFile, path: Path) -> None:
    try:
        templates = load_templates()
    except (OSError, UnicodeError, ValueError):
        templates = None
    text = render(status, templates)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8", newline="\n")
