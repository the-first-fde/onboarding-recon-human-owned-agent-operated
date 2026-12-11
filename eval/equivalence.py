"""E8-25 source comparison. Offline cache reads; reports contain no payload values.

Exit codes: 0 = selected primary source comparisons equal (rendering unverified),
1 = comparison difference, 2 = invalid inputs, 3 = incomplete evidence or an
equal auxiliary snapshot diagnostic. Differences take precedence over incompleteness.
For live client comparisons, any client invocation failure means incomplete (3),
even if another pair differs. Invalid responses differ (1); setup/unexpected CLI
errors are comparison_failed (2). No automatic retries are added.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, timedelta
import hashlib
from importlib.util import find_spec
import json
import os
from pathlib import Path
import tempfile
from typing import Sequence

import yaml

from recon.item_ids import item_id_sort_key
from recon.access import FailClosedError, GuardedClient, ModelInputBlocked
from recon.collectors import MockCollector
from recon import notion_normalize
from recon.drafter import CachedClient, DRAFT_MODEL, PROMPT_VERSION, Drafter
from recon.judge import KST
from recon.clock import daily_cutoff, kst_date
from recon.knowledge import KnowledgeBase, KnowledgeError, load_knowledge
from recon.notion import AllowEntry
from recon.notion_live import (LiveRunError, NOTION_PREFIX, _unlinked_attempts, fold,
                               load_observations, run_live)
from recon.notion_normalize import (NotionFetch, NotionReadError, checked_path,
                                    to_knowledge_text, write_snapshot)
from recon.output import Decision, freshness_path, read_freshness, write_json
from recon.proposals import TARGET_DOCS, build_freshness
from recon.reflection import load_decisions
from ui import freshness_data as ui

ROOT = Path(__file__).resolve().parents[1]
EXCLUDED_FIELDS = {
    "KMS": ["KnowledgeDoc.path", "source", "title"],
    "FreshnessFile": ["knowledge_version 의 앞머리 notion · (나머지 문자열은 비교)"],
    "화면": ["지식: {knowledge_version} 캡션의 같은 앞머리"],
    "파일": ["출력 폴더 이름", "리플레이 전용 run.json", "bundle.json", "status.json"],
    "관측": ["LangSmith 실행 ID", "소요 시간"],
}
BOUNDARIES = ("B2", "B3", "B5", "B7")
WINDOWS_DEVICES = frozenset({"CON", "PRN", "AUX", "NUL"} |
                            {f"{prefix}{n}" for prefix in ("COM", "LPT") for n in range(1, 10)})


def _unrun_boundaries(reason: str = "not_reached") -> dict:
    return {boundary: {"status": "not_run", "reason": reason} for boundary in BOUNDARIES}


def _lf(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def text_hash(text: str) -> str:
    return hashlib.sha256(_lf(text).encode("utf-8")).hexdigest()


def _digest(value) -> str:
    return text_hash(json.dumps(value, ensure_ascii=False, sort_keys=True))


def _file_hash(path: Path) -> str:
    path = input_path(path)
    return text_hash(path.read_text(encoding="utf-8"))[:12]


def _no_links(path: Path) -> None:
    path = path.absolute()
    if any(p.is_symlink() or (hasattr(p, "is_junction") and p.is_junction())
           for p in (path, *path.parents)):
        raise ValueError("invalid_path")
    if path.is_dir():
        for child in path.iterdir():
            _no_links(child)


def _checkout_roots() -> tuple[Path, ...]:
    roots = [ROOT]
    git_dir = ROOT / ".git"
    if git_dir.is_file():
        _no_links(git_dir)
        marker = git_dir.read_text(encoding="utf-8").strip()
        if not marker.startswith("gitdir: "):
            raise ValueError("invalid_path")
        git_dir = Path(os.path.realpath(ROOT / marker.removeprefix("gitdir: ")))
        common_file = git_dir / "commondir"
        _no_links(common_file)
        git_dir = Path(os.path.realpath(
            git_dir / common_file.read_text(encoding="utf-8").strip()))
    if git_dir.is_dir():
        roots.append(git_dir.parent)
        for marker in sorted((git_dir / "worktrees").glob("*/gitdir")):
            _no_links(marker)
            checkout_git = Path(marker.read_text(encoding="utf-8").strip())
            if not checkout_git.is_absolute() or checkout_git.name != ".git":
                raise ValueError("invalid_path")
            roots.append(checkout_git.parent)
    return tuple(roots)


def input_path(path: Path, *, missing_ok: bool = False) -> Path | None:
    """Select input paths from checkout directory listings, never from the argument."""
    try:
        path = Path(path)
        if ".." in path.parts:
            raise ValueError("invalid_path")
        parts = Path(os.path.abspath(path)).parts
        names = tuple(os.path.normcase(part) for part in parts)
        for checkout in _checkout_roots():
            root = Path(os.path.abspath(checkout))
            prefix = tuple(os.path.normcase(part) for part in root.parts)
            if names[:len(prefix)] != prefix:
                continue
            current = root
            for index in range(len(prefix), len(parts)):
                with os.scandir(current) as entries:
                    entry = next((entry for entry in entries
                                  if os.path.normcase(entry.name) == names[index]), None)
                if entry is None:
                    if missing_ok and index == len(parts) - 1:
                        return None
                    raise ValueError("invalid_path")
                current = Path(entry.path)
                if entry.is_symlink() or (hasattr(current, "is_junction")
                                          and current.is_junction()):
                    raise ValueError("invalid_path")
            # Retain rejection of links inside input directories as well.
            _no_links(current)
            return current
    except (ValueError, OSError):
        pass
    raise ValueError("invalid_path") from None


def output_path(path: Path) -> Path:
    try:
        # Inspect original components before OS-specific resolution can trim them.
        if any(part.endswith((".", " ")) or part.split(".", 1)[0].upper() in WINDOWS_DEVICES
               for part in Path(path).parts if part not in (".", "..")):
            raise ValueError
        result = checked_path(path)
        _no_links(result)
        # checked_path also rejects junctions and links in parent directories.
        if any(any(c in p for c in '<>:"|?*') or p.endswith((".", " "))
               for p in result.relative_to(notion_normalize.OUT_ROOT.resolve()).parts):
            raise ValueError
        return result
    except (ValueError, OSError):
        raise ValueError("invalid_path") from None


def input_fingerprints(mock_dir: Path, rules_path: Path, cache_dir: Path,
                       decisions: Path | None) -> dict:
    mock_dir = input_path(mock_dir)
    rules_path = input_path(rules_path)
    cache_dir = input_path(cache_dir, missing_ok=True)
    decisions = input_path(decisions, missing_ok=True) if decisions is not None else None
    files = sorted(cache_dir.glob("*.json")) if cache_dir is not None else []
    return {
        **{name: _file_hash(mock_dir / name) for name in
           ("cases.json", "events.jsonl", "distractors.jsonl", "checklist.jsonl")},
        "rules": _file_hash(rules_path),
        "cache": text_hash("".join(input_path(p).read_text(encoding="utf-8") for p in files))[:12],
        "cache_count": len(files), "model": DRAFT_MODEL, "prompt_version": PROMPT_VERSION,
        "decisions": _file_hash(decisions) if decisions is not None else text_hash("")[:12],
    }


def kms_view(kb: KnowledgeBase) -> dict:
    result = {}
    for doc in kb.docs:
        result.setdefault(doc.id, {})[doc.version] = {
            "kind": doc.kind, "effective_from": doc.effective_from.isoformat(),
            "effective_to": doc.effective_to.isoformat() if doc.effective_to else None,
            "item_ids": list(doc.item_ids), "access_scope": doc.access_scope,
            "body": text_hash(doc.body),
        }
    return result


class RecordingClient:
    def __init__(self, inner):
        self.inner = inner
        self.model = inner.model
        self.calls: list[dict[str, str]] = []

    def complete(self, system: str, user: str) -> str:
        self.calls.append({"system": text_hash(system), "user": text_hash(user)})
        return self.inner.complete(system, user)


def business_view(doc) -> dict | None:
    if doc is None:
        return None
    result = doc.model_dump(mode="json")
    result["knowledge_version"] = result["knowledge_version"].removeprefix(NOTION_PREFIX)
    return result


def screen_view(path: Path) -> dict:
    source = ui.load_source(path, allowed=(path if path.is_dir() else path.parent,))
    days = {}
    for day in source.dates:
        doc = source.days[day]
        proposals = ui.sort_proposals(doc.proposals)
        retro = ui.retro_rows(proposals)
        days[day.isoformat()] = {
            "headline": ui.day_headline(doc), "summary": doc.summary.model_dump(mode="json"),
            "proposals": ui.proposal_rows(proposals), "retro": retro,
            "retro_units": ui.retro_units(retro),
            "knowledge": doc.knowledge_version.removeprefix(NOTION_PREFIX),
            "rules": doc.rules_version,
            "signals": [{"label": ui.signal_label(s), "knowledge": ui.knowledge_label(s.knowledge)}
                        for s in doc.signals],
            "checks": [ui.check_text(p.check) for p in proposals],
            "draft_labels": [ui.draft_copy_label(p) for p in proposals],
        }
    ids = sorted({p.proposal_id for doc in source.days.values() for p in doc.proposals})
    return {"days": days, "timeline": {pid: ui.timeline(source, pid) for pid in ids}}


def first_difference(a, b, path: str = "$") -> str | None:
    if type(a) is not type(b):
        return path
    if isinstance(a, dict):
        for key in sorted(a.keys() | b.keys()):
            next_path = f"{path}.{key}"
            if key not in a or key not in b:
                return next_path
            diff = first_difference(a[key], b[key], next_path)
            if diff is not None:
                return diff
        return None
    if isinstance(a, list):
        for i in range(min(len(a), len(b))):
            diff = first_difference(a[i], b[i], f"{path}[{i}]")
            if diff is not None:
                return diff
        return f"{path}[{min(len(a), len(b))}]" if len(a) != len(b) else None
    return None if a == b else path


def mcp_fixture(doc, allow_entry: AllowEntry) -> str:
    if doc.id != allow_entry.doc_id or doc.kind != allow_entry.kind:
        raise ValueError("invalid_fixture")
    properties = {"문서 ID": doc.id, "판": doc.version,
                  "적용일": doc.effective_from.isoformat(), "제목": doc.title,
                  "AI 열람": "읽어도 됨" if doc.access_scope == "llm_allowed" else "금지"}
    return json.dumps({"text": "<properties>" + json.dumps(properties, ensure_ascii=False)
                       + "</properties>\n<content>\n" + doc.body + "</content>"}, ensure_ascii=False)


def _observed_versions(kb: KnowledgeBase, at: datetime, *, active_only: bool) -> KnowledgeBase:
    """Select observed editions, retaining history unless active-only is requested."""
    day = kst_date(at)
    visible = kb.observable(at)
    docs = tuple(doc for doc in visible.docs if doc.effective_from <= day
                 and (not active_only or doc.effective_to is None or day < doc.effective_to))
    return KnowledgeBase(docs, allow_replay=visible.allow_replay)


def build_synthetic_snapshots(knowledge_dir: Path, out_root: Path,
                              schedule: Sequence[datetime], *, via: str = "mcp", allow_replay: bool = False) -> list[Path]:
    out_root = output_path(out_root)
    knowledge_dir = input_path(knowledge_dir)
    kb = load_knowledge(knowledge_dir, allow_replay=allow_replay)
    folders = []
    for at in schedule:
        texts = {}
        for doc in _observed_versions(kb, at, active_only=True).docs:
            entry = AllowEntry(doc_id=doc.id, kind=doc.kind,
                               page_id="00000000-0000-0000-0000-000000000001")
            if via == "mcp":
                fetch = NotionFetch.from_response(mcp_fixture(doc, entry), doc.id)
                texts[doc.id] = to_knowledge_text(fetch, entry)
            elif via == "snapshot":
                # Approved auxiliary path: skip B1 only, retain the original body.
                meta = doc.model_dump(mode="json", exclude={"path", "body", "effective_to"})
                if doc.observed_kind == 'replay_assumption':
                    # The offline content is captured here; write_snapshot supplies actual capture metadata.
                    for field in ('observed_at', 'observed_kind', 'observed_basis', 'observed_precision'):
                        meta.pop(field)
                meta.update(source=f"notion:{doc.id}")
                texts[doc.id] = "---\n" + yaml.safe_dump(meta, allow_unicode=True, sort_keys=False) + "---\n" + doc.body
            else:
                raise ValueError("invalid_via")
        folder = out_root / at.strftime("%Y%m%dT%H%M%S")
        folders.append(write_snapshot(texts, folder, at))
        # Existing writer is reused as required; normalize its text output for Windows.
        for path in folder.iterdir():
            if path.is_file():
                text = path.read_text(encoding="utf-8")
                path.write_text(text, encoding="utf-8", newline="\n")
    return folders


def _rendering_status() -> dict:
    # Tests can inject comparison runs through UI module constants. This CLI
    # does not execute AppTest, and Streamlit is an optional UI dependency.
    reason = "streamlit_unavailable" if find_spec("streamlit") is None else "rendering_not_executed"
    return {"status": "not_run", "reason": reason,
            "refs": ["#110", "#120"]}


@dataclass
class CaseReport:
    case_id: str
    status: str = "equal"
    first: dict | None = None
    inputs: dict = field(default_factory=dict)
    excluded: dict = field(default_factory=lambda: EXCLUDED_FIELDS)
    steps: list[dict] = field(default_factory=list)
    boundaries: dict = field(default_factory=_unrun_boundaries)
    page_rendering: str = "NOT RUN (#110)"
    rendering: dict = field(default_factory=_rendering_status)
    refs: list[str] = field(default_factory=list)
    reason: str | None = None
    evidence_role: str = "primary_comparison"

    def to_dict(self) -> dict:
        return asdict(self)

    def difference(self, boundary, at, path, *, code=None):
        self.status = "different"
        if (boundary == "B1" or code == "draft_incomplete") and "#121" not in self.refs:
            self.refs.append("#121")
        if self.first is None:
            self.first = {"boundary": boundary, "date": at.isoformat() if at else None, "path": path}
            if code:
                self.first["code"] = code
        return self

    def record(self, boundary, at, diff=None, *, step=None):
        result = {"status": "equal"}
        if diff is not None:
            result = {"status": "different", "date": at.isoformat(), "path": diff}
            self.difference(boundary, at, diff)
        if step is not None and step["boundaries"][boundary]["status"] != "different":
            step["boundaries"][boundary] = result
        # A later equal result must not erase an earlier difference in this boundary.
        if self.boundaries[boundary]["status"] != "different":
            self.boundaries[boundary] = result
        return diff

    def compare(self, boundary, at, a, b, *, step=None):
        return self.record(boundary, at, first_difference(a, b), step=step)

    def unavailable(self, boundaries, reason, *, step=None):
        for boundary in boundaries:
            result = {"status": "not_run", "reason": reason}
            if self.boundaries[boundary]["status"] != "different":
                self.boundaries[boundary] = result
            if step is not None:
                step["boundaries"][boundary] = result


def _schedule(case_id):
    def at(day, hour=None):
        cutoff = daily_cutoff(day)
        return cutoff if hour is None else cutoff.replace(hour=hour)
    start, end = date(2026, 8, 10), date(2026, 11, 23)
    if case_id in ("S1", "S3"):
        result = [at(start + timedelta(days=i)) for i in range((end - start).days + 1)]
        return result + ([at(end, 19)] if case_id == "S3" else [])
    if case_id == "S2":
        return [at(date(2026, 11, 18))]
    return [at(date(2026, 11, day)) for day in (18, 19, 23)]


def _client(mock_dir):
    return RecordingClient(CachedClient(None, mock_dir / "llm_cache", model=DRAFT_MODEL))


def _initial_last_run(kb):
    earliest = min((d.effective_from for d in kb.docs if d.id not in TARGET_DOCS), default=None)
    return earliest - timedelta(days=1) if earliest else None


def _data_run(collector, rules, kb, at, prev, client, decisions, last_run, rules_version):
    drafter = Drafter(client)
    expected = _unlinked_attempts(collector, kb, at, prev, last_run)
    doc = build_freshness(collector, rules, kb, at, prev=prev, drafter=drafter,
                          runner="pipeline", rules_version=rules_version,
                          decisions=load_decisions(decisions, at) if decisions is not None else {},
                          last_run=last_run)
    if doc:
        expected.update((s.knowledge.doc_id, s.knowledge.version) for s in doc.signals
                        if s.judgement == "확정" and s.knowledge)
    if expected - ({(p.source.doc_id, p.source.version) for p in doc.proposals} if doc else set()):
        raise LiveRunError("draft_incomplete")
    if drafter.cache_misses or drafter.failures:
        raise LiveRunError("draft_incomplete")
    return doc


def _repeat_difference(before, after, calls):
    if calls:
        return "$.complete_calls"
    if {p.proposal_id for p in before.proposals} != {p.proposal_id for p in after.proposals}:
        return "$.proposal_ids"
    a, b = business_view(before), business_view(after)
    a.pop("as_of")
    b.pop("as_of")
    for view in (a, b):
        for proposal in view["proposals"]:
            proposal["reflection"].pop("checked_on")
    return first_difference(a, b)


def compare_case(case_id: str, *, mock_dir: Path, knowledge_dir: Path, out_root: Path,
                 rules_path: Path = ROOT / "rules/evidence_rules.yaml",
                 snapshots: Path | None = None, baseline: Path | None = None,
                 decisions: Path | None = None, via: str = "mcp",
                 schedule: Sequence[datetime] | None = None, compare_from: int | None = None,
                 other_inputs: dict | None = None, allow_replay: bool = False) -> CaseReport:
    out_root = output_path(out_root)
    mock_dir = input_path(mock_dir)
    knowledge_dir = input_path(knowledge_dir)
    rules_path = input_path(rules_path)
    snapshots = input_path(snapshots) if snapshots is not None else None
    baseline = input_path(baseline) if baseline is not None else None
    decisions = decisions if decisions is not None else mock_dir / "decisions.jsonl"
    decisions = input_path(decisions, missing_ok=True)
    if case_id == "S5":
        out_root.mkdir(parents=True, exist_ok=True)
        decisions = out_root / "decisions.jsonl"
        decision = Decision(proposal_id="onboarding-checklist@ai-security-guide@2026-11-18/ON-03/modify",
                            decision="반영하지 않음", by="Synthetic HR", at=_schedule("S2")[0],
                            note=None, ref="synthetic:decision")
        decisions.write_text(decision.model_dump_json() + "\n", encoding="utf-8", newline="\n")
    inputs = input_fingerprints(mock_dir, rules_path, mock_dir / "llm_cache", decisions)
    other = input_fingerprints(mock_dir, rules_path, mock_dir / "llm_cache", decisions) if other_inputs is None else other_inputs
    report = CaseReport(case_id, inputs={"data": inputs, "notion": other},
                        evidence_role="auxiliary_diagnostic" if via == "snapshot" else "primary_comparison")
    diff = first_difference(inputs, other)
    if diff:
        report.status, report.first = "input_mismatch", {"boundary": "inputs", "date": None, "path": diff}
        report.unavailable(BOUNDARIES, "input_mismatch")
        return report
    kb = load_knowledge(knowledge_dir, allow_replay=allow_replay)
    if not kb.docs:
        raise ValueError("invalid_inputs")
    report.inputs["knowledge"] = {p.name: _file_hash(p) for p in sorted(knowledge_dir.rglob("*.md"))}
    collector = MockCollector(mock_dir)
    rules = yaml.safe_load(rules_path.read_text(encoding="utf-8"))
    rules_version = f"evidence_rules v{rules['version']} · template {rules['template']}"
    times = list(schedule) if schedule is not None else _schedule(case_id)
    if case_id == "S6":
        if snapshots is None:
            raise ValueError("missing_snapshots")
        observations = load_observations(snapshots)
        times = [observations[-1].observed_at]
    start = compare_from if compare_from is not None else (len(times) - 1 if case_id == "S3" else (1 if case_id == "S4" else 0))
    data_client, notion_client = _client(mock_dir), _client(mock_dir)
    prev_data = prev_notion = None
    last_run = None
    data_results = []
    # S1 validates the complete replay baseline BEFORE comparing the input source.
    if case_id == "S1" and baseline is not None:
        for at in times:
            try:
                prev_data = _data_run(collector, rules, kb, at, prev_data, data_client,
                                      decisions, last_run, rules_version)
            except LiveRunError as error:
                return report.difference("B5", at, "$", code=error.code)
            last_run = kst_date(at)
            path = freshness_path(kst_date(at), baseline)
            original = read_freshness(path) if path.exists() else None
            diff = first_difference(business_view(original), business_view(prev_data))
            if diff:
                return report.difference("B5", at, diff, code="baseline_mismatch")
            if prev_data:
                target = freshness_path(kst_date(at), out_root / "data")
                write_json(prev_data, target)
                diff = first_difference(screen_view(path), screen_view(target))
                if diff:
                    return report.difference("B7", at, diff, code="baseline_mismatch")
            data_results.append(prev_data)
        if any(d is not None for d in data_results):
            diff = first_difference(screen_view(baseline), screen_view(out_root / "data"))
            if diff:
                return report.difference("B7", times[-1], diff, code="baseline_mismatch")
        report.steps.append({"baseline": "PASS", "days": len(times), "B5": "PASS", "B7": "PASS"})
        prev_data, last_run = None, None
        data_client = _client(mock_dir)
    active = out_root / "snapshots"
    for index, at in enumerate(times):
        step = {"date": at.isoformat(), "boundaries": _unrun_boundaries(
            "preparation" if index < start else "not_reached")}
        report.steps.append(step)
        try:
            if case_id != "S6":
                build_synthetic_snapshots(knowledge_dir, active, [at], via=via, allow_replay=allow_replay)
            else:
                active = snapshots
            live_kb = fold(load_observations(active))
        except (NotionReadError, LiveRunError) as error:
            boundary = "B1" if isinstance(error, NotionReadError) else "B2"
            report.unavailable(BOUNDARIES, f"{boundary}:{error.code}", step=step)
            return report.difference(boundary, at,
                                     f"$.{error.doc_id}" if error.doc_id else "$", code=error.code)
        if index >= start:
            # Future versions have not entered either side's as_of comparison yet.
            data_kms = kms_view(_observed_versions(kb, at, active_only=False))
            notion_kms = kms_view(live_kb)
            step["kms_hashes"] = [_digest(data_kms), _digest(notion_kms)]
            report.compare("B2", at, data_kms, notion_kms, step=step)
        data_count, notion_count = len(data_client.calls), len(notion_client.calls)
        if index == 0 and case_id != "S1":
            last_run = _initial_last_run(live_kb)
        errors = []
        data_doc = notion_doc = None
        try:
            data_doc = _data_run(collector, rules, kb, at, prev_data, data_client,
                                 decisions, last_run, rules_version)
        except LiveRunError as error:
            errors.append({"side": "data", "code": error.code})
        try:
            notion_path = run_live(active, out_root / "runs", collector, rules,
                                   Drafter(notion_client), decisions if decisions is not None else {},
                                   rules_version=rules_version)
            notion_doc = read_freshness(notion_path) if notion_path else None
        except LiveRunError as error:
            errors.append({"side": "notion", "code": error.code})
        data_calls, notion_calls = data_client.calls[data_count:], notion_client.calls[notion_count:]
        if errors and index < start:
            # Preparation has no ordered source comparison. Keep its execution failure
            # first; in comparison steps B3 must precede the B5 failure below.
            report.difference("B5", at, "$", code=errors[0]["code"])
        if index >= start or errors:
            step["complete_calls"] = [len(data_calls), len(notion_calls)]
            step["prompt_hashes"] = [data_calls, notion_calls]
            report.compare("B3", at, data_calls, notion_calls, step=step)
        if errors:
            step["execution_errors"] = errors
            reason = "execution_failed:" + ",".join(f"{e['side']}:{e['code']}" for e in errors)
            report.unavailable(("B5", "B7"), reason, step=step)
            return report.difference("B5", at, "$", code=errors[0]["code"])
        if index >= start:
            report.compare("B5", at, business_view(data_doc), business_view(notion_doc), step=step)
            if case_id == "S3":
                for side, before, after, calls in (("data", prev_data, data_doc, data_calls),
                                                   ("notion", prev_notion, notion_doc, notion_calls)):
                    diff = _repeat_difference(before, after, calls) if before and after else (None if before is after else "$")
                    if diff:
                        report.record("B5", at, f"$.{side}" + diff[1:], step=step)
                        step["repeat"] = {"side": side, "path": diff}
                step.setdefault("repeat", "PASS")
            if case_id == "S5":
                pid = "onboarding-checklist@ai-security-guide@2026-11-18/ON-03/modify"
                for doc in (data_doc, notion_doc):
                    if doc is None or not any(p.proposal_id == pid and p.reflection.status == "반영하지 않음"
                                              for p in doc.proposals):
                        report.record("B5", at, "$.decision_preservation", step=step)
                        step["decision_preservation"] = "different"
                step.setdefault("decision_preservation", "PASS")
        screens = []
        for side, doc in (("data", data_doc), ("notion", notion_doc)):
            if doc is None:
                screens.append(None)
            else:
                path = freshness_path(kst_date(at), out_root / side)
                write_json(doc, path)
                screens.append(screen_view(path) if index >= start else None)
        if index >= start:
            step["screen_hashes"] = [_digest(screen) for screen in screens]
            report.compare("B7", at, *screens, step=step)
        prev_data, prev_notion, last_run = data_doc, notion_doc, kst_date(at)
    sources = [out_root / side for side in ("data", "notion")]
    screens = [screen_view(path) if any(path.glob("*/freshness.json")) else None for path in sources]
    report.compare("B7", times[-1], *screens)
    return report


def _atomic_text(path: Path, content: str):
    path = output_path(path)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                     dir=path.parent, prefix=".report-", delete=False) as stream:
        temp = Path(stream.name)
        stream.write(content)
    try:
        if path.exists():
            os.replace(temp, path)
        else:
            temp.rename(path)
    finally:
        temp.unlink(missing_ok=True)


def _cached_chat_factory(reader):
    """A real LangChain model interface backed solely by read-only cache access."""
    from langchain_core.language_models.chat_models import BaseChatModel
    from langchain_core.messages import AIMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    class CacheChat(BaseChatModel):
        @property
        def _llm_type(self):
            return "e825-fixed-cache"

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            raw = reader.complete(messages[0].content, messages[1].content)
            return ChatResult(generations=[ChatGeneration(message=AIMessage(
                content=raw, response_metadata={"stop_reason": "end_turn"}))])

    return lambda **kwargs: CacheChat(cache=False)


class _OutcomeDrafter(Drafter):
    def __init__(self, client):
        super().__init__(client)
        self.outcomes = []

    def draft(self, *args, **kwargs):
        outcome = super().draft(*args, **kwargs)
        self.outcomes.append(asdict(outcome))
        return outcome


class _ResponseClient(RecordingClient):
    def complete(self, system, user):
        call = {"system": text_hash(system), "user": text_hash(user)}
        self.calls.append(call)
        try:
            raw = self.inner.complete(system, user)
        except Exception as error:
            # No exception messages or input/output values in comparison reports.
            call["error"] = type(error).__name__
            raise
        call["response"] = text_hash(raw)
        return raw


def compare_clients(*, mock_dir: Path, knowledge_dir: Path, out_root: Path,
                    rules_path: Path = ROOT / "rules/evidence_rules.yaml",
                    schedule: Sequence[datetime] | None = None, allow_replay: bool = False) -> CaseReport:
    from recon.llm_langchain import LangChainDraftClient

    out_root = output_path(out_root)
    mock_dir = input_path(mock_dir)
    knowledge_dir = input_path(knowledge_dir)
    rules_path = input_path(rules_path)
    cache = mock_dir / "llm_cache"
    decisions = input_path(mock_dir / "decisions.jsonl", missing_ok=True)
    inputs = input_fingerprints(mock_dir, rules_path, cache, decisions)
    inputs["knowledge"] = _digest(kms_view(load_knowledge(knowledge_dir, allow_replay=allow_replay)))[:12]
    report = CaseReport("S1-client", inputs=inputs,
                        boundaries={b: {"status": "not_run", "reason": "not_reached"}
                                    for b in ("B4", "B5", "B7")})
    kb = load_knowledge(knowledge_dir, allow_replay=allow_replay)
    collector = MockCollector(mock_dir)
    rules = yaml.safe_load(rules_path.read_text(encoding="utf-8"))
    rules_version = f"evidence_rules v{rules['version']} · template {rules['template']}"
    readers = [CachedClient(None, cache, model=DRAFT_MODEL) for _ in range(2)]
    clients = [_ResponseClient(readers[0]), _ResponseClient(LangChainDraftClient(
        model=DRAFT_MODEL, chat_factory=_cached_chat_factory(readers[1])))]
    drafters = [_OutcomeDrafter(client) for client in clients]
    previous = [None, None]
    last_run = None
    folders = [out_root / name for name in ("cached", "langchain")]
    dates = list(schedule) if schedule is not None else _schedule("S1")
    for at in dates:
        step = {"date": at.isoformat(), "boundaries": {
            b: {"status": "not_run", "reason": "not_reached"} for b in report.boundaries}}
        report.steps.append(step)
        docs, errors = [], []
        offsets = [(len(c.calls), len(d.outcomes)) for c, d in zip(clients, drafters)]
        for index, drafter in enumerate(drafters):
            try:
                doc = build_freshness(collector, rules, kb, at, prev=previous[index],
                    drafter=drafter, runner="pipeline", rules_version=rules_version,
                    decisions=load_decisions(decisions, at) if decisions is not None else {},
                    last_run=last_run)
                expected = _unlinked_attempts(collector, kb, at, previous[index], last_run)
                if doc:
                    expected.update((s.knowledge.doc_id, s.knowledge.version) for s in doc.signals
                                    if s.judgement == "확정" and s.knowledge)
                if (drafter.cache_misses or drafter.failures or expected - (
                    {(p.source.doc_id, p.source.version) for p in doc.proposals} if doc else set())):
                    raise LiveRunError("draft_incomplete")
                docs.append(doc)
                errors.append(None)
            except LiveRunError as error:
                docs.append(None)
                errors.append({"side": "baseline" if index == 0 else "adapter", "code": error.code})
            except FailClosedError:
                raise
            except Exception:
                docs.append(None)
                errors.append({"side": "baseline" if index == 0 else "adapter", "code": "unexpected_error"})
        calls = [c.calls[start:] for c, (start, _) in zip(clients, offsets)]
        outcomes = [d.outcomes[start:] for d, (_, start) in zip(drafters, offsets)]
        step["calls"] = [len(c) for c in calls]
        step["outcomes"] = [len(o) for o in outcomes]
        report.compare("B4", at, {"calls": calls[0], "outcomes": outcomes[0]},
                       {"calls": calls[1], "outcomes": outcomes[1]}, step=step)
        if any(errors):
            step["execution_errors"] = [error for error in errors if error is not None]
            report.difference("B5", at, "$", code=step["execution_errors"][0]["code"])
            reason = "execution_failed:" + ",".join(
                f"{error['side']}:{error['code']}" for error in step["execution_errors"])
            report.unavailable(("B5", "B7"), reason, step=step)
            break
        report.compare("B5", at, business_view(docs[0]), business_view(docs[1]), step=step)
        for folder, doc in zip(folders, docs):
            folder.mkdir(parents=True, exist_ok=True)
            if doc is not None:
                write_json(doc, freshness_path(kst_date(at), folder))
        screens = [screen_view(folder) if any(folder.glob("*/freshness.json")) else None
                   for folder in folders]
        report.compare("B7", at, *screens, step=step)
        previous = docs
        last_run = kst_date(at)
    after = input_fingerprints(mock_dir, rules_path, cache, decisions)
    if first_difference(inputs | {"knowledge": None}, after | {"knowledge": None}):
        report.status = "input_mismatch"
    return report


def _validated_response(raw, source, template) -> dict:
    """Use Drafter's per-candidate validation; publish only codes and fingerprints."""
    from recon.drafter import _parse_envelope, _validate_items

    try:
        envelope = _parse_envelope(raw)
    except ValueError:
        return {"schema": False, "error": "schema_failed"}
    drafts, rejected = _validate_items(envelope.drafts, source, template)
    validated = []
    for item in drafts:
        check = item.check.model_dump(mode="json")
        validated.append({"item_id": item.item_id, "section": _digest(item.section),
            "op": item.op, "proposed": _digest(item.proposed), "quote": _digest(item.quote),
            "check": {key: value if key in {"method", "item_id", "expect_present"} else _digest(value)
                      for key, value in check.items()}})
    allowed = set(template.item_ids)
    # Nonexclusive diagnostic: an unknown raw ID is also a rejected candidate.
    # Count occurrences, not unique IDs; do not add this to rejected totals.
    unknown = sum(isinstance(item, dict) and item.get("item_id") is not None
                  and (not isinstance(item["item_id"], str) or item["item_id"] not in allowed)
                  for item in envelope.drafts)
    return {"schema": not any(reason == "item_schema" for _, reason in rejected),
            "count": len(drafts), "operations": sorted({item.op for item in drafts}),
            "items": sorted({item.item_id for item in drafts if item.item_id in allowed}, key=item_id_sort_key),
            "unknown_item": unknown, "checks": sorted({item.check.method for item in drafts}),
            "target": _digest(template.id), "validated": validated,
            # Deliberately retain 1-based candidate positions for matching a
            # rejection to the local response, without publishing its contents.
            "rejected": [list(reason) for reason in rejected]}


def compare_live_clients(pairs, *, clients=None, max_calls=4) -> dict:
    """Explicit live mode only. Exactly one completion per client and context."""
    from recon.drafter import AnthropicDraftClient, build_draft_context
    from recon.llm_langchain import LangChainDraftClient

    if len(pairs) != 2 or max_calls < 4:
        raise ValueError("call_budget")
    clients = clients if clients is not None else [AnthropicDraftClient(), LangChainDraftClient()]
    if len(clients) != 2 or clients[0].model != clients[1].model:
        raise ValueError("input_mismatch")
    # Validate both contexts before any model call.
    contexts = [build_draft_context(source, template,
                as_of=max(source.effective_from, template.effective_from)) for source, template in pairs]
    result = {"status": "equal", "calls": 0, "first": None, "pairs": [],
              "execution_errors": [],
              "adapter_transition": "not_justified_by_current_live_samples"}
    for index, (system, user) in enumerate(contexts):
        summaries = []
        execution_errors = []
        for side, client in enumerate(clients):
            result["calls"] += 1
            try:
                raw = GuardedClient(client).complete(system, user)
            except FailClosedError:
                raise
            except ModelInputBlocked as error:
                code = f"model_input_blocked:{error.code}"
            except Exception:
                code = "client_failed"
            else:
                summaries.append(_validated_response(raw, *pairs[index]))
                continue
            execution_errors.append({"pair": index,
                "side": "baseline" if side == 0 else "adapter", "code": code})
            summaries.append({"schema": False, "error": code})
        diff = None if execution_errors else first_difference(*summaries)
        result["pairs"].append({"system": text_hash(system), "user": text_hash(user),
                                "results": summaries, "path": diff,
                                "status": "not_run" if execution_errors else (
                                    "different" if diff or not all(
                                        s["schema"] and not s.get("rejected") for s in summaries) else "equal")})
        if execution_errors:
            result["execution_errors"].extend(execution_errors)
            result["status"] = "incomplete"
            continue
        if diff is not None or not all(s["schema"] and not s.get("rejected") for s in summaries):
            if result["status"] != "incomplete":
                result["status"] = "different"
            if result["first"] is None:
                result["first"] = {"boundary": "B4", "pair": index, "path": diff or "$.schema"}
    return result


def _client_main(args):
    allow_replay = args.allow_replay_assumptions
    try:
        knowledge_dir = input_path(args.knowledge)
        if not args.live:
            mock_dir = input_path(args.mock)
            rules_path = input_path(args.rules)
        destination = output_path(args.out or ROOT / "out/e825/client")
        destination.mkdir(parents=True, exist_ok=True)
        if args.live:
            kb = load_knowledge(knowledge_dir, allow_replay=allow_replay)
            pairs = []
            for source_id, version in (("ga-procedure", "v3"), ("ai-security-guide", "v3.1")):
                source = kb.get(source_id)[0]
                template = next(d for d in kb.get("onboarding-checklist") if d.version == version)
                pairs.append((source, template))
            report = compare_live_clients(pairs, max_calls=args.max_calls)
            payload = {"mode": "live", "cases": [report], "network_calls": report["calls"]}
        else:
            # Only fixed comparison scratch outputs are temporary. Persistent
            # reports are written after cleanup; previous reports survive errors.
            with tempfile.TemporaryDirectory(prefix="execution-", dir=destination) as folder:
                work = output_path(Path(folder))
                report = compare_clients(mock_dir=mock_dir, knowledge_dir=knowledge_dir,
                                         rules_path=rules_path, out_root=work, allow_replay=allow_replay).to_dict()
            payload = {"mode": "fixed", "cases": [report], "network_calls": 0}
        payload["adapter_transition"] = "not_justified_by_current_live_samples"
        _atomic_text(destination / "report.json", json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
        _atomic_text(destination / "report.md", "# E8-25 모델 호출부 비교\n\n```json\n" +
                     json.dumps(payload, ensure_ascii=False, indent=2) + "\n```\n")
    except FailClosedError as error:
        import sys
        print(error.code, file=sys.stderr)
        return 2
    except KnowledgeError:
        print("equivalence: knowledge_unavailable")
        return 2
    except Exception:
        print("equivalence: comparison_failed")
        return 2
    print(f"equivalence: {report['status']}")
    return {"equal": 0, "different": 1, "incomplete": 3}.get(report["status"], 2)


def _snapshot_sources(path: Path) -> tuple[list[Path], str | None]:
    try:
        source = input_path(path)
    except ValueError:
        # An absent output observation folder is optional in --case all. Retain
        # rejection of outside paths and links through the existing output guard.
        absent = output_path(path)
        if not absent.exists():
            return [], "missing_snapshots_path"
        raise
    if not source.is_dir():
        return [], "no_observations"
    sources = ([source] if any(source.glob("*/manifest.json")) else
               sorted(p for p in source.iterdir() if p.is_dir() and any(p.glob("*/manifest.json"))))
    return sources, None if sources else "no_observations"


def _comparison_status(reports: list[dict], via: str) -> tuple[str, int]:
    statuses = {report["status"] for report in reports}
    if "input_mismatch" in statuses:
        return "input_mismatch", 2
    if "different" in statuses:
        return "different", 1
    if "not_run" in statuses or via == "snapshot":
        return "incomplete", 3
    return "equal", 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--step", choices=["source", "client", "trace"], default="source")
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--allow-replay-assumptions", action="store_true")
    parser.add_argument("--max-calls", type=int, default=4)
    parser.add_argument("--rules", type=Path, default=ROOT / "rules/evidence_rules.yaml")
    parser.add_argument("--case", choices=["all", "S1", "S2", "S3", "S4", "S5", "S6"], default="all")
    parser.add_argument("--mock", type=Path, default=ROOT / "data/mock")
    parser.add_argument("--knowledge", type=Path, default=ROOT / "data/knowledge")
    parser.add_argument("--snapshots", type=Path, default=ROOT / "out/e825/source-snapshots")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--via", choices=["mcp", "snapshot"], default="mcp")
    args = parser.parse_args(argv)
    if args.live and args.allow_replay_assumptions:
        print("equivalence: invalid_live_mode")
        return 2
    if args.step == "trace":
        from eval.equivalence_trace import main as trace_main
        return trace_main(args)
    if args.step == "client":
        return _client_main(args)
    if args.live:
        parser.error("--live requires --step client")
    args.out = args.out or ROOT / "out/e825/source"
    try:
        mock_dir = input_path(args.mock)
        knowledge_dir = input_path(args.knowledge)
        destination = output_path(args.out)
        destination.mkdir(parents=True, exist_ok=True)
        # Every invocation has its own work area; previous successful runs stay intact.
        work = Path(tempfile.mkdtemp(prefix="execution-", dir=destination))
        reports = []
        cases = [f"S{i}" for i in range(1, 7)] if args.case == "all" else [args.case]
        for case in cases:
            sources = [None]
            if case == "S6":
                sources, reason = _snapshot_sources(args.snapshots)
                if not sources:
                    if args.case == "S6":
                        raise ValueError(reason)
                    skipped = CaseReport("S6", status="not_run", reason=reason,
                        evidence_role="auxiliary_diagnostic" if args.via == "snapshot" else "primary_comparison")
                    skipped.unavailable(BOUNDARIES, reason)
                    reports.append(skipped.to_dict())
                    continue
            for index, snapshots in enumerate(sources):
                reports.append(compare_case(case, mock_dir=mock_dir, knowledge_dir=knowledge_dir,
                    out_root=work / f"{case}-{index}", snapshots=snapshots, via=args.via,
                    baseline=ROOT / "out/e825/replay" if case == "S1" else None,
                    allow_replay=args.allow_replay_assumptions).to_dict())
        status, exit_code = _comparison_status(reports, args.via)
        payload = {"via": args.via, "excluded": EXCLUDED_FIELDS, "cases": reports,
                   "status": status, "evidence_role": "auxiliary_diagnostic" if args.via == "snapshot" else "primary_comparison",
                   "screen_comparison": {"boundary": "B7", "method": "screen_view", "scope": "view_model"},
                   "rendering": _rendering_status(),
                   "acceptance": {"source_comparison": status, "rendering": "not_verified"},
                   "page_rendering": "NOT RUN (#110)", "network_calls": 0}
        _atomic_text(destination / "report.json", json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
        markdown = "# E8-25 입력 소스 비교\n\n```json\n" + json.dumps(payload, ensure_ascii=False, indent=2) + "\n```\n"
        _atomic_text(destination / "report.md", markdown)
    except FailClosedError as error:
        import sys
        print(error.code, file=sys.stderr)
        return 2
    except KnowledgeError:
        import sys
        print("knowledge_unavailable", file=sys.stderr)
        return 2
    except (ValueError, OSError, TypeError, KeyError) as error:
        import sys
        code = str(error) if str(error) in {"invalid_path", "missing_snapshots_path", "no_observations"} else "comparison_failed"
        print(code, file=sys.stderr)
        return 2
    print(f"equivalence: {status}")
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
