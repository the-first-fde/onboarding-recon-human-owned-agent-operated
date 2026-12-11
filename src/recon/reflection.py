"""E8-06: 관측 가능한 원본 판과 사람의 결정으로 반영을 확인한다."""
from __future__ import annotations

import logging
import re
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime
from pathlib import Path

from pydantic import ValidationError

from recon.item_ids import ITEM_ID_EXTRACT
from recon.drafter import TITLE_FIELD, VERSION_SUMMARY_FIELD, row_cells, template_rows
from recon.freshness import (
    DIFF_AMBIGUOUS_REASON, ITEM_METADATA_MISSING_REASON, Impact, ImpactCandidate,
    judge_impacts, precommit_confirmed,
    retro_targets, template_diff_impacts,
)
from recon.judge import KST
from recon.knowledge import CHECKLIST_DOC_ID, KnowledgeBase, KnowledgeDoc, KnowledgeError
from recon.mapper import redact
from recon.output import ChangeProposal, Decision, Reflection, RetroTarget, normalize_text

DEFAULT_DECISIONS = Path('data/mock/decisions.jsonl')
_LOG = logging.getLogger(__name__)
_CONTRACT_REASON = '반영 확인 결과 계약 검증 실패'
_RETRO_KNOWLEDGE_REASON = '소급 판정 근거 지식 판을 관측할 수 없음'
_VERSION_SUMMARY_REASON = '판 요약 칸은 판마다 바뀌어 반영 기준으로 쓸 수 없음'
_CHECKLIST_TEXT_REASON = '양식 표 본문에는 판 요약 칸이 섞여 문구 대조를 반영 기준으로 쓸 수 없음'
CO_CITED_SECTION = '함께 안내된 원본'
REPLACEMENT_REASON = '같은 원본의 새 항목 후보와 함께 — 대체일 수 있음'


def guard_remove_replacements(proposals, kb, as_of):
    """유효한 새 항목과 함께 나온 반영 전 삭제 확정만 보류한다."""
    kb = kb.observable(as_of)
    proposals = tuple(proposals)
    add_sources = {(p.source.doc_id, p.source.version) for p in proposals
                   if p.target.doc_id == CHECKLIST_DOC_ID and p.op == 'add'
                   and p.reflection.status != '반영하지 않음'}
    result = []
    for proposal in proposals:
        if (proposal.target.doc_id == CHECKLIST_DOC_ID and proposal.op == 'remove'
                and proposal.reflection.status != '반영됨'):
            # 이전 보류도 현재 제안 집합으로 다시 판단한다. add가 거절되면 복구한다.
            if proposal.reason == REPLACEMENT_REASON:
                judgement, reason = _rejudge(proposal, kb, as_of)
                proposal = ChangeProposal.model_validate(proposal.model_dump() | {
                    'judgement': judgement, 'reason': reason})
            if (proposal.judgement == '확정'
                    and (proposal.source.doc_id, proposal.source.version) in add_sources):
                candidate = ImpactCandidate(
                    proposal.source.doc_id, proposal.source.version, proposal.target.doc_id,
                    proposal.target.item_id, proposal.target.section, proposal.op, 'candidate',
                    tuple(proposal.evidence_refs))
                impacts = judge_impacts([candidate], kb, as_of)
                if impacts and impacts[0].reason == ITEM_METADATA_MISSING_REASON:
                    # 판 차이는 반영 전 문구 추정과 독립된 확정 근거다.
                    confirmed_diff = any(
                        impact.judgement == '확정' and impact.change.op == 'remove'
                        and impact.change.item_id == proposal.target.item_id
                        and (impact.source.id, impact.source.version)
                        == (proposal.source.doc_id, proposal.source.version)
                        for impact in template_diff_impacts(kb, as_of))
                    try:
                        template = _baseline(proposal, kb, as_of.astimezone(KST).date())
                    except KnowledgeError:
                        template = None
                    if (not confirmed_diff and template is not None
                            and precommit_confirmed('remove', proposal.target.item_id,
                                                    proposal.quote, impacts[0].knowledge, template)):
                        proposal = ChangeProposal.model_validate(proposal.model_dump() | {
                            'judgement': '확인 필요', 'reason': REPLACEMENT_REASON})
        result.append(proposal)
    return tuple(result)


def _is_co_cited(proposal):
    return (proposal.target.section == CO_CITED_SECTION and proposal.target.item_id is None
            and proposal.target.version is not None and proposal.op == 'modify'
            and proposal.check.method == 'text')


def _co_cited_check(proposal, kb, day):
    versions = [doc for doc in kb.docs if doc.id == proposal.target.doc_id
                and proposal.source.effective_from <= doc.effective_from <= day]
    if versions:
        latest = max(versions, key=lambda doc: doc.effective_from)
        return _result(day, latest, status='확인 필요',
                       reason='원본 뒤 판이 있으나 내용 대조는 담당자 확인')
    try:
        baseline = _baseline(proposal, kb, day)
    except KnowledgeError:
        baseline = None
    return _result(day, baseline)


class _Decisions(dict[str, Decision]):
    """모르는 제안의 결정도 본문 대신 원래 줄 번호로 보고한다."""

    def __init__(self):
        super().__init__()
        self.lines: dict[str, int] = {}


def _aware(value: datetime) -> bool:
    return value.tzinfo is not None and value.utcoffset() is not None


def load_decisions(path: Path, as_of: datetime) -> dict[str, Decision]:
    """시점 내 유효 결정을 읽고 같은 제안의 두 번째 유효 줄부터는 무시한다."""
    if not _aware(as_of):
        raise ValueError('as_of must be timezone-aware')
    result = _Decisions()
    try:
        with path.open(encoding='utf-8') as stream:
            for number, line in enumerate(stream, 1):
                try:
                    decision = Decision.model_validate_json(line)
                except ValidationError:
                    _LOG.warning('decision_rejected line=%d code=schema', number)
                    continue
                if not _aware(decision.at):
                    _LOG.warning('decision_rejected line=%d code=timezone', number)
                    continue
                if decision.at <= as_of and decision.proposal_id not in result:
                    result[decision.proposal_id] = decision
                    result.lines[decision.proposal_id] = number
    except FileNotFoundError:
        pass
    except (OSError, UnicodeError):
        _LOG.warning('decision_rejected code=read')
    return result


def known_decisions(decisions: Mapping[str, Decision], proposal_ids) -> dict[str, Decision]:
    selected = {}
    for pid, decision in decisions.items():
        if pid in proposal_ids:
            selected[pid] = decision
        else:
            _LOG.warning('decision_rejected line=%d code=unknown_proposal',
                         getattr(decisions, 'lines', {}).get(pid, 0))
    return selected


def _section_body(template, section) -> str | None:
    if section is None:
        return template.body
    selected, lines, found = False, [], False
    for line in template.body.splitlines():
        heading = re.match(r'^##\s+(\S.*)$', line)
        if heading:
            selected = normalize_text(heading[1].strip()) == normalize_text(section)
            found = found or selected
        elif selected:
            lines.append(line)
    return '\n'.join(lines) if found else None


def section_items(template, section) -> tuple[str, ...]:
    body = _section_body(template, section)
    return tuple(match[1] for line in (body or '').splitlines()
                 if (match := re.match(rf'^\|\s*({ITEM_ID_EXTRACT.pattern})\s*\|', line))
                 and match[1] in template.item_ids)


def _result(day, template=None, *, status='남음', observed=None, item_id=None, reason=None,
            decision=None) -> Reflection:
    return Reflection(status=status, checked_on=day,
                      observed_version=template.version if template else None,
                      observed=redact(observed) if observed is not None else None,
                      new_item_id=item_id, reason=reason, decision=decision)


def _baseline(proposal, kb, day):
    return kb.version(proposal.target.doc_id, proposal.target.version, day)


def _mismatch(proposal, kb, day, template, observed, previous):
    if template.version == proposal.target.version:
        return _result(day, template, observed=observed)
    try:
        old = _baseline(proposal, kb, day)
    except KnowledgeError:
        return _result(day, template, status='확인 필요', observed=observed,
                       reason='제안 당시 원본 판을 관측할 수 없음')
    before = previous(old)
    changed = before is None or normalize_text(before) != normalize_text(observed or '')
    return _result(day, template, status='확인 필요' if changed else '남음', observed=observed,
                   reason='대상 내용이 바뀌었으나 반영 기준과 다름' if changed else None)


def _field_changed(old_cells, cells, key) -> bool:
    before = normalize_text(old_cells[key])
    after = normalize_text(cells[key])
    if before:
        return before != after
    return bool(after and normalize_text(old_cells.get(TITLE_FIELD, '')))


def _unique_source_diff(proposal: ChangeProposal, kb: KnowledgeBase, day: date,
                        as_of: datetime | None = None) -> bool:
    """원본 적용일 창 안의 확정 판 차이만 반영 확인 근거로 쓴다."""
    if proposal.target.doc_id != CHECKLIST_DOC_ID:
        return False
    try:
        baseline = _baseline(proposal, kb, day)
        current = kb.effective(proposal.target.doc_id, day)
    except KnowledgeError:
        return False
    as_of = as_of if as_of is not None else datetime(day.year, day.month, day.day, tzinfo=KST)
    for impact in template_diff_impacts(kb, as_of):
        if (impact.change.op != 'modify' or impact.change.item_id != proposal.target.item_id
                or (impact.source.id, impact.source.version)
                != (proposal.source.doc_id, proposal.source.version)
                or impact.judgement != '확정'):
            continue
        try:
            new = kb.version(proposal.target.doc_id, impact.change.new_version, day)
        except KnowledgeError:
            continue
        row = template_rows(new).get(proposal.target.item_id)
        if (new.effective_from > baseline.effective_from and row is not None
                and row == template_rows(current).get(proposal.target.item_id)):
            return True
    return False


def _field_check(proposal: ChangeProposal, kb: KnowledgeBase, day: date,
                 template: KnowledgeDoc, *, as_of: datetime | None = None) -> Reflection:
    check = proposal.check
    if VERSION_SUMMARY_FIELD in check.fields:
        return _result(day, template, status='확인 필요', reason=_VERSION_SUMMARY_REASON)
    cells = row_cells(template, check.item_id)
    if cells is None or set(check.fields) - cells.keys():
        return _result(day, template, status='확인 필요', reason='대상 행 또는 열 없음')
    observed = '\n'.join(f'{key}: {cells[key]}' for key in check.fields)
    def matches(row):
        return all(normalize_text(value) == normalize_text(row[key])
                   if check.method == 'field_values' else normalize_text(value) in normalize_text(row[key])
                   for key, value in check.fields.items())

    old = None
    old_cells = None
    if proposal.op == 'modify':
        try:
            old = _baseline(proposal, kb, day)
        except KnowledgeError:
            pass
        old_cells = row_cells(old, check.item_id) if old is not None else None
    baseline_matches = (old_cells is not None and not (set(check.fields) - old_cells.keys())
                        and matches(old_cells))
    if matches(cells) and not baseline_matches:
        return _result(day, template, status='반영됨', observed=observed)
    if proposal.op == 'modify':
        if (old is not None and template.effective_from > old.effective_from
                and old_cells is not None and not (set(check.fields) - old_cells.keys())
                and all(_field_changed(old_cells, cells, key) for key in check.fields)):
            return _result(day, template, status='반영됨', observed=observed)
        if _unique_source_diff(proposal, kb, day, as_of):
            return _result(day, template, status='반영됨', observed=observed)
    if check.method == 'field_values':
        return _result(day, template, observed=observed)
    def previous(old):
        old_cells = row_cells(old, check.item_id)
        if old_cells is None or set(check.fields) - old_cells.keys():
            return None
        return '\n'.join(f'{key}: {old_cells[key]}' for key in check.fields)
    return _mismatch(proposal, kb, day, template, observed, previous)


def _new_check(proposal, kb, day, template):
    try:
        old = _baseline(proposal, kb, day)
    except KnowledgeError:
        return _result(day, template, status='확인 필요', reason='제안 당시 원본 판을 관측할 수 없음')
    section = proposal.target.section
    observed = _section_body(template, section)
    if observed is None:
        return _result(day, template, status='확인 필요', reason='대상 구역 없음')
    def row_ids(body):
        return [match[1] for line in body.splitlines()
                if (match := re.match(rf'^\|\s*({ITEM_ID_EXTRACT.pattern})\s*\|', line))]
    old_ids = set(row_ids(old.body))
    added = [item for item in row_ids(observed) if item not in old_ids]
    matches, unreadable, best = [], False, 0
    for item in added:
        cells = row_cells(template, item)
        if cells is None or TITLE_FIELD not in cells:
            unreadable = True
            continue
        score = sum(normalize_text(word) in normalize_text(cells[TITLE_FIELD])
                    for word in proposal.check.keywords)
        if score > best:
            best, matches = score, [item]
        elif score and score == best:
            matches.append(item)
    if len(matches) == 1:
        return _result(day, template, status='반영됨', observed=observed, item_id=matches[0])
    if matches:
        return _result(day, template, status='확인 필요', observed=observed, reason='새 항목 후보가 둘 이상')
    if unreadable:
        return _result(day, template, status='확인 필요', observed=observed, reason='대상 행 또는 항목 열 없음')
    if (template.version != proposal.target.version and not added
            and not set(row_ids(template.body)) - old_ids):
        return _result(day, template, observed=observed)
    return _mismatch(proposal, kb, day, template, observed, lambda doc: _section_body(doc, section))


def _text_check(proposal, kb, day, template):
    if proposal.target.doc_id == CHECKLIST_DOC_ID:
        return _result(day, template, status='확인 필요', reason=_CHECKLIST_TEXT_REASON)
    observed = _section_body(template, proposal.target.section)
    if observed is None:
        return _result(day, template, status='확인 필요', reason='대상 구역 없음')
    if normalize_text(proposal.check.text) in normalize_text(observed):
        return _result(day, template, status='반영됨', observed=observed)
    return _mismatch(proposal, kb, day, template, observed,
                     lambda doc: _section_body(doc, proposal.target.section))


def check_reflection(proposal, kb: KnowledgeBase, day: datetime) -> Reflection:
    kb = kb.observable(day)
    as_of = day
    day = day.astimezone(KST).date()
    if _is_co_cited(proposal):
        return _co_cited_check(proposal, kb, day)
    try:
        template = kb.effective(proposal.target.doc_id, day)
    except KnowledgeError:
        return _result(day, status='확인 필요',
                       reason=f'원본과 수정 기록이 없어 대조할 수 없음 — {proposal.target.owner} 확인')
    check = proposal.check
    if check.method == 'item_presence':
        matches = (check.item_id in template.item_ids) == check.expect_present
        return _result(day, template, status='반영됨' if matches else '남음')
    if check.method in {'field_values', 'field_contains'}:
        return _field_check(proposal, kb, day, template, as_of=as_of)
    if check.method == 'new_item':
        return _new_check(proposal, kb, day, template)
    if check.method == 'text':
        return _text_check(proposal, kb, day, template)
    try:
        expected = kb.version(proposal.target.doc_id, check.version, day)
    except KnowledgeError:
        return _result(day, template)
    matches = template.effective_from >= expected.effective_from
    return _result(day, template, status='반영됨' if matches else '남음')


def _retro(proposal, reflection, kb, cases, rules, as_of):
    if proposal.op != 'add':
        return proposal.retro
    source = kb.version(proposal.source.doc_id, proposal.source.version, as_of.date())
    candidate = ImpactCandidate(proposal.source.doc_id, proposal.source.version,
                                proposal.target.doc_id, reflection.new_item_id,
                                proposal.target.section, proposal.op, 'candidate',
                                tuple(proposal.evidence_refs))
    impact = Impact(candidate, source, proposal.judgement, proposal.reason, tuple(proposal.evidence_refs))
    return [RetroTarget(**vars(result)) for result in retro_targets(impact, cases, rules, kb, as_of)]


def _rejudge(proposal, kb, as_of):
    candidate = ImpactCandidate(
        proposal.source.doc_id, proposal.source.version, proposal.target.doc_id,
        proposal.target.item_id, proposal.target.section, proposal.op, 'candidate',
        tuple(proposal.evidence_refs))
    impacts = judge_impacts([candidate], kb, as_of)
    if not impacts:
        return '확인 필요', '영향 판정 근거 지식 판을 관측할 수 없음'
    impact = impacts[0]
    if impact.reason != ITEM_METADATA_MISSING_REASON:
        return impact.judgement, impact.reason
    try:
        template = kb.version(proposal.target.doc_id, proposal.target.version,
                              as_of.astimezone(KST).date())
    except KnowledgeError:
        return impact.judgement, impact.reason
    if precommit_confirmed(proposal.op, proposal.target.item_id, proposal.quote,
                           impact.knowledge, template):
        return '확정', None
    return impact.judgement, impact.reason


def _rebuild(proposal, reflection, kb, cases, rules, as_of):
    data = proposal.model_dump()
    try:
        retro = _retro(proposal, reflection, kb, cases, rules, as_of)
    except KnowledgeError:
        _LOG.warning('reflection_retro_unavailable code=knowledge')
        reflection = Reflection.model_validate(reflection.model_dump() | {
            'status': '확인 필요', 'reason': _RETRO_KNOWLEDGE_REASON,
            'new_item_id': None, 'decision': None})
        retro = proposal.retro
    data.update(reflection=reflection, retro=retro)
    if _is_co_cited(proposal):
        return ChangeProposal.model_validate(data)
    if (proposal.target.version is None and proposal.target.item_id is None
            and f'rules:derived_docs.yaml#{proposal.target.doc_id}' in proposal.evidence_refs):
        # 계보는 내용 대조 근거가 아니다. 관측 결과와 영향 판단은 분리한다.
        data.update(judgement='확인 필요',
                    reason=f'원본 본문이 없어 내용 대조 불가 — {proposal.target.owner} 확인')
        return ChangeProposal.model_validate(data)
    if reflection.status == '반영됨' and proposal.reason != DIFF_AMBIGUOUS_REASON:
        data.update(judgement='확정', reason=None)
    elif proposal.judgement == '확정':
        judgement, reason = _rejudge(proposal, kb, as_of)
        data.update(judgement=judgement, reason=reason)
    return ChangeProposal.model_validate(data)


def _log_contract(error):
    fields = sorted({'.'.join(str(part) for part in entry['loc'])
                     for entry in error.errors(include_input=False)})
    _LOG.warning('reflection_contract_rejected fields=%s', fields)


@dataclass(frozen=True)
class ReflectionReport:
    proposal: ChangeProposal
    contract_failed: bool


def reflect_report(proposal, kb, cases, rules, as_of, decisions) -> ReflectionReport:
    if not _aware(as_of):
        raise ValueError('as_of must be timezone-aware')
    as_of = as_of.astimezone(KST)
    kb = kb.observable(as_of)
    day = as_of.date()
    try:
        decision = decisions.get(proposal.proposal_id)
        if decision is not None and _aware(decision.at) and decision.at <= as_of:
            data = decision.model_dump()
            data['note'] = redact(decision.note) if decision.note is not None else None
            reflection = _result(day, status='반영하지 않음', decision=Decision.model_validate(data))
        else:
            reflection = check_reflection(proposal, kb, as_of)
        return ReflectionReport(_rebuild(proposal, reflection, kb, cases, rules, as_of), False)
    except ValidationError as error:
        _log_contract(error)
    try:
        fallback = _result(day, status='확인 필요', reason=_CONTRACT_REASON)
        return ReflectionReport(_rebuild(proposal, fallback, kb, cases, rules, as_of), False)
    except ValidationError as error:
        _log_contract(error)
        return ReflectionReport(proposal, True)


def reflect(proposal, kb, cases, rules, as_of, decisions) -> ChangeProposal:
    return reflect_report(proposal, kb, cases, rules, as_of, decisions).proposal
