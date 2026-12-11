"""E8-05: 변경 신호와 검증된 초안을 기존 판정·출력 계약에 연결한다."""
from __future__ import annotations

import logging
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Annotated

import yaml
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError, model_validator

from recon.item_ids import ITEM_ID_PATTERN, item_id_sort_key
from recon.access import AccessPolicy, default_access_policy
from recon.answer_markers import has_doc_answer_marker
from recon.collectors import PolicyCollector, is_collectable
from recon.snapshot import require_collection
from recon.context import ContextError
from recon.drafter import (
    TITLE_FIELD, VERSION_SUMMARY_FIELD, Drafter, DraftItem, row_cells, template_rows,
)
from recon.freshness import (
    ITEM_METADATA_MISSING_REASON, DiffImpact, Impact, ImpactCandidate, SignalLink,
    detect_signals, judge_impacts, retro_targets,
    precommit_confirmed, template_diff_impacts, unlinked_knowledge,
)
from recon.judge import KST
from recon.knowledge import KnowledgeBase, KnowledgeDoc, KnowledgeError
from recon.mapper import redact
from recon.models import Case
from recon.output import (
    SCHEMA_VERSION, ChangeProposal, ChangeSignal, Decision, FreshnessFile, KnowledgeRef,
    Reflection, ReflectionCheck, RetroTarget, Target, make_proposal_id, normalize_text,
)
from recon.reflection import (
    CO_CITED_SECTION, REPLACEMENT_REASON, guard_remove_replacements, known_decisions, reflect,
)

TARGET_DOCS: dict[str, tuple[str, str]] = {
    "onboarding-checklist": ("온보딩 체크리스트 양식", "인사 담당자"),
    "onboarding-page-template": ("온보딩 페이지 양식", "인사 담당자"),
}
_LOG = logging.getLogger(__name__)
DIFF_ADD_ANCHOR_BASE = 1000
MIN_DUPLICATE_ADD_KEYWORD_LENGTH = 4
DERIVED_DOCS_PATH = Path(__file__).resolve().parents[2] / 'rules' / 'derived_docs.yaml'
_Nonblank = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
_ItemId = Annotated[str, StringConstraints(pattern=ITEM_ID_PATTERN)]


class DerivedDoc(BaseModel):
    """본문 없이 체크리스트 연결 관계만 보관하는 파생 문서 메타데이터."""

    model_config = ConfigDict(extra='forbid', strict=True)
    doc_id: Annotated[str, StringConstraints(pattern=r'^[A-Za-z0-9][A-Za-z0-9._-]*$')]
    title: _Nonblank
    owner: _Nonblank
    items: list[_ItemId] = Field(min_length=1)
    source: _Nonblank


class _DerivedDocs(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    docs: list[DerivedDoc]

    @model_validator(mode='after')
    def _unique(self):
        ids = [doc.doc_id for doc in self.docs]
        if len(ids) != len(set(ids)) or 'onboarding-checklist' in ids:
            raise ValueError('invalid derived document IDs')
        return self


def load_derived_docs(path: Path | None = None) -> tuple[DerivedDoc, ...]:
    """계보 실패는 본문이나 오류 입력을 노출하지 않고 파생 제안만 중단한다."""
    path = path if path is not None else DERIVED_DOCS_PATH
    try:
        # 상위 경로는 정규화하되 파일 자체의 심링크는 거부한다.
        if path.is_symlink() or not path.resolve().is_relative_to(path.parent.resolve()):
            raise ValueError('derived registry outside allowed directory')
        data = yaml.safe_load(path.read_text(encoding='utf-8'))
        return tuple(_DerivedDocs.model_validate(data).docs)
    except (OSError, UnicodeError, yaml.YAMLError, ValueError, RuntimeError):
        _LOG.warning('derived_docs_unavailable')
        return ()


def _derived_proposals(proposals, registry):
    for doc in registry:
        groups = {}
        for proposal in proposals:
            if proposal.target.doc_id != 'onboarding-checklist' or proposal.judgement != '확정':
                continue
            item = (proposal.reflection.new_item_id if proposal.op == 'add'
                    else proposal.target.item_id)
            if item in doc.items:
                groups.setdefault(_source_key(proposal.source), []).append(proposal)
        for key in sorted(groups):
            parents = groups[key]
            source = parents[0].source
            items = ' · '.join(sorted(set(doc.items), key=item_id_sort_key))
            current = f'체크리스트 연결 항목 {items}을 담는 파생 문서이며 원본 본문은 제공되지 않음.'
            proposed = f'체크리스트 연결 항목 {items}의 변경 사항을 확인하고 {doc.owner}가 문서 반영 여부를 확인하세요.'
            yield ChangeProposal(
                proposal_id=make_proposal_id(doc.doc_id, source, 'part-1', 'modify'),
                signal_id=None, source=source,
                target=Target(doc_id=doc.doc_id, title=doc.title, owner=doc.owner,
                              version=None, item_id=None, section='체크리스트 연결 항목'),
                op='modify', current=current, proposed=proposed,
                check=ReflectionCheck(method='text', item_id=None, expect_present=None,
                                      keywords=[], fields={}, version=None, text=proposed),
                evidence_refs=sorted({f'kms:{source.doc_id}@{source.version}',
                                      f'rules:derived_docs.yaml#{doc.doc_id}',
                                      *(p.proposal_id for p in parents)}),
                quote=None, judgement='확인 필요',
                reason=f'원본 본문이 없어 내용 대조 불가 — {doc.owner} 확인', retro=[],
                reflection=Reflection(status='남음', checked_on=None, observed_version=None,
                                      observed=None, new_item_id=None, reason=None, decision=None))


@dataclass(frozen=True)
class _KnowledgeLink:
    """이벤트 신호를 만들지 않고 기존 초안·영향 판정 경로에 지식을 전달한다."""

    knowledge: KnowledgeDoc
    evidence_refs: tuple[str, ...]
    event: None = None
    judgement: str = "확정"


def knowledge_version(kb: KnowledgeBase, day: date) -> str:
    selected = []
    ids = sorted({doc.id for doc in kb.docs}, key=lambda id_: (id_ != "onboarding-checklist", id_))
    for id_ in ids:
        try:
            doc = kb.effective(id_, day)
        except KnowledgeError:
            continue
        selected.append(f"{doc.id} {doc.version}")
    return " · ".join(selected)


def _proposal(signal, draft, impact, template, cases, rules, kb, as_of, anchor):
    source = KnowledgeRef.of(signal.knowledge)
    title, owner = TARGET_DOCS[template.id]
    retro = []
    if draft.op == "add":
        retro = [RetroTarget(**vars(result)) for result in retro_targets(impact, cases, rules, kb, as_of)
                 if result.item_id is None]
    event_refs = (signal.event.ref,) if signal.event is not None else ()
    refs = sorted(set(signal.evidence_refs + impact.evidence_refs + event_refs + (
        f"kms:{source.doc_id}@{source.version}",)))
    return ChangeProposal(
        proposal_id=make_proposal_id(template.id, source, anchor, draft.op),
        signal_id=signal.event.ref if signal.event is not None else None, source=source,
        target=Target(doc_id=template.id, title=title, version=template.version,
                      item_id=draft.item_id, section=draft.section, owner=owner),
        op=draft.op, current=None if draft.op == "add" else template_rows(template).get(draft.item_id),
        proposed=draft.proposed, check=draft.check, evidence_refs=refs, quote=draft.quote,
        judgement=impact.judgement, reason=impact.reason, retro=retro,
        reflection=Reflection(status="남음", checked_on=None, observed_version=None,
                              observed=None, new_item_id=None, reason=None, decision=None))


def draft_template(kb: KnowledgeBase, source: KnowledgeDoc, as_of: datetime) -> KnowledgeDoc:
    """Draft against the source's effective-day edition, observed by execution time."""
    visible = kb.observable(as_of)
    if not any((doc.id, doc.version) == (source.id, source.version) for doc in visible.docs) or source.effective_from > as_of.astimezone(KST).date():
        raise KnowledgeError('proposal_source_unavailable')
    try:
        template = visible.effective('onboarding-checklist', source.effective_from)
    except KnowledgeError:
        raise KnowledgeError('proposal_template_not_effective') from None
    if template.access_scope != 'llm_allowed':
        raise KnowledgeError('proposal_template_access_denied')
    return template


_draft_template = draft_template


@dataclass(frozen=True)
class ProposalReport:
    proposals: tuple[ChangeProposal, ...]
    no_impact: int = 0
    contract_rejected: int = 0
    template_unavailable: bool = False


def to_proposals_report(signal: SignalLink | _KnowledgeLink, drafts: Sequence[DraftItem],
                        kb, cases, rules, as_of: datetime) -> ProposalReport:
    if as_of.tzinfo is None or as_of.utcoffset() is None:
        raise ValueError("as_of must be timezone-aware")
    kb = kb.observable(as_of)
    if signal.knowledge is None or signal.judgement != "확정":
        return ProposalReport(())
    try:
        template = _draft_template(kb, signal.knowledge, as_of)
    except KnowledgeError:
        _LOG.warning("proposal_template_unavailable")
        return ProposalReport((), template_unavailable=True)
    proposals, seen, new_number = [], set(), 0
    no_impact = contract_rejected = 0
    ordered = sorted(drafts, key=lambda d: (
        d.op, d.section or "", d.item_id or "",
        tuple(sorted(normalize_text(word) for word in d.check.keywords))))
    for draft in ordered:
        # 같은 항목·연산 중복은 하나만 유지한다. add는 제목/본문과 위치로 구분한다.
        key = (draft.item_id, draft.op, draft.proposed if draft.op == "add" else None,
               draft.section if draft.op == "add" else None)
        if key in seen:
            continue
        seen.add(key)
        candidate = ImpactCandidate(signal.knowledge.id, signal.knowledge.version, template.id,
                                    draft.item_id, draft.section, draft.op, "candidate", signal.evidence_refs)
        impacts = judge_impacts([candidate], kb, as_of)
        if not impacts:
            no_impact += 1
            _LOG.warning("proposal_no_impact")
            continue
        impact = impacts[0]
        if (impact.reason == ITEM_METADATA_MISSING_REASON
                and precommit_confirmed(draft.op, draft.item_id, draft.quote,
                                        impact.knowledge, template)):
            impact = replace(impact, judgement='확정', reason=None)
        if draft.op == "add":
            new_number += 1
        anchor = f"new-{new_number}" if draft.op == "add" else draft.item_id
        try:
            proposals.append(_proposal(signal, draft, impact, template, cases, rules, kb, as_of, anchor))
        except ValidationError as error:
            contract_rejected += 1
            fields = sorted({".".join(str(part) for part in entry["loc"])
                             for entry in error.errors(include_input=False)})
            _LOG.warning("proposal_contract_rejected fields=%s", fields)
        except (ValueError, TypeError):
            contract_rejected += 1
            _LOG.warning("proposal_contract_rejected")
    guarded = guard_remove_replacements(sorted(proposals, key=lambda p: p.proposal_id), kb, as_of)
    return ProposalReport(guarded, no_impact, contract_rejected)


def to_proposals(signal: SignalLink | _KnowledgeLink, drafts: Sequence[DraftItem], kb, cases, rules,
                 as_of: datetime) -> tuple[ChangeProposal, ...]:
    return to_proposals_report(signal, drafts, kb, cases, rules, as_of).proposals


def change_signal(link: SignalLink) -> ChangeSignal:
    event = link.event
    return ChangeSignal(
        signal_id=event.ref, channel=event.channel, kind=event.kind,
        ts=event.ts.replace(tzinfo=KST) if event.ts.utcoffset() is None else event.ts,
        title=redact(event.title) if event.title else event.title,
        actor=redact(event.actor) if event.actor else event.actor,
        knowledge=KnowledgeRef.of(link.knowledge) if link.knowledge else None,
        judgement=link.judgement, reason=link.reason)


_change_signal = change_signal


def _new_proposals(link, kb, cases, rules, as_of, drafter):
    if link.knowledge is None or link.judgement != "확정":
        return ()
    if drafter is None:
        _LOG.warning("draft_disabled")
        return ()
    try:
        template = _draft_template(kb, link.knowledge, as_of)
        outcome = drafter.draft(link.knowledge, template, as_of=as_of,
                                **({'allow_replay': True} if kb.allow_replay else {}))
        _LOG.info("drafter model=%s prompt_version=%s attempts=%d",
                  outcome.model, outcome.prompt_version, outcome.attempts)
        if not outcome.drafts:
            _LOG.warning("draft_no_proposals")
        return to_proposals(link, outcome.drafts, kb, cases, rules, as_of)
    except (KnowledgeError, ContextError) as error:
        _LOG.warning("draft_boundary_failed exception=%s", type(error).__name__)
        return ()


def _source_key(knowledge: KnowledgeRef | None) -> tuple[str, str] | None:
    return (knowledge.doc_id, knowledge.version) if knowledge else None


def _confirmed_draft_sources(kb: KnowledgeBase, day: date,
                             impacts: Sequence[DiffImpact]) -> dict[tuple[str, str], dict[str, str]]:
    confirmed: dict[tuple[str, str], dict[str, str]] = {}
    for impact in impacts:
        if impact.judgement != '확정':
            continue
        try:
            new = kb.version('onboarding-checklist', impact.change.new_version, day)
        except KnowledgeError:
            _LOG.debug('draft_supersede_version_unavailable')
            continue
        if new.effective_from >= impact.source.effective_from:
            additions = confirmed.setdefault((impact.source.id, impact.source.version), {})
            if impact.change.op == 'add':
                additions[impact.change.item_id] = unicodedata.normalize(
                    'NFC', template_rows(new).get(impact.change.item_id, ''))
    return confirmed


def _draft_changed_rows(kb: KnowledgeBase, day: date | datetime) -> list[tuple[date, set[str]]]:
    kb = kb.observable(day)
    day = day.astimezone(KST).date() if isinstance(day, datetime) else day
    try:
        versions = sorted((doc for doc in kb.get('onboarding-checklist')
                           if doc.effective_from <= day), key=lambda doc: doc.effective_from)
    except (KeyError, KnowledgeError):
        return []
    changes = []
    for old, new in zip(versions, versions[1:]):
        before, after = ({item: ' '.join(unicodedata.normalize('NFC', row).split())
                          for item, row in template_rows(doc).items()} for doc in (old, new))
        changed = set(old.item_ids) ^ set(new.item_ids)
        changed.update(item for item in before.keys() & after.keys() if before[item] != after[item])
        changes.append((new.effective_from, changed))
    return changes


def _draft_claimed_items(proposals: dict[str, ChangeProposal]) -> set[str]:
    claimed: set[str] = set()
    for proposal in proposals.values():
        item = proposal.reflection.new_item_id
        if proposal.target.doc_id != 'onboarding-checklist' or item is None:
            continue
        anchor = f'new-{DIFF_ADD_ANCHOR_BASE + int(item.split("-")[1])}'
        diff_id = make_proposal_id(proposal.target.doc_id, proposal.source, anchor, 'add')
        if proposal.proposal_id != diff_id:
            claimed.add(item)
    return claimed


def _counted_draft_adds(candidates: dict[str, ChangeProposal],
                        confirmed: dict[tuple[str, str], dict[str, str]],
                        proposals: dict[str, ChangeProposal]) -> set[str]:
    """미점유 새 항목 수가 겹치는 후보 수 이상인 원본만 후보를 모두 정리한다."""
    claimed = _draft_claimed_items(proposals)
    available: dict[tuple[str, str], dict[str, str]] = {
        source: {item: row for item, row in additions.items() if item not in claimed}
        for source, additions in confirmed.items()}
    overlapping: dict[tuple[str, str], set[str]] = {}
    for pid, proposal in candidates.items():
        if proposal.op != 'add':
            continue
        source = _source_key(proposal.source)
        keywords = {unicodedata.normalize('NFC', word) for word in proposal.check.keywords if word}
        if any(word in row for row in available[source].values() for word in keywords):
            overlapping.setdefault(source, set()).add(pid)
    removed: set[str] = set()
    for source, drafts in overlapping.items():
        if len(available[source]) >= len(drafts):
            removed.update(drafts)
    return removed


def _supersede_drafts(proposals: dict[str, ChangeProposal], kb: KnowledgeBase,
                      as_of: datetime, impacts: Sequence[DiffImpact],
                      protected: set[str]) -> dict[str, ChangeProposal]:
    """관측한 새 판이 정리한 미결정 체크리스트 후보만 제외한다."""
    confirmed = _confirmed_draft_sources(kb, as_of.date(), impacts)
    if not confirmed:
        return proposals
    changes = _draft_changed_rows(kb, as_of)
    candidates: dict[str, ChangeProposal] = {
        pid: p for pid, p in proposals.items()
        if _source_key(p.source) in confirmed and p.target.doc_id == 'onboarding-checklist'
        and p.judgement == '확인 필요' and p.reflection.status != '반영하지 않음'
        and p.reflection.decision is None and pid not in protected}
    removable_adds = _counted_draft_adds(candidates, confirmed, proposals)
    kept: dict[str, ChangeProposal] = {}
    for pid, proposal in proposals.items():
        reason = None
        if pid in removable_adds:
            reason = 'duplicate_add'
        elif (pid in candidates and proposal.op in {'modify', 'remove'}
              and proposal.target.item_id is not None
              and not any(proposal.target.item_id in items for start, items in changes
                          if start >= proposal.source.effective_from)):
            reason = 'row_unchanged'
        if reason is None:
            kept[pid] = proposal
        else:
            _LOG.info('draft_superseded proposal_id=%s reason=%s', pid, reason)
    return kept


def _merge_duplicate_draft_adds(proposals: dict[str, ChangeProposal],
                                protected: set[str]) -> dict[str, ChangeProposal]:
    """같은 원본·구역에서 핵심어가 상대 문구에 포함되는 A를 남긴다."""
    candidates = {pid: p for pid, p in proposals.items()
                  if p.target.doc_id == 'onboarding-checklist' and p.op == 'add'
                  and p.judgement == '확인 필요' and p.check.method == 'new_item'
                  and p.reflection.status != '반영하지 않음'
                  and p.reflection.decision is None and pid not in protected}
    edges = {pid: set() for pid in candidates}
    for aid, a in candidates.items():
        keywords = tuple(normalize_text(word) for word in a.check.keywords)
        if sum(len(word) for word in keywords) < MIN_DUPLICATE_ADD_KEYWORD_LENGTH:
            continue
        for bid, b in candidates.items():
            if (aid != bid and _source_key(a.source) == _source_key(b.source)
                    and a.target.section == b.target.section and b.proposed is not None
                    and all(word in normalize_text(b.proposed) for word in keywords)):
                edges[aid].add(bid)
    remaining, removed = set(candidates), set()
    while remaining:
        roots = [pid for pid in remaining
                 if not any(pid in edges[other] for other in remaining if other != pid)]
        chosen = min(roots or remaining)
        duplicates = edges[chosen] & remaining
        remaining -= duplicates | {chosen}
        removed.update(duplicates)
    for pid in sorted(removed):
        _LOG.info('draft_superseded proposal_id=%s reason=duplicate_draft_add', pid)
    return {pid: p for pid, p in proposals.items() if pid not in removed}


def _claimed(proposal: ChangeProposal) -> tuple[str, str, str | None, str]:
    item = proposal.reflection.new_item_id if proposal.op == 'add' else proposal.target.item_id
    return (proposal.source.doc_id, proposal.source.version, item, proposal.op)


def _diff_draft(impact: DiffImpact, old: KnowledgeDoc, new: KnowledgeDoc) -> DraftItem:
    change = impact.change
    values = dict(item_id=None if change.op == 'add' else change.item_id,
                  expect_present=None, keywords=[], fields={}, version=None, text=None)
    proposed = None
    if change.op == 'modify':
        before = row_cells(old, change.item_id) or {}
        after = row_cells(new, change.item_id) or {}
        fields = {name: redact(value) for name, value in after.items()
                  if name != VERSION_SUMMARY_FIELD and value.strip() and before.get(name) != value}
        values.update(method='field_contains', fields=fields)
        proposed = '\n'.join(f'{name}: {value}' for name, value in fields.items())
    elif change.op == 'remove':
        values.update(method='item_presence', expect_present=False)
    else:
        values.update(method='new_item', keywords=[redact(word) for word in impact.keywords])
        proposed = redact((row_cells(new, change.item_id) or {}).get(TITLE_FIELD, ''))
    section = redact(impact.section) if impact.section is not None else None
    return DraftItem(item_id=values['item_id'], section=section, op=change.op,
                     proposed=proposed, check=ReflectionCheck(**values), quote=None)


def _diff_proposals(impacts: Sequence[DiffImpact], claimed: set[tuple[str, str, str | None, str]],
                    kb: KnowledgeBase, cases: Sequence[Case], rules: dict,
                    as_of: datetime) -> tuple[ChangeProposal, ...]:
    proposals = []
    for impact in impacts:
        change, source = impact.change, impact.source
        key = (source.id, source.version, change.item_id, change.op)
        if key in claimed:
            continue
        try:
            _draft_template(kb, source, as_of)
            old = kb.version('onboarding-checklist', change.old_version, as_of.date())
            new = kb.version(old.id, change.new_version, as_of.date())
            draft = _diff_draft(impact, old, new)
            refs = tuple(sorted(set(change.evidence_refs + (f'kms:{source.id}@{source.version}',))))
            candidate = ImpactCandidate(source.id, source.version, old.id, draft.item_id,
                                        draft.section, change.op, 'template_diff', refs)
            linked = Impact(candidate, source, impact.judgement, impact.reason, refs)
            anchor = (f'new-{DIFF_ADD_ANCHOR_BASE + int(change.item_id.split("-")[1])}'
                      if change.op == 'add' else change.item_id)
            proposal = _proposal(_KnowledgeLink(source, refs), draft, linked, old,
                                 cases, rules, kb, as_of, anchor)
            data = proposal.model_dump()
            if proposal.current is not None:
                data['current'] = redact(proposal.current)
            proposals.append(ChangeProposal.model_validate(data))
            claimed.add(key)
        except KnowledgeError:
            _LOG.warning('template_diff_unavailable item=%s source=%s@%s',
                         change.item_id, source.id, source.version)
        except (ValidationError, ValueError):
            _LOG.warning('proposal_contract_rejected item=%s source=%s@%s',
                         change.item_id, source.id, source.version)
    return tuple(proposals)


def _reflect_derived(reflected, registry, raw_decisions, kb, cases, rules, as_of):
    for proposal in _derived_proposals(tuple(reflected.values()), registry):
        previous = reflected.get(proposal.proposal_id)
        if previous is not None:
            proposal = ChangeProposal.model_validate(proposal.model_dump() | {
                'reflection': previous.reflection,
                'evidence_refs': sorted(set(previous.evidence_refs) | set(proposal.evidence_refs))})
        derived_decisions = {proposal.proposal_id: raw_decisions[proposal.proposal_id]} \
            if proposal.proposal_id in raw_decisions else {}
        reflected[proposal.proposal_id] = reflect(
            proposal, kb, cases, rules, as_of, derived_decisions)


def _rule_page(doc):
    return (doc.kind == 'rule' and doc.access_scope == 'llm_allowed'
            and not has_doc_answer_marker(doc.id, doc.title, doc.source, doc.path, doc.body))


def _co_cited_proposals(proposals, kb, day):
    """확정 체크리스트 행의 명시적인 문서 연결만 규정 페이지로 확장한다."""
    kb = kb.observable(day)
    day = day.astimezone(KST).date() if isinstance(day, datetime) else day
    try:
        template = kb.effective('onboarding-checklist', day)
    except KnowledgeError:
        return
    rule_versions = {}
    for doc in kb.docs:
        if doc.id != template.id and _rule_page(doc):
            rule_versions.setdefault(doc.id, []).append(doc)
    candidates = []
    for id_ in sorted(rule_versions):
        try:
            current = kb.effective(id_, day)
        except KnowledgeError:
            continue
        if current in rule_versions[id_]:
            candidates.append((current, unicodedata.normalize('NFC', current.title).strip(),
                               rule_versions[id_]))
    groups = {}
    for parent in proposals:
        if (parent.target.doc_id != template.id or parent.judgement != '확정'
                or parent.reflection.status == '반영하지 않음'
                or parent.op not in {'add', 'modify'}):
            continue
        item = parent.reflection.new_item_id if parent.op == 'add' else parent.target.item_id
        if item not in template.item_ids:
            continue
        cells = row_cells(template, item)
        if cells is None:
            continue
        tokens = {unicodedata.normalize('NFC', token).strip()
                  for token in cells.get('안내 문서', '').split(' · ')} - {''}
        try:
            source = kb.version(parent.source.doc_id, parent.source.version, day)
        except KnowledgeError:
            continue
        source_title = unicodedata.normalize('NFC', source.title)
        source_tokens = {token for token in tokens if len(token) >= 4 and token in source_title}
        if not source_tokens:
            continue
        for current, title, versions in candidates:
            if current.id == source.id or title not in tokens or not (source_tokens - {title}):
                continue
            older = [doc for doc in versions if doc.effective_from < source.effective_from]
            if not older:
                continue
            baseline = max(older, key=lambda doc: doc.effective_from)
            key = (source.id, source.version, current.id)
            group = groups.setdefault(key, (source, baseline, current.title, [], set()))
            group[3].append(parent.proposal_id)
            group[4].add(item)
    for key in sorted(groups):
        source_doc, baseline, title, parents, items = groups[key]
        source = KnowledgeRef.of(source_doc)
        context = (f'{title} ({baseline.version}), 원본 {source_doc.title} '
                   f'적용일 {source_doc.effective_from.isoformat()}, '
                   f'근거 체크리스트 항목 {" · ".join(sorted(items, key=item_id_sort_key))}')
        proposed = f'{context}: 함께 안내된 규정 페이지의 변경 사항을 담당자가 확인하고 반영하세요.'
        yield ChangeProposal(
            proposal_id=make_proposal_id(baseline.id, source, 'part-1', 'modify'),
            signal_id=None, source=source,
            target=Target(doc_id=baseline.id, title=title, owner='규정 페이지 담당자',
                          version=baseline.version, item_id=None, section=CO_CITED_SECTION),
            op='modify', current=f'{context}: 규정 페이지 판이 원본 적용일보다 오래됨.',
            proposed=proposed,
            check=ReflectionCheck(method='text', item_id=None, expect_present=None,
                                  keywords=[], fields={}, version=None, text=proposed),
            evidence_refs=sorted({f'kms:{source.doc_id}@{source.version}',
                                  f'kms:{baseline.id}@{baseline.version}', *parents}),
            quote=None, judgement='확정', reason=None, retro=[],
            reflection=Reflection(status='남음', checked_on=None, observed_version=None,
                                  observed=None, new_item_id=None, reason=None, decision=None))


def _reflect_co_cited(reflected, kb, cases, rules, as_of, decisions):
    rejected = {p.proposal_id for p in reflected.values()
                if p.reflection.status == '반영하지 않음'}
    for previous in tuple(reflected.values()):
        if previous.target.section != CO_CITED_SECTION:
            continue
        parents = {ref for ref in previous.evidence_refs
                   if ref.startswith('onboarding-checklist@')}
        if parents and parents <= rejected:
            del reflected[previous.proposal_id]
    for proposal in _co_cited_proposals(tuple(reflected.values()), kb, as_of):
        previous = reflected.get(proposal.proposal_id)
        if previous is not None:
            proposal = ChangeProposal.model_validate(proposal.model_dump() | {
                'reflection': previous.reflection,
                'evidence_refs': sorted((set(previous.evidence_refs) | set(proposal.evidence_refs))
                                        - rejected)})
        selected = {proposal.proposal_id: decisions[proposal.proposal_id]} \
            if proposal.proposal_id in decisions else {}
        reflected[proposal.proposal_id] = reflect(proposal, kb, cases, rules, as_of, selected)


def build_freshness(collector, rules, kb: KnowledgeBase, as_of: datetime, *,
                    prev: FreshnessFile | None, drafter: Drafter | None,
                    runner: str, rules_version: str,
                    decisions: Mapping[str, Decision] | None = None,
                    last_run: date | None = None,
                    policy: AccessPolicy | None = None) -> FreshnessFile | None:
    policy = default_access_policy() if policy is None else policy
    if as_of.tzinfo is None or as_of.utcoffset() is None:
        raise ValueError("as_of must be timezone-aware")
    as_of = as_of.astimezone(KST)
    if not isinstance(collector, PolicyCollector):
        collector = PolicyCollector(collector, policy)
    require_collection(collector, as_of, policy)
    kb = kb.observable(as_of)
    registry = load_derived_docs() if drafter is not None else ()
    target_ids = set(TARGET_DOCS) | {doc.doc_id for doc in registry}
    cases = collector.cases(as_of)
    events = {}
    for case in cases:
        for event in collector.events(case, datetime.min.replace(tzinfo=KST), as_of):
            if is_collectable(event, policy):
                events.setdefault(event.ref, event)
    signals = {s.signal_id: s for s in prev.signals} if prev else {}
    proposals = {p.proposal_id: p for p in prev.proposals} if prev else {}
    attempted = {_source_key(s.knowledge) for s in signals.values() if s.knowledge}
    attempted.update(_source_key(p.source) for p in proposals.values())
    previous_ids = set(signals)
    links = detect_signals(tuple(events.values()), kb, as_of)
    for link in links:
        signal = _change_signal(link)
        # 전날 제안이 참조한 신호·근거 스냅샷도 함께 보존한다.
        signals.setdefault(signal.signal_id, signal)
        key = _source_key(signal.knowledge)
        if signal.signal_id in previous_ids or key in attempted:
            continue
        for proposal in _new_proposals(link, kb, cases, rules, as_of, drafter):
            proposals.setdefault(proposal.proposal_id, proposal)
        if key is not None:
            attempted.add(key)
    day = as_of.date()
    previous_day = prev.as_of.astimezone(KST).date() if prev else last_run
    since = min(previous_day + timedelta(days=1), day) if previous_day is not None else day
    for doc in unlinked_knowledge(kb, links, as_of, since=since):
        # 대상 문서의 새 판은 변경 원본이 아니라 반영 확인 대상이다.
        if doc.id in target_ids or (doc.id, doc.version) in attempted:
            continue
        link = _KnowledgeLink(doc, (f"kms:{doc.id}@{doc.version}",))
        for proposal in _new_proposals(link, kb, cases, rules, as_of, drafter):
            proposals.setdefault(proposal.proposal_id, proposal)
    raw_decisions = decisions if decisions is not None else {}
    ordered_signals = sorted(signals.values(), key=lambda s: (s.ts, s.signal_id))
    diff_impacts = template_diff_impacts(kb, as_of)
    # Position discovery needs observation, while decisions are applied to the final ID set.
    observed = [reflect(p, kb, cases, rules, as_of, {}) for p in proposals.values()]
    if drafter is not None:
        claimed = {_claimed(p) for p in observed}
        for proposal in _diff_proposals(diff_impacts, claimed,
                                        kb, cases, rules, as_of):
            proposals.setdefault(proposal.proposal_id, proposal)
    selected_decisions = {pid: decision for pid, decision in raw_decisions.items()
                          if pid in proposals}
    reflected = {p.proposal_id: reflect(p, kb, cases, rules, as_of, selected_decisions)
                 for p in proposals.values()}
    protected = set(raw_decisions) | {
        p.proposal_id for p in proposals.values()
        if p.judgement == '확정' or p.reflection.status == '반영하지 않음'
        # 대체 가능성으로 보류한 삭제는 낮추기 전 확정의 보호를 유지한다.
        or p.reason == REPLACEMENT_REASON or p.reflection.decision is not None}
    reflected = _supersede_drafts(reflected, kb, as_of, diff_impacts, protected)
    reflected = _merge_duplicate_draft_adds(reflected, protected)
    reflected = {p.proposal_id: p for p in guard_remove_replacements(
        reflected.values(), kb, as_of)}
    _reflect_derived(reflected, registry, raw_decisions, kb, cases, rules, as_of)
    if drafter is not None:
        _reflect_co_cited(reflected, kb, cases, rules, as_of, raw_decisions)
    known_decisions(raw_decisions, reflected)
    if not signals and not reflected:
        return None
    ordered_proposals = sorted(reflected.values(), key=lambda p: p.proposal_id)
    return FreshnessFile(
        schema_version=SCHEMA_VERSION, as_of=as_of, runner=runner, rules_version=rules_version,
        knowledge_version=knowledge_version(kb, as_of.date()), signals=ordered_signals,
        proposals=ordered_proposals, summary=FreshnessFile.summarize(ordered_signals, ordered_proposals))
