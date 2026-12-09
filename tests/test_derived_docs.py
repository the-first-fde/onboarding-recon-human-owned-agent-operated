"""E8-30-03: 합성 체크리스트 제안으로 파생 문서 계보를 검증한다."""

from collection_helpers import SuccessfulCollection
from datetime import date

import pytest

from recon import proposals as module
from recon.knowledge import KnowledgeBase
from recon.output import ChangeProposal, FreshnessFile
from recon.reflection import reflect
from test_reflection import document, instant, proposal


class EmptyCollector(SuccessfulCollection):
    def cases(self, as_of):
        return []


def checklist(item='ON-31', *, op='modify', judgement='확정', version='p1'):
    data = proposal('new_item' if op == 'add' else 'item_presence' if op == 'remove'
                    else 'field_contains').model_dump()
    anchor = 'new-1' if op == 'add' else item
    data['proposal_id'] = f'onboarding-checklist@synthetic-policy@{version}/{anchor}/{op}'
    data['source']['version'] = version
    data['target'].update(doc_id='onboarding-checklist', item_id=None if op == 'add' else item)
    data['check']['item_id'] = None if op == 'add' else item
    data.update(judgement=judgement, reason='Synthetic uncertainty' if judgement != '확정' else None)
    if op == 'add':
        data['reflection'].update(status='반영됨', checked_on=date(2026, 2, 10), new_item_id=item)
    return ChangeProposal.model_validate(data)


def snapshot(proposals):
    return FreshnessFile(schema_version='1.0', as_of=instant(), runner='pipeline',
                         rules_version='synthetic', knowledge_version='synthetic', signals=[],
                         proposals=sorted(proposals, key=lambda p: p.proposal_id),
                         summary=FreshnessFile.summarize([], proposals))


def run(previous=None, *, drafter=object(), kb=None, decisions=None):
    return module.build_freshness(EmptyCollector(), {}, kb or KnowledgeBase(()), instant(),
                                 prev=previous, drafter=drafter, runner='pipeline',
                                 rules_version='synthetic', decisions=decisions)


def isolate(monkeypatch):
    # 최종 반영 확인 뒤의 판단만 주입하여 생성 경계를 검사한다.
    monkeypatch.setattr(module, 'reflect', lambda p, *args: p)
    monkeypatch.setattr(module, 'template_diff_impacts', lambda *args: ())


def derived(result):
    return [p for p in result.proposals if p.target.doc_id == 'onboarding-page-template']


def test_registry_contents():
    doc, = module.load_derived_docs()
    assert (doc.doc_id, doc.title, doc.owner) == (
        'onboarding-page-template', '온보딩 페이지 양식', '인사 담당자')
    assert doc.items == ['ON-14', 'ON-31', 'ON-32', 'ON-44', 'ON-45', 'ON-46']
    assert doc.source == '02_온보딩/01_노션DB_구조.md 표 5'


def test_registry_allows_symlinked_parent(tmp_path, symlink_or_skip, caplog):
    actual = tmp_path / 'actual'
    actual.mkdir()
    (actual / 'registry.yaml').write_text('docs: []\n', encoding='utf-8', newline='\n')
    link = tmp_path / 'linked-directory'
    symlink_or_skip(link, actual, target_is_directory=True)
    # 빈 계보와 로드 실패는 반환값이 같으므로 경고가 없는지도 검사한다.
    assert module.load_derived_docs(link / 'registry.yaml') == ()
    assert 'derived_docs_unavailable' not in caplog.text


def test_registry_rejects_symlinked_file_in_same_directory(tmp_path, symlink_or_skip, caplog):
    target = tmp_path / 'actual.yaml'
    target.write_text('docs: []\n', encoding='utf-8', newline='\n')
    link = tmp_path / 'registry.yaml'
    symlink_or_skip(link, target)
    assert module.load_derived_docs(link) == ()
    assert 'derived_docs_unavailable' in caplog.text


@pytest.mark.parametrize('content', [None, 'docs: [', 'docs: [{}]',
    'docs: [{doc_id: x, title: x, owner: x, items: [bad], source: x}]',
    'docs: [{doc_id: x, title: " ", owner: x, items: [ON-31], source: x}]'])
def test_unavailable_registry_preserves_checklist(tmp_path, monkeypatch, caplog, content):
    isolate(monkeypatch)
    path = tmp_path / 'derived_docs.yaml'
    if content is not None:
        path.write_text(content, encoding='utf-8', newline='\n')
    monkeypatch.setattr(module, 'DERIVED_DOCS_PATH', path)
    p = checklist()
    assert run(snapshot([p])).proposals == [p]
    assert 'derived_docs_unavailable' in caplog.text
    assert module.load_derived_docs(path) == ()


@pytest.mark.parametrize('op', ['modify', 'remove', 'add'])
def test_linked_confirmed_proposals_group_and_carry(monkeypatch, op):
    isolate(monkeypatch)
    p, other = checklist(op=op), checklist('ON-46')
    first = run(snapshot([p]))
    d, = derived(first)
    assert d.proposal_id == 'onboarding-page-template@synthetic-policy@p1/part-1/modify'
    assert (d.target.version, d.target.item_id, d.target.section) == (None, None, '체크리스트 연결 항목')
    assert d.target.title == '온보딩 페이지 양식' and d.target.owner == '인사 담당자'
    assert d.op == 'modify' and d.judgement == '확인 필요'
    assert d.reason == '원본 본문이 없어 내용 대조 불가 — 인사 담당자 확인'
    assert 'ON-31' in d.current and 'ON-31' in d.proposed
    assert d.check.method == 'text' and d.check.text == d.proposed
    assert d.quote is None and d.retro == [] and d.signal_id is None
    assert set(d.evidence_refs) >= {p.proposal_id, 'kms:synthetic-policy@p1',
                                   'rules:derived_docs.yaml#onboarding-page-template'}
    assert FreshnessFile.model_validate_json(first.model_dump_json()) == first
    assert run(first) == first
    second = run(snapshot(first.proposals + [other]))
    updated, = derived(second)
    assert updated.proposal_id == d.proposal_id
    assert set(updated.evidence_refs) >= {p.proposal_id, other.proposal_id}
    assert run(second) == second


def test_only_confirmed_linked_checklist_and_enabled_drafter(monkeypatch):
    isolate(monkeypatch)
    pending_add = checklist(op='add').model_copy(update={'reflection': proposal().reflection})
    proposals = [checklist('ON-01'), checklist(judgement='확인 필요'), pending_add]
    assert derived(run(snapshot(proposals))) == []
    assert derived(run(snapshot([checklist()]), drafter=None)) == []
    result = run(snapshot([checklist(), checklist('ON-46', version='p2')]))
    assert len(derived(result)) == 2


def test_reflection_stays_unknown_even_if_text_later_matches(monkeypatch):
    isolate(monkeypatch)
    d, = derived(run(snapshot([checklist()])))
    result = reflect(d, KnowledgeBase(()), [], {}, instant(), {})
    assert result.judgement == '확인 필요'
    assert result.reflection.status == '확인 필요'
    assert result.reflection.reason == '원본과 수정 기록이 없어 대조할 수 없음 — 인사 담당자 확인'
    body = '## 체크리스트 연결 항목\n' + d.proposed
    kb = KnowledgeBase((document('v1', 1, None, body, (), 'onboarding-page-template'),))
    matched = reflect(d, kb, [], {}, instant(), {})
    assert matched.reflection.status == '반영됨'
    assert matched.judgement == '확인 필요' and matched.reason == d.reason


def test_target_is_excluded_from_unlinked_sources(monkeypatch):
    isolate(monkeypatch)
    doc = document('v1', 1, None, 'Synthetic', (), 'onboarding-page-template')
    monkeypatch.setattr(module, 'unlinked_knowledge', lambda *args, **kwargs: [doc])
    def unexpected(*args):
        pytest.fail('derived target must not be drafted as a change source')
    monkeypatch.setattr(module, '_new_proposals', unexpected)
    assert 'onboarding-page-template' in module.TARGET_DOCS
    assert run(kb=KnowledgeBase((doc,))) is None


@pytest.mark.parametrize('op,item', [('modify', 'ON-31'), ('remove', 'ON-31'), ('add', 'ON-32')])
def test_real_build_uses_final_reflection_and_applies_derived_decision(op, item, caplog):
    from test_reflection import HEADER, decision

    p = checklist(item, op=op)
    old_body = '## Alpha\n' + HEADER + '| ON-31 | Setup | HR | original |\n'
    new_body = '## Alpha\n' + HEADER
    if op != 'remove':
        new_body += '| ON-31 | Setup | HR | safer setup |\n'
    if op == 'add':
        new_body += '| ON-32 | security training | HR | new |\n'
    kb = KnowledgeBase((
        document('v1', 1, 9, old_body, ('ON-31',), 'onboarding-checklist'),
        document('v2', 9, None, new_body,
                 () if op == 'remove' else ('ON-31', 'ON-32') if op == 'add' else ('ON-31',),
                 'onboarding-checklist'),
        document('p1', 5, None, 'Synthetic policy', (), 'synthetic-policy'),
    ))
    pid = 'onboarding-page-template@synthetic-policy@p1/part-1/modify'
    decisions = {pid: decision(pid, day=10)}
    first = run(snapshot([p]), kb=kb, decisions=decisions)
    parent = next(x for x in first.proposals if x.proposal_id == p.proposal_id)
    assert parent.reflection.status == '반영됨' and parent.judgement == '확정'
    assert parent.reflection.new_item_id == ('ON-32' if op == 'add' else None)
    d, = derived(first)
    assert d.judgement == '확인 필요'
    assert d.reflection.status == '반영하지 않음' and d.reflection.decision == decisions[pid]
    assert 'unknown_proposal' not in caplog.text
    assert run(first, kb=kb, decisions=decisions) == first
