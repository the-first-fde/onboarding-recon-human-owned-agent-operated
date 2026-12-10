"""E10-02 independent review regressions, synthetic inputs only."""
import ast
from datetime import date, datetime
from pathlib import Path

import pytest
import yaml

from recon.knowledge import KnowledgeBase, KnowledgeError, KnowledgePolicyError, load_knowledge
from test_snapshot_time import document, instant


@pytest.mark.parametrize('field', ['observed_basis', 'observed_precision', 'observed_kind'])
def test_r1_missing_observation_field_rejected(tmp_path, field):
    values = document().model_dump(mode='json', exclude={'body', 'path'})
    values.pop(field)
    (tmp_path/'doc.md').write_text('---\n'+yaml.safe_dump(values)+'---\nSynthetic', encoding='utf-8', newline='\n')
    with pytest.raises(KnowledgeError, match=field):
        load_knowledge(tmp_path)


def retro_kb():
    old = document(id='onboarding-checklist', kind='template', version='v1',
        effective_from=date(2026, 7, 1), effective_to=date(2026, 11, 10),
        observed_at=instant('2026-07-01T09:00:00+09:00'))
    new = old.model_copy(update={'version': 'v2', 'effective_from': date(2026, 11, 10),
        'effective_to': None, 'observed_at': instant('2026-11-20T09:00:00+09:00')})
    return KnowledgeBase((old, new))


def test_r2_unobserved_successor_does_not_close_visible_predecessor():
    kb = retro_kb()
    before = kb.observable(instant())
    assert before.effective('onboarding-checklist', date(2026, 11, 18)).version == 'v1'
    assert before.docs[0].effective_to is None
    assert kb.docs[0].effective_to == date(2026, 11, 10)
    after = kb.observable(instant('2026-11-20T18:00:00+09:00'))
    assert after.effective('onboarding-checklist', date(2026, 11, 18)).version == 'v2'
    assert before.observable(instant()) == before


def test_r3_date_only_retrieval_never_guesses_signal_cutoff():
    from recon.retriever import retrieve, RetrievalQuery
    from recon.models import Event
    with pytest.raises(ValueError, match='observed_as_of'):
        retrieve(KnowledgeBase((document(),)), RetrievalQuery(doc_ids=('synthetic',)),
                 as_of=date(2026, 11, 20), signal=Event(channel='gmail', kind='received',
                 ref='synthetic:signal', ts=instant('2026-11-20T18:00:00+09:00')))


def test_r4_source_date_tests_do_not_rewrite_proposal_identity():
    tree = ast.parse((Path(__file__).parent/'test_precommit_source_date.py').read_text(encoding='utf-8'))
    assert not any(isinstance(n, ast.Attribute) and n.attr == 'model_copy' for n in ast.walk(tree))


def test_r5_build_allows_general_out_and_sanitizes_unknown_observation():
    from scripts import build_knowledge as build
    assert build.checked_output(build.ROOT/'out'/'synthetic-other-feature'/'knowledge')
    with pytest.raises(build.BuildError):
        build.render_doc({'id':'synthetic-unknown', 'version':'v1'}, 'Synthetic')


def test_r6_replay_does_not_promote_observed_knowledge(tmp_path, monkeypatch):
    from eval import replay as replay_module
    from collection_helpers import SuccessfulCollection
    from recon.access import default_access_policy
    seen = []
    class Stop(Exception): pass
    def capture(*args, **kwargs):
        seen.append(kwargs['kb'].allow_replay)
        raise Stop
    monkeypatch.setattr(replay_module, '_replay_into', capture)
    with pytest.raises(Stop):
        replay_module.replay(SuccessfulCollection(), {}, date(2026,11,18),date(2026,11,18),
            runner=lambda:None, runner_name='pipeline',run_dir=tmp_path/'run',kb=KnowledgeBase((document(),)),
            policy=default_access_policy())
    assert seen == [False]


def test_r7_api_logs_sanitized_collection_code(tmp_path, monkeypatch, capsys):
    from recon.api_engine import ApiEngine, ApiError
    from recon.snapshot import CollectionFailed
    from recon.access import default_access_policy
    engine = ApiEngine(root=tmp_path)
    monkeypatch.setattr(engine,'_policy',default_access_policy)
    def fail(*args): raise CollectionFailed('access_denied')
    monkeypatch.setattr(engine,'_group_status',fail)
    with pytest.raises(ApiError): engine.status()
    assert capsys.readouterr().err == 'api_failure code=access_denied runner=pipeline stage=status\n'


def test_r8_public_proposal_boundary_passes_only_observable_knowledge(monkeypatch):
    from recon import proposals
    from recon.drafter import DraftItem
    from test_drafter import draft, check
    from test_snapshot_time import historical_documents
    old, new, source = historical_documents()
    future = document(id='future', observed_at=instant('2026-11-21T09:00:00+09:00'))
    def judge(candidates, kb, as_of):
        assert future not in kb.docs
        return ()
    monkeypatch.setattr(proposals, 'judge_impacts', judge)
    proposals.to_proposals(proposals._KnowledgeLink(source,()),
        [DraftItem.model_validate(draft(check=check()))],KnowledgeBase((old,new,source,future)),[],{},source.observed_at)


def test_r10_diagnostics_use_no_private_retriever_imports():
    for name in ('location_retrieval_eval', 'kms_security_page'):
        tree = ast.parse((Path(__file__).parents[1]/'eval'/f'{name}.py').read_text(encoding='utf-8'))
        assert not any(a.name.startswith('_') for n in ast.walk(tree)
                       if isinstance(n,ast.ImportFrom) and n.module=='recon.retriever' for a in n.names)


def test_r11_failure_priority_is_access_denied_independent_of_sort():
    from recon.snapshot import CollectionReport, SourceOutcome, CollectionFailed
    at=instant()
    report=CollectionReport(at,(SourceOutcome('a:input','collection_failed',at),
                                SourceOutcome('z:input','access_denied',at)))
    for expected in ({'a:input','z:input'},{'a:input','z:input','missing:input'}):
        with pytest.raises(CollectionFailed) as caught: report.require_complete(expected)
        assert caught.value.code == 'access_denied'


def test_r11_draft_context_requires_explicit_cutoff():
    from recon.drafter import build_draft_context
    from recon.context import ContextError
    with pytest.raises((ContextError,TypeError), match='as_of'):
        build_draft_context(document(),document(id='onboarding-checklist',kind='template'))


@pytest.mark.parametrize('cutoff,expected', [('2026-11-18T18:00:00+09:00','v1'),
                                           ('2026-11-20T18:00:00+09:00','v2')])
def test_r2_pipeline_and_freshness_keep_last_observed_edition(cutoff, expected, monkeypatch):
    from recon import pipeline, freshness
    from test_pipeline import SyntheticCollector, make_case, make_rules
    kb=retro_kb()
    seen=[]
    def active(visible, case, day):
        seen.append(visible.effective('onboarding-checklist',day).version)
        return frozenset()
    monkeypatch.setattr(pipeline,'active_items',active)
    collector=SyntheticCollector(cases=[make_case(template_version='v1',template_history=[])])
    pipeline.run(collector,make_rules(),instant(cutoff),knowledge=kb)
    assert seen == [expected]
    # No future diff; once captured, the actual content change can be compared.
    assert freshness.template_changes(kb,instant(cutoff)) == ()


def test_r2_proposals_and_reflection_recover_observable_predecessor():
    from recon.proposals import _draft_template
    from recon.reflection import check_reflection
    from recon.output import ReflectionCheck
    from test_reflection import proposal
    kb=retro_kb()
    source=document(effective_from=date(2026,11,18),observed_at=instant('2026-11-17T09:00:00+09:00'))
    kb=KnowledgeBase((*kb.docs,source))
    assert _draft_template(kb,source,instant()).version == 'v1'
    # Version checks observe the execution edition, not an unobserved retroactive successor.
    p=proposal('template_version',version='v1')
    values=p.model_dump();values['target']['doc_id']='onboarding-checklist'
    values['proposal_id']=p.proposal_id.replace('synthetic-template@','onboarding-checklist@')
    values['check']=ReflectionCheck(method='template_version',version='v1',item_id=None,
        expect_present=None,keywords=[],fields={},text=None).model_dump()
    from recon.output import ChangeProposal
    p=ChangeProposal.model_validate(values)
    assert check_reflection(p,kb,instant()).observed_version == 'v1'
    assert check_reflection(p,kb,instant('2026-11-20T18:00:00+09:00')).observed_version == 'v2'


def test_r6_explicit_replay_rejects_mixed_actual_capture_before_staging(tmp_path):
    from eval import replay as module
    from collection_helpers import SuccessfulCollection
    assumed=document(id='assumed',observed_kind='replay_assumption',observed_precision='day')
    kb=KnowledgeBase((document(),assumed))
    for allow in (False,True):
        with pytest.raises(KnowledgePolicyError) as caught:
            module.replay(SuccessfulCollection(),{},date(2026,11,18),date(2026,11,18),
                runner=lambda:None,runner_name='pipeline',run_dir=tmp_path/'run',kb=kb,allow_replay=allow)
        assert caught.value.code == ('observed_knowledge_cannot_be_promoted' if allow else 'replay_assumption_not_allowed')
        assert not (tmp_path/'run').exists()
        assert not list(tmp_path.iterdir())


@pytest.mark.parametrize('error',[TypeError('PRIVATE programming'),KeyError('PRIVATE programming')])
def test_r7_programming_errors_are_not_disguised_as_collection_errors(error):
    from recon.collectors import PolicyCollector
    from recon.access import default_access_policy
    class Broken:
        def cases(self,as_of):raise error
    with pytest.raises(type(error)):
        PolicyCollector(Broken(),default_access_policy()).cases(instant())


def test_r7_debug_conversion_records_only_exception_type(caplog):
    import logging
    from recon.collectors import PolicyCollector
    from recon.snapshot import CollectionFailed, require_collection
    from recon.access import default_access_policy
    class Broken:
        def cases(self,as_of):raise OSError('PRIVATE path detail')
        def report(self,as_of):raise OSError('PRIVATE path detail')
    with caplog.at_level(logging.DEBUG):
        for call in (lambda:PolicyCollector(Broken(),default_access_policy()).cases(instant()),
                     lambda:require_collection(Broken(),instant(),default_access_policy())):
            with pytest.raises(CollectionFailed):call()
    assert [r.getMessage() for r in caplog.records] == ['OSError','OSError']


def test_r8_private_change_and_cocitation_paths_exclude_unobserved_revision():
    from recon.proposals import _draft_changed_rows, _co_cited_proposals
    kb=retro_kb()
    old=kb.docs[0].model_copy(update={'body':'| ON-01 | Old |','item_ids':('ON-01',)})
    new=kb.docs[1].model_copy(update={'body':'| ON-01 | New |','item_ids':('ON-01',)})
    kb=KnowledgeBase((old,new))
    assert _draft_changed_rows(kb,instant()) == []
    assert _draft_changed_rows(kb,instant('2026-11-20T18:00:00+09:00')) == [(date(2026,11,10),{'ON-01'})]
    assert tuple(_co_cited_proposals((),kb,instant())) == ()


def test_r8_cocited_rule_uses_only_observed_template_content():
    from recon.proposals import _co_cited_proposals
    from test_co_cited_rule_page import fixture
    from test_reflection import instant as at
    kb, parent = fixture()
    docs = tuple(doc.model_copy(update={'observed_at': at(12)})
                 if doc.id == 'onboarding-checklist' and doc.version == 'v2' else doc for doc in kb.docs)
    kb = KnowledgeBase(docs)
    assert tuple(_co_cited_proposals((parent,),kb,at(10))) == ()
    later = tuple(_co_cited_proposals((parent,),kb,at(12)))
    assert len(later) == 1 and later[0].target.doc_id == 'companion'


def test_r1_legacy_manifest_explicitly_supplies_all_capture_metadata(tmp_path):
    values=document().model_dump(mode='json',exclude={'body','path','observed_at',
        'observed_kind','observed_basis','observed_precision'})
    (tmp_path/'doc.md').write_text('---\n'+yaml.safe_dump(values)+'---\nSynthetic',encoding='utf-8',newline='\n')
    with pytest.raises(KnowledgeError):load_knowledge(tmp_path)
    kb=load_knowledge(tmp_path,observation_times={'synthetic':instant()})
    captured,=kb.docs
    assert (captured.observed_at,captured.observed_kind,captured.observed_precision,captured.observed_basis) == (
        instant(),'observed','second','manifest')


@pytest.mark.parametrize('cutoff', ['2026-11-17T18:00:00+09:00','2026-11-19T18:00:00+09:00'])
def test_r14_retrieval_rejects_another_kst_day(cutoff):
    from recon.retriever import RetrievalQuery, retrieve
    with pytest.raises(ValueError, match='as_of'):
        retrieve(KnowledgeBase(()),RetrievalQuery(doc_ids=('synthetic',)),
                 as_of=date(2026,11,18),observed_as_of=instant(cutoff))


def test_r15_mapper_missing_execution_time_raises_before_rejection():
    from recon.mapper import Mapper
    from recon.models import Event
    from recon.retriever import RetrievalQuery
    from unittest.mock import Mock
    with pytest.raises(ValueError,match='observed_as_of'):
        Mapper(Mock(model='synthetic'),KnowledgeBase(()),()).map(
            Event(ts=instant(),channel='chat',kind='dm',ref='synthetic:dm'),
            cases=[],candidates=[],history=[],query=RetrievalQuery(doc_ids=('synthetic',)),as_of=date(2026,11,18))


def test_r15_context_missing_execution_time_raises_before_other_validation():
    from recon.context import build_context
    from recon.models import Event, MappingResult
    from recon.retriever import RetrievalQuery
    with pytest.raises(ValueError,match='observed_as_of'):
        build_context(instructions='Synthetic',event=Event(ts=instant(),channel='chat',kind='dm',ref='synthetic:dm'),
            cases=[],candidates=[],history=[],kb=KnowledgeBase(()),query=RetrievalQuery(doc_ids=('synthetic',)),
            output_model=MappingResult,as_of=date(2026,11,18))


@pytest.mark.parametrize('entry',['knowledge','reflection'])
def test_r16_runtime_entries_never_guess_midnight(entry):
    from recon.reflection import check_reflection
    from test_reflection import proposal
    with pytest.raises(ValueError):
        if entry=='knowledge':KnowledgeBase(()).observable(date(2026,11,18))
        else:check_reflection(proposal(),KnowledgeBase(()),date(2026,11,18))


@pytest.mark.parametrize('field,value',[
    ('observed_at','2026-11-18T17:00:00+09:00'),('observed_basis','other capture'),
    ('observed_kind','replay_assumption'),('observed_precision','day')])
def test_r17_manifest_conflicting_observation_is_rejected(tmp_path,field,value):
    values=document(observed_at=instant()).model_dump(mode='json',exclude={'body','path'})
    values[field]=value
    (tmp_path/'doc.md').write_text('---\n'+yaml.safe_dump(values)+'---\nSynthetic',encoding='utf-8',newline='\n')
    with pytest.raises(KnowledgeError,match='observ'):
        load_knowledge(tmp_path,allow_replay=True,observation_times={'synthetic':instant()})


@pytest.mark.parametrize('code',['replay_assumption_not_allowed','observed_knowledge_cannot_be_promoted'])
def test_r18_optional_freshness_never_swallows_policy_refusal(tmp_path,monkeypatch,code):
    from eval import replay as module
    def denied(*args,**kwargs):raise KnowledgePolicyError(code)
    monkeypatch.setattr(module,'load_knowledge',denied)
    with pytest.raises(KnowledgePolicyError,match=code) as caught:module._load_freshness_knowledge(tmp_path)
    assert caught.value.code == code
    assert module._load_freshness_knowledge(tmp_path/'absent') is None


@pytest.mark.parametrize('reverse',[False,True])
def test_r19_combined_source_status_conflict_fails_explicitly(reverse):
    from recon.api_engine import _CombinedCollector
    from recon.access import AccessPolicy
    from recon.snapshot import CollectionReport,SourceOutcome,CollectionFailed
    class Collector:
        policy=AccessPolicy(frozenset({('gmail','received')}))
        def __init__(self,status):self.status=status
        def report(self,at):return CollectionReport(at,(
            SourceOutcome('gmail:received','ok',at),SourceOutcome('notion:page',self.status,at)))
    collectors=[Collector('excluded'),Collector('ok')]
    if reverse:collectors.reverse()
    with pytest.raises(CollectionFailed) as caught:_CombinedCollector(collectors).report(instant())
    assert caught.value.code=='collection_failed'


def test_r20_cleanup_fixture_has_no_overwritten_initial_setup():
    tree=ast.parse((Path(__file__).parent/'test_superseded_drafts.py').read_text(encoding='utf-8'))
    test=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='test_add_overlap_and_retro_removed')
    first=next(n.value for n in test.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='kb' for t in n.targets))
    assert isinstance(first,ast.Call) and first.args
