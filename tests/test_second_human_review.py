"""PR58 second human review J1-J3, synthetic inputs only."""
from datetime import date
from types import SimpleNamespace

import pytest
import yaml

from recon import pipeline
from recon.access import default_access_policy
from recon.context import CandidateItem
from recon.knowledge import KnowledgeBase, KnowledgeError, KnowledgePolicyError
from recon.mapper import MappingOutcome
from test_pipeline import make_case, make_rules, mapping_event, mapping_rule
from test_snapshot_time import document, instant
from test_equivalence import inputs


def test_j1_expired_template_chosen_by_case_history_invalidates_candidates():
    old = document(id='onboarding-checklist', kind='template', version='v1', item_ids=('ON-01',),
        effective_from=date(2026,7,1), effective_to=date(2026,11,17),
        observed_at=instant('2026-07-01T12:00:00+09:00'),
        body='| ID | 항목 |\n| --- | --- |\n| ON-01 | Synthetic old task |')
    current = old.model_copy(update={'version':'v2','effective_from':date(2026,11,17),
                                    'effective_to':None,'body':old.body.replace('old','current')})
    original = KnowledgeBase((old,current))
    class Mapper:
        general_affairs=()
        kb=original
        def __init__(self): self.candidates=[]
        def map(self,event,**kwargs):
            self.candidates.append(kwargs['candidates'])
            return MappingOutcome(status='rejected',event_ref=event.ref,model='synthetic',attempts=0)
    mapper=Mapper();memo={}
    case=make_case(template_history=[{'from':'2026-07-01','version':'v1'}],template_version='v1')
    event=mapping_event(ts=instant('2026-11-18T12:00:00+09:00'))
    def run(kb):
        return pipeline._mapped_evidence(mapper,case,make_rules(mapping_rule()),[event],kb,memo,default_access_policy())
    run(original)
    changed=KnowledgeBase((old.model_copy(update={'body':old.body.replace('old','changed')}),current))
    run(changed)
    assert len(mapper.candidates)==2
    assert mapper.candidates[0][0].name=='Synthetic old task'
    assert mapper.candidates[1][0].name=='Synthetic changed task'
    run(changed)
    assert len(mapper.candidates)==2


def test_j1_mapper_view_includes_observable_expired_edition(monkeypatch):
    from test_human_followup import mapping_setup
    doc=document(effective_to=date(2026,11,17),observed_at=instant('2026-11-01T12:00:00+09:00'))
    mapper,run,_=mapping_setup(monkeypatch,KnowledgeBase((doc,)))
    memo={};run(memo)
    mapper.kb=KnowledgeBase((doc.model_copy(update={'body':'Synthetic expired edition changed'}),))
    run(memo)
    assert len(mapper.calls)==2


def test_j1_unrelated_candidate_document_does_not_invalidate_input(monkeypatch):
    from test_human_followup import mapping_setup
    kb=KnowledgeBase((document(observed_at=instant('2026-11-01T12:00:00+09:00')),))
    mapper,run,_=mapping_setup(monkeypatch,kb)
    selection=pipeline.RuleCandidates((CandidateItem(item_id='ON-01',name='Same actual candidate',owner='HR'),),{})
    monkeypatch.setattr(pipeline,'candidates_for',lambda *args,**kwargs:selection)
    memo={};run(memo)
    run(memo,KnowledgeBase(kb.docs+(document(id='unrelated',observed_at=instant('2026-11-01T12:00:00+09:00')),)))
    assert len(mapper.calls)==1


def test_j2_live_health_uses_latest_snapshot_after_replay_end(tmp_path,monkeypatch):
    from recon import api_engine
    engine=api_engine.ApiEngine(root=tmp_path)
    older=instant('2026-11-24T18:00:00+09:00')
    latest=instant('2026-11-24T15:00:00+00:00')  # KST Nov 25 midnight.
    doc=document(id='post-replay',effective_from=date(2026,11,25),observed_at=latest)
    future=document(id='not-yet-observed',effective_from=date(2026,11,25),
                    observed_at=instant('2026-11-25T00:00:01+09:00'))
    monkeypatch.setattr(engine,'_metadata_input_signature',lambda:'synthetic')
    monkeypatch.setattr(engine,'_observations',lambda:(SimpleNamespace(observed_at=latest),SimpleNamespace(observed_at=older)))
    monkeypatch.setattr(api_engine,'fold',lambda observations:KnowledgeBase((doc,future)))
    _,live=engine._health_metadata()
    assert live['knowledge_version']==api_engine.NOTION_PREFIX+'post-replay v1'


def assumed_inputs(inputs):
    mock,knowledge,rules,out=inputs
    for path in knowledge.glob('*.md'):
        _,header,body=path.read_text(encoding='utf-8').split('---',2)
        meta=yaml.safe_load(header)
        meta.update(observed_kind='replay_assumption',observed_precision='second',
                    observed_basis='explicit synthetic offline replay assumption')
        path.write_text('---\n'+yaml.safe_dump(meta,allow_unicode=True)+'---'+body,encoding='utf-8',newline='\n')
    return mock,knowledge,rules,out


@pytest.mark.parametrize('mode',['source','source-snapshot','client'])
def test_j3_direct_comparison_requires_explicit_replay_optin(inputs,mode):
    from eval import equivalence as eq
    mock,knowledge,rules,out=assumed_inputs(inputs)
    function=eq.compare_case if mode.startswith('source') else eq.compare_clients
    args=('S4',) if mode.startswith('source') else ()
    kwargs=dict(mock_dir=mock,knowledge_dir=knowledge,rules_path=rules,out_root=out/mode,
                schedule=[instant()])
    if mode.startswith('source'):
        kwargs.update(schedule=[instant(),instant('2026-11-19T18:00:00+09:00')],compare_from=1)
    if mode=='source-snapshot': kwargs['via']='snapshot'
    with pytest.raises(KnowledgePolicyError,match='replay_assumption_not_allowed') as caught:
        function(*args,**kwargs)
    assert caught.value.code == 'replay_assumption_not_allowed'
    report=function(*args,**kwargs,allow_replay=True)
    assert report.status=='equal'
    assert all(value['status']=='equal' for value in report.boundaries.values())


@pytest.mark.parametrize('mode',['source','client'])
def test_j3_cli_connects_replay_optin(inputs,monkeypatch,capsys,mode):
    from eval import equivalence as eq
    mock,knowledge,rules,out=assumed_inputs(inputs)
    monkeypatch.setattr(eq,'_schedule',lambda case:[instant(),instant('2026-11-19T18:00:00+09:00')])
    args=['--step',mode,'--case','S4','--mock',str(mock),'--knowledge',str(knowledge),
          '--rules',str(rules),'--out',str(out/mode)]
    assert eq.main(args)==2
    captured=capsys.readouterr()
    assert captured.err.strip() == 'replay_assumption_not_allowed'
    assert eq.main(args+['--allow-replay-assumptions'])==0
    assert (out/mode/'report.json').exists()


def test_j3_live_rejects_replay_optin_before_any_client(monkeypatch,capsys):
    from eval import equivalence as eq
    monkeypatch.setattr(eq,'_client_main',lambda args:pytest.fail('live client must not run'))
    assert eq.main(['--step','client','--live','--allow-replay-assumptions'])==2
    assert capsys.readouterr().out=='equivalence: invalid_live_mode\n'
