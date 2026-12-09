"""J4/J5 memo validity, synthetic event history only."""
from types import SimpleNamespace


from recon import pipeline
from recon.access import default_access_policy
from recon.context import CandidateItem
from recon.knowledge import KnowledgeBase
from recon.mapper import MappingOutcome
from test_pipeline import make_case, mapping_event
from test_snapshot_time import document, instant


def setup_mapping(monkeypatch):
    target=mapping_event(ref='synthetic-target',ts=instant('2026-11-18T12:00:00+09:00'))
    prior=mapping_event(ref='synthetic-prior',ts=instant('2026-11-18T10:00:00+09:00'),text='Synthetic previous body')
    kb=KnowledgeBase((document(observed_at=instant('2026-11-17T12:00:00+09:00')),))
    calls=[]
    def map_event(event,**kwargs):
        calls.append(kwargs['history'])
        return MappingOutcome(status='rejected',event_ref=event.ref,model='synthetic',attempts=0)
    mapper=SimpleNamespace(kb=kb,general_affairs=(),map=map_event)
    def select(event,*args,**kwargs):
        return pipeline.RuleCandidates((CandidateItem(item_id='ON-01',name='Synthetic',owner='HR'),)
                                       if event.ref==target.ref else (),{})
    monkeypatch.setattr(pipeline,'candidates_for',select)
    memo={}
    def run(history):
        pipeline._mapped_evidence(mapper,make_case(),{},[target,*history],kb,memo,default_access_policy())
    return SimpleNamespace(target=target,prior=prior,mapper=mapper,calls=calls,memo=memo,run=run)


def test_unchanged_history_reuses_mapping(monkeypatch):
    state=setup_mapping(monkeypatch)
    state.run([state.prior]);state.run([state.prior])
    assert len(state.calls)==len(state.memo)==1
    assert state.calls[0]==[state.prior]


def test_j4_same_history_ref_changed_body_remaps(monkeypatch):
    state=setup_mapping(monkeypatch)
    prior=state.prior
    state.run([prior])
    changed=prior.model_copy(update={'text':'Synthetic changed history body'})
    state.run([changed]);state.run([changed])
    assert len(state.calls)==len(state.memo)==2
    assert state.calls[0]==[prior] and state.calls[1]==[changed]
    assert 'Synthetic changed history body' not in str(tuple(state.memo))


def test_j4_late_arrival_of_earlier_event_remaps(monkeypatch):
    state=setup_mapping(monkeypatch)
    state.run([state.prior])
    late=state.prior.model_copy(update={'ref':'synthetic-late','ts':instant('2026-11-18T09:00:00+09:00'),
                                       'text':'Synthetic late arriving history'})
    state.run([state.prior,late]);state.run([late,state.prior])
    assert len(state.calls)==len(state.memo)==2
    assert state.calls==[[state.prior],[late,state.prior]]


def test_j5_document_observed_after_event_does_not_invalidate_memo(monkeypatch):
    state=setup_mapping(monkeypatch)
    state.run([state.prior])
    future=document(id='synthetic-later-observation',observed_at=instant('2026-11-19T12:00:00+09:00'))
    state.mapper.kb=KnowledgeBase(state.mapper.kb.docs+(future,))
    state.run([state.prior])
    assert len(state.calls)==len(state.memo)==1


def test_empty_text_history_stays_excluded_before_memo(monkeypatch):
    state=setup_mapping(monkeypatch)
    prior=state.prior.model_copy(update={'text':None,'title':'Synthetic title'})
    state.run([prior])
    state.run([prior.model_copy(update={'title':'Synthetic changed title'})])
    assert state.calls==[[]]
    assert len(state.memo)==1
