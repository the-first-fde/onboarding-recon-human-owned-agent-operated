"""J4/J5 memo validity, synthetic event history only."""
from types import SimpleNamespace
import json

import pytest


from recon import pipeline
from recon.access import AccessPolicy, default_access_policy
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
    inputs=[]
    def map_event(event,**kwargs):
        calls.append(kwargs['history'])
        inputs.append((event,kwargs))
        return MappingOutcome(status='rejected',event_ref=event.ref,model='synthetic',attempts=0)
    mapper=SimpleNamespace(kb=kb,general_affairs=(),map=map_event)
    def select(event,*args,**kwargs):
        return pipeline.RuleCandidates((CandidateItem(item_id='ON-01',name='Synthetic',owner='HR'),)
                                       if event.ref==target.ref else (),{})
    monkeypatch.setattr(pipeline,'candidates_for',select)
    memo={}
    def run(history, *, current=None, case=None, policy=None):
        return pipeline._mapped_evidence(mapper,case or make_case(),{},
            [current or target,*history],kb,memo,policy or default_access_policy())
    return SimpleNamespace(target=target,prior=prior,mapper=mapper,calls=calls,inputs=inputs,memo=memo,run=run)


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


@pytest.mark.parametrize('field,value', [
    ('text','가온 Synthetic changed current body'),
    ('title','Synthetic changed current title'),
    ('ts',instant('2026-11-18T13:00:00+09:00')),
    ('actor','Synthetic alternate actor'),
])
def test_k1_current_event_full_input_change_remaps(monkeypatch,field,value):
    state=setup_mapping(monkeypatch)
    current=state.target.model_copy(update={'text':'가온 Synthetic current body'})
    state.run([state.prior],current=current)
    changed=current.model_copy(update={field:value})
    state.run([state.prior],current=changed)
    state.run([state.prior],current=changed)
    assert len(state.calls)==len(state.memo)==2
    assert [event for event,kwargs in state.inputs]==[current,changed]
    assert 'Synthetic changed current' not in str(tuple(state.memo))


@pytest.mark.parametrize('changes', [
    {'ts':instant('2026-11-18T09:00:00+09:00')},
    {'kind':'space_reply'},
    {'title':'Synthetic other history title'},
])
def test_k1_history_full_event_change_remaps(monkeypatch,changes):
    state=setup_mapping(monkeypatch)
    state.run([state.prior])
    changed=state.prior.model_copy(update=changes)
    assert changed.ref==state.prior.ref and changed.text==state.prior.text
    state.run([changed]);state.run([changed])
    assert len(state.calls)==len(state.memo)==2
    assert state.calls==[[state.prior],[changed]]


@pytest.mark.parametrize('field,value', [('department','Synthetic changed department'),
                                       ('leader','Synthetic changed leader')])
def test_k1_case_full_input_change_remaps(monkeypatch,field,value):
    state=setup_mapping(monkeypatch)
    original=make_case()
    state.run([state.prior],case=original)
    changed=original.model_copy(update={field:value})
    state.run([state.prior],case=changed);state.run([state.prior],case=changed)
    assert len(state.calls)==len(state.memo)==2
    assert [kwargs['cases'] for event,kwargs in state.inputs]==[[original],[changed]]
    assert value not in str(tuple(state.memo))


def test_k1_policy_change_remaps_and_equivalent_allowed_set_reuses(monkeypatch):
    state=setup_mapping(monkeypatch)
    original=default_access_policy()
    state.run([state.prior],policy=original)
    changed=AccessPolicy(frozenset({('chat','space_post'),('chat','space_reply')}))
    state.run([state.prior],policy=changed)
    equivalent=AccessPolicy(frozenset(reversed(sorted(changed.allowed))))
    state.run([state.prior],policy=equivalent)
    assert len(state.calls)==len(state.memo)==2
    assert [kwargs['policy'] for event,kwargs in state.inputs]==[original,changed]


def test_k1_changed_current_body_revalidates_quote_in_real_mapper(monkeypatch):
    from recon.mapper import Mapper
    state=setup_mapping(monkeypatch)
    calls=[]
    class Client:
        model='synthetic'
        def complete(self,system,user):
            calls.append((system,user))
            return json.dumps({'case':'가온','item_id':'ON-01','signal':'done','confidence':0.9,
                               'quote':'Synthetic original quote','reason':'Synthetic'})
    mapper=Mapper(Client(),state.mapper.kb,())
    selection=pipeline.RuleCandidates((CandidateItem(item_id='ON-01',name='Synthetic',owner='HR'),),
                                     {'ON-01':frozenset({'done'})})
    monkeypatch.setattr(pipeline,'candidates_for',lambda *args,**kwargs:selection)
    current=state.target.model_copy(update={'title':None,'text':'가온 Synthetic original quote'})
    memo={}
    def run(event):
        return pipeline._mapped_evidence(mapper,make_case(),{},[event],mapper.kb,memo,default_access_policy())
    first=run(current)
    assert first['ON-01'][0].quote=='Synthetic original quote'
    changed=current.model_copy(update={'text':'가온 Synthetic replaced body'})
    assert run(changed)=={}
    assert len(calls)==2
    assert any(outcome.reason_code=='quote_not_in_input' for outcome in memo.values())
    assert run(changed)=={} and len(calls)==2



def test_k2_event_fingerprints_once_preserve_full_memo_keys(monkeypatch):
    import hashlib
    state=setup_mapping(monkeypatch)
    selection=pipeline.RuleCandidates((CandidateItem(item_id='ON-01',name='Synthetic',owner='HR'),),{})
    monkeypatch.setattr(pipeline,'candidates_for',lambda *args,**kwargs:selection)
    events=[state.prior,state.target]
    def fingerprint(value):
        return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True).encode('utf-8')).hexdigest()
    expected=set()
    for event in events:
        history=[prior for prior in events if prior.ts<event.ts]
        expected.add((make_case().case_id,event.ref,
            fingerprint(event.model_dump(mode='json')),
            fingerprint([item.model_dump(mode='json') for item in selection.items]),
            pipeline._knowledge_fingerprint(state.mapper.kb.observable(event.ts)),
            fingerprint([fingerprint(prior.model_dump(mode='json')) for prior in history]),
            fingerprint(make_case().model_dump(mode='json')),
            fingerprint(sorted(default_access_policy().allowed))))
    event_type=type(state.target)
    original=event_type.model_dump
    counts={id(event):0 for event in events}
    def counted(event,*args,**kwargs):
        if id(event) in counts:
            counts[id(event)]+=1
        return original(event,*args,**kwargs)
    monkeypatch.setattr(event_type,'model_dump',counted)
    state.run([state.prior])
    assert set(state.memo)==expected
    assert list(counts.values())==[1,1]
