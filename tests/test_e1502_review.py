"""E15-02 독립 리뷰 1회차: 합성 입력만 사용한다."""
import ast
from datetime import date
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace as N

import pytest

from test_e1502_expanded import spec, proposal, checkout_tmp_path, freeze_test_holdout
from scripts.build_corpus_manifest import build_corpus_manifest, read_spec
from scripts.build_expanded_truth import build_expanded_truth, build_location_truth
from scripts.build_synth_cases import build_synth_cases
from eval import expanded_score as es
from eval import location_retrieval_eval as le

DAY = date(2026, 11, 18)


def corpus(observed=None):
    return {'documents':[dict(doc_id='doc', version='v1', kind='template', observed_at=observed,
        effective_from='2026-11-01', effective_to=None, duplicate_of=None, source_path='fake.md',
        body='| ON-30 | 합성 보안 |', item_ids=['ON-30'])]}


def locations():
    return {'queries':[dict(signal='sig',signal_on='2026-11-18',text='합성 보안',
                            locations=[dict(doc_id='doc',anchor='ON-30')])]}


def original():
    return dict(changes=[dict(version='v3.2',date='2026-11-18',doc_id='onboarding-checklist',
        item_id='ON-30',op='add',basis_date='2026-11-18',in_scope=True,reflection='반영됨',after='합성 보안')],
        retro=[dict(version='v3.2',basis_date='2026-11-18',case_id='T01',name='가상인T01',item_id='ON-30')],targets=[])


def test_p1_1_unknown_observation_is_null_not_zero():
    row=le.evaluate_location_retrieval(corpus(),locations(),DAY)['queries'][0]
    assert row['temporal_leaks'] is None
    assert row['leak_status']=='NOT_VERIFIED'
    assert row['verified_temporal_leaks']==0 and row['unverified_candidates']==1


def test_p1_1_expired_candidate_is_counted_even_if_retriever_returns_it(monkeypatch):
    c=corpus('2026-11-01'); c['documents'][0]['effective_to']='2026-11-18'
    candidate=N(doc_id='doc',version='v1',paragraph='ON-30',effective_from=date(2026,11,1),effective_to=DAY)
    monkeypatch.setattr(le,'retrieve_paragraphs',lambda *a,**kw:[candidate])
    row=le.evaluate_location_retrieval(c,locations(),DAY)['queries'][0]
    assert row['verified_temporal_leaks']==1 and row['temporal_leaks']==1


def test_p1_2_metadata_only_bias_is_explicit():
    text=' '.join(le.evaluate_location_retrieval(corpus(),locations(),DAY)['limitations'])
    assert all(term in text for term in ['43','distractor','CSV','순위','과소'])


def test_p1_3_original_day0_reflection_has_no_denominator(monkeypatch):
    monkeypatch.setattr(es,'_load_run',lambda *a:N(proposals=[proposal()]))
    t=build_expanded_truth(spec(),original())
    row=es.score_expanded({'original':(es.ROOT/'out'/'fake')},t,'original',DAY)['groups'][0]
    assert row['metrics']['VM-05']==dict(numerator=None,denominator=0,status='N/A',reason='반영 전')


@pytest.mark.parametrize('missing',[False,True])
def test_p2_1_reflection_signal_comes_from_label(monkeypatch,missing):
    s=spec();s['signals']['earlier']=dict(signal_on='2026-10-01',template_on='2026-10-02',items=['ON-30'])
    label=dict(item_id='ON-30',expected='남음',basis=['R'])
    if not missing: label['signal']='earlier'
    s['cases'][0]['reflection_labels']=[label]
    monkeypatch.setattr(es,'_load_run',lambda *a:N(proposals=[]))
    t=build_expanded_truth(s,{})
    if missing:
        with pytest.raises(ValueError): es.score_expanded({'T01':(es.ROOT/'out'/'fake')},t,'dev',DAY)
    else:
        groups=es.score_expanded({'T01':(es.ROOT/'out'/'fake')},t,'dev',DAY)['groups']
        assert next(g for g in groups if g['signal_on']=='2026-10-01')['metrics']['VM-05']['denominator']==1


def test_p2_2_existing_run_folder_with_missing_freshness_is_not_run(tmp_path):
    (tmp_path/'2026-11-18').mkdir()
    row=es.score_expanded({'T01':tmp_path},build_expanded_truth(spec(),{}),'dev',DAY)['groups'][0]
    assert row['status']=='NOT RUN' and row['missing_runs']==['T01']


def test_p2_3_default_expanded_truth_contains_no_holdout():
    assert 'holdout' not in build_expanded_truth(spec(),{})['synthetic']


def test_p2_3_audit_path_is_fixed(tmp_path):
    with pytest.raises(ValueError,match='audit_path'):
        es.score_expanded({}, {}, 'holdout',DAY,allow_holdout=True,audit_path=tmp_path/'arbitrary.jsonl')
    assert not (tmp_path/'arbitrary.jsonl').exists()


def test_p2_3_audit_records_hash_and_case_ids(tmp_path,monkeypatch):
    audit=tmp_path/'holdout_access.jsonl';monkeypatch.setattr(es,'HOLDOUT_AUDIT_PATH',audit,raising=False)
    t=build_expanded_truth(spec(),{},split='holdout')
    path=tmp_path/'holdout_truth.json';path.write_text(json.dumps(t),encoding='utf-8',newline='\n')
    runs=freeze_test_holdout(path)
    es.score_expanded(runs,path,'holdout',DAY,allow_holdout=True,audit_path=audit)
    records=[json.loads(s) for s in audit.read_text(encoding='utf-8').splitlines()]
    access=next(r for r in records if r['action']=='truth_access')
    assert access['truth_sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
    assert access['case_ids']==['T02']


def test_p2_4_score_functions_are_at_most_50_lines():
    tree=ast.parse(Path(es.__file__).read_text(encoding='utf-8'))
    assert all(n.end_lineno-n.lineno+1<=50 for n in ast.walk(tree) if isinstance(n,ast.FunctionDef))


def test_p2_5_synthetic_location_na_is_reported_as_intentional():
    r=es.score_expanded({},build_expanded_truth(spec(),{}),'dev',DAY)
    assert any('합성 위치' in text and 'N/A' in text for text in r['limitations'])


def test_p2_6_original_identity_does_not_follow_prediction_name(monkeypatch):
    p=proposal(case_id='wrong-id');p.retro[0].name='가상인T01'
    monkeypatch.setattr(es,'_load_run',lambda *a:N(proposals=[p]))
    r=es.score_expanded({'original':(es.ROOT/'out'/'fake')},build_expanded_truth(spec(),original()),'original',DAY)
    assert r['groups'][0]['metrics']['VM-04a']['numerator']==0


@pytest.mark.parametrize('content',['null','[]','42'])
def test_p2_7_non_mapping_yaml_is_sanitized(tmp_path,content):
    path=tmp_path/'private-source.yaml';path.write_text(content,encoding='utf-8',newline='\n')
    with pytest.raises(ValueError) as error: read_spec(path)
    assert str(path) not in str(error.value)


def test_p2_7_non_mapping_knowledge_metadata(tmp_path):
    raw,kb=tmp_path/'raw',tmp_path/'kb';raw.mkdir();kb.mkdir()
    (kb/'x.md').write_text('---\n[]\n---\nSYNTH_SECRET\n',encoding='utf-8',newline='\n')
    with pytest.raises(ValueError) as error: build_corpus_manifest(raw,kb)
    assert 'SYNTH_SECRET' not in str(error.value)


def test_p2_7_bad_front_matter_does_not_raise_indexerror(tmp_path):
    c=corpus();c['documents'][0].pop('body');c['documents'][0]['retrieval_scope']='body'
    path=tmp_path.parent/'data'/'knowledge'/'private.md';path.parent.mkdir(parents=True)
    path.write_text('SYNTH_SECRET',encoding='utf-8',newline='\n')
    c['documents'][0].update(source='kms',source_path=path.as_posix());c['roots']={'kms':tmp_path.as_posix()}
    with pytest.raises(ValueError) as error: le.evaluate_location_retrieval(c,locations(),DAY)
    assert str(path) not in str(error.value) and 'SYNTH_SECRET' not in str(error.value)
    with pytest.raises(ValueError): le.evaluate_location_retrieval([],locations(),DAY)


def test_p3_events_are_sorted_by_timestamp(tmp_path):
    source=tmp_path/'signals.jsonl'
    row=dict(ref='early',ts='2026-01-01T09:00:00+09:00',channel='gmail',kind='received')
    source.write_text(json.dumps(row)+'\n',encoding='utf-8',newline='\n')
    build_synth_cases(spec(),tmp_path/'mock',original_events=source,signal_refs=['early'],split='dev')
    rows=[json.loads(x) for x in (tmp_path/'mock/dev/T01/events.jsonl').read_text(encoding='utf-8').splitlines()]
    # 원본 신호가 늦은 경우도 포함: 생성 이벤트보다 뒤로 가야 한다.
    row['ts']='2026-12-01T09:00:00+09:00';source.write_text(json.dumps(row)+'\n',encoding='utf-8',newline='\n')
    build_synth_cases(spec(),tmp_path/'mock',original_events=source,signal_refs=['early'],split='dev')
    rows=[json.loads(x) for x in (tmp_path/'mock/dev/T01/events.jsonl').read_text(encoding='utf-8').splitlines()]
    assert rows[-1]['ref']=='early'


def test_p3_large_copy_comparison_is_skipped_and_reported(tmp_path,monkeypatch):
    from scripts import build_corpus_manifest as cm
    raw,kb=tmp_path/'raw',tmp_path/'kb';raw.mkdir();kb.mkdir()
    (raw/'a.md').write_text('x'*100000,encoding='utf-8',newline='\n')
    (raw/'a (1).md').write_text('x'*100000+'y',encoding='utf-8',newline='\n')
    def forbidden(*args,**kwargs): raise AssertionError('unbounded fuzzy comparison')
    monkeypatch.setattr(cm,'SequenceMatcher',forbidden)
    result=cm.build_corpus_manifest(raw,kb)
    assert result['copy_comparison_skipped_files']==1


def test_p3_false_positive_metrics_are_counts(monkeypatch):
    monkeypatch.setattr(es,'_load_run',lambda *a:N(proposals=[]))
    r=es.score_expanded({'original':(es.ROOT/'out'/'fake')},build_expanded_truth(spec(),original()),'original',DAY)
    assert r['groups'][0]['metrics']['VM-03a']==dict(count=0,signal_count=1)


@pytest.mark.parametrize('error_type',[StopIteration,AttributeError,IndexError])
def test_p2_7_lookup_failures_are_sanitized(tmp_path,monkeypatch,error_type):
    from scripts import build_expanded_truth as bt
    change,extra=tmp_path/'private-changes.md',tmp_path/'private-extra.md'
    change.write_text('합성 입력',encoding='utf-8',newline='\n')
    extra.write_text('### 2-2. 합성\n가상 온보딩 페이지 양식\n',encoding='utf-8',newline='\n')
    def broken(text): raise error_type('SYNTH_SECRET_PATH')
    monkeypatch.setattr(bt,'parse',broken)
    with pytest.raises(ValueError) as error: bt.build_location_truth(change,extra)
    assert 'SYNTH_SECRET_PATH' not in str(error.value)


def test_p1_3_seven_locations_are_na_before_observation_not_row_date(monkeypatch):
    o=original()
    o['changes']=[dict(o['changes'][0],item_id=f'ON-{n:02d}') for n in range(1,6)]
    o['targets']=[dict(doc_id=f'other-{n}',basis_date='2026-11-18',reflection='확인 필요') for n in range(2)]
    monkeypatch.setattr(es,'_load_run',lambda *a:N(proposals=[]))
    t=build_expanded_truth(spec(),o)
    early=es.score_expanded({'original':(es.ROOT/'out'/'fake')},t,'original',DAY)['groups'][0]
    later=es.score_expanded({'original':(es.ROOT/'out'/'fake')},t,'original',date(2026,11,19))['groups'][0]
    assert early['metrics']['VM-02a']['denominator']==7
    assert early['metrics']['VM-05']['denominator']==0 and early['metrics']['VM-05']['reason']=='반영 전'
    assert later['metrics']['VM-05']['denominator']==7


def test_p2_3_dev_rejects_mixed_truth_before_loading_runs(monkeypatch):
    t=build_expanded_truth(spec(),{});t['synthetic']['holdout']=[]
    monkeypatch.setattr(es,'_load_run',lambda *a:pytest.fail('must not score mixed truth'))
    with pytest.raises(ValueError,match='truth_split_mismatch'):
        es.score_expanded({},t,'dev',DAY)


def test_p2_3_malformed_truth_access_still_has_a_hash(tmp_path,monkeypatch):
    audit=tmp_path/'holdout_access.jsonl';monkeypatch.setattr(es,'HOLDOUT_AUDIT_PATH',audit)
    path=tmp_path/'invalid.json';path.write_text('SYNTH_SECRET',encoding='utf-8',newline='\n')
    runs=freeze_test_holdout(path)
    with pytest.raises(ValueError): es.score_expanded(runs,path,'holdout',DAY,allow_holdout=True,audit_path=audit)
    rows=[json.loads(s) for s in audit.read_text(encoding='utf-8').splitlines()]
    assert rows[-1]['truth_sha256']==hashlib.sha256(path.read_bytes()).hexdigest()
    assert 'SYNTH_SECRET' not in audit.read_text(encoding='utf-8')


def test_p2_6_original_ids_are_built_from_source_cases():
    o=original();o['retro'][0].pop('case_id')
    with pytest.raises(ValueError,match='original_case_id_required'):
        build_expanded_truth(spec(),o)
    t=build_expanded_truth(spec(),o,original_cases=[dict(case_id='source-id',name='가상인T01')])
    assert t['original']['retro'][0]['case_id']=='source-id'


def test_p2_2_missing_case_is_recorded_even_without_applicable_labels(tmp_path):
    s=spec();s['cases'][0]['labels']=[]
    r=es.score_expanded({'T01':tmp_path},build_expanded_truth(s,{}),'dev',DAY)
    assert r['missing_runs']==['T01'] and r['status']=='NOT RUN'


def test_p2_6_same_id_with_changed_display_name_still_matches(monkeypatch):
    p=proposal();p.retro[0].name='다른 표시 이름'
    monkeypatch.setattr(es,'_load_run',lambda *a:N(proposals=[p]))
    r=es.score_expanded({'original':(es.ROOT/'out'/'fake')},build_expanded_truth(spec(),original()),'original',DAY)
    assert r['groups'][0]['metrics']['VM-04a']['numerator']==1


def test_p2_7_invalid_contract_does_not_expose_payload(tmp_path):
    folder=tmp_path/'2026-11-18';folder.mkdir()
    (folder/'freshness.json').write_text(json.dumps({'secret':'SYNTH_SECRET'}),encoding='utf-8',newline='\n')
    with pytest.raises(ValueError) as error:
        es.score_expanded({'T01':tmp_path},build_expanded_truth(spec(),{}),'dev',DAY)
    assert 'SYNTH_SECRET' not in str(error.value) and str(tmp_path) not in str(error.value)


def test_p2_3_case_split_marker_cannot_hide_holdout_in_dev(monkeypatch):
    t=build_expanded_truth(spec(),{});t['synthetic']['dev'][0]['split']='holdout'
    monkeypatch.setattr(es,'_load_run',lambda *a:pytest.fail('must reject before run access'))
    with pytest.raises(ValueError,match='truth_split_mismatch'):
        es.score_expanded({},t,'dev',DAY)
