"""E8-31: synthetic disk inputs, cache-only clients and snapshot selection."""
import json
import socket
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime

from collection_helpers import write_snapshot_fixture_manifest
import pytest
import yaml

from recon.api_engine import ApiEngine, ApiError
from recon.judge import KST
from recon.output import FreshnessFile, StatusFile


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    monkeypatch.delenv('RECON_DATA_ROOT', raising=False)
    monkeypatch.delenv('RECON_OUT_ROOT', raising=False)
    monkeypatch.delenv('RECON_API_URL', raising=False)
    original_connect = socket.socket.connect
    def blocked(*args, **kwargs):
        pytest.fail('external client or network created')
    def loopback_only(client, address):
        if isinstance(address, tuple) and address[0] in {'127.0.0.1', '::1'}:
            return original_connect(client, address)
        blocked()
    monkeypatch.setattr(socket.socket, 'connect', loopback_only)
    monkeypatch.setattr('recon.mapper.AnthropicClient', blocked)
    monkeypatch.setattr('recon.drafter.AnthropicDraftClient', blocked)


@pytest.fixture
def inputs(tmp_path, monkeypatch):
    from recon import notion_normalize
    monkeypatch.setattr(notion_normalize, 'OUT_ROOT', tmp_path / 'out')
    data = tmp_path / 'data'
    for folder in ('mock', 'mock_normal', 'mock_notion', 'mock_normal_notion'):
        path = data / folder
        path.mkdir(parents=True)
        (path / 'cases.json').write_text('[]', encoding='utf-8', newline='\n')
        for filename in ('events.jsonl', 'distractors.jsonl', 'checklist.jsonl'):
            (path / filename).write_text('', encoding='utf-8', newline='\n')
    kb = data / 'knowledge'
    kb.mkdir()
    meta = dict(observed_at="2000-01-01T00:00:00+09:00", id='onboarding-checklist', kind='template', title='Synthetic',
                source='synthetic/checklist', version='v3', effective_from='2026-01-01',
                effective_to=None, item_ids=['ON-01'], access_scope='llm_allowed', observed_basis='manifest', observed_precision='second', observed_kind='observed')
    (kb / 'template.md').write_text('---\n' + yaml.safe_dump(meta) + '---\n| ON-01 | Synthetic |\n',
                                  encoding='utf-8', newline='\n')
    rules = tmp_path / 'rules'
    rules.mkdir()
    from pathlib import Path
    (rules / 'sources.yaml').write_text(
        (Path(__file__).resolve().parents[1] / 'rules' / 'sources.yaml').read_text(encoding='utf-8'),
        encoding='utf-8', newline='\n')
    (rules / 'evidence_rules.yaml').write_text('version: synthetic\ntemplate: v3\nroles: {}\nitems: []\n',
                                             encoding='utf-8', newline='\n')
    return tmp_path, data


def test_all_status_runners_cache_and_restart(inputs, monkeypatch):
    root, data = inputs
    from recon import pipeline
    original = pipeline.run
    calls = []
    def spy(*a, **kw):
        calls.append(a[2])
        return original(*a, **kw)
    monkeypatch.setattr(pipeline, 'run', spy)
    engine = ApiEngine(root=root, data_root=data)
    day = date(2026, 9, 1)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: engine.status('pipeline', day), range(2)))
    count = len(calls)
    assert count == 212
    assert results[0] == results[1]
    engine.status('pipeline', date(2026, 9, 2))
    assert len(calls) == count
    StatusFile.model_validate(engine.status('baseline', day).model_dump())
    ApiEngine(root=root, data_root=data).status('pipeline', day)
    assert len(calls) > count
    assert not (root / 'out').exists()  # no result writes or disk result cache


def test_failed_run_is_not_cached(inputs, monkeypatch):
    root, data = inputs
    from recon import pipeline
    original = pipeline.run
    monkeypatch.setattr(pipeline, 'run', lambda *a, **kw: (_ for _ in ()).throw(ValueError('private')))
    engine = ApiEngine(root=root, data_root=data)
    with pytest.raises(ApiError):
        engine.status('pipeline', date(2026, 9, 1))
    monkeypatch.setattr(pipeline, 'run', original)
    assert engine.status('pipeline', date(2026, 9, 1)).runner == 'pipeline'


def test_cache_only_clients_track_misses_without_writes(inputs):
    root, data = inputs
    engine = ApiEngine(root=root, data_root=data)
    mapper, drafter = engine.clients('pipeline')
    with pytest.raises(LookupError):
        mapper.client.complete('synthetic', 'synthetic')
    with pytest.raises(LookupError):
        drafter.client.complete('synthetic', 'synthetic')
    health = engine.health()['runners']['pipeline']
    assert health['mapper_cache_misses'] == 1
    assert health['draft_cache_misses'] == 1
    assert not (data / 'mock' / 'llm_cache').exists()


def test_snapshots_use_observation_time_and_no_future(inputs, monkeypatch):
    root, data = inputs
    snapshots = root / 'out' / 'notion' / 'snapshots'
    for day in (18, 20):
        folder = snapshots / str(day)
        folder.mkdir(parents=True)
        content = (data / 'knowledge' / 'template.md').read_text(encoding='utf-8')
        (folder / 'template.md').write_text(content, encoding='utf-8', newline='\n')
        write_snapshot_fixture_manifest((folder / 'manifest.json').parent, {'onboarding-checklist': {
            'observed_at': f'2026-11-{day}T12:30:00+09:00'}})
    observed = []
    def build(*a, **kw):
        observed.append(a[3])
        return FreshnessFile(schema_version='1.0', as_of=a[3], runner='pipeline',
                             rules_version='synthetic', knowledge_version='synthetic', signals=[], proposals=[],
                             summary=FreshnessFile.summarize([], []))
    monkeypatch.setattr('recon.api_engine.build_freshness', build)
    engine = ApiEngine(root=root, data_root=data)
    result = engine.freshness('pipeline', date(2026, 11, 19))
    assert result.as_of == datetime(2026, 11, 18, 12, 30, tzinfo=KST)
    assert engine.freshness('pipeline', None).as_of.day == 20
    assert [t.day for t in observed] == [18, 20]
    assert engine.runners()[0]['snapshot_dates'] == ['2026-11-18', '2026-11-20']
    with pytest.raises(ApiError) as error:
        engine.freshness('pipeline', date(2026, 11, 17))
    assert error.value.status_code == 404
    assert engine.health()['runners']['pipeline']['refresh_required'] is False


def populate_case(root, data):
    from test_pipeline import make_case, make_event, make_rule, make_rules
    case = make_case(template_history=[{'from': '2026-08-10', 'version': 'v3'}])
    rule = make_rule(due='D+3')
    rules = make_rules(rule)
    (root / 'rules' / 'evidence_rules.yaml').write_text(yaml.safe_dump(rules), encoding='utf-8', newline='\n')
    for folder in ('mock', 'mock_normal', 'mock_notion', 'mock_normal_notion'):
        folder_case = case.model_copy(update={'case_id': 'synthetic-2', 'name': '나래'}) if folder == 'mock_normal_notion' else case
        (data / folder / 'cases.json').write_text(json.dumps([folder_case.model_dump(mode='json')]), encoding='utf-8', newline='\n')
        (data / folder / 'events.jsonl').write_text(make_event().model_dump_json() + '\n', encoding='utf-8', newline='\n')
    return case


def test_real_pipeline_preserves_status_history_and_copies(inputs):
    root, data = inputs
    populate_case(root, data)
    engine = ApiEngine(root=root, data_root=data)
    before = engine.status('pipeline', date(2026, 9, 2))
    after = engine.status('pipeline', date(2026, 9, 3))
    assert before.cases[0].items[0].status == '예정'
    assert after.cases[0].items[0].status == '완료'
    assert after.cases[0].items[0].mismatch == ['체크 제안']
    after.cases.clear()
    assert len(engine.status('pipeline', date(2026, 9, 3)).cases) == 2


def test_cache_files_reused_after_new_engine(inputs):
    import hashlib
    from recon.mapper import PROMPT_VERSION as MAP_VERSION
    from recon.drafter import PROMPT_VERSION as DRAFT_VERSION
    root, data = inputs
    folder = data / 'mock' / 'llm_cache'
    folder.mkdir()
    system, user = 'synthetic system', 'synthetic user'
    for _ in range(2):
        engine = ApiEngine(root=root, data_root=data)
        mapper, drafter = engine.clients('pipeline')
        for client, version, response, prefix, field in (
            (mapper.client, MAP_VERSION, 'synthetic mapped response', 'map-', 'responses'),
            (drafter.client, DRAFT_VERSION, '{"drafts": []}', '', 'response'),
        ):
            key = hashlib.sha256(json.dumps([client.model, version, system, user], ensure_ascii=False).encode('utf-8')).hexdigest()
            path = folder / f'{prefix}{key}.json'
            if not path.exists():
                value = [response] if field == 'responses' else response
                path.write_text(json.dumps(dict(model=client.model, prompt_version=version) | {field: value}),
                                encoding='utf-8', newline='\n')
            original = path.read_bytes()
            assert client.complete(system, user) == response
            assert path.read_bytes() == original
        assert not engine.health()['runners']['pipeline']['draft_cache_misses']


def test_real_freshness_baseline_and_cache_miss_health(inputs):
    root, data = inputs
    populate_case(root, data)
    meta = dict(observed_at="2000-01-01T00:00:00+09:00", id='sample-policy', kind='policy', title='Synthetic policy', source='synthetic/policy',
                version='v1', effective_from='2026-09-03', effective_to=None, item_ids=['ON-01'],
                access_scope='llm_allowed', observed_basis='manifest', observed_precision='second', observed_kind='observed')
    (data / 'knowledge' / 'policy.md').write_text('---\n' + yaml.safe_dump(meta) + '---\nSynthetic policy update.\n',
                                               encoding='utf-8', newline='\n')
    engine = ApiEngine(root=root, data_root=data)
    from test_api_review import make_snapshot
    folder = make_snapshot(root / 'out', data)
    import shutil
    shutil.copy2(data / 'knowledge' / 'policy.md', folder / 'policy.md')
    write_snapshot_fixture_manifest((folder / 'manifest.json').parent, {name: {
        'observed_at': '2026-09-03T18:30:00+09:00'} for name in ('onboarding-checklist', 'sample-policy')})
    for runner in ('pipeline', 'baseline'):
        doc = engine.freshness(runner, date(2026, 9, 3))
        FreshnessFile.model_validate(doc.model_dump())
        assert doc.runner == ('baseline' if runner == 'baseline' else 'pipeline')
        assert engine.health()['runners'][runner]['draft_cache_misses'] > 0


def test_input_link_rejected_without_creating_links(inputs, monkeypatch):
    root, data = inputs
    from pathlib import Path
    original = Path.is_symlink
    target = data / 'mock_notion' / 'events.jsonl'
    monkeypatch.setattr(Path, 'is_symlink', lambda self: self == target or original(self))
    with pytest.raises(ApiError) as error:
        ApiEngine(root=root, data_root=data).status('pipeline', date(2026, 9, 1))
    assert error.value.status_code == 503


def test_notion_missing_draft_continues_without_output_or_network(inputs):
    root, data = inputs
    populate_case(root, data)
    folder = root / 'out' / 'notion' / 'snapshots' / 'synthetic'
    folder.mkdir(parents=True)
    (folder / 'template.md').write_text((data / 'knowledge' / 'template.md').read_text(encoding='utf-8'),
                                       encoding='utf-8', newline='\n')
    meta = dict(observed_at="2000-01-01T00:00:00+09:00", id='sample-policy', kind='policy', title='Synthetic policy', source='synthetic/policy',
                version='v1', effective_from='2026-09-03', effective_to=None, item_ids=['ON-01'],
                access_scope='llm_allowed', observed_basis='manifest', observed_precision='second', observed_kind='observed')
    (folder / 'policy.md').write_text('---\n' + yaml.safe_dump(meta) + '---\nSynthetic policy update.\n',
                                    encoding='utf-8', newline='\n')
    write_snapshot_fixture_manifest((folder / 'manifest.json').parent, {name: {
        'observed_at': '2026-09-03T18:30:00+09:00'} for name in ('onboarding-checklist', 'sample-policy')})
    originals = {p: p.read_bytes() for p in root.rglob('*') if p.is_file()}
    for _ in range(2):
        engine = ApiEngine(root=root, data_root=data)
        for runner in ('pipeline', 'baseline'):
            result = engine.freshness(runner)
            assert result.as_of == datetime(2026, 9, 3, 18, 30, tzinfo=KST)
            assert result.signals and not result.proposals
            state = engine.health()['runners'][runner]
            assert state['draft_cache_misses'] > 0 and state['refresh_required']
            assert 'cache_miss' not in result.model_dump_json()
    assert {p: p.read_bytes() for p in root.rglob('*') if p.is_file()} == originals


def test_in_process_endpoint_smoke_on_synthetic_inputs(inputs):
    from fastapi.testclient import TestClient
    from recon.api import create_app
    root, data = inputs
    populate_case(root, data)
    client = TestClient(create_app(ApiEngine(root=root, data_root=data)), base_url='http://127.0.0.1')
    assert client.get('/api/health').json()['status'] == 'ok'
    assert len(client.get('/api/runners').json()) == 2
    doc = StatusFile.model_validate(client.get('/api/status?runner=pipeline&date=2026-09-03').json())
    assert doc.cases[0].items[0].status == '완료'
    assert client.get('/api/compare?date=2026-09-03').status_code == 404


def test_map_miss_does_not_become_evidence(inputs):
    from test_pipeline import make_event, make_rules, make_rule
    root, data = inputs
    case = populate_case(root, data)
    rules = make_rules(make_rule(evidence=[{'role': 'done', 'channel': 'chat',
                                          'kind': 'space_post', 'llm_signal': 'done'}]))
    (root / 'rules' / 'evidence_rules.yaml').write_text(yaml.safe_dump(rules), encoding='utf-8', newline='\n')
    event = make_event(channel='chat', kind='space_post', actor=case.name,
                       title=None, text='합성 업무를 마쳤습니다', ref='chat:synthetic')
    (data / 'mock_notion' / 'events.jsonl').write_text(event.model_dump_json() + '\n', encoding='utf-8', newline='\n')
    engine = ApiEngine(root=root, data_root=data)
    doc = engine.status('pipeline', date(2026, 9, 3))
    assert not doc.cases[0].items[0].evidence
    assert engine.health()['runners']['pipeline']['mapper_cache_misses'] > 0


def test_new_code_text_io_and_no_shell_or_symlink_creation():
    import ast
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    names = ('src/recon/api.py', 'src/recon/api_engine.py', 'ui/api_client.py',
             'ui/app.py', 'ui/status_page.py', 'ui/freshness_page.py',
             'ui/viewer_data.py', 'ui/freshness_data.py',
             'tests/test_api.py', 'tests/test_api_engine.py', 'tests/test_api_review.py', 'tests/test_ui_api_client.py',
             'tests/test_api_multi_case.py', 'tests/test_api_cleanup.py', 'tests/test_compare_view.py')
    for name in names:
        tree = ast.parse((root / name).read_text(encoding='utf-8'))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            attr = node.func.attr if isinstance(node.func, ast.Attribute) else ''
            assert attr not in ('symlink_to', 'symlink', 'system', 'popen')
            keywords = {k.arg: k.value for k in node.keywords}
            if attr in ('read_text', 'write_text'):
                assert isinstance(keywords.get('encoding'), ast.Constant)
                assert keywords['encoding'].value == 'utf-8'
            if attr == 'write_text':
                assert keywords['newline'].value == '\n'


def test_health_exposes_input_versions_before_first_run(inputs):
    root, data = inputs
    engine = ApiEngine(root=root, data_root=data)
    engine.health()
    engine._metadata_thread.join(timeout=2)
    assert not engine._metadata_thread.is_alive()
    info = engine.health()['runners']['pipeline']
    engine._metadata_thread.join(timeout=2)
    assert not engine._metadata_thread.is_alive()
    assert info['status']['rules_version'] == 'evidence_rules vsynthetic · template v3'
    assert 'onboarding-checklist v3' in info['status']['knowledge_version']
