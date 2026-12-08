"""E15-02 CI 경계 회귀: 가짜 checkout과 합성 파일만 사용한다."""
from datetime import date, datetime
from pathlib import Path

import pytest

from eval import expanded_score as es, location_retrieval_eval as le
from scripts import build_corpus_manifest as cm, build_expanded_truth as bt
from scripts import build_synth_cases as bs, run_synth_replay as sr


@pytest.fixture
def checkout(tmp_path, monkeypatch):
    root = tmp_path / 'checkout'
    for name in ('data', 'out'):
        (root / name).mkdir(parents=True)
    for module in (cm, bt, bs, es, le, sr):
        monkeypatch.setattr(module, 'ROOT', root, raising=False)
    return root


@pytest.mark.parametrize('operation', ['spec', 'signals', 'changelog', 'supplement', 'audit', 'write'])
def test_s8707_external_paths_rejected_before_io(checkout, tmp_path, monkeypatch, operation):
    outside = tmp_path / 'outside.json'
    outside.write_text('{}', encoding='utf-8', newline='\n')
    inside = checkout / 'data' / 'inside.md'
    inside.write_text('synthetic', encoding='utf-8', newline='\n')
    original = Path.open

    def guarded(path, *a, **kw):
        if path == outside:
            pytest.fail('external file was opened')
        return original(path, *a, **kw)

    monkeypatch.setattr(Path, 'open', guarded)
    calls = {
        'spec': lambda: cm.read_spec(outside),
        'signals': lambda: bs.selected_signals(outside, ['fake-ref']),
        'changelog': lambda: bt.build_location_truth(outside, inside),
        'supplement': lambda: bt.build_location_truth(inside, outside),
        'audit': lambda: es._audit(outside, 'score_attempt', date(2026, 11, 18)),
        'write': lambda: cm.write_json(outside, {}),
    }
    with pytest.raises(ValueError):
        calls[operation]()


def test_s8707_cli_cannot_expand_output_roots(checkout, tmp_path):
    with pytest.raises(ValueError):
        cm.validate_output(tmp_path / 'escape.json')


@pytest.mark.parametrize('main,arguments', [
    (es.main, ['--truth', 'TRUTH', '--runs', 'INPUT', '--day', '2026-11-18']),
    (le.main, ['--truth', 'TRUTH', '--corpus', 'INPUT', '--as-of', '2026-11-18']),
])
@pytest.mark.parametrize('outside_truth', [False, True])
def test_s8707_cli_read_boundary(checkout, tmp_path, monkeypatch, main, arguments, outside_truth):
    outside = tmp_path / 'outside.json'
    outside.write_text('{}', encoding='utf-8', newline='\n')
    truth = checkout / 'out' / 'truth.json'
    truth.write_text('{}', encoding='utf-8', newline='\n')
    selections = {'INPUT': truth if outside_truth else outside, 'TRUTH': outside if outside_truth else truth}
    args = [str(selections[a]) if a in selections else a for a in arguments]
    original = Path.read_text

    def guarded(path, *a, **kw):
        if path == outside:
            pytest.fail('external CLI input was opened')
        return original(path, *a, **kw)

    monkeypatch.setattr(Path, 'read_text', guarded)
    with pytest.raises(ValueError):
        main([*args, '--out', str(checkout / 'out' / 'report.json')])


def test_s8707_original_cases_boundary(checkout, tmp_path, monkeypatch):
    outside = tmp_path / 'outside.json'
    from test_e1502_expanded import spec
    monkeypatch.setattr(bt, 'read_spec', lambda path: spec())
    monkeypatch.setattr(bt, 'build_location_truth', lambda *a: {'original': {}})
    monkeypatch.setattr(Path, 'read_text', lambda *a, **kw: pytest.fail('external cases were opened'))
    with pytest.raises(ValueError, match='path_outside_checkout'):
        bt.main(['--spec', str(checkout/'data'/'spec.yaml'), '--changelog', str(checkout/'data'/'c.md'),
                 '--supplement', str(checkout/'data'/'s.md'), '--original-cases', str(outside),
                 '--out-dir', str(checkout/'out'/'truth')])


@pytest.mark.parametrize('module', [cm, bt, bs, es, le, sr])
def test_resolved_traversal_and_sibling_prefix_are_rejected(checkout, module):
    for path in (checkout/'out'/'..'/'..'/'escape', checkout/'outside'/'file'):
        with pytest.raises(ValueError):
            module._inside(path, module.ROOT/'data', module.ROOT/'out')


@pytest.mark.parametrize('parts', [('out',), ('data', 'ground_truth', 'e1502'), ('data', 'mock_synth')])
def test_allowed_checkout_outputs_remain_usable(checkout, parts):
    target = checkout.joinpath(*parts, 'fake.json')
    cm.write_json(target, {'합성': True})
    assert cm.read_spec(target) == {'합성': True}


def test_invalid_yaml_inside_checkout_is_sanitized(checkout):
    path = checkout/'data'/'bad.yaml'
    path.write_text('labels: [SYNTH_SECRET', encoding='utf-8', newline='\n')
    with pytest.raises(ValueError) as error:
        cm.read_spec(path)
    assert str(error.value) == 'invalid_spec_yaml'
    assert 'SYNTH_SECRET' not in str(error.value) and str(path) not in str(error.value)


def test_s2083_manifest_cannot_choose_external_body_root(checkout, tmp_path, monkeypatch):
    outside = tmp_path / 'external.md'
    outside.write_text('---\n{}\n---\nsynthetic', encoding='utf-8', newline='\n')
    original = Path.read_text

    def guarded(path, *a, **kw):
        if path == outside:
            pytest.fail('manifest-controlled file was opened')
        return original(path, *a, **kw)

    monkeypatch.setattr(Path, 'read_text', guarded)
    corpus = {'roots': {'kms': tmp_path.as_posix()}, 'documents': [dict(
        source='kms', source_path=outside.as_posix(), retrieval_scope='body',
        doc_id='fake', kind='policy', version='1')]}
    with pytest.raises(ValueError):
        le._documents(corpus)


def test_s2083_selects_body_from_checkout_knowledge_listing(checkout):
    folder = checkout / 'data' / 'knowledge'
    folder.mkdir()
    path = folder / 'fake.md'
    path.write_text('---\n{}\n---\n합성 본문', encoding='utf-8', newline='\n')
    corpus = {'documents': [dict(source='kms', source_path=path.as_posix(),
        retrieval_scope='body', doc_id='fake', kind='policy', version='1')]}
    kb, _ = le._documents(corpus)
    assert kb.docs[0].body == '\n합성 본문'


def test_s2083_never_expands_raw_body_search(checkout, monkeypatch):
    path = checkout/'data'/'raw'/'fake.md'
    monkeypatch.setattr(Path, 'read_text', lambda *a, **kw: pytest.fail('raw body was opened'))
    with pytest.raises(ValueError, match='body_source_not_allowed'):
        le._documents({'documents': [dict(source='original', source_path=path.as_posix(),
                                        retrieval_scope='body')]})


def test_s2083_linked_knowledge_root_is_rejected(checkout, monkeypatch):
    root = checkout/'data'/'knowledge'
    root.mkdir()
    original = Path.is_symlink
    monkeypatch.setattr(Path, 'is_symlink', lambda path: path == root or original(path))
    with pytest.raises(ValueError, match='linked_path'):
        le._knowledge_files()


@pytest.mark.parametrize('error_type', [IsADirectoryError, PermissionError])
def test_audit_os_errors_prevent_truth_access(checkout, monkeypatch, error_type):
    audit = checkout / 'out' / 'directory.jsonl'
    audit.mkdir()
    monkeypatch.setattr(es, 'HOLDOUT_AUDIT_PATH', audit)
    original = Path.read_text

    def fail(path, *a, **kw):
        if path == audit:
            raise error_type('synthetic audit failure')
        return original(path, *a, **kw)

    monkeypatch.setattr(Path, 'read_text', fail)
    monkeypatch.setattr(es, '_truth_payload', lambda *a: pytest.fail('truth was accessed'))
    monkeypatch.setattr(es, '_load_run', lambda *a: pytest.fail('run was accessed'))
    with pytest.raises(error_type):
        es.score_expanded({}, {}, 'holdout', date(2026, 11, 18), allow_holdout=True, audit_path=audit)


@pytest.mark.parametrize('location', ['external', 'external_existing', 'missing', 'traversal'])
def test_s6549_run_content_does_not_probe_requested_path(checkout, tmp_path, monkeypatch, location):
    from test_e1502_expanded import spec
    targets = {'external': tmp_path/'external'/'run',
               'external_existing': tmp_path/'external'/'existing',
               'missing': checkout/'out'/'unknown'/'run',
               'traversal': checkout/'out'/'..'/'..'/'external'/'run'}
    requested = targets[location]
    if location == 'external_existing':
        requested.mkdir(parents=True)
        (requested/'run.json').write_text('{}', encoding='utf-8', newline='\n')
    for method in ('resolve', 'exists', 'stat', 'is_dir', 'is_file', 'open'):
        original = getattr(Path, method)

        def guarded(path, *a, _original=original, **kw):
            if path == requested or requested in path.parents:
                pytest.fail('run JSON path reached filesystem probe')
            return _original(path, *a, **kw)

        monkeypatch.setattr(Path, method, guarded)
    report = es.score_expanded({'T01': requested.as_posix()},
                               bt.build_expanded_truth(spec(), {}), 'dev', date(2026, 11, 18))
    assert report['missing_runs'] == ['T01'] and report['status'] == 'NOT RUN'
    assert report['groups'][0]['metrics']['VM-04a']['numerator'] is None


def test_s6549_metadata_does_not_resolve_or_probe_unknown_folder(checkout, monkeypatch):
    from types import SimpleNamespace
    requested = checkout/'out'/'missing'
    original = Path.resolve

    def guarded(path, *a, **kw):
        if path == requested or requested in path.parents:
            pytest.fail('metadata resolved unlisted run JSON path')
        return original(path, *a, **kw)

    monkeypatch.setattr(Path, 'resolve', guarded)
    metadata = es._run_metadata(requested.as_posix(), SimpleNamespace(runner='pipeline'))
    assert metadata['conditions'] == 'unknown: run.json missing; functional verification only'


@pytest.mark.parametrize('relative', [False, True])
def test_s6549_reads_only_paths_returned_from_directory_listings(checkout, monkeypatch, relative):
    from recon.output import FreshnessFile
    folder = checkout/'out'/'runs'/'dev'/'T01'
    day = date(2026, 11, 18)
    instant = datetime.fromisoformat('2026-11-18T18:00:00+09:00')
    payload = FreshnessFile(schema_version='1.0', as_of=instant, runner='pipeline',
        rules_version='synthetic', knowledge_version='synthetic', signals=[], proposals=[],
        summary=FreshnessFile.summarize([], []))
    summary = es.RunSummary(schema_version='1.0', generated_at=instant, runner='pipeline',
        from_=date(2026, 8, 10), to=date(2026, 11, 23), at='18:00', full_range=True,
        mapper_mode='cached', drafter_mode='cached', api_calls=0, blocked_events=0,
        cache_hits=0, cache_writes=0, freshness_failed=[], limits=[])
    cm.write_json(folder/day.isoformat()/'freshness.json', payload.model_dump(mode='json'))
    cm.write_json(folder/'run.json', summary.model_dump(mode='json', by_alias=True))
    listed = []
    original_iterdir, original_read = Path.iterdir, Path.read_text

    def listing(path):
        entries = list(original_iterdir(path))
        listed.extend(entries)
        return iter(entries)

    def read(path, *a, **kw):
        if path.name in {'freshness.json', 'run.json'}:
            assert any(path is entry for entry in listed)
        return original_read(path, *a, **kw)

    monkeypatch.setattr(Path, 'iterdir', listing)
    monkeypatch.setattr(Path, 'read_text', read)
    for method in ('resolve', 'exists'):
        original = getattr(Path, method)

        def guarded(path, *a, _original=original, **kw):
            if path == folder or folder in path.parents:
                pytest.fail('run folder used in resolve/exists')
            return _original(path, *a, **kw)

        monkeypatch.setattr(Path, method, guarded)
    monkeypatch.chdir(checkout)
    requested = folder.relative_to(checkout).as_posix() if relative else folder.as_posix()
    result = es._load_run(requested, day)
    metadata = es._run_metadata(requested, result)
    assert result == payload
    assert metadata['mapper_mode'] == metadata['drafter_mode'] == 'cached'
    assert metadata['api_calls'] == 0 and metadata['limits'] == [] and metadata['full_range']


@pytest.mark.parametrize('day_exists', [False, True])
def test_s6549_missing_day_or_freshness_stays_not_run(checkout, day_exists):
    from test_e1502_expanded import spec
    folder = checkout/'out'/'runs'/'T01'
    folder.mkdir(parents=True)
    if day_exists:
        (folder/'2026-11-18').mkdir()
    result = es.score_expanded({'T01': folder.as_posix()},
                              bt.build_expanded_truth(spec(), {}), 'dev', date(2026, 11, 18))
    assert result['status'] == 'NOT RUN' and result['missing_runs'] == ['T01']


def test_s6549_file_instead_of_run_folder_is_missing(checkout):
    path = checkout/'out'/'not-directory'
    path.write_text('synthetic', encoding='utf-8', newline='\n')
    assert es._load_run(path.as_posix(), date(2026, 11, 18)) is None


@pytest.mark.parametrize('component', ['run', 'day', 'freshness', 'summary'])
@pytest.mark.parametrize('link_method', ['is_symlink', 'is_junction'])
def test_s6549_rejects_links_in_listed_components(checkout, monkeypatch, component, link_method):
    folder = checkout/'out'/'runs'/'T01'
    day = folder/'2026-11-18'
    day.mkdir(parents=True)
    freshness, summary = day/'freshness.json', folder/'run.json'
    for path in (freshness, summary):
        path.write_text('{}', encoding='utf-8', newline='\n')
    bad = {'run': folder, 'day': day, 'freshness': freshness, 'summary': summary}[component]
    original = getattr(Path, link_method, lambda path: False)
    monkeypatch.setattr(Path, link_method, lambda path: path == bad or original(path), raising=False)
    children = ('run.json',) if component == 'summary' else ('2026-11-18', 'freshness.json')
    with pytest.raises(ValueError, match='linked_path'):
        es._select_run_path(folder.as_posix(), *children)
