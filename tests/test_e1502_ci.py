"""E15-02 CI 경계 회귀: 가짜 checkout과 합성 파일만 사용한다."""
from datetime import date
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
