"""E8-26 link checks: fake identifiers only, no live entry point calls."""
import json
from datetime import date, datetime
from pathlib import Path

import pytest

from eval import kms_link_probe as p
from recon.knowledge import KnowledgeBase, KnowledgeDoc
from recon.notion import AllowEntry, Allowlist

A = "00000000-0000-0000-0000-000000000001"
B = "00000000-0000-0000-0000-000000000002"


def allow():
    return Allowlist(data_source_id=B, entries=(AllowEntry(doc_id="guide", page_id=A, kind="policy"),))


def knowledge(**changes):
    values = dict(observed_at="2000-01-01T00:00:00+09:00", observed_precision="second",
                  observed_basis="declared synthetic capture", observed_kind="observed", id="guide", kind="policy", title="Synthetic", source="notion:guide", version="v1",
                  effective_from=date(2026, 1, 1), item_ids=(), access_scope="llm_allowed", body="Synthetic", path=Path("fake.md"))
    return KnowledgeBase((KnowledgeDoc(**(values | changes)),))


def test_tag_and_markdown_targets_in_document_order():
    raw = json.dumps({"text": '<content><mention-page url="https://www.notion.so/' + A.replace('-', '') + '">private</mention-page> [x](https://www.notion.so/' + B.replace('-', '') + ') <mention-page>unknown</mention-page></content>'})
    refs = p.extract_link_targets(raw)
    assert [r.kind for r in refs] == ["mention-page", "markdown", "mention-page"]
    assert [r.target_id for r in refs] == [A, B, None]
    assert [p.classify(r, allow(), knowledge(), date(2026, 11, 23)) for r in refs] == ["allowlisted", "not_allowlisted", "unresolved"]


@pytest.mark.parametrize("changes", [{"effective_from": date(2027, 1, 1)}, {"effective_to": date(2026, 2, 1)}, {"access_scope": "code_only"}])
def test_inaccessible_allowed_page_is_unresolved(changes):
    ref = p.extract_link_targets(f'<mention-page id="{A}"/>')[0]
    assert p.classify(ref, allow(), knowledge(**changes), date(2026, 11, 23)) == "unresolved"


def test_survival_public_fields_and_hash_privacy():
    ref = p.extract_link_targets(f'[x](https://www.notion.so/{A.replace("-", "")})')[0]
    assert p.survives(ref, "normalized without link") is False
    assert p.survives(ref, A.replace("-", "")) is True
    row = p.public_row(ref, doc_id="guide", ordinal=1, classification="allowlisted", normalized_text=A)
    assert set(row) == {"doc_id", "ordinal", "kind", "classification", "target_hash", "survives"}
    assert len(row["target_hash"]) == 8
    assert A not in json.dumps(row) and "https:" not in json.dumps(row)
    assert A not in repr(ref)


def test_external_and_malformed_links_do_not_resolve():
    refs = p.extract_link_targets(f'[x](https://example.com/{A}) [y](broken)')
    assert len(refs) == 2
    assert all(r.target_id is None for r in refs)
    assert all(p.classify(r, allow(), knowledge(), date(2026, 11, 23)) == "unresolved" for r in refs)


def test_normalizer_drops_tag_but_preserves_markdown():
    from recon.notion_normalize import NotionFetch, to_knowledge_text
    properties = {"문서 ID": "guide", "판": "v1", "적용일": "2026-01-01", "제목": "Synthetic", "AI 열람": "읽어도 됨"}
    content = f'<mention-page id="{A}">hidden</mention-page>\n[x](https://www.notion.so/{B.replace("-", "")})'
    raw = json.dumps({"text": "<properties>" + json.dumps(properties) + "</properties>\n<content>" + content + "</content>"})
    text = to_knowledge_text(NotionFetch.from_response(raw, "guide"), allow().entries[0])
    refs = p.extract_link_targets(raw)
    assert [p.survives(r, text) for r in refs] == [False, True]
    rows = p.probe(raw, doc_id="guide", allow=allow(), kb=knowledge(), as_of=date(2026, 11, 23), normalized_text=text)
    assert [r["classification"] for r in rows] == ["allowlisted", "not_allowlisted"]
    assert all(r["target_hash"] for r in rows)
    assert "https:" not in json.dumps(rows)


def test_normalized_knowledge_remains_in_memory(tmp_path):
    import yaml
    d = knowledge().docs[0]
    text = '---\n' + yaml.safe_dump(d.model_dump(mode='json', exclude={'body', 'path'})) + '---\n' + d.body
    before = list(tmp_path.iterdir())
    result = p.knowledge_from_texts({'guide': text})
    assert result.docs[0].id == 'guide'
    assert result.docs[0].body == d.body
    assert list(tmp_path.iterdir()) == before


@pytest.mark.parametrize('tags', [
    f'<mention-page id="{A}"/> <mention-page id="{B}">x</mention-page>',
    f'<mention-page id="{A}">x</mention-page> <page id="{B}"/>',
    f'<page id="{A}"/> [x](https://www.notion.so/{B})',
])
def test_mixed_link_forms_preserve_order(tags):
    assert [r.target_id for r in p.extract_link_targets(tags)] == [A, B]


@pytest.mark.parametrize('broken', [None, 'complete', 'source', 'target', 'out_of_contract'])
def test_mock_main_keeps_links_on_normalization_failure(tmp_path, monkeypatch, capsys, broken):
    from eval import kms_rag_baseline as b, equivalence as eq
    roots = eq._checkout_roots()
    monkeypatch.setattr(eq, '_checkout_roots', lambda: (*roots, tmp_path))
    from recon import notion_normalize
    root = tmp_path / 'eval-out'
    monkeypatch.setattr(p, 'LINK_OUT_ROOT', root, raising=False)
    monkeypatch.setattr(notion_normalize, 'OUT_ROOT', tmp_path / 'foreign-out')
    entries = Allowlist(data_source_id=B, entries=(
        AllowEntry(doc_id='onboarding-checklist', page_id=B, kind='template'),
        AllowEntry(doc_id='guide', page_id=A, kind='policy')))
    checklist = knowledge(id='onboarding-checklist', kind='template', source='notion:onboarding-checklist',
                          version='v3.2', item_ids=('ON-30',),
                          body='| ID | Task |\n| --- | --- |\n| ON-30 | 보안 AI 가이드 |\n').docs[0]
    body = checklist.body + f'<mention-page id="{A}"/> [x](https://www.notion.so/00000000000000000000000000000003)'
    if broken == 'complete':
        body = checklist.body + '| ON-32 | 가이드 |\n' + f'<mention-page id="{A}"/><mention-page id="00000000000000000000000000000003"/>'
    elif broken == 'source':
        body += '\n<!-- unsupported -->'
    elif broken == 'out_of_contract':
        body = body.replace('ON-30', 'ON-10000')
    raw = {entry.doc_id: b.mcp_fixture(checklist.model_copy(update={'body': body})
           if entry.kind == 'template' else knowledge().docs[0], entry) for entry in entries.entries}
    if broken == 'target':
        raw['guide'] = b.mcp_fixture(knowledge(body='<!-- unsupported -->').docs[0], entries.entries[1])
    (tmp_path / 'mock.yaml').write_text(entries.model_dump_json(), encoding='utf-8')
    monkeypatch.setattr(b, 'load_allowlist', lambda path: entries)
    async def fetch(allowlist):
        assert allowlist == entries
        return raw
    monkeypatch.setattr(p, 'fetch_pages', fetch)
    class SyntheticCaptureClock(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2026, 11, 23, 9, tzinfo=tz)
    monkeypatch.setattr(p, 'datetime', SyntheticCaptureClock)
    labels = tmp_path / 'labels.json'
    labels.write_text(json.dumps({'scenarios': {
        'R1': {'docs': ['onboarding-checklist@v3.2'], 'rows': ['ON-30', 'ON-32'],
               'live_after_edit_rows': ['ON-57']},
        'R2': {'docs': ['onboarding-checklist@v3.1'], 'rows': []}, 'R4': None}}), encoding='utf-8')
    before = labels.read_bytes()
    code = p.main(['--allowlist', str(tmp_path / 'mock.yaml'), '--as-of', '2026-11-23',
                   '--labels', str(labels), '--out', str(root / 'link')])
    assert code == (0 if broken == 'complete' else 2 if broken else 1)
    report = json.loads((root / 'link/report.json').read_text(encoding='utf-8'))
    assert [r['classification'] for r in report['links']] == ['allowlisted', 'not_allowlisted']
    source_invalid = broken in ('source', 'out_of_contract')
    assert report['normalization']['onboarding-checklist']['status'] == ('invalid_knowledge' if source_invalid else 'valid')
    assert report['links'][1]['survives'] is (None if source_invalid else broken != 'complete')
    if not source_invalid:
        rows = report['recall']['queries']['R1']['rows']
        assert rows['ranks'] == {'ON-30': 1, 'ON-32': 2 if broken == 'complete' else None}
        assert ('ON-32' in rows['missed']['5']) is (broken != 'complete')
        assert report['status'] == ('equal' if broken == 'complete' else 'different')
    assert labels.read_bytes() == before
    verified = report['verification']
    expected_link_status = 'verified' if broken == 'complete' else 'unverified'
    assert verified['allowlisted_link_classification'] == verified['not_allowlisted_link_classification'] == expected_link_status
    assert verified['notion_edit_requery'] == verified['new_row_search'] == 'unverified'
    public = capsys.readouterr().out + json.dumps(report)
    assert A not in public and B not in public and 'https:' not in public


def test_cross_worktree_cli_uses_eval_output_root(tmp_path):
    import os
    import subprocess
    import sys
    import tempfile
    from eval.kms_rag_baseline import ROOT
    # Simulate a separate source output root; use only this branch and fake fetching.
    code = '''import json, socket, sys
from pathlib import Path
from eval import kms_link_probe as p
from recon import notion_normalize
from recon.notion import load_allowlist as real_load_allowlist
from eval import kms_rag_baseline as b
from eval import equivalence as eq
roots = eq._checkout_roots()
eq._checkout_roots = lambda: (*roots, Path(sys.argv[3]).parent)
notion_normalize.OUT_ROOT = Path(sys.argv[3]).parent
real_selector = b._select_input
validated = set()
def checked(path, *, missing_ok=False):
    result = real_selector(path, missing_ok=missing_ok)
    validated.add(result)
    return result
b._select_input = checked
original_connect = socket.socket.connect
def blocked(*args, **kwargs):
    raise AssertionError("network forbidden")
socket.socket.connect = lambda client, address: (
    original_connect(client, address)
    if isinstance(address, tuple) and address[0] in {"127.0.0.1", "::1"} else blocked())
socket.socket.connect_ex = socket.create_connection = blocked
assert notion_normalize.OUT_ROOT != p.LINK_OUT_ROOT
def load(path):
    assert path == Path(sys.argv[3]).resolve()
    assert path in validated
    return real_load_allowlist(path)
b.load_allowlist = load
async def fetch(allow):
    return {e.doc_id: json.dumps({"text": "<properties>" + json.dumps({"문서 ID":e.doc_id, "판":"v1", "적용일":"2026-01-01", "제목":"Synthetic", "AI 열람":"읽어도 됨"}) + "</properties><content>" + (("## " + e.section + "\\nSynthetic") if e.section else "Synthetic") + "</content>"}) for e in allow.entries}
p.fetch_pages = fetch
result = p.main(["--allowlist", sys.argv[3], "--as-of", "2026-11-23", "--out", sys.argv[1], "--labels", sys.argv[2]])
assert result == 1
assert (Path(sys.argv[1]) / "report.json").is_file()
'''
    with tempfile.TemporaryDirectory(prefix='link-mock-', dir=ROOT / 'out') as folder:
        labels = Path(folder) / 'labels.json'
        labels.write_text(json.dumps({'scenarios': {'R1': {'docs': ['guide@v1'], 'rows': []},
                          'R2': {'docs': ['guide@v1'], 'rows': []}, 'R4': None}}), encoding='utf-8')
        allowlist = tmp_path / 'allowlist.yaml'
        allowlist.write_text('data_source_id: ' + B + '\nentries:\n'
                             '  - doc_id: guide\n    page_id: ' + A + '\n    kind: policy\n',
                             encoding='utf-8')
        result = subprocess.run([sys.executable, '-c', code, folder, str(labels), str(allowlist)], cwd=ROOT,
                                env=os.environ | {'PYTHONPATH': os.pathsep.join((str(ROOT / 'src'), str(ROOT)))},
                                capture_output=True, encoding='utf-8')
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize('name', ['CON', 'nul.txt', 'COM1', 'bad.', 'bad:name'])
def test_link_output_rejects_reserved_paths(tmp_path, monkeypatch, name):
    monkeypatch.setattr(p, 'LINK_OUT_ROOT', tmp_path)
    with pytest.raises(ValueError, match='invalid_path'):
        p.link_output_path(tmp_path / name)


def test_link_output_rejects_links_and_outside(tmp_path, monkeypatch, symlink_or_skip):
    root = tmp_path / 'out'
    root.mkdir()
    target = tmp_path / 'target'
    target.mkdir()
    symlink_or_skip(root / 'linked', target, target_is_directory=True)
    monkeypatch.setattr(p, 'LINK_OUT_ROOT', root)
    for path in (root / 'linked/report', target / 'report'):
        with pytest.raises(ValueError, match='invalid_path'):
            p.link_output_path(path)


@pytest.mark.parametrize('flag', ['--labels', '--allowlist'])
def test_link_cli_rejects_unregistered_input_before_open(tmp_path, monkeypatch, flag):
    from eval import equivalence as eq, kms_rag_baseline as b
    from recon import notion_normalize
    root = tmp_path / 'checkout'
    root.mkdir()
    monkeypatch.setattr(eq, '_checkout_roots', lambda: (root,))
    monkeypatch.setattr(p, 'LINK_OUT_ROOT', root / 'out')
    labels = root / 'labels.json'
    labels.write_text(json.dumps({'scenarios': {'R1': {'docs': ['guide@v1'], 'rows': []},
                      'R2': {'docs': ['guide@v1'], 'rows': []}, 'R4': None}}), encoding='utf-8')
    foreign = tmp_path / 'outside.json'
    foreign.write_bytes(labels.read_bytes())
    def forbidden(*args, **kwargs):
        pytest.fail('unregistered input must be rejected before loading/fetching')
    monkeypatch.setattr(b, 'load_allowlist', forbidden)
    read_text, read_bytes = Path.read_text, Path.read_bytes
    def guard(method):
        def read(path, *args, **kwargs):
            if path == foreign:
                pytest.fail('unregistered input opened')
            return method(path, *args, **kwargs)
        return read
    monkeypatch.setattr(Path, 'read_text', guard(read_text))
    monkeypatch.setattr(Path, 'read_bytes', guard(read_bytes))
    argv = ['--allowlist', str(root / 'mock.yaml'), '--labels', str(labels), '--as-of', '2026-11-23', '--out', str(root / 'out/report')]
    assert p.main(argv + [flag, str(foreign)]) == 2


def test_link_cli_uses_only_selected_input_paths(tmp_path, monkeypatch, capsys):
    from eval import equivalence as eq, kms_rag_baseline as b
    checkout = tmp_path / 'checkout'
    checkout.mkdir()
    monkeypatch.setattr(eq, '_checkout_roots', lambda: (checkout,))
    monkeypatch.setattr(p, 'LINK_OUT_ROOT', checkout / 'out')
    labels = checkout / 'selected-labels.json'
    labels.write_text(json.dumps({'scenarios': {'R1': {'docs': ['guide@v1'], 'rows': []},
                      'R2': {'docs': ['guide@v1'], 'rows': []}, 'R4': None}}), encoding='utf-8')
    allowlist = checkout / 'selected-allowlist.yaml'
    allowlist.write_text(allow().model_dump_json(), encoding='utf-8')
    originals = (tmp_path / 'unselected-labels.json', tmp_path / 'unselected-allowlist.yaml')
    selector = b._select_input
    def checked(path, *, missing_ok=False):
        return {originals[0]: labels, originals[1]: allowlist}.get(path) or selector(path, missing_ok=missing_ok)
    monkeypatch.setattr(b, '_select_input', checked)
    def load(path):
        assert path == allowlist
        # Its out-only policy is covered by the real cross-worktree test.
        return Allowlist.model_validate_json(path.read_text(encoding='utf-8'))
    monkeypatch.setattr(b, 'load_allowlist', load)
    async def fetch(entries):
        assert entries == allow()
        return {'guide': json.dumps({'text': '<properties>' + json.dumps({'문서 ID': 'guide', '판': 'v1', '적용일': '2026-01-01', '제목': 'Synthetic', 'AI 열람': '읽어도 됨'}) + '</properties><content>Synthetic</content>'})}
    monkeypatch.setattr(p, 'fetch_pages', fetch)
    original_read, original_stat = Path.read_text, Path.is_file
    def guarded_read(path, *args, **kwargs):
        assert path not in originals, 'original CLI input reached read'
        return original_read(path, *args, **kwargs)
    def guarded_stat(path):
        assert path not in originals, 'original CLI input reached stat'
        return original_stat(path)
    monkeypatch.setattr(Path, 'read_text', guarded_read)
    monkeypatch.setattr(Path, 'is_file', guarded_stat)
    assert p.main(['--labels', str(originals[0]), '--allowlist', str(originals[1]), '--as-of', '2026-11-23', '--out', str(checkout / 'out/report')]) == 1
    report = json.loads((checkout / 'out/report/report.json').read_text(encoding='utf-8'))
    assert report['normalization']['guide']['status'] == 'valid'
    assert capsys.readouterr().err == ''


def test_link_main_delegates_input_loading(tmp_path, monkeypatch, capsys):
    from eval import kms_rag_baseline as b
    monkeypatch.setattr(p, 'LINK_OUT_ROOT', tmp_path / 'out')
    called = []
    def read(labels, allowlist):
        called.append((labels, allowlist))
        raise ValueError('invalid_path')
    monkeypatch.setattr(b, 'read_link_inputs', read, raising=False)
    labels, allowlist = tmp_path / 'labels.json', tmp_path / 'allow.yaml'
    assert p.main(['--labels', str(labels), '--allowlist', str(allowlist), '--as-of', '2026-11-23', '--out', str(tmp_path / 'out/report')]) == 2
    assert called == [(labels, allowlist)]
    assert capsys.readouterr().err.strip() == 'link_probe_input_error'


def test_rv126_verification_requires_observed_links_and_new_row_hits():
    from eval import kms_rag_baseline as b
    assert set(b.verification_statuses().values()) == {'unverified'}
    template = knowledge(id='onboarding-checklist', kind='template', version='v3.2', item_ids=('ON-30',), body='| ID | Task |\n| --- | --- |\n| ON-30 | 보안 |\n')
    result = b.run_scenario(template, b.SCENARIOS[0])
    labels = {'R1': {'docs': ['onboarding-checklist@v3.2'], 'live_after_edit_rows': ['ON-32']}}
    links = [{'classification': 'allowlisted'}, {'classification': 'not_allowlisted'}]
    evidence = dict(after_observation=observation(template, 23), invalid=False, missing=False, security_finding=False)
    assert set(b.verification_statuses(links=links, result=result, labels=labels).values()) == {'unverified'}
    status = b.verification_statuses(links=links, result=result, labels=labels, **evidence)
    assert status['allowlisted_link_classification'] == status['not_allowlisted_link_classification'] == 'verified'
    assert status['new_row_search'] == status['notion_edit_requery'] == 'unverified'
    labels['R1']['live_after_edit_rows'] = ['ON-30']
    current = b.verification_statuses(links=links, result=result, labels=labels, **evidence)
    assert current['new_row_search'] == 'verified'
    assert current['notion_edit_requery'] == 'unverified'
    other = knowledge(id='other-template', kind='template', version='v3.2', item_ids=('ON-30',), body=template.docs[0].body)
    wrong_result = b.run_scenario(other, b.SCENARIOS[0])
    assert b.verification_statuses(links=links, result=wrong_result, labels=labels, **evidence)['new_row_search'] == 'unverified'


def observation(kb, day):
    from datetime import datetime
    from recon.judge import KST
    from recon.notion_live import Observation
    return Observation(Path('in-memory'), datetime(2026, 11, day, 9, tzinfo=KST), kb.docs)


def verification_fixture():
    from eval import kms_rag_baseline as b
    template = knowledge(id='onboarding-checklist', kind='template', version='v3.2', item_ids=('ON-30',),
                         body='| ID | Task |\n| --- | --- |\n| ON-30 | 보안 |\n')
    return dict(links=[{'classification': 'allowlisted'}, {'classification': 'not_allowlisted'}],
                result=b.run_scenario(template, b.SCENARIOS[0]),
                labels={'R1': {'docs': ['onboarding-checklist@v3.2'], 'rows': [], 'live_after_edit_rows': ['ON-30']}},
                after_observation=observation(template, 23), invalid=False, missing=False, security_finding=False)


@pytest.mark.parametrize('failure', ['invalid', 'missing', 'security_finding', 'absent_observation', 'absent_outcome'])
def test_rv126f_failed_probe_cannot_claim_verified_links(failure):
    from eval import kms_rag_baseline as b
    values = verification_fixture()
    if failure == 'absent_observation': values['after_observation'] = None
    elif failure == 'absent_outcome': values.pop('invalid')
    else: values[failure] = True
    status = b.verification_statuses(**values)
    assert status['allowlisted_link_classification'] == status['not_allowlisted_link_classification'] == 'unverified'


def test_rv126f_requery_requires_new_row_transition_independent_of_search():
    from eval import kms_rag_baseline as b
    values = verification_fixture()
    status = b.verification_statuses(**values)
    assert status['new_row_search'] == 'verified'
    assert status['notion_edit_requery'] == 'unverified'  # No pre-edit observation.
    before = knowledge(id='onboarding-checklist', kind='template', version='v3.1', item_ids=(), body='Before synthetic edit')
    values['before_observation'] = observation(before, 22)
    assert b.verification_statuses(**values)['notion_edit_requery'] == 'verified'
    result = values['result']
    values['result'] = None
    independent = b.verification_statuses(**values)
    assert independent['notion_edit_requery'] == 'verified' and independent['new_row_search'] == 'unverified'
    values['result'] = result
    values['before_observation'] = observation(KnowledgeBase(values['after_observation'].docs), 22)
    assert b.verification_statuses(**values)['notion_edit_requery'] == 'unverified'  # Row already existed.
    values['before_observation'] = observation(before, 24)
    assert b.verification_statuses(**values)['notion_edit_requery'] == 'unverified'  # Reversed time.
    values['before_observation'] = observation(KnowledgeBase(()), 22)
    assert b.verification_statuses(**values)['notion_edit_requery'] == 'unverified'  # Missing source is not absence proof.


def test_rv126f_partial_classification_does_not_verify_missing_category():
    from eval import kms_rag_baseline as b
    values = verification_fixture()
    values['links'] = [{'classification': 'allowlisted'}]
    status = b.verification_statuses(**values)
    assert status['allowlisted_link_classification'] == 'verified'
    assert status['not_allowlisted_link_classification'] == 'unverified'
