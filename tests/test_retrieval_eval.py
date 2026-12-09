"""E4-07: 합성 데이터로 검색 평가·누출 탐지·보고서 경계를 검증한다."""
from collection_helpers import synthetic_cutoff

from collection_helpers import SuccessfulCollection
import ast
import builtins
import inspect
import json
from datetime import date
from pathlib import Path

import pytest

from eval import retrieval_eval as evaluation
from recon.context import ContextBudget, Slot
from recon.knowledge import KnowledgeBase

DAY = date(2026, 11, 19)


def test_recall_is_scored_after_retrieval(tmp_path, monkeypatch):
    kb, queries, labels = evaluation.synthetic_fixture(tmp_path)
    assert len(queries) >= 5
    assert 'labels' not in inspect.signature(evaluation.run_queries).parameters
    runs = evaluation.run_queries(kb, queries)
    monkeypatch.setattr(evaluation, 'retrieve', lambda *a, **k: pytest.fail('late retrieval'))
    results = evaluation.score_recall(runs, labels)
    by_id = {row.query_id: row for row in results}
    assert by_id['tie'].recall_at_k == {1: 0.5, 3: 1.0, 5: 1.0}
    assert by_id['miss'].recall_at_k == {1: 0.0, 3: 0.0, 5: 0.0}
    assert by_id['miss'].missed_at_k[5] == ('alpha',)
    assert by_id['tie'].refs[:2] == ('kms:alpha@v1', 'kms:beta@v1')
    assert all(row.purpose == 'llm' and row.top_k == 5 for row in results)


def test_synthetic_report_boundaries_and_denominators(tmp_path):
    report = evaluation.run_synthetic(tmp_path)
    assert report.mode == 'synthetic'
    assert report.query_count >= 5 and report.expected_documents >= 5
    assert report.leaks.total == 0
    assert report.blocked['answer_marker'] >= 3
    assert report.blocked['dm'] >= 1
    assert all(report.leaks.denominators[key] > 0 for key in evaluation.LEAK_TYPES)
    assert report.context.groundedness == 1.0
    assert report.context.contexts > 0
    assert report.compression_context.budget_dropped_refs > 0
    assert any('토큰 아님' in note for note in report.notes)


def test_audits_detect_each_leak_and_ungrounded_quote(tmp_path):
    kb, queries, _ = evaluation.synthetic_fixture(tmp_path)
    runs = evaluation.run_queries(kb, queries)
    candidate = runs[0].candidates[0]
    private = next(doc for doc in kb.docs if doc.access_scope == 'code_only')
    bad = candidate.model_copy(update={
        'doc_id': private.id, 'version': private.version,
        'ref': f'kms:{private.id}@{private.version}', 'source': 'labels.jsonl',
    })
    leaks = evaluation.audit_candidates((bad,), kb, date(2025, 1, 1))
    assert leaks.code_only == leaks.invalid_version == leaks.answer_marker == 1
    case, event, history = evaluation.synthetic_events()
    bundle = evaluation.make_context(kb, queries[0].query, case, event, history)
    text = json.dumps([{'ref': 'bad-ref', 'quote': 'INVENTED_QUOTE'}])
    bad_slot = Slot(id='S4', name='선행 증거', text=text, chars=len(text), refs=('bad-ref',))
    bad_bundle = bundle.model_copy(update={
        'slots': tuple(bad_slot if slot.id == 'S4' else slot for slot in bundle.slots),
    })
    leaks, stats = evaluation.audit_context(
        bad_bundle, injected_refs={'dm': ('bad-ref',), 'future': ('bad-ref',),
                                   'other_case': ('bad-ref',), 'answer_marker': ('bad-ref',)},
        as_of=DAY, sources=evaluation.source_map(kb, []) | {'bad-ref': event},
    )
    assert leaks.dm == leaks.future == leaks.other_case == leaks.answer_marker == 1
    assert stats.ungrounded_refs == ('bad-ref',)
    assert stats.groundedness < 1
    assert stats.total.minimum == sum(map(len, bad_bundle.render()))
    assert stats.slots['S4'].median == len(text)


def test_render_only_leak_and_redacted_grounding(tmp_path):
    kb, queries, _ = evaluation.synthetic_fixture(tmp_path)
    case, event, _ = evaluation.synthetic_events()
    phone = '-'.join(('010', '0000', '0000'))
    prior = event.model_copy(update={'ref': 'redacted', 'text': phone})
    bundle = evaluation.make_context(kb, queries[0].query, case, event, [prior])
    leaks, stats = evaluation.audit_context(bundle, injected_refs={}, as_of=DAY,
                                           sources=evaluation.source_map(kb, [event, prior]))
    assert leaks.total == 0 and stats.groundedness == 1
    changed = bundle.slots[0].model_copy(update={'text': 'hidden-in-render'})
    bundle = bundle.model_copy(update={'slots': (changed,) + bundle.slots[1:]})
    leaks, _ = evaluation.audit_context(bundle, injected_refs={'dm': ('hidden-in-render',)},
                                       as_of=DAY, sources={})
    assert leaks.dm == 1


def test_local_missing_paths_never_falls_back_or_writes(tmp_path):
    with pytest.raises(FileNotFoundError) as caught:
        evaluation.run_local(tmp_path, DAY, DAY)
    assert 'knowledge' in str(caught.value) and 'events.jsonl' in str(caught.value)
    assert not list(tmp_path.iterdir())


def local_fixture(root):
    knowledge = root / 'knowledge'
    knowledge.mkdir()
    evaluation.synthetic_fixture(knowledge)
    case, event, history = evaluation.synthetic_events()
    mock = root / 'mock'
    mock.mkdir()
    (mock / 'cases.json').write_text(json.dumps([case.model_dump(mode='json')]), encoding='utf-8')
    for name, events in [('events.jsonl', [event]), ('blocked_dm.jsonl', [history[0]]),
                         ('distractors.jsonl', []), ('checklist.jsonl', [])]:
        (mock / name).write_text('\n'.join(e.model_dump_json() for e in events), encoding='utf-8')
    (mock / 'labels.jsonl').write_text('DO_NOT_OPEN', encoding='utf-8')
    return root


def test_local_full_day_loop_and_no_label_reads(tmp_path, monkeypatch):
    root = local_fixture(tmp_path)
    original = builtins.open
    original_io = __import__('io').open

    def guarded(opener):
        def open_(file, *args, **kwargs):
            assert 'labels.jsonl' not in str(file) and 'ground_truth' not in str(file)
            return opener(file, *args, **kwargs)
        return open_

    monkeypatch.setattr(builtins, 'open', guarded(original))
    monkeypatch.setattr(__import__('io'), 'open', guarded(original_io))
    report = evaluation.run_local(root, DAY, date(2026, 11, 20), allow_replay=True)
    assert report.days == 2 and report.query_count == 2
    assert report.recall_status == 'N/A' and not report.queries
    assert report.leaks.total == 0 and report.leaks.denominators['dm'] == 2
    assert report.leaks.denominators['other_case'] == 2
    assert report.context.contexts == 2
    assert report.context.groundedness == 1.0
    assert any('개발용' in note for note in report.notes)


def test_report_no_body_and_separate_mode_paths(tmp_path):
    report = evaluation.run_synthetic(tmp_path / 'fixture')
    out = tmp_path / 'out'
    evaluation.write_report(report, out)
    evaluation.write_report(report.model_copy(update={'mode': 'local'}), out)
    for mode in evaluation.MODES:
        path = out / mode
        raw = (path / 'report.json').read_text(encoding='utf-8')
        assert 'SYNTHETIC_BODY_SENTINEL' not in raw
        assert '가상하나' not in raw and 'quote' not in json.loads(raw)
        assert (path / 'report.md').exists()
        assert json.loads(raw)['mode'] == mode


def test_cli_requires_mode_and_local_only_dates():
    with pytest.raises(SystemExit):
        evaluation.main([])
    with pytest.raises(SystemExit):
        evaluation.main(['--mode', 'synthetic', '--from', DAY.isoformat()])


def test_no_runtime_or_network_imports():
    tree = ast.parse(Path(evaluation.__file__).read_text(encoding='utf-8'))
    imports = [node.module or '' for node in ast.walk(tree) if isinstance(node, ast.ImportFrom)]
    imports += [alias.name for node in ast.walk(tree) if isinstance(node, ast.Import) for alias in node.names]
    assert not any(any(part in name.split('.') for part in (
        'anthropic', 'pipeline', 'judge', 'requests', 'httpx', 'socket', 'urllib',
    )) for name in imports)


def test_version_refs_are_matched_as_whole_refs(tmp_path):
    kb, queries, _ = evaluation.synthetic_fixture(tmp_path)
    case, event, _ = evaluation.synthetic_events()
    bundle = evaluation.make_context(kb, queries[-1].query, case, event, [])
    leak, stats = evaluation.audit_context(bundle, injected_refs={}, as_of=DAY,
                                          sources=evaluation.source_map(kb, [event]))
    assert leak.invalid_version == 0
    assert stats.groundedness == 1.0


def test_labels_are_read_only_after_all_context_calls(tmp_path, monkeypatch):
    real_fixture = evaluation.synthetic_fixture
    real_build = evaluation.build_context
    scored = False
    contexts = 0

    class Labels(dict):
        def __getitem__(self, key):
            nonlocal scored
            assert contexts >= 6
            scored = True
            return super().__getitem__(key)

    def fixture(root):
        kb, queries, labels = real_fixture(root)
        return kb, queries, Labels(labels)

    def build(**kwargs):
        nonlocal contexts
        assert not scored
        contexts += 1
        assert 'labels' not in kwargs
        return real_build(**kwargs)

    monkeypatch.setattr(evaluation, 'synthetic_fixture', fixture)
    monkeypatch.setattr(evaluation, 'build_context', build)
    evaluation.run_synthetic(tmp_path)
    assert scored and contexts >= 6


def test_cli_leak_exit_and_missing_paths(tmp_path, monkeypatch, capsys):
    report = evaluation.run_synthetic(tmp_path / 'fixture')
    leak = evaluation.LeakCounts(dm=1, failure_refs=('fake-dm-ref',))
    monkeypatch.setattr(evaluation, 'run_synthetic', lambda _: report.model_copy(update={'leaks': leak}))
    monkeypatch.setattr(evaluation, 'OUT_ROOT', tmp_path / 'out')
    assert evaluation.main(['--mode', 'synthetic']) == 1
    monkeypatch.setattr(evaluation, 'ROOT', tmp_path)
    monkeypatch.chdir(tmp_path)
    assert evaluation.main(['--mode', 'local']) == 1
    output = capsys.readouterr().out
    assert 'data/mock/events.jsonl' in output
    assert str(tmp_path) not in output
    assert '\\' not in output


def test_frozen_reports_and_budget_drop_ratio(tmp_path):
    from pydantic import ValidationError

    report = evaluation.run_synthetic(tmp_path)
    with pytest.raises(ValidationError):
        report.mode = 'local'
    with pytest.raises(ValidationError):
        report.leaks.dm = 1
    assert 0 < report.compression_context.budget_drop_ratio <= 1
    assert report.compression_context.budget_drop_ratio == (
        report.compression_context.budget_dropped_refs / report.compression_context.eligible_refs)


def test_synthetic_reports_the_actual_compression_budget(tmp_path):
    report = evaluation.run_synthetic(tmp_path)
    assert report.compression_budget.history == 0
    assert report.compression_context.slots['S4'].maximum <= report.compression_budget.history
    assert report.budget == ContextBudget()
    assert report.context.slots['S4'].maximum > 0


@pytest.mark.parametrize('category', ['dm', 'future', 'other_case'])
def test_r1_synthetic_detects_disabled_history_filter(tmp_path, monkeypatch, category):
    import recon.context as context

    select = context._select_history
    target = {'dm': 'synthetic-dm', 'future': 'synthetic-future',
              'other_case': 'synthetic-other'}[category]

    def unfiltered(history, event, cases):
        rows, dropped = select(history, event, cases)
        for prior in history:
            if prior.ref == target:
                rows.append({'ref': prior.ref, 'quote': prior.text or '',
                             'ts': prior.ts.isoformat(), 'channel': prior.channel, 'kind': prior.kind})
        return rows, tuple(ref for ref in dropped if ref != target)

    monkeypatch.setattr(context, '_select_history', unfiltered)
    report = evaluation.run_synthetic(tmp_path)
    assert getattr(report.leaks, category) >= 1
    assert target in report.failure_refs


def test_r1_leak_and_compression_measurements_are_separate(tmp_path):
    report = evaluation.run_synthetic(tmp_path)
    assert report.budget == ContextBudget()
    assert report.context.slots['S4'].maximum > 0
    assert report.compression_budget.history == 0
    assert report.compression_context.slots['S4'].maximum == 0
    assert report.compression_context.budget_dropped_refs > 0
    assert any('누출' in note and '압축' in note for note in report.notes)


def replace_slot(bundle, slot_id, text, refs):
    slot = next(slot for slot in bundle.slots if slot.id == slot_id)
    changed = slot.model_copy(update={'text': text, 'chars': len(text), 'refs': refs})
    return bundle.model_copy(update={
        'slots': tuple(changed if slot.id == slot_id else slot for slot in bundle.slots)})


@pytest.mark.parametrize('category', ['code_only', 'invalid_version', 'future'])
def test_r1_context_leaks_from_sources_without_injection(tmp_path, category):
    kb, queries, _ = evaluation.synthetic_fixture(tmp_path)
    case, event, history = evaluation.synthetic_events()
    bundle = evaluation.make_context(kb, queries[0].query, case, event, [])
    if category == 'future':
        source = history[2]
        ref, body, slot_id = source.ref, source.text, 'S4'
    else:
        source = next(doc for doc in kb.docs if (
            doc.access_scope == 'code_only' if category == 'code_only' else doc.version == 'v3'))
        ref, body, slot_id = f'kms:{source.id}@{source.version}', source.body, 'S3'
    bundle = replace_slot(bundle, slot_id, json.dumps([{'ref': ref, 'quote': body}]), (ref,))
    leak, _ = evaluation.audit_context(bundle, injected_refs={}, as_of=DAY,
                                       sources=evaluation.source_map(kb, [event, *history]))
    assert getattr(leak, category) == 1
    assert leak.denominators[category] > 0 and ref in leak.failure_refs


@pytest.mark.parametrize('text', ['plain text', '{}', '[', '[42]', '[{"ref":"bad-ref"}]'])
def test_r1_malformed_quote_slots_fail_closed(tmp_path, text):
    kb, queries, _ = evaluation.synthetic_fixture(tmp_path)
    case, event, _ = evaluation.synthetic_events()
    bundle = evaluation.make_context(kb, queries[0].query, case, event, [])
    bundle = replace_slot(bundle, 'S4', text, ('bad-ref',))
    _, stats = evaluation.audit_context(bundle, injected_refs={}, as_of=DAY,
                                        sources=evaluation.source_map(kb, [event]))
    assert 'bad-ref' in stats.ungrounded_refs
    assert stats.groundedness < 1


def test_r1_empty_quotes_are_excluded_from_denominator(tmp_path):
    kb, queries, _ = evaluation.synthetic_fixture(tmp_path)
    case, event, _ = evaluation.synthetic_events()
    bundle = evaluation.make_context(kb, queries[0].query, case, event, [])
    ref = 'kms:alpha@v1'
    bundle = replace_slot(bundle, 'S3', json.dumps([{'ref': ref, 'quote': ''}]), (ref,))
    _, stats = evaluation.audit_context(bundle, injected_refs={}, as_of=DAY,
                                        sources=evaluation.source_map(kb, [event]))
    assert stats.quotes == stats.grounded_quotes == 0
    assert stats.groundedness is None and not stats.ungrounded_refs


def test_r1_query_results_record_actual_call_parameters(tmp_path, monkeypatch):
    from dataclasses import replace

    kb, queries, labels = evaluation.synthetic_fixture(tmp_path)
    query = replace(queries[0], purpose='code', top_k=1)
    calls = []
    retrieve = evaluation.retrieve

    def spy(*args, **kwargs):
        calls.append((kwargs['purpose'], kwargs['top_k']))
        return retrieve(*args, **kwargs)

    monkeypatch.setattr(evaluation, 'retrieve', spy)
    runs = evaluation.run_queries(kb, [query])
    result = evaluation.score_recall(runs, labels)[0]
    assert calls == [('code', 1)]
    assert (result.purpose, result.top_k) == calls[0]


def test_r1_context_audit_helpers_have_bounded_size():
    tree = ast.parse(Path(evaluation.__file__).read_text(encoding='utf-8'))
    functions = {node.name: node for node in tree.body if isinstance(node, ast.FunctionDef)}
    for name in ('audit_context', 'context_forbidden_refs', 'context_leaks',
                 'context_grounding', 'context_size_stats'):
        node = functions[name]
        assert node.end_lineno - node.lineno + 1 <= 50


def test_r77_cli_paths_are_relative_to_repository(tmp_path, monkeypatch):
    root = Path(evaluation.__file__).resolve().parents[1]
    report = evaluation.run_synthetic(tmp_path / 'fixture')
    calls = []
    writes = []
    monkeypatch.setattr(evaluation, 'run_local', lambda *args, **kwargs: calls.append(args) or report)
    monkeypatch.setattr(evaluation, 'write_report', lambda *args: writes.append(args))
    monkeypatch.chdir(tmp_path)

    assert evaluation.main(['--mode', 'local']) == 0
    assert evaluation.ROOT == root
    assert calls == [(root / 'data', evaluation.START, evaluation.END)]
    assert writes == [(report, root / 'out/eval/retrieval')]


@pytest.mark.parametrize('count', [0, 1])
def test_r77_zero_opportunities_display_na_without_changing_json(
        tmp_path, monkeypatch, capsys, count):
    report = evaluation.run_synthetic(tmp_path / 'fixture')
    denominators = dict.fromkeys(evaluation.LEAK_TYPES, 0)
    denominators['dm'] = 2
    leaks = evaluation.LeakCounts(dm=count, denominators=denominators)
    report = report.model_copy(update={'leaks': leaks})
    monkeypatch.setattr(evaluation, 'run_synthetic', lambda _: report)
    out = tmp_path / 'out'
    monkeypatch.setattr(evaluation, 'OUT_ROOT', out)

    assert evaluation.main(['--mode', 'synthetic']) == int(count > 0)
    console = capsys.readouterr().out
    markdown = (out / 'synthetic/report.md').read_text(encoding='utf-8')
    raw = json.loads((out / 'synthetic/report.json').read_text(encoding='utf-8'))
    for category in evaluation.LEAK_TYPES:
        if category == 'dm':
            assert f'dm={count} (분모=2)' in console
            assert f'| dm | {count} | 2 |' in markdown
        else:
            assert f'{category}=N/A (기회 없음)' in console
            assert f'| {category} | N/A (기회 없음) | 0 |' in markdown
        assert raw['leaks'][category] == getattr(leaks, category)
    assert raw['leaks']['denominators'] == denominators


# E4-07 P1: 기존 테스트를 유지하고 문단 검색 검증을 추가한다.
def paragraph_fixture(root):
    return evaluation.synthetic_paragraph_fixture(root)


def test_p1_paragraph_refs_resolve_document_and_ground_quotes(tmp_path):
    kb, source, _ = paragraph_fixture(tmp_path)
    results = evaluation.related_paragraphs(kb, source, as_of=DAY, observed_as_of=synthetic_cutoff(DAY))
    candidates = tuple(c for row in results for c in row.candidates)
    assert candidates
    assert evaluation.doc_key(candidates[0].ref) == candidates[0].ref.split('#')[0]
    assert evaluation.audit_candidates(candidates, kb, DAY).total == 0
    stats = evaluation.audit_paragraphs(results, kb, source, DAY)
    assert stats.sources == stats.calls == 1
    assert stats.candidates == len(candidates)
    assert stats.quotes == len(results) + len(candidates)
    assert stats.groundedness == 1 and stats.self_inclusions == 0


@pytest.mark.parametrize('kind', ['code_only', 'invalid_version', 'answer_marker',
                                  'self', 'quote', 'long_quote', 'source_quote', 'anchor'])
def test_p1_injected_paragraph_failures_are_detected(tmp_path, kind):
    kb, source, _ = paragraph_fixture(tmp_path)
    rows = evaluation.related_paragraphs(kb, source, as_of=DAY, observed_as_of=synthetic_cutoff(DAY))
    row = rows[0]
    candidate = row.candidates[0]
    if kind in ('code_only', 'invalid_version', 'answer_marker'):
        doc = next(d for d in kb.docs if (
            d.access_scope == 'code_only' if kind == 'code_only' else
            not evaluation.effective(d, DAY) if kind == 'invalid_version' else
            evaluation.answer_marker(d.id, d.source)))
        candidate = candidate.model_copy(update={
            'ref': f'kms:{doc.id}@{doc.version}#p1', 'source': doc.source})
    elif kind == 'self':
        candidate = candidate.model_copy(update={'ref': row.source_ref, 'doc_id': source.id})
    elif kind == 'source_quote':
        row = row.model_copy(update={'source_quote': 'INVENTED'})
    else:
        candidate = candidate.model_copy(update={
            'ref': candidate.ref + '-absent'} if kind == 'anchor' else
            {'quote': 'x' * 61 if kind == 'long_quote' else 'INVENTED'})
    row = row.model_copy(update={'candidates': (candidate,)})
    stats = evaluation.audit_paragraphs((row,), kb, source, DAY)
    if kind in evaluation.LEAK_TYPES:
        assert getattr(stats.leaks, kind) == 1
        assert stats.leaks.denominators[kind] > 0
    elif kind == 'self':
        assert stats.self_inclusions == 1 and stats.self_denominator == 1
    else:
        assert stats.ungrounded_refs and stats.groundedness < 1


def test_p1_blocks_and_unblocked_probes(tmp_path, monkeypatch):
    kb, _, _ = paragraph_fixture(tmp_path)
    leak, blocked = evaluation.probe_paragraph_blocks(kb, DAY)
    assert leak.total == 0
    assert blocked == {'code_only': 1, 'future': 1, 'answer_marker': 1, 'dm': 1}
    assert all(leak.denominators[key] == 1 for key in blocked)
    monkeypatch.setattr(evaluation, 'related_paragraphs', lambda *a, **k: (object(),))
    leak, blocked = evaluation.probe_paragraph_blocks(kb, DAY)
    assert leak.total == 4 and not any(blocked.values())


def test_p1_recall_and_labels_after_all_searches(tmp_path, monkeypatch):
    fixture = evaluation.synthetic_paragraph_fixture
    search = evaluation.related_paragraphs
    calls = 0
    scored = False

    class Labels(dict):
        def __getitem__(self, key):
            nonlocal scored
            assert calls >= 5  # 일반 검색 + 차단 probe 4회
            scored = True
            return super().__getitem__(key)

    def wrapped(root):
        kb, source, labels = fixture(root)
        return kb, source, Labels(labels)

    def spy(*args, **kwargs):
        nonlocal calls
        assert not scored and 'labels' not in kwargs
        calls += 1
        return search(*args, **kwargs)

    monkeypatch.setattr(evaluation, 'synthetic_paragraph_fixture', wrapped)
    monkeypatch.setattr(evaluation, 'related_paragraphs', spy)
    stats = evaluation.run_synthetic(tmp_path).paragraphs
    assert scored and stats.leaks.total == 0 and stats.groundedness == 1
    by_id = {q.query_id: q for q in stats.queries}
    assert by_id['kms:change@v1#p1'].recall_at_k == {1: 0.5, 3: 1.0, 5: 1.0}
    assert by_id['kms:change@v1#p2'].missed_at_k[5] == ('kms:alpha@v1#p2',)
    assert all(q.purpose == 'llm' and q.top_k == 5 for q in stats.queries)


def test_p1_local_daily_sources_and_no_labels(tmp_path, monkeypatch):
    root = local_fixture(tmp_path)
    search = evaluation.related_paragraphs
    calls = []

    def spy(kb, source, **kwargs):
        calls.append((source.id, kwargs['as_of']))
        assert kwargs['purpose'] == 'llm' and kwargs['top_k'] == 5
        return search(kb, source, **kwargs)

    monkeypatch.setattr(evaluation, 'related_paragraphs', spy)
    stats = evaluation.run_local(root, DAY, date(2026, 11, 20), allow_replay=True).paragraphs
    end = date(2026, 11, 20)
    assert calls == ([(name, day) for day in (DAY, end)
                      for name in ('alpha', 'beta', 'private')]
                     + [('synthetic-probe', end)] * 4)
    assert len(calls) == 10
    assert stats.sources == stats.calls == 6 and stats.candidates > 0
    expected_blocks = {'code_only': 3, 'future': 1, 'answer_marker': 1, 'dm': 1}
    assert stats.blocked == stats.block_denominators == expected_blocks
    assert stats.leaks.total == stats.self_inclusions == 0
    assert stats.groundedness == 1 and stats.recall_status == 'N/A' and not stats.queries


@pytest.mark.parametrize('failure', ['leaks', 'self_inclusions', 'ungrounded_refs'])
def test_p1_report_and_cli_failures(tmp_path, monkeypatch, failure):
    report = evaluation.run_synthetic(tmp_path / 'fixture')
    value = (evaluation.LeakCounts(code_only=1) if failure == 'leaks' else
             1 if failure == 'self_inclusions' else ('kms:fake@v1#p1',))
    report = report.model_copy(update={
        'paragraphs': report.paragraphs.model_copy(update={failure: value})})
    monkeypatch.setattr(evaluation, 'run_synthetic', lambda _: report)
    monkeypatch.setattr(evaluation, 'OUT_ROOT', tmp_path / 'out')
    assert evaluation.main(['--mode', 'synthetic']) == 1
    for suffix in ('json', 'md'):
        raw = (tmp_path / f'out/synthetic/report.{suffix}').read_text(encoding='utf-8')
        assert 'paragraphs' in raw and 'PARAGRAPH_BODY_SENTINEL' not in raw
        assert 'source_quote' not in raw and 'keywords' not in raw


def test_p1_resume_fixture_has_real_marker(tmp_path):
    kb, source, _ = paragraph_fixture(tmp_path)
    marked = next(d for d in kb.docs if evaluation.answer_marker(d.id, d.source))
    assert 'labels.jsonl' in marked.source
    results = evaluation.related_paragraphs(kb, source, as_of=DAY, observed_as_of=synthetic_cutoff(DAY))
    assert all(evaluation.doc_key(c.ref) != f'kms:{marked.id}@{marked.version}'
               for row in results for c in row.candidates)
    assert evaluation.audit_paragraphs(results, kb, source, DAY).leaks.total == 0


@pytest.mark.parametrize('category', ['code_only', 'answer_marker'])
@pytest.mark.parametrize('unblocked', [False, True])
def test_p1_resume_local_source_blocks(tmp_path, monkeypatch, category, unblocked):
    root = local_fixture(tmp_path)
    kb, _, _ = paragraph_fixture(tmp_path)
    source = next(d for d in kb.docs if (d.access_scope == 'code_only'
                  if category == 'code_only' else evaluation.answer_marker(d.id, d.source)))
    # 문서 검색·컨텍스트 대신 문단 일별 루프만 실행하는 합성 collector.
    class EmptyCollector(SuccessfulCollection):
        def __init__(self, root):
            pass

        def cases(self, cutoff):
            return []

    monkeypatch.setattr(evaluation, 'load_knowledge', lambda _, *, allow_replay: KnowledgeBase((source,), allow_replay=allow_replay))
    monkeypatch.setattr(evaluation, 'MockCollector', EmptyCollector)
    if unblocked:
        search = evaluation.related_paragraphs
        monkeypatch.setattr(evaluation, 'related_paragraphs',
                            lambda kb, doc, **kw: () if doc.id == source.id else search(kb, doc, **kw))
    stats = evaluation.run_local(root, DAY, DAY, allow_replay=True).paragraphs
    assert stats.sources == stats.calls == 1
    assert stats.blocked[category] == (0 if unblocked else 1) + 1  # 원본 + probe
    assert getattr(stats.leaks, category) == (1 if unblocked else 0)
    assert stats.leaks.denominators[category] == 2
    assert stats.candidates == stats.quotes == 0
    assert stats.groundedness is None


def test_p1_resume_local_probe_failures_are_counted(tmp_path, monkeypatch):
    root = local_fixture(tmp_path)
    search = evaluation.related_paragraphs

    def unblocked(kb, source, **kwargs):
        if source.id == 'synthetic-probe':
            return (object(),)
        return search(kb, source, **kwargs)

    monkeypatch.setattr(evaluation, 'related_paragraphs', unblocked)
    stats = evaluation.run_local(root, DAY, DAY, allow_replay=True).paragraphs
    assert stats.leaks.total == 4
    assert stats.blocked['code_only'] == 1  # 일별 실제 차단만 남는다.
    assert stats.blocked['dm'] == stats.blocked['future'] == stats.blocked['answer_marker'] == 0


def test_p1_resume_paragraph_table_and_na(tmp_path, monkeypatch, capsys):
    report = evaluation.run_synthetic(tmp_path / 'fixture')
    empty = evaluation.ParagraphStats()
    report = report.model_copy(update={'paragraphs': empty})
    monkeypatch.setattr(evaluation, 'run_synthetic', lambda _: report)
    monkeypatch.setattr(evaluation, 'OUT_ROOT', tmp_path / 'out')
    assert evaluation.main(['--mode', 'synthetic']) == 0
    console = capsys.readouterr().out
    raw = json.loads((tmp_path / 'out/synthetic/report.json').read_text(encoding='utf-8'))
    md = (tmp_path / 'out/synthetic/report.md').read_text(encoding='utf-8')
    assert '## 문단 검증' in md and '| 문단 누출 지표 | 건수 | 분모 |' in md
    for category in evaluation.LEAK_TYPES:
        assert f'paragraphs.{category}=N/A (기회 없음) (분모=0)' in console
        assert raw['paragraphs']['leaks'][category] == 0
    assert '| 원본 자기 포함 | N/A (기회 없음) | 0 |' in md
    assert '| 인용 근거성 | N/A (기회 없음) | 0 |' in md
    assert 'Recall@K: N/A' in md and '차단' in md


def test_p1_resume_paragraph_table_recall_and_blocks(tmp_path):
    report = evaluation.run_synthetic(tmp_path / 'fixture')
    evaluation.write_report(report, tmp_path / 'out')
    md = (tmp_path / 'out/synthetic/report.md').read_text(encoding='utf-8')
    assert '| 원본 수 | 1 |' in md and '| 호출 수 | 1 |' in md
    assert '| 후보 수 | 2 |' in md
    assert '| code_only | 1 | 1 |' in md  # 차단 / 차단 검증 기회
    assert '| 질의 ref | Recall@1 | Recall@3 | Recall@5 |' in md
    assert '| kms:change@v1#p1 | 0.5 | 1.0 | 1.0 |' in md
    assert '| kms:change@v1#p2 | 0.0 | 0.0 | 0.0 |' in md
    assert 'PARAGRAPH_BODY_SENTINEL' not in md


@pytest.mark.parametrize('kind', ['code_only', 'invalid_version', 'self', 'quote'])
def test_p1_resume_local_injected_candidates(tmp_path, monkeypatch, kind):
    root = local_fixture(tmp_path)
    search = evaluation.related_paragraphs

    def injected(kb, source, **kwargs):
        results = search(kb, source, **kwargs)
        if source.id != 'alpha':
            return results
        row = results[0]
        candidate = row.candidates[0]
        if kind == 'quote':
            candidate = candidate.model_copy(update={'quote': 'INVENTED'})
        else:
            doc = (source if kind == 'self' else next(d for d in kb.docs if (
                d.access_scope == 'code_only' if kind == 'code_only' else
                not evaluation.effective(d, DAY))))
            candidate = candidate.model_copy(update={'ref': f'kms:{doc.id}@{doc.version}#p1'})
        return (row.model_copy(update={'candidates': (candidate,)}),)

    monkeypatch.setattr(evaluation, 'related_paragraphs', injected)
    stats = evaluation.run_local(root, DAY, DAY, allow_replay=True).paragraphs
    if kind in evaluation.LEAK_TYPES:
        assert getattr(stats.leaks, kind) == 1
    elif kind == 'self':
        assert stats.self_inclusions == 1
    else:
        assert stats.ungrounded_refs and stats.groundedness < 1


def test_p1_resume_zero_block_opportunities_display_na(tmp_path, monkeypatch, capsys):
    report = evaluation.run_synthetic(tmp_path / 'fixture')
    report = report.model_copy(update={'paragraphs': evaluation.ParagraphStats()})
    monkeypatch.setattr(evaluation, 'run_synthetic', lambda _: report)
    monkeypatch.setattr(evaluation, 'OUT_ROOT', tmp_path / 'out')
    assert evaluation.main(['--mode', 'synthetic']) == 0
    md = (tmp_path / 'out/synthetic/report.md').read_text(encoding='utf-8')
    console = capsys.readouterr().out
    for category in ('code_only', 'future', 'answer_marker', 'dm'):
        assert f'| {category} | N/A (기회 없음) | 0 |' in md
        assert f'paragraphs.blocked.{category}=N/A (기회 없음) (분모=0)' in console


def test_pr1_normal_source_body_with_labels_is_not_a_leak(tmp_path):
    kb, source, _ = paragraph_fixture(tmp_path)
    source = source.model_copy(update={'body': 'orchid labels are descriptive words'})
    stats = evaluation.audit_paragraph_source(kb, source, DAY)
    assert stats.leaks.total == 0
    assert not stats.blocked and not stats.block_denominators
    assert stats.candidates > 0 and stats.groundedness == 1


def test_pr1_local_paragraph_cache_is_reused_and_scoped_to_run(tmp_path, monkeypatch):
    root = local_fixture(tmp_path)
    split, redact = evaluation.split_paragraphs, evaluation.redact
    splits, redactions = [], []

    class EmptyCollector(SuccessfulCollection):
        def __init__(self, root):
            pass

        def cases(self, cutoff):
            return []

    def split_spy(doc):
        splits.append((doc.id, doc.version))
        return split(doc)

    def redact_spy(text):
        redactions.append(text)
        return redact(text)

    monkeypatch.setattr(evaluation, 'split_paragraphs', split_spy)
    monkeypatch.setattr(evaluation, 'redact', redact_spy)
    monkeypatch.setattr(evaluation, 'MockCollector', EmptyCollector)
    reports = []
    for _ in range(2):
        splits.clear()
        redactions.clear()
        reports.append(evaluation.run_local(root, DAY, date(2026, 11, 20), allow_replay=True).paragraphs)
        kb = evaluation.load_knowledge(root / 'knowledge', allow_replay=True)
        assert sorted(splits) == sorted((doc.id, doc.version) for doc in kb.docs)
        assert len(redactions) == sum(len(split(doc)) for doc in kb.docs)
    assert reports[0] == reports[1]
    assert reports[0].groundedness == 1 and reports[0].leaks.total == 0


def test_pr1_paragraph_cache_keeps_versions_and_external_source(tmp_path):
    kb, source, _ = paragraph_fixture(tmp_path)
    older = source.model_copy(update={'version': 'v0', 'body': 'older paragraph'})
    # 원본이 KB 밖에 있어도 인용 검증용 텍스트를 캐시한다.
    kb = KnowledgeBase((older,))
    cache = {}
    texts = evaluation.paragraph_texts(kb, source, cache=cache)
    assert texts['kms:change@v0#p1'] == 'older paragraph'
    assert texts['kms:change@v1#p1'] == 'orchid'
    assert set(cache) == {'change@v0', 'change@v1'}


def test_r88_text_io_uses_explicit_utf8():
    for path in (Path(__file__), Path(evaluation.__file__)):
        tree = ast.parse(path.read_text(encoding='utf-8'))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in ('read_text', 'write_text'):
                    assert any(keyword.arg == 'encoding' and
                               isinstance(keyword.value, ast.Constant) and
                               keyword.value.value == 'utf-8'
                               for keyword in node.keywords), (path.name, node.lineno)


def test_r88_source_body_answer_marker_is_counted_as_blocked(tmp_path):
    kb, source, _ = paragraph_fixture(tmp_path)
    source = source.model_copy(update={'body': 'orchid data/mock/labels.jsonl'})
    stats = evaluation.audit_paragraph_source(kb, source, DAY)
    assert stats.blocked == {'answer_marker': 1}
    assert stats.block_denominators == {'answer_marker': 1}
    assert stats.leaks.denominators['answer_marker'] == 1
    assert stats.leaks.total == 0
    assert not evaluation.paragraph_failed(stats)


def test_r88_labels_guide_source_is_not_an_answer_marker(tmp_path):
    kb, source, _ = paragraph_fixture(tmp_path)
    source = source.model_copy(update={'source': 'hr/labels-guide'})
    stats = evaluation.audit_paragraph_source(kb, source, DAY)
    assert stats.leaks.total == 0
    assert not stats.blocked
    assert not evaluation.paragraph_failed(stats)


@pytest.mark.parametrize('field,value,expected', [
    ('body', 'orchid data/mock/labels.jsonl', 1),
    ('path', Path('synthetic/ground_truth/answers.md'), 1),
    ('source', r'synthetic\ground_truth\answers.md', 1),
    ('source', 'hr/labels-guide', 0),
])
def test_r88_candidate_document_markers_and_denominators(tmp_path, field, value, expected):
    kb, source, _ = paragraph_fixture(tmp_path)
    candidate = evaluation.related_paragraphs(kb, source, as_of=DAY, observed_as_of=synthetic_cutoff(DAY))[0].candidates[0]
    doc = next(doc for doc in kb.docs if doc.id == candidate.doc_id)
    marked = doc.model_copy(update={field: value})
    kb = KnowledgeBase((marked,))
    if field == 'source':
        candidate = candidate.model_copy(update={'source': value})
    leaks = evaluation.audit_candidates((candidate,), kb, DAY)
    assert leaks.answer_marker == expected
    assert leaks.denominators['answer_marker'] == expected


@pytest.mark.parametrize('field', ['ref', 'source'])
def test_r88_candidate_string_markers_without_document(tmp_path, field):
    kb, source, _ = paragraph_fixture(tmp_path)
    candidate = evaluation.related_paragraphs(kb, source, as_of=DAY, observed_as_of=synthetic_cutoff(DAY))[0].candidates[0]
    candidate = candidate.model_copy(update={field: r'synthetic\ground_truth\answers.md'})
    assert evaluation.audit_candidates((candidate,), KnowledgeBase(()), DAY).answer_marker == 1
