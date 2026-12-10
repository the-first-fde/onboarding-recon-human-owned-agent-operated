"""E8-26 guarantees, using synthetic knowledge and local files only."""
import json
import subprocess
from datetime import date, datetime
from pathlib import Path

import pytest
import yaml

from eval import kms_rag_baseline as b
from recon import notion_normalize
from recon.knowledge import KnowledgeBase, KnowledgeDoc


pytestmark = pytest.mark.usefixtures("no_external_network")


@pytest.fixture
def out(tmp_path, monkeypatch):
    from eval import equivalence as eq
    roots = eq._checkout_roots()
    monkeypatch.setattr(eq, "_checkout_roots", lambda: (*roots, tmp_path))
    root = tmp_path / "out"
    root.mkdir()
    monkeypatch.setattr(notion_normalize, "OUT_ROOT", root)
    return root


def doc(**changes):
    values = dict(observed_at="2000-01-01T00:00:00+09:00", observed_precision="second",
                  observed_basis="declared synthetic capture", observed_kind="observed", id="onboarding-checklist", kind="template", title="Synthetic",
                  source="notion:onboarding-checklist", version="v3.2",
                  effective_from=date(2026, 11, 19), item_ids=("ON-30", "ON-32"),
                  access_scope="llm_allowed", path=Path("synthetic.md"),
                  body="## Setup\n\n| ID | Task | Owner |\n| --- | --- | --- |\n| ON-30 | 보안 AI | HR |\n| ON-32 | 가이드 | HR |\n")
    return KnowledgeDoc(**(values | changes))


def kb(*docs):
    return KnowledgeBase(tuple(docs))


def pair(a, other=None):
    return b.compare_kms(kb(a), kb(other or a), doc_ids={a.id})


def test_build_comment_only_first_line():
    assert b.strip_build_comment("<!-- build_knowledge.py generated -->\nbody") == "body"
    assert b.strip_build_comment("<!-- build_knowledge.py: synthetic -->\nbody") == "body"
    for body in ("<!-- other -->\nbody", "\n<!-- build_knowledge.py generated -->", "<!-- build_knowledge.py broken"):
        assert b.strip_build_comment(body) == body


def test_allowed_metadata_and_observed_end_are_separate():
    a = doc()
    n = a.model_copy(update={"title": "Different title", "path": Path("elsewhere.md"),
                             "effective_to": date(2027, 1, 1)})
    result = pair(a, n)
    assert result["status"] == "equal"
    assert result["documents"][0]["observed_derived"]["effective_to"] == [None, "2027-01-01"]
    assert result["documents"][0]["source_traceable"] == [True, True]


def test_every_cell_metadata_and_section_difference_reported_without_text():
    a = doc()
    n = a.model_copy(update={"access_scope": "code_only", "effective_from": date(2026, 11, 20),
                             "body": a.body.replace("Setup", "OTHER_SENTINEL").replace("보안 AI", "SECRET_SENTINEL").replace("가이드", "MUTATED")})
    result = pair(a, n)
    paths = result["documents"][0]["differences"]
    assert result["status"] == "different"
    assert any("access_scope" in p for p in paths)
    assert any("effective_from" in p for p in paths)
    assert any("ON-30" in p and "Task" in p for p in paths)
    assert any("ON-32" in p for p in paths)
    assert any("sections" in p for p in paths)
    assert "SECRET_SENTINEL" not in json.dumps(result)
    assert "OTHER_SENTINEL" not in json.dumps(result)


def test_table_column_order_does_not_change_cells():
    a = doc()
    n = doc(body=a.body.replace("ID | Task | Owner", "ID | Owner | Task").replace("ON-30 | 보안 AI | HR", "ON-30 | HR | 보안 AI").replace("ON-32 | 가이드 | HR", "ON-32 | HR | 가이드"))
    assert b.doc_view(a)["rows"] == b.doc_view(n)["rows"]
    paths = pair(a, n)["documents"][0]["differences"]
    assert paths and all("column_order" in p for p in paths)


def test_missing_and_untraceable_sources_fail():
    assert b.compare_kms(kb(doc()), kb(), doc_ids={doc().id})["status"] == "different"
    assert pair(doc(source="notion:wrong"))["status"] == "different"


def test_r2_document_only_does_not_call_paragraph_search(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("R2 must not call paragraph retrieval")
    monkeypatch.setattr(b, "retrieve_paragraphs", forbidden)
    docs = kb(doc(version="v3", effective_from=date(2026, 8, 10), effective_to=date(2026, 9, 3)),
              doc(version="v3.1", effective_from=date(2026, 9, 3), effective_to=date(2026, 11, 19)), doc())
    result = b.run_scenario(docs, b.SCENARIOS[1])
    assert [c.version for c in result.documents] == ["v3.1"]
    assert result.paragraphs is None
    assert b.search_view(result)["paragraph_status"] == "N/A"
    assert b.boundary_audit([result], docs, {doc().id})["total"] == 0


def test_search_errors_propagate(monkeypatch):
    def broken(*args, **kwargs):
        raise ValueError("intentional")
    monkeypatch.setattr(b, "retrieve_paragraphs", broken)
    with pytest.raises(ValueError, match="intentional"):
        b.run_scenario(kb(doc()), b.SCENARIOS[0])


def test_recall_ranks_rows_and_no_answer_denominator():
    results = [b.run_scenario(kb(doc()), s) for s in (b.SCENARIOS[0], b.SCENARIOS[2])]
    labels = {"R1": {"docs": ["onboarding-checklist@v3.2"], "rows": ["ON-30", "ON-32"]}, "R4": None}
    table = b.score(results, labels)
    assert table["document_denominator"] == 1
    assert table["row_denominator"] == 2
    assert table["queries"]["R1"]["documents"]["recall"][1] == 1
    assert table["queries"]["R1"]["rows"]["recall"][1] == .5
    assert table["queries"]["R1"]["rows"]["ranks"] == {"ON-30": 1, "ON-32": 2}
    assert table["queries"]["R4"]["recall"] is None
    assert table["queries"]["R4"]["returned"] == 0


def test_boundary_audit_uses_reference_not_candidate_dates():
    run = b.run_scenario(kb(doc()), b.SCENARIOS[0])
    reference = kb(doc(access_scope="code_only", effective_from=date(2027, 1, 1)))
    audit = b.boundary_audit([run], reference, set())
    assert audit["code_only"] > 0
    assert audit["invalid_version"] > 0
    assert audit["future"] > 0
    assert audit["not_allowlisted"] > 0
    assert audit["total"] > 0


def test_answer_marker_audit():
    run = b.run_scenario(kb(doc(body="labels.jsonl 보안")), b.SCENARIOS[0])
    assert b.boundary_audit([run], kb(doc(body="labels.jsonl 보안")), {doc().id})["answer_marker"] > 0


@pytest.mark.parametrize("a,c,kms,expected", [
    ({"documents": ["a"]}, {"documents": ["b"]}, {"status": "different"}, "normalize"),
    ({"link_loss": False}, {"link_loss": True}, {"status": "equal"}, "link_extract"),
    ({"documents": ["a"]}, {"documents": ["b"]}, {"status": "equal"}, "filter"),
    ({"documents": ["a", "b"]}, {"documents": ["b", "a"]}, {"status": "equal"}, "rank"),
    ({"documents": ["a"], "paragraphs": ["p1"]}, {"documents": ["a"], "paragraphs": ["p2"]}, {"status": "equal"}, "paragraph_split"),
])
def test_difference_stage(a, c, kms, expected):
    assert b.classify_first_difference(a, c, kms) == expected


def test_label_lock_detects_mutation_and_links(out):
    p = out / "labels.json"
    p.write_text('{"scenarios":{}}', encoding="utf-8")
    digest = b.lock_labels(p)
    assert len(digest) == 64
    p.write_text('{"scenarios":{"R4":null}}', encoding="utf-8")
    with pytest.raises(ValueError, match="labels_changed"):
        b.verify_labels(p, digest)


@pytest.mark.parametrize("name", ["CON", "nul.txt", "COM1", "bad."])
def test_reserved_output_rejected(out, name):
    with pytest.raises(ValueError, match="invalid_path"):
        b.write_report(out / name, {})


def test_symlink_rejected(out, symlink_or_skip):
    target = out / "target"
    target.mkdir()
    link = out / "linked"
    symlink_or_skip(link, target, target_is_directory=True)
    with pytest.raises(ValueError, match="invalid_path"):
        b.write_report(link / "report", {})


def test_report_utf8_lf_and_header(out):
    header = b.report_header(knowledge=kb(doc()), labels_hash="a" * 64, observations=[])
    assert set(("main_sha", "branch_sha", "live_sha", "fixture", "observations", "model", "labels_sha256")) <= header.keys()
    assert header["model"] == "none"
    b.write_report(out / "report", {"header": header, "status": "equal"})
    assert b'\r' not in (out / "report/report.md").read_bytes()
    assert json.loads((out / "report/report.json").read_text(encoding="utf-8"))["header"] == header


def inputs(out, tmp_path):
    knowledge = tmp_path / "knowledge"
    knowledge.mkdir()
    d = doc()
    text = "---\n" + yaml.safe_dump(d.model_dump(mode="json", exclude={"body", "path"})) + "---\n" + "<!-- build_knowledge.py generated -->\n" + d.body
    (knowledge / "doc.md").write_text(text, encoding="utf-8")
    labels = out / "labels.json"
    labels.write_text(json.dumps({"scenarios": {"R1": {"docs": ["onboarding-checklist@v3.2"], "rows": ["ON-30", "ON-32"]}, "R2": {"docs": ["onboarding-checklist@v3.1"], "rows": []}, "R4": None}}), encoding="utf-8")
    return knowledge, labels


def test_syn_cli_reports_raw_invalid_and_adjusted_results(out, tmp_path):
    knowledge, labels = inputs(out, tmp_path)
    code = b.main(["--side", "syn", "--knowledge", str(knowledge), "--labels", str(labels), "--out", str(out / "syn")])
    assert code == 1
    report = json.loads((out / "syn/report.json").read_text(encoding="utf-8"))
    assert report["raw_normalization"][0]["status"] == "invalid_knowledge"
    assert report["kms"]["status"] == "equal"
    assert report["boundary"]["N"]["total"] == 0
    assert report["search"]["N"]["R2"]["paragraph_status"] == "N/A"
    assert "보안 AI" not in json.dumps(report, ensure_ascii=False)


@pytest.mark.parametrize("error", [
    FileNotFoundError("git unavailable"),
    OSError("git execution failed"),
    subprocess.CalledProcessError(128, ["git", "rev-parse", "HEAD"]),
])
def test_rv126w2_sha_git_failure_is_unknown(monkeypatch, tmp_path, error):
    def failed_git(*args, **kwargs):
        raise error

    monkeypatch.setattr(b.subprocess, "run", failed_git)
    assert b._sha(tmp_path) == "unknown"


@pytest.mark.parametrize("error", [
    FileNotFoundError("git unavailable"),
    OSError("git execution failed"),
    subprocess.CalledProcessError(128, ["git", "rev-parse", "HEAD"]),
])
@pytest.mark.parametrize("record_live", [False, True])
def test_rv126w2_cli_continues_after_git_failure(
    out, tmp_path, monkeypatch, capsys, error, record_live,
):
    knowledge, labels = inputs(out, tmp_path)

    def failed_git(*args, **kwargs):
        raise error

    monkeypatch.setattr(b.subprocess, "run", failed_git)
    destination = out / "git-failure"
    args = ["--side", "syn", "--knowledge", str(knowledge), "--labels", str(labels),
            "--out", str(destination)]
    if record_live:
        args.extend(["--live-checkout", str(tmp_path)])

    assert b.main(args) == 1
    captured = capsys.readouterr()
    assert "comparison_input_error" not in captured.err
    assert "kms_rag_baseline: different" in captured.out
    report = json.loads((destination / "report.json").read_text(encoding="utf-8"))
    assert report["header"]["branch_sha"] == "unknown"
    assert report["header"]["live_sha"] == ("unknown" if record_live else None)
    assert report["raw_normalization"][0]["status"] == "invalid_knowledge"
    assert report["kms"]["status"] == "equal"
    assert report["comparison_result"] == "different"
    assert report["boundary"]["N"]["total"] == 0


def test_live_single_observation_is_staged_without_mutation(out, tmp_path):
    from datetime import datetime
    from recon.judge import KST
    from recon.notion_normalize import write_snapshot
    knowledge, labels = inputs(out, tmp_path)
    # A real snapshot is one observation folder, not a parent of observations.
    from eval.equivalence import mcp_fixture
    from recon.notion import AllowEntry
    from recon.notion_normalize import NotionFetch, to_knowledge_text
    entry = AllowEntry(doc_id=doc().id, kind="template", page_id="00000000-0000-0000-0000-000000000001")
    normalized = to_knowledge_text(NotionFetch.from_response(mcp_fixture(doc(), entry), doc().id), entry)
    original = write_snapshot({doc().id: normalized}, out / "single", datetime(2026, 11, 23, 9, tzinfo=KST))
    before = {p.name: p.read_bytes() for p in original.iterdir()}
    code = b.main(["--side", "live", "--snapshots", str(original), "--knowledge", str(knowledge), "--labels", str(labels), "--out", str(out / "live")])
    assert code == 0
    report = json.loads((out / "live/report.json").read_text(encoding="utf-8"))
    assert len(report["header"]["observations"]) == 1
    assert "R2" not in report["search"]["N"]
    assert before == {p.name: p.read_bytes() for p in original.iterdir()}


def test_input_failure_exit_two_and_no_sensitive_error(out, capsys):
    assert b.main(["--side", "syn", "--knowledge", str(out / "absent"), "--labels", str(out / "absent.json"), "--out", str(out / "failed")]) == 2
    assert "comparison_input_error" in capsys.readouterr().err


def test_invalid_live_snapshot_reports_invalid_knowledge(out, tmp_path):
    knowledge, labels = inputs(out, tmp_path)
    snapshot = out / "broken"
    snapshot.mkdir()
    (snapshot / "manifest.json").write_text("{}", encoding="utf-8")
    code = b.main(["--side", "live", "--snapshots", str(snapshot), "--knowledge", str(knowledge), "--labels", str(labels), "--out", str(out / "invalid")])
    assert code == 2
    report = json.loads((out / "invalid/report.json").read_text(encoding="utf-8"))
    assert report["invalid_knowledge"][0]["status"] == "invalid_knowledge"
    assert report["search"]["N"] == {}


def test_cli_label_change_is_input_failure(out, tmp_path, monkeypatch):
    knowledge, labels = inputs(out, tmp_path)
    original = b.run_scenario
    def mutation(k, s):
        labels.write_text('{"scenarios":{}}', encoding="utf-8")
        return original(k, s)
    monkeypatch.setattr(b, "run_scenario", mutation)
    assert b.main(["--side", "syn", "--knowledge", str(knowledge), "--labels", str(labels), "--out", str(out / "changed")]) == 2


def test_source_must_resolve_not_just_look_like_a_data_path(out, tmp_path, monkeypatch):
    monkeypatch.setattr(b, 'DATA_ROOT', tmp_path / 'data')
    b.DATA_ROOT.mkdir()
    file = tmp_path / 'doc.md'
    file.write_text('synthetic', encoding='utf-8')
    assert pair(doc(path=file, source='data/missing-e826.md'))['status'] == 'different'


def test_private_link_values_never_enter_comparison_output():
    a = doc()
    secret = 'https://www.notion.so/00000000000000000000000000000002'
    n = doc(body=a.body.replace('보안 AI', secret) + '\n## ' + secret + '\n' + secret)
    report = pair(a, n)
    assert report['status'] == 'different'
    assert secret not in json.dumps(report)


def test_snapshot_variant_reuses_existing_writer_and_preserves_body(out, tmp_path, monkeypatch):
    from eval.equivalence import build_synthetic_snapshots
    from recon.knowledge import load_knowledge
    from recon.notion_live import load_observations
    knowledge, labels = inputs(out, tmp_path)
    file = knowledge / 'doc.md'
    text = file.read_text(encoding='utf-8').replace('2026-11-19', '2026-08-10').replace('<!-- build_knowledge.py generated -->', '<!-- build_knowledge.py generated -->\n<!-- synthetic retained comment -->')
    file.write_text(text, encoding='utf-8')
    original_body = load_knowledge(knowledge).docs[0].body
    calls = []
    def writer(source, destination, schedule, *, via, allow_replay=False):
        calls.append((source, tuple(schedule), via))
        folders = build_synthetic_snapshots(source, destination, schedule, via=via, allow_replay=allow_replay)
        assert load_observations(destination)[-1].docs[0].body == original_body
        return folders
    def forbidden(*args, **kwargs):
        pytest.fail('snapshot variant must skip MCP normalization')
    monkeypatch.setattr(b, 'build_synthetic_snapshots', writer, raising=False)
    monkeypatch.setattr(b, 'to_knowledge_text', forbidden)
    code = b.main(['--side', 'syn', '--via', 'snapshot', '--knowledge', str(knowledge), '--labels', str(labels), '--out', str(out / 'syn-snapshot')])
    assert code == 1  # Existing D-only build-comment exception is unchanged.
    assert calls == [(knowledge, b.SCHEDULE, 'snapshot')]
    report = json.loads((out / 'syn-snapshot/report.json').read_text(encoding='utf-8'))
    assert report['via'] == 'snapshot'
    assert report['normalization'] == 'NOT RUN (snapshot variant)'
    assert report['raw_normalization'] == report['invalid_knowledge'] == []
    assert report['search']['D'] == report['search']['N']
    assert report['boundary']['N']['total'] == 0
    assert report['allowed_diffs']['data_first_line'] == '<!-- build_knowledge.py … -->'
    assert 'synthetic retained comment' not in json.dumps(report)


def test_default_and_explicit_mcp_results_match(out, tmp_path):
    knowledge, labels = inputs(out, tmp_path)
    common = ['--side', 'syn', '--knowledge', str(knowledge), '--labels', str(labels)]
    assert b.main(common + ['--out', str(out / 'default')]) == 1
    assert b.main(common + ['--via', 'mcp', '--out', str(out / 'explicit')]) == 1
    default = json.loads((out / 'default/report.json').read_text(encoding='utf-8'))
    explicit = json.loads((out / 'explicit/report.json').read_text(encoding='utf-8'))
    assert default == explicit
    assert default['via'] == 'mcp'
    assert default['raw_normalization'][0]['status'] == 'invalid_knowledge'


def test_variants_cannot_overwrite_each_others_report(out, tmp_path):
    knowledge, labels = inputs(out, tmp_path)
    common = ['--side', 'syn', '--knowledge', str(knowledge), '--labels', str(labels), '--out', str(out / 'shared')]
    assert b.main(common) == 1
    path = out / 'shared/report.json'
    before = path.read_bytes()
    assert b.main(common + ['--via', 'snapshot']) == 2
    assert path.read_bytes() == before


def test_snapshot_variant_rejected_for_live(out):
    with pytest.raises(SystemExit) as error:
        b.main(['--side', 'live', '--via', 'snapshot', '--knowledge', str(out), '--labels', str(out / 'labels.json'), '--out', str(out / 'live')])
    assert error.value.code == 2


def test_duplicate_columns_keep_all_cell_differences():
    a = doc(body='| ID | Task | Task |\n| --- | --- | --- |\n| ON-30 | before | same |')
    n = doc(body=a.body.replace('before', 'after'))
    assert b.doc_view(a)['rows']['ON-30']['Task#2'] == b.doc_view(n)['rows']['ON-30']['Task#2']
    assert '$.rows.ON-30.Task' in pair(a, n)['documents'][0]['differences']


@pytest.mark.parametrize('sid,value', [
    ('R1', None), ('R2', {'docs': []}), ('R4', {'docs': ['x@v1']}),
    ('R1', {'docs': 'x@v1'}), ('R2', {'docs': [42]}),
    ('R1', {'docs': ['x@v1'], 'rows': 'ON-30'}),
    ('R1', {'docs': ['x@v1', 'x@v1']}),
])
def test_invalid_label_meaning_rejected_before_search(out, tmp_path, monkeypatch, sid, value):
    knowledge, labels = inputs(out, tmp_path)
    content = json.loads(labels.read_text(encoding='utf-8'))
    content['scenarios'][sid] = value
    labels.write_text(json.dumps(content), encoding='utf-8')
    def forbidden(*args, **kwargs):
        pytest.fail('invalid labels must fail before retrieval')
    monkeypatch.setattr(b, 'run_scenario', forbidden)
    assert b.main(['--side', 'syn', '--knowledge', str(knowledge), '--labels', str(labels),
                   '--out', str(out / 'bad-labels')]) == 2


def stage_pair(a, n, *, scenario=None):
    scenario = scenario or b.SCENARIOS[0]
    kms = b.compare_kms(a, n, doc_ids={d.id for d in (*a.docs, *n.docs)})
    return b.classify_first_difference(b.search_view(b.run_scenario(a, scenario)),
                                     b.search_view(b.run_scenario(n, scenario)), kms,
                                     scenario=scenario)


def test_stage_ignores_unrelated_kms_difference(monkeypatch):
    unrelated = doc(id='unrelated', source='notion:unrelated', kind='policy', body='unrelated')
    a = kb(doc(), unrelated)
    n = kb(doc(), unrelated.model_copy(update={'body': 'changed'}))
    original = b.retrieve
    def rank_change(knowledge, query, **kwargs):
        rows = original(knowledge, query, **kwargs)
        return tuple(c.model_copy(update={'score': c.score + 1}) for c in rows) if knowledge is n else rows
    monkeypatch.setattr(b, 'retrieve', rank_change)
    assert stage_pair(a, n) == 'rank'


def test_top_k_membership_change_is_rank_not_filter(monkeypatch):
    docs = kb(*(doc(id=f'd{i}', source=f'notion:d{i}') for i in range(7)))
    other = kb(*docs.docs)
    original = b.retrieve
    def ranking(knowledge, query, **kwargs):
        rows = original(knowledge, query, **(kwargs | {'top_k': 7}))
        if knowledge is other:
            rows = tuple(reversed(rows))
        return rows[:kwargs['top_k']]
    monkeypatch.setattr(b, 'retrieve', ranking)
    assert stage_pair(docs, other) == 'rank'


def test_stage_ignores_difference_in_irrelevant_old_version(monkeypatch):
    old = doc(version='v3', effective_from=date(2026, 8, 10), effective_to=date(2026, 9, 3))
    a = kb(old, doc())
    n = kb(old.model_copy(update={'body': 'changed old body'}), doc())
    original = b.retrieve
    def ranking(knowledge, query, **kwargs):
        rows = original(knowledge, query, **kwargs)
        return tuple(c.model_copy(update={'score': c.score + 1}) for c in rows) if knowledge is n else rows
    monkeypatch.setattr(b, 'retrieve', ranking)
    assert stage_pair(a, n) == 'rank'


def test_real_kb_normalize_filter_and_paragraph_stages(monkeypatch):
    a = kb(doc())
    changed = kb(doc(body=doc().body.replace('보안 AI', '보안')))
    assert stage_pair(a, changed) == 'normalize'
    same = kb(doc())
    original = b.retrieve
    def filtered(knowledge, query, **kwargs):
        return () if knowledge is same else original(knowledge, query, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(b, 'retrieve', filtered)
        assert stage_pair(a, same) == 'filter'
    original_paragraphs = b.retrieve_paragraphs
    def paragraphs(knowledge, query, **kwargs):
        rows = original_paragraphs(knowledge, query, **kwargs)
        return tuple(reversed(rows)) if knowledge is same else rows
    monkeypatch.setattr(b, 'retrieve_paragraphs', paragraphs)
    assert stage_pair(a, same) == 'paragraph_split'


def test_link_stage_uses_observed_raw_to_normalized_loss(monkeypatch):
    from recon.notion import AllowEntry
    from recon.notion_normalize import NotionFetch, to_knowledge_text
    from eval.kms_link_probe import knowledge_from_texts
    entry = AllowEntry(doc_id=doc().id, kind='template', page_id='00000000-0000-0000-0000-000000000001')
    raw = b.mcp_fixture(doc(body=doc().body + '<mention-page id="00000000-0000-0000-0000-000000000002"/>'), entry)
    text = to_knowledge_text(NotionFetch.from_response(raw, doc().id), entry)
    losses = {f'{doc().id}@{doc().version}': b.link_loss_count(raw, text)}
    assert losses == {f'{doc().id}@{doc().version}': 1}
    a = knowledge_from_texts({doc().id: text}, observed_at=datetime.fromisoformat('2000-01-01T00:00:00+09:00'))
    n = knowledge_from_texts({doc().id: text}, observed_at=datetime.fromisoformat('2000-01-01T00:00:00+09:00'))
    original = b.retrieve
    def filtered(knowledge, query, **kwargs):
        return () if knowledge is n else original(knowledge, query, **kwargs)
    monkeypatch.setattr(b, 'retrieve', filtered)
    kms = b.compare_kms(a, n, doc_ids={doc().id})
    assert kms['status'] == 'equal'
    assert b.classify_first_difference(b.search_view(b.run_scenario(a, b.SCENARIOS[0])),
           b.search_view(b.run_scenario(n, b.SCENARIOS[0])), kms,
           scenario=b.SCENARIOS[0], link_losses=losses) == 'link_extract'


def test_synthetic_records_link_loss_evidence(out):
    from eval.kms_link_probe import knowledge_from_texts
    from recon.notion import AllowEntry
    from recon.notion_normalize import NotionFetch, to_knowledge_text
    entry = AllowEntry(doc_id=doc().id, kind='template', page_id='00000000-0000-0000-0000-000000000001')
    text = to_knowledge_text(NotionFetch.from_response(b.mcp_fixture(doc(), entry), doc().id), entry)
    source = knowledge_from_texts({doc().id: text}, observed_at=datetime.fromisoformat('2000-01-01T00:00:00+09:00')).docs[0]
    source = source.model_copy(update={'body': source.body + '<mention-page id="00000000-0000-0000-0000-000000000002"/>'})
    *_, losses = b._synthetic(kb(source), out)
    assert losses == {f'{doc().id}@{doc().version}': 1}


@pytest.mark.parametrize('flag', ['--knowledge', '--labels', '--snapshots', '--data-root', '--live-checkout'])
def test_cli_input_outside_checkout_rejected_before_read(out, tmp_path, monkeypatch, flag):
    knowledge, labels = inputs(out, tmp_path)
    outside = tmp_path.parent / (tmp_path.name + '-outside')
    outside.mkdir()
    (outside / 'doc.md').write_text((knowledge / 'doc.md').read_text(encoding='utf-8'), encoding='utf-8')
    (outside / 'manifest.json').write_text('{}', encoding='utf-8')
    foreign_labels = outside / 'labels.json'
    foreign_labels.write_bytes(labels.read_bytes())
    read_text, read_bytes = Path.read_text, Path.read_bytes
    def guarded_text(path, *args, **kwargs):
        if path.is_relative_to(outside):
            pytest.fail('outside input opened before input_path rejection')
        return read_text(path, *args, **kwargs)
    def guarded_bytes(path, *args, **kwargs):
        if path.is_relative_to(outside):
            pytest.fail('outside input opened before input_path rejection')
        return read_bytes(path, *args, **kwargs)
    monkeypatch.setattr(Path, 'read_text', guarded_text)
    monkeypatch.setattr(Path, 'read_bytes', guarded_bytes)
    argv = ['--side', 'live' if flag == '--snapshots' else 'syn', '--knowledge', str(knowledge),
            '--labels', str(labels), '--out', str(out / 'rejected')]
    argv += [flag, str(foreign_labels if flag == '--labels' else outside)]
    assert b.main(argv) == 2


def test_lock_labels_rejects_outside_checkout_before_open(tmp_path, monkeypatch):
    from eval import equivalence as eq
    monkeypatch.setattr(eq, '_checkout_roots', lambda: (tmp_path / 'checkout',))
    outside = tmp_path / 'labels.json'
    outside.write_text('{}', encoding='utf-8')
    with pytest.raises(ValueError, match='^invalid_path$'):
        b.lock_labels(outside)


@pytest.mark.parametrize('side', ['syn', 'live'])
def test_cli_files_are_checked_by_input_path_before_each_read(out, tmp_path, monkeypatch, side):
    from eval import equivalence as eq
    from datetime import datetime
    from recon.judge import KST
    from recon.notion_normalize import write_snapshot
    knowledge, labels = inputs(out, tmp_path)
    targets = {labels, knowledge / 'doc.md'}
    argv = ['--side', side, '--knowledge', str(knowledge), '--labels', str(labels), '--out', str(out / 'checked')]
    if side == 'live':
        snapshot = write_snapshot({doc().id: (knowledge / 'doc.md').read_text(encoding='utf-8')}, out / 'observation', datetime(2026, 11, 23, 9, tzinfo=KST))
        targets.update(snapshot.iterdir())
        argv += ['--snapshots', str(snapshot)]
    validated = set()
    selector = b._select_input
    def checked(path, *, missing_ok=False):
        result = selector(path, missing_ok=missing_ok)
        validated.add(result)
        return result
    monkeypatch.setattr(b, '_select_input', checked, raising=False)
    read_text, read_bytes = Path.read_text, Path.read_bytes
    def guarded(method):
        def read(path, *args, **kwargs):
            if path in targets:
                assert path in validated, 'CLI file must pass input_path before opening'
            return method(path, *args, **kwargs)
        return read
    monkeypatch.setattr(Path, 'read_text', guarded(read_text))
    monkeypatch.setattr(Path, 'read_bytes', guarded(read_bytes))
    assert b.main(argv) == 1
    assert targets <= validated


def test_traceable_uses_selected_paths_before_stat(out, tmp_path, monkeypatch):
    data = tmp_path / 'data'
    data.mkdir()
    source = data / 'selected.md'
    source.write_text('synthetic source', encoding='utf-8')
    selected = tmp_path / 'selected-doc.md'
    selected.write_text('synthetic doc', encoding='utf-8')
    original = tmp_path / 'unselected-doc.md'
    source_argument = data / 'source.md'
    real_is_file = Path.is_file
    def guarded(path):
        assert path not in (original, source_argument), 'original path reached stat'
        return real_is_file(path)
    def checked(path, *, missing_ok=False):
        assert missing_ok
        return {original: selected, source_argument: source, data: data}[path]
    monkeypatch.setattr(b, 'DATA_ROOT', data)
    monkeypatch.setattr(b, '_select_input', checked)
    monkeypatch.setattr(Path, 'is_file', guarded)
    assert b._traceable(doc(path=original, source='data/source.md'), {doc().id})


def test_header_uses_only_selected_fixture_path(out, tmp_path, monkeypatch):
    import hashlib
    selected = tmp_path / 'selected.md'
    selected.write_text('synthetic selected fixture', encoding='utf-8')
    original = tmp_path / 'unselected.md'
    real_is_file = Path.is_file
    def guarded(path):
        assert path != original, 'original fixture path reached stat'
        return real_is_file(path)
    def checked(path, *, missing_ok=False):
        assert path == original and missing_ok
        return selected
    monkeypatch.setattr(b, '_select_input', checked)
    monkeypatch.setattr(Path, 'is_file', guarded)
    header = b.report_header(knowledge=kb(doc(path=original)), labels_hash='a' * 64, observations=[])
    assert header['fixture'] == {selected.name: hashlib.sha256(selected.read_bytes()).hexdigest()}


def test_optional_source_and_fixture_absence_remain_non_success(out, tmp_path):
    missing = tmp_path / 'missing.md'
    result = pair(doc(path=missing, source='data/missing-e826.md'))
    assert result['status'] == 'different'
    assert result['documents'][0]['source_traceable'] == [False, False]
    assert b.report_header(knowledge=kb(doc(path=missing)), labels_hash='a' * 64, observations=[])['fixture'] == {}


@pytest.mark.parametrize('case,missing_ok,expected', [
    ('file', False, 'file'), ('missing', True, None), ('missing', False, 'reject'),
    ('middle', True, 'reject'), ('parent', False, 'reject'),
    ('outside', False, 'reject'), ('prefix', False, 'reject'),
])
def test_local_selector_keeps_listing_boundaries(tmp_path, monkeypatch, case, missing_ok, expected):
    from eval import equivalence as eq
    root = tmp_path / 'checkout'
    root.mkdir()
    file = root / 'file'
    file.write_text('synthetic', encoding='utf-8')
    monkeypatch.setattr(eq, '_checkout_roots', lambda: (root,))
    monkeypatch.setattr(eq, 'input_path', lambda *a, **k: pytest.fail('local selector must not delegate sanitization'))
    paths = {'file': file, 'missing': root / 'missing', 'middle': root / 'missing/file',
             'parent': root / 'folder/../file', 'outside': tmp_path / 'file',
             'prefix': tmp_path / 'checkout-other/file'}
    if expected == 'reject':
        with pytest.raises(ValueError, match='^invalid_path$'):
            b._select_input(paths[case], missing_ok=missing_ok)
    else:
        result = b._select_input(paths[case], missing_ok=missing_ok)
        assert result == (file if expected == 'file' else None)


@pytest.mark.parametrize('kind', ['middle', 'dangling', 'nested'])
def test_local_selector_rejects_links(tmp_path, monkeypatch, symlink_or_skip, kind):
    from eval import equivalence as eq
    root = tmp_path / 'checkout'
    root.mkdir()
    target = tmp_path / 'target'
    target.mkdir()
    (target / 'file').write_text('synthetic', encoding='utf-8')
    monkeypatch.setattr(eq, '_checkout_roots', lambda: (root,))
    symlink_or_skip(root / 'link', target if kind != 'dangling' else tmp_path / 'absent', target_is_directory=True)
    path = root if kind == 'nested' else root / 'link/file'
    with pytest.raises(ValueError, match='^invalid_path$'):
        b._select_input(path, missing_ok=True)


def test_local_selector_returns_listing_spelling_without_realpath(tmp_path, monkeypatch):
    import os
    from eval import equivalence as eq
    root = tmp_path / 'checkout'
    root.mkdir()
    selected = root / 'MiXeD.json'
    selected.write_text('{}', encoding='utf-8')
    monkeypatch.setattr(eq, '_checkout_roots', lambda: (root,))
    monkeypatch.setattr(os.path, 'normcase', lambda value: str(value).lower())
    monkeypatch.setattr(os.path, 'realpath', lambda *a, **k: pytest.fail('argument must not reach realpath'))
    assert b._select_input(root / 'mixed.json') == selected


def test_read_link_inputs_returns_validated_memory_values(out, tmp_path, monkeypatch):
    import hashlib
    from recon.notion import AllowEntry, Allowlist
    knowledge, labels = inputs(out, tmp_path)
    allow = Allowlist(data_source_id='00000000-0000-0000-0000-000000000002',
                     entries=(AllowEntry(doc_id='guide', kind='policy', page_id='00000000-0000-0000-0000-000000000001'),))
    allow_file = out / 'allow.yaml'
    allow_file.write_text(allow.model_dump_json(), encoding='utf-8')
    aliases = (tmp_path / 'unselected-labels', tmp_path / 'unselected-allow')
    selector = b._select_input
    seen = []
    def selected(path, *, missing_ok=False):
        seen.append(path)
        return {aliases[0]: labels, aliases[1]: allow_file}.get(path) or selector(path, missing_ok=missing_ok)
    monkeypatch.setattr(b, '_select_input', selected)
    actual_labels, digest, actual_allow = b.read_link_inputs(*aliases)
    assert seen[:2] == list(aliases)
    assert actual_labels == json.loads(labels.read_text(encoding='utf-8'))['scenarios']
    assert digest == hashlib.sha256(labels.read_bytes()).hexdigest()
    assert actual_allow == allow


def test_rv126_live_uses_side_boundaries_and_reports_source_divergence(out, tmp_path):
    from datetime import datetime
    from recon.judge import KST
    from recon.notion_normalize import write_snapshot
    knowledge, labels = inputs(out, tmp_path)
    old = doc(version='v3.1', effective_from=date(2026, 9, 3), effective_to=date(2026, 11, 19))
    def text(d):
        return '---\n' + yaml.safe_dump(d.model_dump(mode='json', exclude={'body', 'path'})) + '---\n' + d.body
    (knowledge / 'old.md').write_text(text(old), encoding='utf-8')
    source = out / 'snapshots'
    write_snapshot({old.id: text(old.model_copy(update={'effective_to': None}))}, source / 'observation', datetime(2026, 11, 23, 9, tzinfo=KST))
    code = b.main(['--side', 'live', '--snapshots', str(source / 'observation'), '--knowledge', str(knowledge), '--labels', str(labels), '--out', str(out / 'rv126-live')])
    assert code == 1
    report = json.loads((out / 'rv126-live/report.json').read_text(encoding='utf-8'))
    assert report['boundary']['D']['total'] == report['boundary']['N']['total'] == 0
    divergence = report['source_divergence']
    assert divergence['counts']['version_mismatch'] == 1
    assert divergence['counts']['effective_to_mismatch'] == 1
    assert divergence['reclassified_count'] == 3  # One document and two paragraphs.
    assert all(row['reason'] == 'expired_in_data' for row in divergence['reclassified_candidates'])
    assert report['comparison_mode'] == report['status'] == 'diagnostic'
    assert report['equivalence_evidence'] is False
    assert all(value == 'unverified' for value in report['verification'].values())


def test_rv126_source_divergence_hashes_body_without_leaking_text():
    a = doc(effective_to=date(2027, 1, 1))
    n = doc(body=a.body + '\nPRIVATE_BODY_SENTINEL', effective_to=None)
    report = b.source_divergence(kb(a), kb(n), notion_results=[], allow={a.id})
    assert report['counts']['body_mismatch'] == 1
    assert report['counts']['effective_to_mismatch'] == 1
    assert 'PRIVATE_BODY_SENTINEL' not in json.dumps(report)
    assert report['reclassified_count'] == 0


def test_rv126_allowed_differences_remain_frozen_after_normalization_failure(out, tmp_path):
    expected = {'excluded': ('path', 'source', 'title'), 'knowledge_version_prefix': 'notion · ',
                'data_first_line': '<!-- build_knowledge.py … -->', 'effective_to': 'observed_derived'}
    assert b.ALLOWED_DIFFS == expected
    knowledge, labels = inputs(out, tmp_path)
    file = knowledge / 'doc.md'
    file.write_text(file.read_text(encoding='utf-8') + '\n<!-- unapproved extra comment -->', encoding='utf-8')
    assert b.main(['--side', 'syn', '--knowledge', str(knowledge), '--labels', str(labels), '--out', str(out / 'rv126-frozen')]) == 1
    report = json.loads((out / 'rv126-frozen/report.json').read_text(encoding='utf-8'))
    assert report['invalid_knowledge']
    assert b.ALLOWED_DIFFS == expected
    assert report['verification'] == b.verification_statuses()
    assert set(report['verification'].values()) == {'unverified'}


def test_rv126_live_equal_search_is_diagnostic_not_equivalence(out, tmp_path):
    from datetime import datetime
    from recon.judge import KST
    from recon.notion_normalize import write_snapshot
    knowledge, labels = inputs(out, tmp_path)
    normalized = (knowledge / 'doc.md').read_text(encoding='utf-8').replace('<!-- build_knowledge.py generated -->\n', '')
    snapshot = write_snapshot({doc().id: normalized}, out / 'same', datetime(2026, 11, 23, 9, tzinfo=KST))
    assert b.main(['--side', 'live', '--snapshots', str(snapshot), '--knowledge', str(knowledge), '--labels', str(labels), '--out', str(out / 'rv126-same')]) == 0
    report = json.loads((out / 'rv126-same/report.json').read_text(encoding='utf-8'))
    assert report['search']['D'] == report['search']['N']
    assert report['comparison_mode'] == 'diagnostic'
    assert report['equivalence_evidence'] is False
    assert report['status'] == 'diagnostic'


@pytest.mark.parametrize('via,evidence', [('mcp', True), ('snapshot', False)])
def test_rv126f_only_mcp_can_supply_equivalence_evidence(out, tmp_path, via, evidence):
    knowledge, labels = inputs(out, tmp_path)
    file = knowledge / 'doc.md'
    file.write_text(file.read_text(encoding='utf-8').replace('<!-- build_knowledge.py generated -->\n', '').replace('2026-11-19', '2026-08-10'), encoding='utf-8')
    assert b.main(['--side', 'syn', '--via', via, '--knowledge', str(knowledge), '--labels', str(labels), '--out', str(out / via)]) == 0
    report = json.loads((out / via / 'report.json').read_text(encoding='utf-8'))
    assert report['equivalence_evidence'] is evidence


@pytest.mark.parametrize('case,expected', [('not_allowlisted', None), ('n_private', None),
    ('n_expired', None), ('n_marked', None), ('missing', 'missing_in_data'), ('future', 'not_effective_in_data')])
def test_rv126f_reclassification_negative_paths(case, expected):
    n = doc()
    run = b.run_scenario(kb(n), b.SCENARIOS[0])
    d = doc(effective_to=date(2026, 11, 20))
    allow = {n.id}
    data = kb(d)
    if case == 'not_allowlisted': allow = set()
    if case == 'n_private': n = n.model_copy(update={'access_scope': 'code_only'})
    if case == 'n_expired': n = n.model_copy(update={'effective_to': date(2026, 11, 20)})
    if case == 'n_marked': n = n.model_copy(update={'body': 'labels.jsonl'})
    if case == 'missing': data = kb()
    if case == 'future': data = kb(doc(effective_from=date(2027, 1, 1)))
    report = b.source_divergence(data, kb(n), notion_results=[run], allow=allow)
    if expected is None:
        assert report['reclassified_count'] == 0
        assert b.boundary_audit([run], kb(n), allow)['total'] > 0
    else:
        assert report['reclassified_count'] == 3
        assert {row['reason'] for row in report['reclassified_candidates']} == {expected}
        assert b.boundary_audit([run], kb(n), allow)['total'] == 0


def test_rv126f_version_count_is_independent_document_id_metric():
    report = b.source_divergence(kb(doc(version='v1'), doc(version='v2')), kb(doc(version='v3')),
                                 notion_results=[], allow={doc().id})
    assert report['counts']['version_mismatch'] == 1
    assert report['counts']['missing_in_notion'] == 2
    assert report['count_semantics']['version_mismatch']['unit'] == 'document_id'
    assert report['count_semantics']['aggregation'] == 'non_additive'


def test_rv126f_live_rejects_observation_parent(out, tmp_path):
    from datetime import datetime
    from recon.judge import KST
    from recon.notion_normalize import write_snapshot
    knowledge, labels = inputs(out, tmp_path)
    text = (knowledge / 'doc.md').read_text(encoding='utf-8')
    parent = out / 'observations'
    for hour in (9, 10):
        write_snapshot({doc().id: text}, parent / str(hour), datetime(2026, 11, 23, hour, tzinfo=KST))
    assert b.main(['--side', 'live', '--snapshots', str(parent), '--knowledge', str(knowledge), '--labels', str(labels), '--out', str(out / 'rejected')]) == 2


def test_rv126f_diagnostic_stdout_explains_result_and_exit(out, tmp_path, capsys):
    from datetime import datetime
    from recon.judge import KST
    from recon.notion_normalize import write_snapshot
    knowledge, labels = inputs(out, tmp_path)
    snapshot = write_snapshot({doc().id: (knowledge / 'doc.md').read_text(encoding='utf-8')}, out / 'observation', datetime(2026, 11, 23, 9, tzinfo=KST))
    assert b.main(['--side', 'live', '--snapshots', str(snapshot), '--knowledge', str(knowledge), '--labels', str(labels), '--out', str(out / 'diagnostic')]) == 1
    stdout = capsys.readouterr().out
    assert 'diagnostic' in stdout and 'comparison_result=different' in stdout and 'exit_code=1' in stdout
    report = json.loads((out / 'diagnostic/report.json').read_text(encoding='utf-8'))
    assert report['exit_code'] == 1
    assert 'comparison' in report['exit_code_meaning']


def test_rv126w_default_data_root_is_checkout_relative():
    assert b.DATA_ROOT == b.ROOT / 'data'


def test_rv126w_sha_none_never_runs_git(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail('absent live checkout must not invoke git')
    monkeypatch.setattr(b.subprocess, 'run', forbidden)
    assert b._sha(None) is None


def test_rv126w_cli_without_live_checkout_records_null(out, tmp_path):
    knowledge, labels = inputs(out, tmp_path)
    assert b.main(['--side', 'syn', '--knowledge', str(knowledge), '--labels', str(labels),
                   '--out', str(out / 'no-live')]) == 1
    report = json.loads((out / 'no-live/report.json').read_text(encoding='utf-8'))
    assert report['header']['live_sha'] is None
    assert report['kms']['status'] == 'equal'


def test_rv126w_cli_uses_selected_roots(out, tmp_path, monkeypatch):
    knowledge, labels = inputs(out, tmp_path)
    data = tmp_path / 'selected-data'
    data.mkdir()
    source = data / 'source.md'
    source.write_text('synthetic source', encoding='utf-8')
    file = knowledge / 'doc.md'
    file.write_text(file.read_text(encoding='utf-8').replace('notion:onboarding-checklist',
                                                         'data/source.md'), encoding='utf-8')
    live = tmp_path / 'selected-live'
    live.mkdir()
    data_arg, live_arg = tmp_path / 'data-argument', tmp_path / 'live-argument'
    original = b._select_input
    selected = []
    def select(path, *, missing_ok=False):
        if path in (data_arg, live_arg):
            selected.append(path)
            return data if path == data_arg else live
        return original(path, missing_ok=missing_ok)
    monkeypatch.setattr(b, '_select_input', select)
    original_sha = b._sha
    def sha(root):
        if root == live:
            return 'a' * 40
        assert root != live_arg
        return original_sha(root)
    monkeypatch.setattr(b, '_sha', sha)
    assert b.main(['--side', 'syn', '--knowledge', str(knowledge), '--labels', str(labels),
                   '--data-root', str(data_arg), '--live-checkout', str(live_arg),
                   '--out', str(out / 'selected-roots')]) == 1
    report = json.loads((out / 'selected-roots/report.json').read_text(encoding='utf-8'))
    assert selected == [data_arg, live_arg]
    assert report['header']['live_sha'] == 'a' * 40
    assert report['kms']['status'] == 'equal'
    assert report['kms']['documents'][0]['source_traceable'] == [True, True]
    assert b.DATA_ROOT == b.ROOT / 'data'


@pytest.mark.parametrize('flag', ['--data-root', '--live-checkout'])
def test_rv126w_cli_roots_reject_links(out, tmp_path, flag, symlink_or_skip):
    knowledge, labels = inputs(out, tmp_path)
    target = tmp_path / 'root'
    target.mkdir()
    link = tmp_path / 'root-link'
    symlink_or_skip(link, target, target_is_directory=True)
    assert b.main(['--side', 'syn', '--knowledge', str(knowledge), '--labels', str(labels),
                   flag, str(link), '--out', str(out / 'linked-root')]) == 2


def _e1509_replay_fixture(out, tmp_path):
    knowledge, labels = inputs(out, tmp_path)
    d = doc(effective_from=date(2026, 8, 1), observed_at='2026-08-01T00:00:00+09:00',
            observed_kind='replay_assumption', observed_precision='day', observed_basis='synthetic replay')
    metadata = d.model_dump(mode='json', exclude={'body', 'path'})
    (knowledge / 'doc.md').write_text('---\n' + yaml.safe_dump(metadata, allow_unicode=True)
                                      + '---\n' + d.body, encoding='utf-8', newline='\n')
    return knowledge, labels


@pytest.mark.parametrize('via', ['mcp', 'snapshot'])
def test_e1509_cli_replay_option_propagates(out, tmp_path, monkeypatch, capsys, via):
    knowledge, labels = _e1509_replay_fixture(out, tmp_path)
    args = ['--side', 'syn', '--via', via, '--knowledge', str(knowledge),
            '--labels', str(labels), '--out', str(out / f'replay-{via}')]
    assert b.main(args) == 2
    capture = capsys.readouterr()
    assert capture.out == '' and capture.err == 'replay_assumption_not_allowed\n'
    calls = []
    original_load = b.load_knowledge
    original_synthetic = b._synthetic
    original_snapshot = b.build_synthetic_snapshots
    original_run = b.run_scenario
    original_audit = b.boundary_audit
    def load(*args, **kwargs):
        result = original_load(*args, **kwargs)
        calls.append(('load', result.allow_replay))
        return result
    def synthetic(kb, work):
        calls.append(('synthetic', kb.allow_replay))
        return original_synthetic(kb, work)
    def snapshot(*args, **kwargs):
        calls.append(('snapshot', kwargs.get('allow_replay')))
        return original_snapshot(*args, **kwargs)
    def run(kb, scenario):
        calls.append(('run', kb.allow_replay, tuple(d.observed_kind for d in kb.docs)))
        return original_run(kb, scenario)
    def audit(results, kb, allow):
        calls.append(('audit', kb.allow_replay, tuple(d.observed_kind for d in kb.docs)))
        return original_audit(results, kb, allow)
    monkeypatch.setattr(b, 'load_knowledge', load)
    monkeypatch.setattr(b, '_synthetic', synthetic)
    monkeypatch.setattr(b, 'build_synthetic_snapshots', snapshot)
    monkeypatch.setattr(b, 'run_scenario', run)
    monkeypatch.setattr(b, 'boundary_audit', audit)
    code = b.main(args + ['--allow-replay-assumptions'])
    assert code in (0, 1)
    assert ('load', True) in calls
    assert (('synthetic', True) if via == 'mcp' else ('snapshot', True)) in calls
    for phase in ('run', 'audit'):
        entries = [entry for entry in calls if entry[0] == phase]
        assert any(entry[1] and 'replay_assumption' in entry[2] for entry in entries)
        assert any(not entry[1] and 'observed' in entry[2] for entry in entries)


@pytest.mark.parametrize('kind', ['policy', 'ambiguous'])
@pytest.mark.parametrize('prior', [False, True])
def test_e1509_cli_fail_closed_preserves_reports(out, tmp_path, monkeypatch, capsys, kind, prior):
    from recon.access import KnowledgePolicyError
    from recon.snapshot import ObservationAmbiguous
    knowledge, labels = inputs(out, tmp_path)
    destination = out / 'fail-closed'
    destination.mkdir()
    saved = {'report.json': b'{"side":"syn","via":"mcp"}\n', 'report.md': b'previous\n'}
    if prior:
        for name, content in saved.items():
            (destination / name).write_bytes(content)
    error = KnowledgePolicyError('replay_assumption_not_allowed') if kind == 'policy' else ObservationAmbiguous()
    def fail(*args, **kwargs):
        raise error
    monkeypatch.setattr(b, 'run_scenario', fail)
    assert b.main(['--side', 'syn', '--knowledge', str(knowledge), '--labels', str(labels),
                   '--out', str(destination)]) == 2
    captured = capsys.readouterr()
    assert captured.out == '' and captured.err == error.code + '\n'
    for name, content in saved.items():
        assert (destination / name).read_bytes() == content if prior else not (destination / name).exists()


def test_e1509_empty_kms_capture_skipped(out, monkeypatch):
    future = doc(observed_at='2027-01-01T00:00:00+09:00')
    kb, observations, raw, invalid, losses = b._synthetic(kb_for_e1509(future), out / 'empty')
    assert not kb.docs and not observations and not raw and not invalid and not losses
    assert not (out / 'empty' / 'synthetic').exists()


def kb_for_e1509(*docs):
    return KnowledgeBase(tuple(docs))


def test_e1509_synthetic_capture_excludes_future_and_fold_retains_history(out, monkeypatch):
    from recon.clock import KST
    first_at = datetime(2026, 8, 10, 9, tzinfo=KST)
    second_at = datetime(2026, 9, 3, 9, tzinfo=KST)
    monkeypatch.setattr(b, 'SCHEDULE', (first_at, second_at))
    first = doc(version='v1', effective_from=date(2026, 8, 1), effective_to=date(2026, 9, 3),
                observed_at='2026-08-01T00:00:00+09:00', body='## FIRST_SYNTHETIC\n')
    second = doc(version='v2', effective_from=date(2026, 9, 3),
                 observed_at='2026-09-03T09:00:00+09:00', body='## SECOND_SYNTHETIC\n')
    folded, observations, _, invalid, _ = b._synthetic(KnowledgeBase((first, second)), out / 'history')
    assert not invalid
    assert len(observations) == 2
    first_file = observations[0].folder / f'{first.id}.md'
    second_file = observations[1].folder / f'{second.id}.md'
    assert 'FIRST_SYNTHETIC' in first_file.read_text(encoding='utf-8')
    assert 'SECOND_SYNTHETIC' not in first_file.read_text(encoding='utf-8')
    assert 'SECOND_SYNTHETIC' in second_file.read_text(encoding='utf-8')
    assert {d.version for d in folded.docs} == {'v1', 'v2'}


def test_e1509_live_option_does_not_promote_live_observations(out, tmp_path, monkeypatch):
    from recon.clock import KST
    from recon.notion import AllowEntry
    from recon.notion_normalize import NotionFetch, to_knowledge_text, write_snapshot
    knowledge, labels = _e1509_replay_fixture(out, tmp_path)
    live = doc(effective_from=date(2026, 8, 1), observed_at='2026-11-23T09:00:00+09:00')
    entry = AllowEntry(doc_id=live.id, kind=live.kind, page_id='00000000-0000-0000-0000-000000000001')
    normalized = to_knowledge_text(NotionFetch.from_response(b.mcp_fixture(live, entry), live.id), entry)
    folder = write_snapshot({live.id: normalized}, out / 'live-input', datetime(2026, 11, 23, 9, tzinfo=KST))
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    seen = []
    original = b.run_scenario
    def run(kb, scenario):
        seen.append((kb.allow_replay, tuple((d.observed_kind, d.observed_at) for d in kb.docs)))
        return original(kb, scenario)
    monkeypatch.setattr(b, 'run_scenario', run)
    code = b.main(['--side', 'live', '--snapshots', str(folder), '--knowledge', str(knowledge),
                   '--labels', str(labels), '--out', str(out / 'live-result'), '--allow-replay-assumptions'])
    assert code in (0, 1)
    assert any(not allow and all(kind == 'observed' and observed == datetime(2026, 11, 23, 9, tzinfo=KST)
                                 for kind, observed in docs) for allow, docs in seen if docs)
    assert before == {p.name: p.read_bytes() for p in folder.iterdir()}


def test_pr_r3_cli_fails_on_filtered_only_violation(out, tmp_path, monkeypatch):
    from recon.retriever import Candidate
    knowledge, labels = inputs(out, tmp_path)
    source = doc(observed_at='2026-11-24T00:00:00+09:00')
    meta = source.model_dump(mode='json', exclude={'body', 'path'})
    (knowledge / 'doc.md').write_text('---\n' + yaml.safe_dump(meta, allow_unicode=True) + '---\n' + source.body,
                                      encoding='utf-8', newline='\n')
    candidate = Candidate(doc_id=source.id, kind=source.kind, title=source.title, source=source.source,
                          version=source.version, effective_from=source.effective_from, effective_to=None,
                          matched_item_ids=(), score=1, ref=f'kms:{source.id}@{source.version}', quote='synthetic')
    monkeypatch.setattr(b, '_synthetic', lambda knowledge, work: (knowledge, (), [], [], {}))
    monkeypatch.setattr(b, 'compare_kms', lambda *args, **kwargs: {'status': 'equal'})
    monkeypatch.setattr(b, 'classify_first_difference', lambda *args, **kwargs: None)
    monkeypatch.setattr(b, 'source_divergence', lambda *args, **kwargs: {})
    monkeypatch.setattr(b, 'run_scenario', lambda knowledge, scenario: b.SearchResult(scenario, (), (), (candidate,)))
    destination = out / 'filtered-only'
    assert b.main(['--side', 'syn', '--knowledge', str(knowledge), '--labels', str(labels),
                   '--out', str(destination)]) == 1
    report = json.loads((destination / 'report.json').read_text(encoding='utf-8'))
    assert report['boundary']['D']['total'] == 0
    assert report['boundary']['D']['filtered_documents_only']['invalid_version'] == len(b.SCENARIOS)
    assert report['exit_code'] == 1


@pytest.mark.parametrize(('top', 'filtered', 'expected'), [
    (0, 0, True), (1, 0, False), (0, 1, False), (1, 1, False),
])
def test_pr_r4_boundary_passed_requires_both_totals_zero(top, filtered, expected):
    assert b.boundary_passed({'total': top, 'filtered_documents_only': {'total': filtered}}) is expected
