"""E10-02 observation boundaries; all knowledge is synthetic."""
from collection_helpers import synthetic_cutoff
from datetime import date, datetime, timezone
from pathlib import Path

import pytest
from pydantic import ValidationError

from recon.knowledge import KnowledgeBase, KnowledgeDoc, KnowledgeError, KnowledgePolicyError, load_knowledge


def instant(value='2026-11-18T18:00:00+09:00'):
    return datetime.fromisoformat(value)


def document(**changes):
    values = dict(id='synthetic', kind='policy', title='Synthetic', source='synthetic',
                  version='v1', effective_from=date(2026, 11, 10), item_ids=(),
                  access_scope='llm_allowed', body='Synthetic', path=Path('synthetic.md'),
                  observed_at=instant('2026-11-20T12:00:00+09:00'),
                  observed_kind='observed', observed_precision='second', observed_basis='manifest')
    return KnowledgeDoc(**(values | changes))


def test_retroactive_version_and_exact_boundary():
    doc = document()
    kb = KnowledgeBase((doc,))
    assert kb.observable(synthetic_cutoff(instant())).docs == ()
    assert kb.observable(synthetic_cutoff(doc.observed_at)).docs == (doc,)
    assert kb.observable(synthetic_cutoff(doc.observed_at.astimezone(timezone.utc))).docs == (doc,)
    assert kb.observable(synthetic_cutoff(instant('2026-11-20T11:59:59+09:00'))).docs == ()


@pytest.mark.parametrize('bad', [None, 'invalid', '2026-11-20T12:00:00', 0])
def test_observation_requires_aware_timestamp(bad):
    with pytest.raises(ValidationError):
        document(observed_at=bad)


def test_loader_requires_observation(tmp_path):
    path = tmp_path / 'synthetic.md'
    path.write_text('---\nid: synthetic\nkind: policy\ntitle: Synthetic\nsource: synthetic\n'
                    'version: v1\neffective_from: 2026-01-01\nitem_ids: []\n'
                    'access_scope: llm_allowed\n---\nSynthetic\n', encoding='utf-8', newline='\n')
    with pytest.raises(KnowledgeError, match='observed_at'):
        load_knowledge(tmp_path)


def test_replay_opt_in_and_month_ambiguity():
    from recon.snapshot import ObservationAmbiguous
    doc = document(observed_at=instant('2026-07-01T00:00:00+09:00'),
                   observed_kind='replay_assumption', observed_precision='month')
    with pytest.raises(KnowledgePolicyError) as caught:
        KnowledgeBase((doc,)).observable(synthetic_cutoff(instant()))
    assert caught.value.code == 'replay_assumption_not_allowed'
    kb = KnowledgeBase((doc,), allow_replay=True)
    assert kb.observable(synthetic_cutoff(instant('2026-06-30T18:00:00+09:00'))).docs == ()
    with pytest.raises(ObservationAmbiguous, match='observation_ambiguous'):
        kb.observable(synthetic_cutoff(instant('2026-07-31T18:00:00+09:00')))
    assert kb.observable(synthetic_cutoff(instant('2026-08-01T00:00:00+09:00'))).docs == (doc,)


def test_day_assumption_is_only_available_in_daily_replay():
    doc = document(observed_kind='replay_assumption', observed_precision='day')
    kb = KnowledgeBase((doc,), allow_replay=True)
    assert kb.observable(synthetic_cutoff(instant('2026-11-19T18:00:00+09:00'))).docs == ()
    assert kb.observable(synthetic_cutoff(instant('2026-11-20T00:00:00+09:00'))).docs == (doc,)


def test_freshness_retroactive_source_is_not_a_signal():
    from recon.freshness import unlinked_knowledge
    doc = document()
    kb = KnowledgeBase((doc,))
    assert unlinked_knowledge(kb, (), instant(), since=date(2026, 11, 1)) == ()
    assert unlinked_knowledge(kb, (), doc.observed_at, since=date(2026, 11, 19)) == (doc,)


def test_draft_observation_uses_exact_timestamp():
    from recon.context import ContextError
    from recon.drafter import build_draft_context
    doc = document()
    template = document(id='onboarding-checklist', kind='template', body='| ID | Task |\n| ON-01 | Synthetic |')
    with pytest.raises(ContextError, match='future_knowledge'):
        build_draft_context(doc, template, as_of=instant())


def test_retrieval_filters_observation_before_effective_period():
    from recon.retriever import RetrievalQuery, retrieve
    doc = document()
    assert retrieve(KnowledgeBase((doc,)), RetrievalQuery(doc_ids=('synthetic',)),
                    as_of=date(2026, 11, 18), observed_as_of=synthetic_cutoff(date(2026, 11, 18))) == ()


def test_approved_metadata_is_pinned_and_build_is_repeatable(raw):
    import yaml
    from scripts import build_knowledge as build
    expected = {
        ('onboarding-checklist', 'v3'): ('2026-07-01T00:00:00+09:00', 'month'),
        ('onboarding-checklist', 'v3.1'): ('2026-09-03T00:00:00+09:00', 'day'),
        ('onboarding-checklist', 'v3.2'): ('2026-11-19T00:00:00+09:00', 'day'),
        ('ai-security-guide', '2026-11-18'): ('2026-11-18T00:00:00+09:00', 'day'),
        ('ga-procedure', '2026-08-27'): ('2026-09-03T00:00:00+09:00', 'day'),
    }
    first = build.build_all(raw)
    assert first == build.build_all(raw)
    assert len(first) == len(expected)
    for text in first.values():
        meta = yaml.safe_load(text.split('---')[1])
        assert (meta['observed_at'], meta['observed_precision']) == expected[(meta['id'], meta['version'])]
        assert meta['observed_kind'] == 'replay_assumption'
        assert meta['observed_basis']
    ga = yaml.safe_load(first['ga-procedure_2026-08-27.md'].split('---')[1])
    assert ga['effective_from'] == '2026-08-27'


# Reuse synthetic raw-input fixture; no datapack contents in the tests.
from test_build_knowledge import raw


def test_fold_preserves_first_per_version_observation():
    from recon.notion_live import Observation, fold
    first = document(observed_at=instant('2026-11-20T12:00:00+09:00'))
    later = first.model_copy(update={'observed_at': instant('2026-11-22T12:00:00+09:00')})
    result = fold((Observation(Path('later'), later.observed_at, (later,)),
                   Observation(Path('first'), first.observed_at, (first,))))
    assert result.docs[0].observed_at == first.observed_at


def test_reflection_excludes_same_day_future_template():
    from recon.reflection import check_reflection
    from test_reflection import proposal
    template = document(id='synthetic-template', kind='template', item_ids=('ON-01',))
    kb = KnowledgeBase((template,))
    p = proposal('item_presence')
    before = check_reflection(p, kb, synthetic_cutoff(instant('2026-11-20T11:59:59+09:00')))
    after = check_reflection(p, kb, synthetic_cutoff(template.observed_at))
    assert before.status == '확인 필요' and before.observed_version is None
    assert after.status == '반영됨' and after.observed_version == template.version


@pytest.mark.parametrize('tz', ['UTC', 'Asia/Seoul', 'America/Los_Angeles'])
def test_observation_does_not_depend_on_machine_timezone(monkeypatch, tz):
    monkeypatch.setenv('TZ', tz)
    doc = document()
    assert KnowledgeBase((doc,)).observable(synthetic_cutoff(doc.observed_at.astimezone(timezone.utc))).docs == (doc,)


@pytest.mark.parametrize('kind,precision,opt_in,allowed', [
    ('observed', 'second', False, True),
    ('observed', 'day', False, False),
    ('observed', 'month', True, False),
    ('replay_assumption', 'day', False, False),
    ('replay_assumption', 'month', False, False),
    ('replay_assumption', 'day', True, True),
    ('replay_assumption', 'month', True, True),
])
def test_loader_precision_and_mode_boundary(tmp_path, kind, precision, opt_in, allowed):
    import yaml
    doc = document(observed_kind=kind, observed_precision=precision)
    metadata = doc.model_dump(mode='json', exclude={'path', 'body'})
    (tmp_path / 'doc.md').write_text('---\n' + yaml.safe_dump(metadata) + '---\nSynthetic\n',
                                   encoding='utf-8', newline='\n')
    if allowed:
        assert len(load_knowledge(tmp_path, allow_replay=opt_in).docs) == 1
    else:
        with pytest.raises(KnowledgePolicyError) as caught:
            load_knowledge(tmp_path, allow_replay=opt_in)
        assert caught.value.code == ('observation_precision_invalid' if kind == 'observed' else 'replay_assumption_not_allowed')


def test_related_source_uses_same_exact_cutoff_as_candidates():
    from recon.models import Event
    from recon.retriever import related_paragraphs
    doc = document()
    signal = Event(channel='gmail', kind='received', ref='synthetic:signal', ts=doc.observed_at,
                   title='Synthetic')
    related = related_paragraphs(KnowledgeBase((doc,)), doc,
                                 as_of=doc.observed_at.date(), signal=signal, observed_as_of=synthetic_cutoff(doc.observed_at.date()))
    assert len(related) == 1


def test_notion_manifest_supplies_observation_for_existing_snapshot(tmp_path, monkeypatch):
    import json
    import yaml
    from recon import notion_live as live, notion_normalize
    from test_notion_live import snapshot, instant as notion_instant
    out = tmp_path / 'out'
    monkeypatch.setattr(notion_normalize, 'OUT_ROOT', out)
    snapshots = out / 'snapshots'
    folder = snapshot(snapshots, 'existing')
    for path in folder.glob('*.md'):
        _, header, body = path.read_text(encoding='utf-8').split('---', 2)
        metadata = yaml.safe_load(header)
        metadata.pop('observed_at')
        path.write_text('---\n' + yaml.safe_dump(metadata) + '---' + body,
                        encoding='utf-8', newline='\n')
    manifest_path = folder / 'manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    manifest['documents']['sample-policy']['observed_at'] = notion_instant(hour=12).isoformat()
    manifest_path.write_text(json.dumps(manifest), encoding='utf-8', newline='\n')
    observation, = live.load_observations(snapshots)
    docs = {doc.id: doc for doc in observation.docs}
    assert observation.observed_at == notion_instant(hour=18)
    assert docs['sample-policy'].observed_at == notion_instant(hour=12)
    assert docs['onboarding-checklist'].observed_at == notion_instant(hour=18)


def historical_documents():
    old = document(id='onboarding-checklist', kind='template', version='v1',
                   effective_from=date(2026, 11, 1), effective_to=date(2026, 11, 15),
                   observed_at=instant('2026-11-01T12:00:00+09:00'), item_ids=('ON-01',),
                   body='## Synthetic section\n| ID | 항목 | 담당 |\n| --- | --- | --- |\n| ON-01 | Old | HR |\n')
    new = old.model_copy(update={'version': 'v2', 'effective_from': date(2026, 11, 15),
                                'effective_to': None, 'observed_at': instant('2026-11-15T12:00:00+09:00'),
                                'body': old.body.replace('Old', 'New')})
    source = document(item_ids=('ON-01',), body='New policy')
    return old, new, source


def test_delayed_policy_drafts_historical_template_and_reflects_current():
    from recon.proposals import _KnowledgeLink, to_proposals
    from recon.reflection import reflect
    from recon.drafter import DraftItem
    from test_drafter import draft, check
    old, new, source = historical_documents()
    kb = KnowledgeBase((old, new, source))
    item = DraftItem.model_validate(draft(proposed='New', quote='New policy',
                                         check=check(fields={'항목': 'New'})))
    proposal, = to_proposals(_KnowledgeLink(source, ('synthetic:policy',)), [item], kb, [], {}, source.observed_at)
    assert proposal.target.version == 'v1'
    assert proposal.current == '| ON-01 | Old | HR |'
    reflected = reflect(proposal, kb, [], {}, source.observed_at, {})
    assert reflected.reflection.status == '반영됨'
    assert reflected.reflection.observed_version == 'v2'


@pytest.mark.parametrize('unavailable', ['unobserved', 'denied', 'gap'])
def test_missing_historical_target_never_falls_back(unavailable):
    from recon.proposals import _new_proposals, _KnowledgeLink
    old, new, source = historical_documents()
    if unavailable == 'unobserved':
        old = old.model_copy(update={'observed_at': instant('2026-11-21T00:00:00+09:00')})
    elif unavailable == 'denied':
        old = old.model_copy(update={'access_scope': 'code_only'})
    else:
        old = old.model_copy(update={'effective_to': date(2026, 11, 9)})
    class Forbidden:
        def draft(self, *args, **kwargs):
            pytest.fail('must not draft a replacement template')
    assert _new_proposals(_KnowledgeLink(source, ()), KnowledgeBase((old, new, source)),
                          [], {}, source.observed_at, Forbidden()) == ()


def test_future_policy_does_not_create_confirmed_early_proposal():
    from recon.proposals import _KnowledgeLink, _new_proposals
    from recon.drafter import Drafter
    from test_drafter import FakeClient
    old, new, source = historical_documents()
    source = source.model_copy(update={'effective_from': date(2026, 11, 25)})
    client = FakeClient()
    assert _new_proposals(_KnowledgeLink(source, ()), KnowledgeBase((old, new, source)),
                          [], {}, source.observed_at, Drafter(client)) == ()
    assert client.calls == []


@pytest.mark.parametrize('day,expected_versions', [(24, []), (25, ['v2'])])
def test_future_policy_is_drafted_only_when_effective(day, expected_versions):
    from types import SimpleNamespace
    from recon.proposals import _KnowledgeLink, _new_proposals
    old, new, source = historical_documents()
    source = source.model_copy(update={'effective_from': date(2026, 11, 25)})
    versions = []
    class RecordingDraft:
        def draft(self, policy, template, *, as_of):
            versions.append(template.version)
            assert as_of == instant(f'2026-11-{day}T18:00:00+09:00')
            return SimpleNamespace(drafts=(), model='synthetic', prompt_version='synthetic', attempts=1)
    assert _new_proposals(_KnowledgeLink(source, ()), KnowledgeBase((old, new, source)),
                          [], {}, instant(f'2026-11-{day}T18:00:00+09:00'), RecordingDraft()) == ()
    assert versions == expected_versions


def test_diff_fallback_cannot_confirm_when_historical_target_unavailable():
    from recon.freshness import template_diff_impacts
    from recon.proposals import _diff_proposals
    from test_template_diff import knowledge, instant as diff_instant
    kb = knowledge()
    impacts = template_diff_impacts(kb, diff_instant())
    assert impacts
    old = kb.docs[0].model_copy(update={'observed_at': diff_instant(12)})
    unavailable = KnowledgeBase((old, *kb.docs[1:]))
    assert _diff_proposals(impacts, set(), unavailable, [], {}, diff_instant()) == ()


@pytest.mark.parametrize('metadata', [{}, {'observed_at': '2026-11-18T09:00:00+09:00',
    'observed_precision': 'day', 'observed_kind': 'replay_assumption', 'observed_basis': 'synthetic day'}])
def test_link_probe_never_invents_or_accepts_assumed_live_capture(metadata):
    import yaml
    from eval.kms_link_probe import knowledge_from_texts
    values = document().model_dump(mode='json', exclude={
        'body', 'path', 'observed_at', 'observed_basis', 'observed_precision', 'observed_kind'}) | metadata
    text = '---\n' + yaml.safe_dump(values) + '---\nSynthetic'
    if metadata:
        with pytest.raises(KnowledgePolicyError) as caught:
            knowledge_from_texts({'synthetic': text})
        assert caught.value.code == 'replay_assumption_not_allowed'
    else:
        with pytest.raises((KnowledgeError, ValidationError)):
            knowledge_from_texts({'synthetic': text})
