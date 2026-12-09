"""Source applicability gates and missing historical editions are distinct guarantees."""
from datetime import date
import pytest
from recon.freshness import precommit_confirmed, ITEM_METADATA_MISSING_REASON
from recon.knowledge import CHECKLIST_DOC_ID, KnowledgeBase
from recon.output import ChangeProposal
from recon.proposals import _KnowledgeLink, to_proposals
from recon.reflection import reflect
from test_precommit import document, draft, instant


def fixture(source_day):
    body = '| ID | 항목 | 담당 | 비고 |\n| --- | --- | --- | --- |\n'
    body += '| ON-01 | abcdefg | HR | original |\n'
    body += ''.join(f'| ON-{i:02} | unrelated | HR | original |\n' for i in range(2, 14))
    template = document(CHECKLIST_DOC_ID, body, 'template', effective_from=date(2026,2,2),
                        item_ids=tuple(f'ON-{i:02}' for i in range(1,14)))
    source = document('synthetic-policy','abcdefg',effective_from=date(2026,2,source_day))
    return source, template, KnowledgeBase((source,template))


@pytest.mark.parametrize('source_day,confirmed', [(1,False),(2,False),(3,True)])
@pytest.mark.parametrize('op',['modify','remove'])
def test_source_date_gate_is_independent_of_proposal_creation(source_day,confirmed,op):
    source, template, kb = fixture(source_day)
    assert precommit_confirmed(op,'ON-01','abc',source,template) is confirmed


@pytest.mark.parametrize('op',['modify','remove'])
def test_absent_historical_edition_creates_no_proposal(op):
    source, template, kb = fixture(1)
    assert to_proposals(_KnowledgeLink(source,()),[draft(op)],kb,[],{},instant()) == ()


@pytest.mark.parametrize('source_day,confirmed',[(1,False),(2,False),(3,True)])
@pytest.mark.parametrize('op',['modify','remove'])
def test_previously_confirmed_proposal_is_rejudged_without_rewriting_identity(source_day,confirmed,op):
    source, template, kb = fixture(source_day)
    # Explicit historical persisted output, not a new proposal manufactured via another source.
    from recon.output import KnowledgeRef, Target, Reflection, make_proposal_id
    item = draft(op)
    proposal = ChangeProposal(proposal_id=make_proposal_id(template.id,KnowledgeRef.of(source),'ON-01',op),
        signal_id=None, source=KnowledgeRef.of(source), target=Target(doc_id=template.id,title='Synthetic',
        owner='Synthetic',version=template.version,item_id='ON-01',section=None),op=op,
        current="| ON-01 | abcdefg | HR | original |",proposed=item.proposed,check=item.check,quote=item.quote,evidence_refs=['synthetic:policy'],
        judgement='확정',reason=None,retro=[],reflection=Reflection(status='남음',checked_on=None,
        observed_version=None,observed=None,new_item_id=None,reason=None,decision=None))
    rebuilt=reflect(proposal,kb,[],{},instant(11),{})
    assert rebuilt.judgement == ('확정' if confirmed else '확인 필요')
    assert rebuilt.reason == (None if confirmed else ITEM_METADATA_MISSING_REASON)


@pytest.mark.parametrize('source_day,confirmed',[(2,False),(3,True)])
@pytest.mark.parametrize('op',['modify','remove'])
def test_available_edition_proposal_uses_source_date_gate(source_day,confirmed,op):
    source, template, kb=fixture(source_day)
    proposal,=to_proposals(_KnowledgeLink(source,()),[draft(op)],kb,[],{},instant())
    assert proposal.target.version == template.version
    assert proposal.judgement == ('확정' if confirmed else '확인 필요')
