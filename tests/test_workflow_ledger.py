import pytest

from recon.workflow.ledger import ReviewSubject, record_decision


def test_subject_digest_binds_proposal_and_result():
    subject = ReviewSubject(knowledge_digest="1" * 64, rules_digest="2" * 64,
                            prompt_digest="3" * 64, result_digest="4" * 64)
    first = "template@policy@v1/ON-57/modify"
    assert subject.digest(first) != subject.digest("template@policy@v2/ON-57/modify")
    assert subject.digest(first) != subject.model_copy(update={"result_digest": "5" * 64}).digest(first)
    with pytest.raises(ValueError):
        subject.digest("not a proposal")


def test_record_decision_rejects_caller_selected_round():
    subject = ReviewSubject(knowledge_digest="1" * 64, rules_digest="2" * 64,
                            prompt_digest="3" * 64, result_digest="4" * 64)
    proposal = "template@policy@v1/ON-57/modify"
    with pytest.raises(TypeError, match="decision_version"):
        record_decision(None, "run-example", proposal, "round-" + "a" * 32, "approve", "fixture-actor", subject,
                        decision_version=1)


def test_round_and_decision_lock_same_key_before_reading_round():
    from contextlib import contextmanager
    from types import SimpleNamespace

    from recon.workflow.ledger import open_review_round

    calls = []

    class Connection:
        locked = True

        @contextmanager
        def transaction(self):
            calls.append("begin")
            yield
            calls.append("commit")

        def execute(self, sql, params):
            calls.append((sql, params))
            return SimpleNamespace(fetchone=lambda: {"locked": self.locked, "decision_version": 1,
                                                     "subject_digest": None})

    subject = ReviewSubject(knowledge_digest="1" * 64, rules_digest="2" * 64,
                            prompt_digest="3" * 64, result_digest="4" * 64)
    proposal = "template@policy@v1/ON-57/modify"
    conn = Connection()
    opened = open_review_round(conn, "run-example", proposal, subject)
    assert opened.decision_version == 1
    assert record_decision(conn, "run-example", proposal, opened.round_ref, "approve", "fixture-actor",
                           subject).code == "decision_subject_changed"
    begin, opening, _, committed, next_begin, recording, _, end = calls
    assert (begin, committed, next_begin, end) == ("begin", "commit", "begin", "commit")
    assert "pg_try_advisory_xact_lock" in opening[0]
    assert "pg_advisory_xact_lock" in recording[0]
    assert opening[1] == recording[1]
    conn.locked = False
    calls.clear()
    assert open_review_round(conn, "run-example", proposal, subject) is None
    assert calls == ["begin", opening, "commit"]


def test_r6_unknown_round_ref_is_rejected():
    from contextlib import nullcontext
    from types import SimpleNamespace

    conn = SimpleNamespace(transaction=nullcontext,
                           execute=lambda *_: SimpleNamespace(fetchone=lambda: None))
    subject = ReviewSubject(knowledge_digest="1" * 64, rules_digest="2" * 64,
                            prompt_digest="3" * 64, result_digest="4" * 64)
    outcome = record_decision(conn, "run-example", "template@policy@v1/ON-57/modify",
                              "round-" + "a" * 32, "approve", "fixture-actor", subject)
    assert outcome.code == "decision_subject_changed"


@pytest.mark.parametrize("refusal_id", [0, -1, True, "1"])
def test_abandon_rejects_invalid_refusal_id(refusal_id):
    from recon.workflow.ledger import abandon_run

    with pytest.raises(ValueError, match="invalid_abandon_request"):
        abandon_run(None, "run-example", refusal_id, "fixture-actor", "checkpoint_invalid")


def test_append_audit_rejects_missing_run():
    from types import SimpleNamespace
    from recon.workflow.ledger import AuditEvent, append_audit

    conn = SimpleNamespace(execute=lambda *args: SimpleNamespace(rowcount=0))
    with pytest.raises(ValueError, match="^invalid_audit_record$"):
        append_audit(conn, "run-missing", AuditEvent.RESUME_REFUSED, "fixture-actor",
                     "resume_context_mismatch")


def test_abandon_audit_retains_selected_refusal_id():
    from types import SimpleNamespace
    from recon.workflow.ledger import AuditEvent, append_audit

    calls = []
    conn = SimpleNamespace(execute=lambda sql, params: calls.append((sql, params)) or SimpleNamespace(rowcount=1))
    append_audit(conn, "run-example", AuditEvent.RUN_ABANDONED, "fixture-actor",
                 "resume_context_mismatch", refusal_audit_id=42)
    assert "refusal_audit_id" in calls[0][0]
    assert 42 in calls[0][1]
