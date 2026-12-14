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
