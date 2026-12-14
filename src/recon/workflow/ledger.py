"""Append-only workflow audit and server-owned decision rounds."""
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from hashlib import sha256
from typing import Annotated, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from recon.access import is_safe_ref
from recon.workflow.checkpoint import GRAPH_VERSION, STATE_SCHEMA_VERSION, is_round_ref
from recon.workflow.digests import digest
from recon.workflow.state import ABANDONABLE_REASONS, COMPLETED_REASONS, FAILED_REASONS, WorkflowState

REFUSALS = frozenset({
    "permission_denied", "run_busy", "run_terminal", "resume_version_incompatible",
    "checkpoint_invalid", "resume_context_mismatch", "access_sync_unverified",
    "knowledge_unapproved", "operations_halted", "db_unavailable", "checkpoint_write_refused",
    "decision_subject_changed", "decision_conflict", "decision_round_stale", "node_failed",
}) | COMPLETED_REASONS.keys() | FAILED_REASONS


class AuditEvent(StrEnum):
    RUN_STARTED = "run_started"
    RUN_FINISHED = "run_finished"
    RUN_ABANDONED = "run_abandoned"
    RESUME_REQUESTED = "resume_requested"
    RUN_RESUMED = "run_resumed"
    RESUME_REFUSED = "resume_refused"
    CHECKPOINTS_PURGED = "checkpoints_purged"
    DECISION_RECORDED = "decision_recorded"
    DECISION_DUPLICATE = "decision_duplicate"
    DECISION_CONFLICT = "decision_conflict"


def append_audit(conn, run_id, event, actor_ref, reason=None,
                 versions=(GRAPH_VERSION, STATE_SCHEMA_VERSION), *, refusal_audit_id=None):
    if (not all(map(is_safe_ref, (run_id, actor_ref, *versions)))
            or (reason is not None and reason not in REFUSALS)):
        raise ValueError("invalid_audit_record")
    result = conn.execute(
        """INSERT INTO recon.workflow_audit
           (run_id,event,actor_ref,reason,graph_version,state_schema_version,execution_epoch,refusal_audit_id)
           SELECT %s,%s,%s,%s,%s,%s,execution_epoch,%s FROM recon.workflow_run WHERE run_id=%s""",
        (run_id, AuditEvent(event).value, actor_ref, reason, *versions, refusal_audit_id, run_id),
    )
    if result.rowcount != 1:
        raise ValueError("invalid_audit_record")


HexDigest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class ReviewSubject(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True,
                              revalidate_instances="always")
    knowledge_digest: HexDigest
    rules_digest: HexDigest
    prompt_digest: HexDigest
    result_digest: HexDigest

    def digest(self, proposal_id):
        WorkflowState._sorted_ids((proposal_id,))
        return digest(ReviewSubject.model_validate(self).model_dump() | {"proposal_id": proposal_id})


def new_server_ref(prefix, generate_uuid):
    for _ in range(16):
        ref = f"{prefix}-{generate_uuid().hex}"
        if is_safe_ref(ref):
            return ref
    raise ValueError("dependency_failed")


def run_lock_key(run_id):
    fingerprint = sha256(("recon.workflow:" + run_id).encode("utf-8")).digest()
    return tuple(int.from_bytes(fingerprint[index:index + 4], "big", signed=True) for index in (0, 4))


@dataclass(frozen=True)
class ReviewRound:
    round_ref: str
    decision_version: int


@dataclass(frozen=True)
class DecisionOutcome:
    code: Literal["recorded", "duplicate", "decision_conflict", "decision_subject_changed",
                  "decision_round_stale"]
    decision_version: int | None = None
    decision: str | None = None


def _review_lock_key(run_id, proposal_id):
    prefix = digest(["workflow-review", run_id, proposal_id])[:16]
    return int.from_bytes(bytes.fromhex(prefix), "big", signed=True)


def open_review_round(conn, run_id, proposal_id, subject: ReviewSubject):
    subject_hash = ReviewSubject.model_validate(subject).digest(proposal_id)
    with conn.transaction():
        # Preserve the existing non-winning opener result for simultaneous requests.
        locked = conn.execute("SELECT pg_try_advisory_xact_lock(%s::bigint) AS locked",
                              (_review_lock_key(run_id, proposal_id),)).fetchone()
        if not locked["locked"]:
            return None
        round_ref = new_server_ref("round", uuid4)
        row = conn.execute(
            """INSERT INTO recon.review_round
                   (run_id, proposal_id, decision_version, subject_digest, round_ref)
               SELECT %s, %s, coalesce(max(decision_version), 0) + 1, %s, %s
               FROM recon.review_round WHERE run_id=%s AND proposal_id=%s
               RETURNING decision_version""",
            (run_id, proposal_id, subject_hash, round_ref, run_id, proposal_id),
        ).fetchone()
    return ReviewRound(round_ref, row["decision_version"])


def record_decision(conn, run_id, proposal_id, round_ref, decision, actor_ref, subject: ReviewSubject):
    if decision not in {"approve", "reject"} or not is_safe_ref(actor_ref):
        raise ValueError("invalid_review_decision")
    if not is_round_ref(round_ref):
        return DecisionOutcome("decision_subject_changed")
    subject_hash = ReviewSubject.model_validate(subject).digest(proposal_id)
    with conn.transaction():
        conn.execute("SELECT pg_advisory_xact_lock(%s::bigint)",
                     (_review_lock_key(run_id, proposal_id),))
        row = conn.execute(
            """SELECT r.decision_version,r.subject_digest,d.decision,
                      EXISTS (SELECT 1 FROM recon.review_round newer
                              WHERE newer.run_id=r.run_id AND newer.proposal_id=r.proposal_id
                                AND newer.decision_version>r.decision_version) AS stale
               FROM recon.review_round r LEFT JOIN recon.review_decision d
                    USING (run_id,proposal_id,decision_version)
               WHERE r.round_ref=%s AND r.run_id=%s AND r.proposal_id=%s""",
            (round_ref, run_id, proposal_id),
        ).fetchone()
        if row is None or row["subject_digest"] != subject_hash:
            return DecisionOutcome("decision_subject_changed")
        version = row["decision_version"]
        existing = row["decision"]
        if existing is None and row["stale"]:
            append_audit(conn, run_id, AuditEvent.DECISION_CONFLICT, actor_ref, "decision_round_stale")
            return DecisionOutcome("decision_round_stale", version)
        if existing is None:
            inserted = conn.execute(
                """INSERT INTO recon.review_decision
                   (run_id,proposal_id,decision_version,decision,decided_by) VALUES (%s,%s,%s,%s,%s)
                   ON CONFLICT DO NOTHING RETURNING decision""",
                (run_id, proposal_id, version, decision, actor_ref),
            ).fetchone()
            if inserted is not None:
                append_audit(conn, run_id, AuditEvent.DECISION_RECORDED, actor_ref)
                return DecisionOutcome("recorded", version, decision)
            existing = conn.execute(
                """SELECT decision FROM recon.review_decision
                   WHERE run_id=%s AND proposal_id=%s AND decision_version=%s""",
                (run_id, proposal_id, version),
            ).fetchone()["decision"]
        if existing == decision:
            append_audit(conn, run_id, AuditEvent.DECISION_DUPLICATE, actor_ref)
            return DecisionOutcome("duplicate", version, existing)
        append_audit(conn, run_id, AuditEvent.DECISION_CONFLICT, actor_ref, "decision_conflict")
        return DecisionOutcome("decision_conflict", version)


def abandon_run(conn, run_id, refusal_id, actor_ref, reason):
    if (type(refusal_id) is not int or refusal_id <= 0 or reason not in ABANDONABLE_REASONS
            or not all(map(is_safe_ref, (run_id, actor_ref)))):
        raise ValueError("invalid_abandon_request")
    with conn.transaction():
        locked = conn.execute("SELECT pg_try_advisory_xact_lock(%s::int,%s::int) AS locked",
                              run_lock_key(run_id)).fetchone()
        if not locked["locked"]:
            raise ValueError("run_busy")
        row = conn.execute(
            """UPDATE recon.workflow_run
               SET lifecycle='failed',reason=%s,execution_epoch=execution_epoch+1,
                   updated_at=now(),finished_at=now()
               WHERE run_id=%s AND lifecycle='running' AND EXISTS (
                   SELECT 1 FROM recon.workflow_audit a
                   WHERE a.audit_id=%s AND a.run_id=recon.workflow_run.run_id
                     AND a.event='resume_refused' AND a.reason=%s
                     AND a.execution_epoch=recon.workflow_run.execution_epoch)
               RETURNING graph_version,state_schema_version""",
            (reason, run_id, refusal_id, reason),
        ).fetchone()
        if row is None:
            raise ValueError("run_not_abandonable")
        append_audit(conn, run_id, AuditEvent.RUN_ABANDONED, actor_ref, reason,
                     versions=(row["graph_version"], row["state_schema_version"]),
                     refusal_audit_id=refusal_id)


def purge_checkpoints(conn, run_id, actor_ref):
    if not is_safe_ref(run_id) or not is_safe_ref(actor_ref):
        raise ValueError("invalid_purge_request")
    with conn.transaction():
        row = conn.execute(
            """SELECT thread_id,lifecycle,graph_version,state_schema_version
               FROM recon.workflow_run WHERE run_id=%s FOR UPDATE""", (run_id,),
        ).fetchone()
        if row is None or row["lifecycle"] == "running":
            raise ValueError("run_not_terminal")
        for statement in (
            "DELETE FROM recon.checkpoint_writes WHERE thread_id=%s",
            "DELETE FROM recon.checkpoint_blobs WHERE thread_id=%s",
            "DELETE FROM recon.checkpoints WHERE thread_id=%s",
        ):
            conn.execute(statement, (row["thread_id"],))
        append_audit(conn, run_id, AuditEvent.CHECKPOINTS_PURGED, actor_ref,
                     versions=(row["graph_version"], row["state_schema_version"]))
