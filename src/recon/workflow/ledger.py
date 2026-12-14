"""Append-only workflow audit and server-owned decision rounds."""
from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from recon.access import is_safe_ref
from recon.workflow.checkpoint import GRAPH_VERSION, STATE_SCHEMA_VERSION
from recon.workflow.digests import digest
from recon.workflow.state import COMPLETED_REASONS, FAILED_REASONS, WorkflowState

REFUSALS = frozenset({
    "permission_denied", "run_busy", "run_terminal", "resume_version_incompatible",
    "checkpoint_invalid", "resume_context_mismatch", "access_sync_unverified",
    "knowledge_unapproved", "operations_halted", "db_unavailable", "checkpoint_write_refused",
    "decision_subject_changed", "decision_conflict", "node_failed",
}) | COMPLETED_REASONS.keys() | FAILED_REASONS


class AuditEvent(StrEnum):
    RUN_STARTED = "run_started"
    RUN_FINISHED = "run_finished"
    RESUME_REQUESTED = "resume_requested"
    RUN_RESUMED = "run_resumed"
    RESUME_REFUSED = "resume_refused"
    CHECKPOINTS_PURGED = "checkpoints_purged"
    DECISION_RECORDED = "decision_recorded"
    DECISION_DUPLICATE = "decision_duplicate"
    DECISION_CONFLICT = "decision_conflict"


def append_audit(conn, run_id, event, actor_ref, reason=None,
                 versions=(GRAPH_VERSION, STATE_SCHEMA_VERSION)):
    if (not all(map(is_safe_ref, (run_id, actor_ref, *versions)))
            or (reason is not None and reason not in REFUSALS)):
        raise ValueError("invalid_audit_record")
    conn.execute(
        """INSERT INTO recon.workflow_audit
           (run_id,event,actor_ref,reason,graph_version,state_schema_version)
           VALUES (%s,%s,%s,%s,%s,%s)""",
        (run_id, AuditEvent(event).value, actor_ref, reason, *versions),
    )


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


@dataclass(frozen=True)
class DecisionOutcome:
    code: Literal["recorded", "duplicate", "decision_conflict", "decision_subject_changed"]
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
        row = conn.execute(
            """INSERT INTO recon.review_round (run_id, proposal_id, decision_version, subject_digest)
               SELECT %s, %s, coalesce(max(decision_version), 0) + 1, %s
               FROM recon.review_round WHERE run_id=%s AND proposal_id=%s
               ON CONFLICT DO NOTHING RETURNING decision_version""",
            (run_id, proposal_id, subject_hash, run_id, proposal_id),
        ).fetchone()
    return row["decision_version"] if row else None


def record_decision(conn, run_id, proposal_id, decision, actor_ref, subject: ReviewSubject):
    if decision not in {"approve", "reject"} or not is_safe_ref(actor_ref):
        raise ValueError("invalid_review_decision")
    subject_hash = ReviewSubject.model_validate(subject).digest(proposal_id)
    with conn.transaction():
        conn.execute("SELECT pg_advisory_xact_lock(%s::bigint)",
                     (_review_lock_key(run_id, proposal_id),))
        round_row = conn.execute(
            """SELECT decision_version,subject_digest FROM recon.review_round
               WHERE run_id=%s AND proposal_id=%s ORDER BY decision_version DESC LIMIT 1""",
            (run_id, proposal_id),
        ).fetchone()
        if round_row is None or round_row["subject_digest"] != subject_hash:
            return DecisionOutcome("decision_subject_changed")
        version = round_row["decision_version"]
        key = (run_id, proposal_id, version)
        inserted = conn.execute(
            """INSERT INTO recon.review_decision
               (run_id,proposal_id,decision_version,decision,decided_by)
               VALUES (%s,%s,%s,%s,%s) ON CONFLICT DO NOTHING RETURNING decision""",
            (*key, decision, actor_ref),
        ).fetchone()
        if inserted is not None:
            append_audit(conn, run_id, AuditEvent.DECISION_RECORDED, actor_ref)
            return DecisionOutcome("recorded", version, decision)
        existing = conn.execute(
            """SELECT decision FROM recon.review_decision
               WHERE run_id=%s AND proposal_id=%s AND decision_version=%s""",
            key,
        ).fetchone()["decision"]
        if existing == decision:
            append_audit(conn, run_id, AuditEvent.DECISION_DUPLICATE, actor_ref)
            return DecisionOutcome("duplicate", version, existing)
        append_audit(conn, run_id, AuditEvent.DECISION_CONFLICT, actor_ref, "decision_conflict")
        return DecisionOutcome("decision_conflict", version)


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
