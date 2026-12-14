"""Content-free state channels and validated workflow outcomes."""
from __future__ import annotations

import re
from datetime import datetime
from enum import StrEnum
from typing import Annotated, Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from recon.access import KNOWLEDGE_POLICY_DEFAULT, POLICY_CODES, is_safe_ref
from recon.clock import aware
from recon.output import ANCHOR, PROPOSAL_ID


class WorkflowMode(StrEnum):
    EVALUATION = "evaluation"


NodeName = Literal["collect", "classify_signal", "select_template", "draft",
                   "judge_rules", "verify_reflection"]
RunStatus = Literal["running", "completed", "failed"]
Analysis = Literal["analyzed", "not_applicable", "needs_review", "not_measured", "unsupported"]

COMPLETED_REASONS: dict[str, Analysis] = {
    "proposals_ready": "analyzed",
    "no_proposals": "analyzed",
    "proposals_rejected": "needs_review",
    "not_signal_kind": "not_applicable",
    "no_linked_knowledge": "needs_review",
    "signal_ambiguous": "needs_review",
    "template_not_effective": "needs_review",
    "draft_cache_miss": "not_measured",
    "draft_empty": "needs_review",
    "draft_rejected_only": "needs_review",
    "draft_schema_failed": "needs_review",
    "unsupported_prompt_item_id": "unsupported",
}
POLICY_FAILURES = POLICY_CODES | {KNOWLEDGE_POLICY_DEFAULT,
                                "access_policy_unavailable", "dm_not_allowed", "unknown_kind"}
FAILED_REASONS = POLICY_FAILURES | {
    "invalid_input", "signal_not_collected", "signal_not_observed",
    "collection_failed", "access_denied", "observation_ambiguous", "model_gate_error",
    "model_input_blocked", "draft_context_rejected", "prompt_read_failed", "dependency_failed",
    "source_unavailable", "template_access_denied", "result_contract_failed", "collector_unsupported",
}


ABANDONABLE_REASONS = frozenset({
    "checkpoint_invalid", "resume_version_incompatible", "resume_context_mismatch",
})


class _Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, hide_input_in_errors=True,
                              revalidate_instances="always")


class _RequestFields(_Contract):
    @field_validator("run_id", "signal_ref", check_fields=False)
    @classmethod
    def _safe_identifier(cls, value: str | None) -> str | None:
        if value is not None and not is_safe_ref(value):
            raise ValueError("unsafe identifier")
        return value

    @field_validator("as_of", mode="before", check_fields=False)
    @classmethod
    def _kst(cls, value: object) -> datetime | None:
        if value is None:
            return None
        if isinstance(value, str):
            try:
                value = datetime.fromisoformat(value)
            except ValueError:
                raise ValueError("ISO timestamp with timezone required") from None
        if not isinstance(value, datetime):
            raise ValueError("timestamp with timezone required")
        try:
            return aware(value)
        except OverflowError:
            raise ValueError("timestamp outside supported range") from None


class WorkflowInput(_RequestFields):
    run_id: str
    as_of: datetime
    mode: WorkflowMode
    signal_ref: str


class StepResult(_Contract):
    node: NodeName
    status: Literal["ok", "stopped", "failed"]
    reason: str | None = None

    @model_validator(mode="after")
    def _status_matches_reason(self) -> Self:
        if ((self.status == "ok" and self.reason is None)
                or (self.status == "stopped" and self.reason in COMPLETED_REASONS)
                or (self.status == "failed" and self.reason in FAILED_REASONS - {"invalid_input", "collector_unsupported"})):
            return self
        raise ValueError("invalid step outcome")


def append_steps(
    previous: tuple[StepResult, ...], updates: tuple[StepResult, ...],
) -> tuple[StepResult, ...]:
    # Checkpoint serialization can restore tuples as lists.
    return tuple(previous) + tuple(updates)


Count = Annotated[int, Field(ge=0, strict=True)]


class WorkflowState(_RequestFields):
    """Only the invalid-input result can omit the request fields."""

    run_id: str | None = None
    as_of: datetime | None = None
    mode: WorkflowMode | None = None
    signal_ref: str | None = None
    run_status: RunStatus = "running"
    analysis: Analysis | None = None
    reason: str | None = None
    rules_version: str | None = None
    knowledge_version: str | None = None
    source_ref: str | None = None
    template_ref: str | None = None
    prompt_version: str | None = None
    draft_attempts: Count = 0
    draft_valid: Count = 0
    draft_rejected: Count = 0
    proposal_ids: tuple[str, ...] = ()
    steps: Annotated[tuple[StepResult, ...], append_steps] = ()

    @field_validator("rules_version", "knowledge_version", "prompt_version")
    @classmethod
    def _safe_version(cls, value: str | None) -> str | None:
        return cls._safe_identifier(value)

    @field_validator("source_ref", "template_ref")
    @classmethod
    def _safe_kms_ref(cls, value: str | None) -> str | None:
        if value is None:
            return value
        doc_id, _, version = value[4:].partition("@")
        if (not value.startswith("kms:") or len(value) > 128 or value.count("@") != 1
                or not is_safe_ref(doc_id) or not is_safe_ref(version)):
            raise ValueError("invalid knowledge reference")
        return value

    @field_validator("proposal_ids")
    @classmethod
    def _sorted_ids(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        for value in values:
            identity, _, tail = value.partition("/")
            anchor, _, operation = tail.partition("/")
            parts = identity.split("@")
            if (not re.fullmatch(PROPOSAL_ID, value) or len(parts) != 3
                    or not all(is_safe_ref(part) for part in parts) or not ANCHOR.fullmatch(anchor)
                    or operation not in {"add", "modify", "remove"}):
                raise ValueError("invalid proposal identifier")
        return tuple(sorted(values))

    @model_validator(mode="after")
    def _approved_outcome(self) -> Self:
        has_request = (self.run_id, self.mode, self.signal_ref, self.as_of)
        if self.reason == "invalid_input":
            if (self.run_status == "failed" and self.analysis is None
                    and self.model_dump(exclude_defaults=True) == {
                        "run_status": "failed", "reason": "invalid_input",
                    }):
                return self
        elif all(value is not None for value in has_request):
            if self.run_status == "running" and self.analysis is None and self.reason is None:
                return self
            if (self.run_status == "completed" and self.reason in COMPLETED_REASONS
                    and self.analysis == COMPLETED_REASONS[self.reason]):
                return self
            if self.run_status == "failed" and self.reason in FAILED_REASONS and self.analysis is None:
                return self
        raise ValueError("invalid workflow outcome")
