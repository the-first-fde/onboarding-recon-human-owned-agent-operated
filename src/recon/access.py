"""E10-01: fail-closed collection policy and final model input boundary."""
from __future__ import annotations

import os
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from recon.models import KINDS

if TYPE_CHECKING:
    from recon.mapper import LlmClient

DEFAULT = Path(__file__).resolve().parents[2] / "rules" / "sources.yaml"


class FailClosedError(RuntimeError):
    """Policy or gate infrastructure failure: stop the whole execution."""


POLICY_CODES = frozenset({
    "replay_assumption_not_allowed", "observed_knowledge_cannot_be_promoted",
    "observation_precision_invalid",
})


KNOWLEDGE_POLICY_DEFAULT = "knowledge_policy_refused"


class KnowledgePolicyError(FailClosedError):
    """A fixed policy code and an optional separate diagnostic message."""

    def __init__(self, code: str, message: str | None = None):
        self.code = code if code in POLICY_CODES else KNOWLEDGE_POLICY_DEFAULT
        self.message = message
        super().__init__(self.code)


class AccessPolicyError(FailClosedError):
    """Only fixed policy codes may cross this boundary."""
    def __init__(self, code: str):
        self.code = code if code in {"access_policy_unavailable", "dm_not_allowed", "unknown_kind"} else "access_policy_unavailable"
        super().__init__(self.code)


@dataclass(frozen=True)
class AccessPolicy:
    allowed: frozenset[tuple[str, str]]


class _PolicyLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        keys = [self.construct_object(key, deep=deep) for key, _ in node.value]
        if len(keys) != len(set(keys)):
            raise ValueError("duplicate_key")
        return super().construct_mapping(node, deep=deep)


def load_access_policy(path: Path = DEFAULT) -> AccessPolicy:
    try:
        if path.is_symlink() or getattr(path, "is_junction", lambda: False)():
            raise ValueError
        value = yaml.load(path.read_text(encoding="utf-8"), Loader=_PolicyLoader)
        if not isinstance(value, dict) or set(value) != {"sources"} or not isinstance(value["sources"], dict):
            raise ValueError
        allowed = set()
        for channel, kinds in value["sources"].items():
            if not isinstance(channel, str) or not isinstance(kinds, list) or any(not isinstance(k, str) for k in kinds):
                raise ValueError
            if channel == "chat" and "dm" in kinds:
                raise AccessPolicyError("dm_not_allowed")
            if channel not in KINDS or any(k not in KINDS[channel] for k in kinds):
                raise AccessPolicyError("unknown_kind")
            allowed.update((channel, kind) for kind in kinds)
        if not allowed:
            raise ValueError
        return AccessPolicy(frozenset(allowed))
    except AccessPolicyError:
        raise
    except (OSError, ValueError, TypeError, yaml.YAMLError):
        raise AccessPolicyError("access_policy_unavailable") from None


def default_access_policy() -> AccessPolicy:
    return load_access_policy()



class ModelInputBlocked(RuntimeError):
    def __init__(self, code: str):
        self.code = code if code in {"pii_pattern", "answer_markers", "credential", "compensation_value"} else "blocked"
        super().__init__(self.code)


class ModelGateError(FailClosedError):
    def __init__(self):
        self.code = "model_gate_error"
        super().__init__(self.code)


_CREDENTIAL = re.compile(
    r"\b(?:sk-(?:ant-)?[\w-]{8,}|gh[pousr]_[\w]{16,}|github_pat_[\w]{16,}|xox[baprs]-[\w-]{8,})"
    r"|-----BEGIN (?:[A-Z0-9]+ )*PRIVATE KEY-----"
    r"|\beyJ[\w-]{8,}\.[\w-]{8,}\.[\w-]{8,}"
    r"|\bAuthorization\s*:\s*Basic\s+[A-Za-z0-9+/=]+"
    r"|\bBearer\s+[\w.\-+/=]{8,}", re.IGNORECASE)
_ASSIGNMENT = re.compile(
    r"(?<![\w])(?:비밀번호|password|passwd|pwd|pw|passcode|client[_ -]?secret|secret|api[_ -]?key|access[_ -]?token|token)"
    r"(?![\w])[\"']?\s*(?P<separator>[:=])\s*"
    r"(?:\"(?P<double>[^\"\r\n]*)(?:\"|(?=[\r\n]|\Z))|'(?P<single>[^'\r\n]*)(?:'|(?=[\r\n]|\Z))|(?P<bare>[^\s\"',;)}]+))",
    re.IGNORECASE)
_PAY_WORD = r"(?:처우|연봉(?:계약)?|급여|월급|기본급|성과급|인센티브|salary)"
_NUMBER = r"(?<![\d,.])\d[\d,]{0,23}(?:\.\d{1,2})?(?![\d,.])"
_MONEY = (r"(?:(?:[$₩€]|USD|KRW)\s*" + _NUMBER + "|" + _NUMBER
          + r"\s*(?:(?:천만|백만|십만|만|억|천|[kKmM])(?:\s*원)?|원|KRW|USD|달러)"
          + r"|(?<![가-힣])[영공일이삼사오육칠팔구십백천만억]{1,12}\s*원)(?![가-힣\d])")
_DATE_TOKEN = (r"(?:\d{4}년|\d{1,2}[월일]|"
               r"\d{4}[-./]\d{1,2}(?:[-./]\d{1,2})?)(?!\d)")
_GAP = r"(?:[^.。\n\r\d]|" + _DATE_TOKEN + r"){0,40}?"
_UNITLESS_NUMBER = r"(?<![\d,.])\d(?:,?\d){3,20}(?:\.\d{1,2})?(?![\d,.])(?!\s*(?:년|월|일|회|차|%))"
_COMPENSATION = re.compile(
    _PAY_WORD + _GAP + _MONEY
    + "|" + _MONEY + _GAP + _PAY_WORD
    + "|" + _PAY_WORD + _GAP + _UNITLESS_NUMBER, re.IGNORECASE)
_SPACED_RRN = re.compile(r"(?<!\d)\d{6}\s*-\s*[1-4]\d{6}(?!\d)")

_CREDENTIAL_END = re.compile(r'[ \t]*(?:$|[\r\n.,;)}。!?"\'])')


def _has_credential(text: str) -> bool:
    if _CREDENTIAL.search(text):
        return True
    # Context rows are JSON: inspect their escaped string values as well.
    text = text.replace('\\"', '"').replace("\\'", "'")
    for match in _ASSIGNMENT.finditer(text):
        value = next(match.group(name) for name in ("double", "single", "bare")
                     if match.group(name) is not None)
        if not value.strip():
            continue
        if match.group("separator") == "=" or match.group("bare") is None:
            return True
        if _CREDENTIAL_END.match(text, match.end()):
            return True
    return False


def is_safe_ref(ref: str) -> bool:
    """References are identifiers; never carry personal or authentication values."""
    if not isinstance(ref, str) or not re.fullmatch(r"[A-Za-z0-9가-힣ㄱ-ㅎㅏ-ㅣ_.:#/\-]{1,128}", ref):
        return False
    from recon.mapper import redact

    return (redact(ref) == ref and not _SPACED_RRN.search(ref)
            and not _has_credential(ref) and not _COMPENSATION.search(ref))


def check_model_input(system: str, user: str) -> str | None:
    # Lazy imports keep mapper's redact helper free of an import cycle and make
    # marker loading failures pass through the same fail-closed boundary.
    from recon.mapper import redact
    from recon.answer_markers import has_doc_answer_marker

    for original in (system, user):
        if not isinstance(original, str):
            raise TypeError
        normalized = unicodedata.normalize("NFKC", original)
        normalized = "".join(c for c in normalized if unicodedata.category(c) != "Cf")
        for text in dict.fromkeys((original, normalized)):
            if redact(text) != text or _SPACED_RRN.search(text):
                return "pii_pattern"
            if has_doc_answer_marker(text):
                return "answer_markers"
            if _has_credential(text):
                return "credential"
            if _COMPENSATION.search(text):
                return "compensation_value"
    return None


def enforce_model_input(system: str, user: str) -> None:
    try:
        code = check_model_input(system, user)
        if code is not None and code not in {"pii_pattern", "answer_markers", "credential", "compensation_value"}:
            raise ValueError
    except Exception:
        raise ModelGateError() from None
    if code is not None:
        raise ModelInputBlocked(code)


class GuardedClient:
    def __new__(cls, inner: LlmClient) -> GuardedClient:
        return inner if isinstance(inner, cls) else super().__new__(cls)

    def __init__(self, inner: LlmClient) -> None:
        if inner is not self:
            self.inner = inner

    def __getattr__(self, name: str) -> Any:
        inner = object.__getattribute__(self, "inner")
        return getattr(inner, name)

    def complete(self, system: str, user: str) -> str:
        enforce_model_input(system, user)
        return self.inner.complete(system, user)


def require_mcp_context_exception() -> None:
    if os.environ.get("RECON_MCP_CONTEXT_EXCEPTION") != "accepted":
        raise RuntimeError("mcp_context_exception_not_accepted")
