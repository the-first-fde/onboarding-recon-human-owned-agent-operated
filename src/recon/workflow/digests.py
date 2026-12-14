"""Canonical hashes for approved inputs and temporary evaluation results."""
from __future__ import annotations

from hashlib import sha256
import json
from pathlib import Path

from pydantic import TypeAdapter

from recon.drafter import PROMPT_VERSION
from recon.kms_db import content_hash, edition_hash, file_hash

_PROMPT = Path(__file__).resolve().parents[3] / "prompts" / f"{PROMPT_VERSION}.md"
_JSON_VALUE = TypeAdapter(object)


def digest(value):
    normalized = _JSON_VALUE.dump_python(value, mode="json")
    encoded = json.dumps(normalized, sort_keys=True, separators=(",", ":"),
                         ensure_ascii=False, allow_nan=False).encode("utf-8")
    return sha256(encoded).hexdigest()


def knowledge_version(scope):
    editions = sorted((doc.id, doc.version) for doc in scope.kb.docs)
    return "sha256:" + sha256(json.dumps(editions, ensure_ascii=False).encode("utf-8")).hexdigest()


def input_digests(scope, source_knowledge):
    # Each PolicyCollector layer participates in source filtering.
    from recon.collectors import PolicyCollector

    collector = scope.collector
    policies = [sorted(scope.policy.allowed)]
    while type(collector) is PolicyCollector:
        policies.append(sorted(collector.policy.allowed))
        collector = collector.inner
    policies.append(sorted(collector.policy.allowed) if hasattr(collector, "policy") else None)
    observed = {(doc.id, doc.version) for doc in scope.kb.docs}
    editions = sorted((doc.id, doc.version, edition_hash(doc)) for doc in source_knowledge.docs
                      if (doc.id, doc.version) in observed)
    return {
        "knowledge_digest": digest(sorted((doc.id, doc.version, content_hash(doc))
                                          for doc in scope.kb.docs)),
        "rules_digest": digest(scope.rules),
        "policy_digest": digest([policies, scope.kb.allow_replay, editions,
                                 sorted((doc.id, doc.version, doc.access_scope, edition_hash(doc))
                                        for doc in scope.kb.docs)]),
        "decisions_digest": digest(scope.decisions),
        "prompt_digest": digest([file_hash(path.read_bytes()) for path in
                                 (_PROMPT, _PROMPT.with_suffix(".schema.json"))]),
    }


def step_digest(node, scope, update):
    values = {
        "collect": lambda: [scope.cases, scope.events, scope.future_ref_returned],
        "classify_signal": lambda: [scope.signal, None if scope.link is None else [
            scope.link.event.ref, scope.link.knowledge.id, scope.link.knowledge.version]],
        "select_template": lambda: None if scope.template is None else [
            scope.template.id, scope.template.version, content_hash(scope.template)],
        "draft": lambda: [scope.drafts, scope.draft_rejections, scope.draft_status,
                          scope.draft_response_hashes],
        "judge_rules": lambda: scope.candidates,
        "verify_reflection": lambda: scope.proposals,
    }
    return digest([values[node](), update])
