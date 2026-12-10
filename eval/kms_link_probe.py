"""E8-26: inspect link targets in memory; export only a restricted public view."""
from __future__ import annotations

import argparse
import asyncio
from dataclasses import dataclass, field
from datetime import date, datetime
import hashlib
from html import unescape
from html.parser import HTMLParser
import json
import os
from pathlib import Path
import re
import sys
import tempfile
from uuid import UUID

import yaml

from eval.equivalence import WINDOWS_DEVICES, _no_links
from recon.access import KnowledgePolicyError
from recon.judge import KST
from recon.knowledge import KnowledgeBase, KnowledgeDoc, KnowledgeContent, validate_observation, capture_metadata
from eval.location_retrieval_eval import DiagnosticCorpus
from recon.notion_live import Observation
from recon.notion import Allowlist, fetch_pages
from recon.notion_normalize import NotionFetch, NotionReadError, _is_junction, to_knowledge_text

_UUID = r"(?:[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}|[0-9a-fA-F]{32})"
_MARKDOWN_LINK = re.compile(r'\[[^\]\n]*\]\(([^\s)]+)\)')
LINK_OUT_ROOT = Path(__file__).resolve().parents[1] / 'out'


@dataclass(frozen=True)
class LinkRef:
    kind: str
    target_id: str | None = field(repr=False)
    url: str | None = field(default=None, repr=False)


def _target(value: str) -> str | None:
    value = unescape(value)
    if re.fullmatch(_UUID, value):
        return str(UUID(value))
    match = re.fullmatch(r'https://(?:www\.notion\.so|notion\.so|app\.notion\.com)/(?:[^/?#\s]+/)*(?:[^/?#\s]+-)?(' + _UUID + r')(?:\?[^#\s]*)?(?:#[^\s]*)?', value)
    return str(UUID(match[1])) if match else None


class _LinkParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.refs = []
        self.pending = []

    def _append(self, kind, value):
        self.refs.append(LinkRef(kind, _target(value), value if value.startswith('https://') else None))

    def _flush(self):
        for match in _MARKDOWN_LINK.finditer(''.join(self.pending)):
            self._append('markdown', unescape(match[1]))
        self.pending.clear()

    def handle_starttag(self, tag, attrs):
        self._flush()
        if tag in ('mention-page', 'page'):
            attrs = dict(attrs)
            value = next((attrs[k] for k in ('page-id', 'id', 'url', 'href') if attrs.get(k)), '')
            self._append(tag, value)

    def handle_endtag(self, tag):
        self._flush()

    def handle_data(self, data):
        self.pending.append(data)

    def close(self):
        super().close()
        self._flush()


def extract_link_targets(raw: str) -> tuple[LinkRef, ...]:
    """Accept an MCP JSON envelope or a synthetic content fragment."""
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        text = raw
    else:
        if not isinstance(payload, dict) or not isinstance(payload.get('text'), str):
            raise ValueError('invalid_link_input')
        text = payload['text']
    if '<content>' in text:
        text = text.split('<content>', 1)[1].split('</content>', 1)[0]
    parser = _LinkParser()
    parser.feed(text)
    parser.close()
    return tuple(parser.refs)


def classify(link: LinkRef, allow: Allowlist, kb: KnowledgeBase, as_of: date) -> str:
    if link.target_id is None:
        return 'unresolved'
    entry = next((e for e in allow.entries if e.page_id == link.target_id), None)
    if entry is None:
        return 'not_allowlisted'
    valid = any(d.id == entry.doc_id and d.kind == entry.kind and d.access_scope == 'llm_allowed'
                and d.effective_from <= as_of and (d.effective_to is None or as_of < d.effective_to)
                for d in kb.docs)
    return 'allowlisted' if valid else 'unresolved'


def survives(link: LinkRef, normalized_text: str) -> bool:
    values = [link.url]
    if link.target_id:
        values.extend((link.target_id, link.target_id.replace('-', '')))
    return any(value and value.casefold() in normalized_text.casefold() for value in values)


def public_row(link: LinkRef, *, doc_id: str, ordinal: int, classification: str,
               normalized_text: str | None) -> dict:
    return dict(doc_id=doc_id, ordinal=ordinal, kind=link.kind, classification=classification,
                target_hash=hashlib.sha256(link.target_id.encode('utf-8')).hexdigest()[:8] if link.target_id else None,
                survives=survives(link, normalized_text) if normalized_text is not None else None)


def probe(raw: str, *, doc_id: str, allow: Allowlist, kb: KnowledgeBase,
          as_of: date, normalized_text: str) -> list[dict]:
    return [public_row(link, doc_id=doc_id, ordinal=i,
                       classification=classify(link, allow, kb, as_of), normalized_text=normalized_text)
            for i, link in enumerate(extract_link_targets(raw), 1)]


def knowledge_from_texts(texts: dict[str, str], *, observed_at: datetime | None = None) -> KnowledgeBase:
    """Validate normalized knowledge without writing surviving links to disk."""
    docs = []
    for doc_id, text in texts.items():
        opening, metadata, body = text.split('---\n', 2)
        if opening:
            raise ValueError('invalid_normalized_knowledge')
        values = yaml.safe_load(metadata)
        if observed_at is not None:
            values = capture_metadata(observed_at, 'link probe fetch capture') | values
        doc = KnowledgeDoc(**values, body=body, path=Path(f'{doc_id}.md'))
        validate_observation(doc, allow_replay=False)
        if doc.id != doc_id:
            raise ValueError('invalid_normalized_knowledge')
        docs.append(doc)
    return KnowledgeBase(tuple(docs))


def link_output_path(path: Path) -> Path:
    """The eval worktree owns reports even when recon is imported from #118."""
    path = path.absolute()
    _no_links(path)
    _no_links(LINK_OUT_ROOT)
    if any(_is_junction(p) for p in (path, *path.parents, LINK_OUT_ROOT, *LINK_OUT_ROOT.parents)):
        raise ValueError('invalid_path')
    if any(p.endswith(('.', ' ')) or p.split('.', 1)[0].upper() in WINDOWS_DEVICES for p in path.parts):
        raise ValueError('invalid_path')
    resolved = path.resolve()
    root = LINK_OUT_ROOT.resolve()
    if resolved == root or not resolved.is_relative_to(root):
        raise ValueError('invalid_path')
    if any(any(c in part for c in '<>:"|?*') for part in resolved.relative_to(root).parts):
        raise ValueError('invalid_path')
    return resolved


def _write_report(destination: Path, payload: dict) -> None:
    path = link_output_path(destination / 'report.json')
    with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', newline='\n',
                                     dir=path.parent, prefix='.report-', delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(json.dumps(payload, ensure_ascii=False, indent=2) + '\n')
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    try:
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def main(argv=None) -> int:
    """Human-run live entry point. Never persist the raw MCP responses."""
    from eval.kms_rag_baseline import SCENARIOS, read_link_inputs, run_scenario, score, search_view, verification_statuses, verify_labels

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--allowlist', type=Path, required=True)
    parser.add_argument('--as-of', type=date.fromisoformat, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--labels', type=Path, default=Path(__file__).resolve().parents[1] / 'out/e826/labels.local.json')
    args = parser.parse_args(argv)
    try:
        destination = link_output_path(args.out)
        destination.mkdir(parents=True, exist_ok=True)
        labels, digest, allow = read_link_inputs(args.labels, args.allowlist)
        raw = asyncio.run(fetch_pages(allow))
        captured_at = datetime.now(KST)
        refs = {e.doc_id: extract_link_targets(raw[e.doc_id]) for e in allow.entries}
        texts, normalization, fetches, metadata_docs = {}, {}, {}, []
        for entry in allow.entries:
            try:
                fetch = NotionFetch.from_response(raw[entry.doc_id], entry.doc_id)
                if fetch.properties.doc_id != entry.doc_id:
                    raise NotionReadError(entry.doc_id, 'invalid_fetch')
                fetches[entry.doc_id] = fetch
                props = fetch.properties
                # Only identity, permission and validity are needed for link classification.
                # This metadata view is never used for retrieval or normalization success.
                metadata_docs.append(KnowledgeContent(id=entry.doc_id, kind=entry.kind, title=props.title,
                    source=f'notion:{entry.doc_id}', version=props.version, effective_from=props.effective_from,
                    item_ids=(), access_scope='llm_allowed' if props.access == '읽어도 됨' else 'code_only',
                    body='', path=Path(f'{entry.doc_id}.md')))
            except NotionReadError as error:
                normalization[entry.doc_id] = {'status': 'invalid_knowledge', 'code': error.code}
        metadata_kb = DiagnosticCorpus(tuple(metadata_docs))
        classifications = {entry.doc_id: [classify(link, allow, metadata_kb, args.as_of)
                           for link in refs[entry.doc_id]] for entry in allow.entries}
        for entry in allow.entries:
            if entry.doc_id not in fetches:
                continue
            try:
                text = to_knowledge_text(fetches[entry.doc_id], entry)
                knowledge_from_texts({entry.doc_id: text}, observed_at=captured_at)
            except NotionReadError as error:
                normalization[entry.doc_id] = {'status': 'invalid_knowledge', 'code': error.code}
            else:
                texts[entry.doc_id] = text
                normalization[entry.doc_id] = {'status': 'valid', 'code': None}
        kb = knowledge_from_texts(texts, observed_at=captured_at)
        rows = [public_row(link, doc_id=entry.doc_id, ordinal=i,
                classification=classifications[entry.doc_id][i - 1], normalized_text=texts.get(entry.doc_id))
                for entry in allow.entries for i, link in enumerate(refs[entry.doc_id], 1)]
        result = run_scenario(kb, SCENARIOS[0])
        verify_labels(args.labels, digest)
        recall = score([result], labels)
        query = recall['queries']['R1']
        missing = bool(query['documents']['missed'][5] or query['rows']['missed'][5])
        invalid = any(row['status'] != 'valid' for row in normalization.values())
        security = any(row['survives'] for row in rows)
        payload = {'links': rows, 'R1': search_view(result), 'recall': recall,
                   'normalization': normalization, 'labels_sha256': digest,
                   'verification': verification_statuses(links=rows, result=result, labels=labels,
                       invalid=invalid, missing=missing, security_finding=security,
                       after_observation=Observation(Path('in-memory'), captured_at, kb.docs)),
                   'status': 'different' if invalid or missing or security else 'equal',
                   'security_finding': security}
        _write_report(destination, payload)
    except KnowledgePolicyError as error:
        print(error.code, file=sys.stderr)
        return 2
    except (ValueError, OSError, KeyError, TypeError):
        print('link_probe_input_error', file=sys.stderr)
        return 2
    print(json.dumps(payload, ensure_ascii=False))
    return 2 if invalid else 1 if payload['status'] == 'different' else 0


if __name__ == '__main__':
    raise SystemExit(main())
